package scallama.model

import java.nio.file.{Files, Path, StandardCopyOption}
import scala.util.Using
import scallama.backend.{CpuBackend, KvCacheType, StartProgress}
import scallama.gguf.GgufFile

class NemoChonkSuite extends munit.FunSuite:
  private lazy val path: Path =
    val copy = Files.createTempFile("nemochonk", ".gguf")
    Using.resource(getClass.getResourceAsStream("/nemochonk/tiny.gguf"))(Files.copy(_, copy, StandardCopyOption.REPLACE_EXISTING))
    copy
  override def afterAll(): Unit = Files.deleteIfExists(path): Unit

  private def withModel(run: Transformer => Unit): Unit =
    Using.resource(GgufFile.open(path))(file => Using.resource(CpuBackend())(cpu => run(Transformer(cpu, file, maxBatch = 16))))

  test("the family loads on the processor and each layer keeps just the rows it reads") {
    withModel { model =>
      val config = model.config
      assertEquals(config.architecture.id, "nemochonk")
      assertEquals(config.recurrent.toSeq, Seq(true, true, false, true))
      assertEquals(config.memory.map(_.matrices), Some(2 * 64 * 128))
      assertEquals(config.memory.map(_.window), Some(3 * 2 * (128 + 3 * (128 + 64))))
      assertEquals(config.indexMemory(3), None)
      assertEquals(config.indexMemory(64, 5).map(_.window), Some(5 * 32))
      assertEquals(model.cacheBytes(64), 64L * 2 * 32 * 4)
    }
  }

  private val reference = Using.resource(scala.io.Source.fromResource("nemochonk/reference.txt")) { input =>
    input.getLines().map(_.split(" ")).toVector
  }
  private val tokens = reference.head.tail.map(_.toInt)
  private val prompt = Input.tokens(tokens)
  private val logits = reference.filter(_.head == "logits").map(_.tail.map(_.toFloat))
  private def difference(actual: Array[Float], expected: Array[Float]): Float =
    assertEquals(actual.length, expected.length)
    actual.indices.map(i => Math.abs(actual(i) - expected(i))).max

  private def check(actual: Array[Float], expected: Array[Float], label: String): Unit =
    val error = difference(actual, expected)
    assert(error <= 1e-5f, s"$label maximum absolute difference $error")

  private def checkRows(rows: IndexedSeq[Array[Float]], start: Int = 0): Unit =
    assertEquals(rows.size, tokens.length - start)
    rows.indices.foreach(i => check(rows(i), logits(i + start), s"token ${i + start}"))

  test("all logits for the whole prompt, several batches, split prompts and single steps") {
    withModel { model =>
      assertEquals(logits.length, tokens.length)
      val whole = model.newSession(64).evalEach(tokens)
      checkRows(whole)
      println(s"NemoChonk maximum absolute logit error ${whole.indices.map(i => difference(whole(i), logits(i))).max}")
      for split <- 1 until tokens.length do
        val s = model.newSession(64)
        check(s.eval(prompt.take(split)), logits(split - 1), "prefix")
        checkRows(s.evalEach(tokens.drop(split)), split)
      val single = model.newSession(64)
      prompt.indices.foreach(i => check(single.eval(Array(prompt(i))), logits(i), s"step $i"))
      check(model.newSession(3).eval(prompt.take(3)), logits(2), "whole context fits in the index budget")
    }
    Using.resource(GgufFile.open(path))(file => Using.resource(CpuBackend()) { cpu =>
      val model = Transformer(cpu, file, maxBatch = 4)
      checkRows(model.newSession(64).evalEach(tokens))
    })
  }

  test("every component of every stream after each layer") {
    import scallama.backend.{KvLayout, Span}
    Using.resource(GgufFile.open(path))(file => Using.resource(CpuBackend()) { cpu =>
      val c = ModelConfig.fromGguf(file)
      val n = tokens.length
      val weights = Weights[cpu.type](cpu, file, c)
      val stack = Layers[cpu.type](weights, c, n)
      val x = cpu.alloc(n * c.dim)
      tokens.indices.foreach(i => weights.embed(tokens(i), x, i * c.dim))
      val cache = cpu.kvCache(KvLayout.dense(n, c.kvWidths.toIndexedSeq))
      val memory = cpu.memory(c.recurrent.count(identity), c.memory.get)
      val index = c.indexMemory(n).map(cpu.memory(c.recurrent.count(!_), _))
      val run = stack.Run(cache, Some(memory), Span(0, n, 0), None, index = index)
      stack.begin(x, n, i => Some(tokens(i)))
      for l <- 0 until c.layers do
        stack(l, x, n, Seq(run))
        val state = stack.streamState(n).get
        val expected = reference.find(_.head == s"l_out-$l").get.tail.map(_.toFloat)
        val ordered = Array.tabulate(state.length)(i => state(i / (3 * c.dim) * 3 * c.dim + (i % 3) * c.dim + i / 3 % c.dim))
        check(ordered, expected, s"layer $l")
        println(s"NemoChonk layer $l maximum absolute stream error ${difference(ordered, expected)}")
    })
  }

  test("several sequences at different positions across a batch boundary") {
    withModel { model =>
      val begun = model.newSession(64)
      begun.eval(prompt.take(5)): Unit
      val answers = model.evalTogether(Seq(model.newSession(64) -> prompt, begun -> prompt.drop(5), model.newSession(3) -> prompt.take(3)))
      check(answers(0), logits.last, "whole")
      check(answers(1), logits.last, "continued")
      check(answers(2), logits(2), "short")
    }
  }

  test("rewind and fork restore the matrices, convolution history and prefix of index keys") {
    withModel { model =>
      val original = model.newSession(64, paged = false, first = 3, cuts = false, pages = false)
      check(original.eval(prompt.take(3)), logits(2), "before growth")
      check(original.eval(prompt.slice(3, 6)), logits(5), "after growth")
      original.mark()
      original.eval(prompt.takeRight(3)): Unit
      val copy = model.newSession(64)
      assertEquals(Fork(model)(original, copy, prompt, 6), 6)
      assertEquals(original.truncate(7), 6)
      checkRows(original.evalEach(tokens.drop(6)), 6)
      original.close()
      checkRows(copy.evalEach(tokens.drop(6)), 6)
    }
  }

  test("a parked prefix resumes in another session after the original has closed") {
    Using.resource(GgufFile.open(path))(file => Using.resource(CpuBackend.forModel(Architecture.NemoChonk, file.tensors.values,
      KvCacheType.Native, StartProgress.Silent)) { cpu =>
      val model = Transformer(cpu, file, maxBatch = 16)
      val parked = ParkedStates[model.type](model)(model.backend.stateParking(ParkedStates.shape(model, 64), 0L, Some(1L << 20)).fold(fail(_), identity))
      assertEquals(parked.via.pageBytes, 64L * 3 * 32 * 4)
      val s = model.newSession(64)
      s.eval(prompt.take(7)): Unit
      val pages = IndexedSeq.fill(parked.via.pages(7))(parked.via.allocate().get)
      parked.out(s, 7, pages)
      parked.via.finish()
      s.close()
      val other = model.newSession(64)
      assertEquals(parked.back(other, prompt, 7)(Some(IndexedSeq.empty -> pages)), 7)
      checkRows(other.evalEach(tokens.drop(7)), 7)
    })
  }

  test("a complete page, a partial page and the state round-trip with native and Q8 keys") {
    for format <- Seq(KvCacheType.Native, KvCacheType.Q8) do
      Using.resource(GgufFile.open(path))(file => Using.resource(CpuBackend.forModel(Architecture.NemoChonk, file.tensors.values,
        format, StartProgress.Silent)) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 16)
        val all = Input.tokens(Array.tabulate(75)(i => tokens(i % tokens.length)))
        val original = model.newSession(96)
        original.eval(all.take(69)): Unit
        val parked = ParkedStates[model.type](model)(model.backend.stateParking(ParkedStates.shape(model, 96), 0L, Some(1L << 20)).fold(fail(_), identity))
        val page = parked.via.allocate().get
        val end = IndexedSeq.fill(parked.via.pages(69))(parked.via.allocate().get)
        parked.out(original, 0, page)
        parked.out(original, 69, end)
        parked.via.finish()
        val expected = original.eval(all.drop(69)).clone()
        original.close()
        val resumed = model.newSession(96)
        assertEquals(parked.back(resumed, all, 69)(Some(IndexedSeq(page) -> end)), 69)
        assertEquals(resumed.eval(all.drop(69)).toSeq, expected.toSeq)
      })
  }

  test("a request for Q8 KV on CUDA is refused before opening a device") {
    import scallama.{Device, EngineLoader, EngineOptions}
    val error = intercept[IllegalArgumentException](EngineLoader.load(path.toString, EngineOptions(device = Device.Cuda, kvCacheType = KvCacheType.Q8)))
    assert(error.getMessage.contains("NemoChonk") && error.getMessage.contains("--kv-cache q8") && error.getMessage.contains("--backend cpu"))
  }

  test("the directory rejects a Q2_K down matrix with whole blocks but the wrong row width") {
    import scallama.MadeUpGguf.{Tensor, meta, withFile}
    import scallama.gguf.GgmlType.Q2_K
    Using.resource(GgufFile.open(path)) { original =>
      val down = "blk.3.ffn_down_exps.weight"
      val tensors = original.tensors.values.map { t =>
        // Keep the same number of weights per expert.
        if t.name == down then Tensor(down, Seq(t.shape(0), t.shape(1) * t.cols / Q2_K.blockElems, Q2_K.blockElems), Q2_K)
        else Tensor(t.name, t.shape.toIndexedSeq)
      }
      withFile(original.metadata.map((k, v) => k -> meta(v)).toSeq, tensors.toSeq) { file =>
        val error = intercept[IllegalArgumentException](ModelConfig.fromGguf(file))
        assert(error.getMessage.contains(down) && error.getMessage.contains("Q2_K"), error.getMessage)
      }
    }
  }

  test("CUDA refuses an unsupported expert up matrix before loading the first weight") {
    import scallama.{Device, EngineOptions, NemoFiles}
    import scallama.MadeUpGguf.{Meta, Tensor, meta, withFile}
    import scallama.gguf.GgmlType.{MXFP4, Q5_0}
    Using.resource(GgufFile.open(path)) { original =>
      val metadata = original.metadata.map((k, v) => k -> meta(v)).updated("nemochonk.moe_latent_size", Meta.Num(32))
      val up = "blk.3.ffn_up_exps.weight"
      val down = "blk.3.ffn_down_exps.weight"
      val tensors = original.tensors.values.map { t =>
        // Widen the tiny fixture's latent dimension to one full block.
        val dims = t.shape.toIndexedSeq.map(d => if d == 16 then 32 else d)
        Tensor(t.name, dims, if t.name.endsWith("_exps.weight") then MXFP4 else t.tpe)
      }.toSeq
      for name <- Seq(up, down) do
        withFile(metadata.toSeq, tensors.map(t => if t.name == name then t.copy(tpe = Q5_0) else t)) { file =>
          val config = ModelConfig.fromGguf(file)
          def check(device: Device) = NemoFiles.checked(file, config, None, EngineOptions(device = device))
          Using.resource(CpuBackend())(cpu => Transformer(cpu, check(Device.Cpu), maxBatch = 1))
          def refused(load: => Any): Unit =
            val error = intercept[IllegalArgumentException](load)
            assert(error.getMessage.contains(name) && error.getMessage.contains("Q5_0"), error.getMessage)
          if name == up then
            val card = new CpuBackend():
              override private[scallama] val cudaOrdinal = Some(0)
              override def weight(t: scallama.gguf.TensorInfo): Weight = fail(s"started to upload $t")
            Using.resource(card)(backend => refused(Transformer(backend, file, maxBatch = 1)))
          for device <- Seq(Device.Auto, Device.Cuda) do
            if name == down then assert(check(device) eq file)
            else refused(check(device))
        }
    }
  }

  test("the list command and the loader agree on the architecture") {
    import scallama.{ListCommand, ModelKind, Support}
    val tiny = ListCommand.described(StoredModel("tiny", Files.size(path), path, None))
    assertEquals(tiny.kind, ModelKind.Text)
    assertEquals(tiny.support, Some(Support.Untested(Architecture.NemoChonk)))
    Using.resource(GgufFile.open(path))(file => Using.resource(CpuBackend.forModel(Architecture.NemoChonk, file.tensors.values,
      KvCacheType.Native, StartProgress.Silent)) { cpu =>
      checkRows(Transformer(cpu, file, maxBatch = 16).newSession(64).evalEach(tokens))
    })
  }

  test("a fork without index keys must start again when the target needs them") {
    withModel { model =>
      val short = model.newSession(3)
      short.eval(prompt.take(3)): Unit
      short.mark()
      val target = model.newSession(64)
      assertEquals(Fork(model)(short, target, prompt, 3), 0)
      checkRows(target.evalEach(tokens))
    }
  }

  test("a misplaced prediction layer, an image encoder and contradictory feed-forward widths are refused") {
    import scallama.MadeUpGguf.{Meta, Tensor, meta, withFile}
    Using.resource(GgufFile.open(path)) { original =>
      val metadata = original.metadata.map((k, v) => k -> meta(v))
      val tensors = original.tensors.values.map(t => Tensor(t.name, t.shape.toIndexedSeq)).toSeq
      def rejects(fields: Map[String, Meta], extra: Seq[Tensor], message: String): Unit =
        withFile((metadata ++ fields).toSeq, tensors ++ extra) { file =>
          val error = intercept[IllegalArgumentException](Using.resource(CpuBackend())(cpu => Transformer(cpu, file, maxBatch = 1)))
          assert(error.getMessage.contains(message), error.getMessage)
        }
      rejects(Map("nemochonk.nextn_predict_layers" -> Meta.Num(4)), Nil, "4 of 4 blocks")
      rejects(Map.empty, Seq(Tensor("blk.4.nextn.enorm.weight", Seq(32))), "MTP")
      rejects(Map.empty, Seq(Tensor("v.blk.0.attn_norm.weight", Seq(32))), "image encoder")
      rejects(Map("nemochonk.expert_feed_forward_length" -> Meta.Ints(Seq(0, 0, 32, 0))), Nil, "blk.3")
    }
  }

  test("the processor engine serves the reference prompt with parking enabled") {
    import scallama.{Device, Engine, EngineOptions, Prompt}
    val options = EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 2, parkedBytes = Some(1L << 20))
    Using.resource(Engine.load(path.toString, options)) { engine =>
      assertEquals(engine.config.architecture, Architecture.NemoChonk)
      assert(engine.parkedIn.exists(_.isRight), engine.parkedIn)
      // The fixture assigns one printable character to each ID after the three special tokens.
      val text = tokens.tail.map(id => (id + 30).toChar).mkString
      val answer = engine.nextTokenLogProbs(Prompt.Raw(text), logits.last.length).fold(e => fail(e.toString), identity)
      val normalizer = Math.log(logits.last.iterator.map(x => Math.exp(x.toDouble)).sum)
      assertEquals(answer.map(_._1).sorted, logits.last.indices.toSeq)
      for (id, value) <- answer do assertEqualsDouble(value, logits.last(id) - normalizer, 1e-5)
    }
    for (choice, message) <- Seq(options.copy(projector = Some(path.toString)) -> "image encoder", options.copy(draftModel = Some(path.toString)) -> "MTP") do
      val refused = intercept[IllegalArgumentException](Engine.load(path.toString, choice))
      assert(refused.getMessage.contains(message), refused.getMessage)
  }

  test("forking a marked prefix brings its stowed index back with its KV") {
    import scallama.backend.{KvLayout, MemorySize, Spilled}
    // The arrays themselves stand in for host copies. Both sessions have a fixed capacity here.
    val cpu = new CpuBackend():
      private def held[S, A](value: A): Spilled[S, A] = new Spilled[S, A]:
        def bytes: Long = 0L
        def back(size: S): A = value
        def close(): Unit = ()
      override private[scallama] def stowKv(cache: KvCache, rows: Int): Option[Spilled[KvLayout, KvCache]] = Some(held(cache))
      override private[scallama] def stowMemory(memory: Memory, part: MemorySize): Option[Spilled[MemorySize, Memory]] = Some(held(memory))
    Using.resource(cpu)(processor => Using.resource(GgufFile.open(path)) { file =>
      val model = Transformer(processor, file, maxBatch = 16)
      val source = model.newSession(64)
      source.eval(prompt.take(6)): Unit
      source.mark()
      assert(source.capacity.stow())
      assertEquals(source.recurrentState.index.isEmpty, true)
      val target = model.newSession(64)
      assertEquals(Fork(model)(source, target, prompt, 6), 6)
      checkRows(target.evalEach(tokens.drop(6)), 6)
    })
  }

  test("layer capture follows all three streams, including layers without a feed-forward block") {
    Using.resource(GgufFile.open(path))(file => Using.resource(CpuBackend()) { cpu =>
      val c = ModelConfig.fromGguf(file)
      val seen = Vector.newBuilder[LayerTrace.Point]
      LayerCapture.run(cpu, file, tokens) { row =>
        val at = row.at
        seen += at
        if at.state == "logits" then check(row.values, logits(at.position), at.toString)
        if at.state == "residual" && at.layer >= 0 && (at.block == "ffn" || at.block == "experts" || at.layer == 1) then
          val expected = reference.find(_.head == s"l_out-${at.layer}").get.tail
          check(row.values, Array.tabulate(c.dim)(i => expected((at.position * c.dim + i) * 3 + at.stream).toFloat), at.toString)
      }
      val points = seen.result()
      for position <- tokens.indices do
        val rows = points.filter(_.position == position)
        assertEquals(rows.filter(p => p.state == "residual" && p.layer >= 0).map(p => p.block -> p.stream),
          Vector("recurrent", "ffn", "recurrent", "attention", "experts", "recurrent", "experts").flatMap(b => (0 until 3).map(b -> _)))
        assertEquals(rows.count(_.state == "matrix"), 3)
        assertEquals(rows.count(_.state == "window"), 3)
        assertEquals(rows.filter(_.state == "key").map(_.block).sorted, Vector("attention", "index"))
        assertEquals(rows.count(_.state == "value"), 1)
        assertEquals(rows.count(_.state == "logits"), 1)
    })
  }
