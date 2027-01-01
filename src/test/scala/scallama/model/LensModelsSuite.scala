package scallama.model

import java.nio.file.{Files, StandardCopyOption}
import scala.collection.mutable.ArrayBuffer
import scala.concurrent.duration.*
import scala.util.Using
import scallama.{CardSuite, ExpertFixture, Fixtures, Inkling2Fixtures, Lfm2MoeFixture, MadeUpGguf, Qwen35MoeFixture}
import scallama.backend.{Backend, CpuBackend, DeltaShape, KvCacheType, KvLayout, Span, StreamMixer, StreamSize}
import scallama.cuda.{CudaBackend, FlintFixture}
import scallama.gguf.{GgmlType, GgufFile}

/** Compare full logits before sorting or rounding, on the same backend in fresh sessions. */
class LensModelsSuite extends CardSuite:
  override val cardLimit = 5.minutes

  private val ids = Array(1, 3, 0, 5, 2, 7, 4, 6)
  private val prompt = Input.tokens(ids)
  private val context = 16
  private def bits(values: Array[Float]) = values.iterator.map(java.lang.Float.floatToRawIntBits).toVector

  /** Runs `use` with a Jacobian lens whose matrices leave every state as it is. Every other one is F16: rows go
    * through those together, and through the rest one at a time.
    */
  private def withIdentity(config: ModelConfig)(use: JacobianLens => Unit): Unit =
    val shape    = Seq(config.dim, config.dim)
    val diagonal = for row <- 0 until config.dim; column <- 0 until config.dim yield row == column
    val tensors  = (0 until config.layers - 1).map { layer =>
      val name = s"jlens.blk.$layer.weight"
      if layer % 2 == 0 then MadeUpGguf.Tensor(name, shape, GgmlType.F16, raw = diagonal.flatMap(one => Seq[Byte](0, if one then 0x3c else 0)))
      else MadeUpGguf.Tensor(name, shape, f32 = diagonal.map(one => if one then 1f else 0f))
    }
    val metadata = Seq("general.architecture" -> MadeUpGguf.Meta.Str("jlens"), "jlens.target_layer" -> MadeUpGguf.Meta.Num(config.layers - 1),
      "jlens.embedding_length" -> MadeUpGguf.Meta.Num(config.dim))
    if tensors.nonEmpty then MadeUpGguf.withFile(metadata, tensors)(file => Using.resource(JacobianLens.open(file.path).fold(why => fail(why), identity))(use))

  /** A session whose cache starts smaller than the prompt: each way to run a pass has to make room for its rows. */
  private def fresh(model: Transformer): model.Session = model.newSession(context, paged = false, first = 2, cuts = false, pages = false)

  private def compare(backend: Backend, file: GgufFile, batch: Int, checkBatch: Boolean, jacobian: Boolean): Unit =
    val model = Transformer(backend, file, maxBatch = batch, longPasses = Some(true), positions = context)
    backend.prefetch(0L)
    val (own, rows) = Using.resource(fresh(model)) { session =>
      val output = session.eval(prompt).clone()
      // Read the same completed pass one row at a time. A wider output product can round differently.
      (output, ids.indices.map(i => bits(model.logitsOf(session, i))))
    }
    assert(own.forall(_.isFinite) && own.min < own.max)
    val taps = Lens.taps(model.config, LensAsk(positions = LensPositions.All), ids.length).fold(why => fail(why), identity)
    val (out, cells) = Using.resource(fresh(model))(session => model.lensPass(session, prompt, taps)((_, _, logits) => bits(logits)))
    assertEquals(bits(out), bits(own))
    assertEquals(cells.size, model.config.layers * ids.length)
    assertEquals(cells.last, bits(own))
    assertEquals(cells.takeRight(ids.length), rows)
    // The states of a whole text are read by a pass of their own, and a marked prompt by another.
    assert(Using.resource(fresh(model))(_.states(prompt)).forall(_.isFinite))
    Using.resource(fresh(model))(session => assert(session.evalMarking(prompt.take(5), prompt.drop(5)).forall(_.isFinite)))
    if checkBatch then
      val expected = Using.resource(fresh(model))(_.evalEach(ids).map(bits))
      assertEquals(cells.takeRight(ids.length), expected)
      inParts(model)
    assertEquals(Lens.refusal(model.config), None)
    assertEquals(JacobianLens.refusal(model.config).isEmpty, jacobian)
    if jacobian then withIdentity(model.config) { lens =>
      val (_, carried) = Using.resource(fresh(model))(session => model.lensPass(session, prompt, taps, Some(lens))((_, _, logits) => bits(logits)))
      assertEquals(carried, cells)
    }

  /** A reading that begins behind the first positions and goes over several passes has the cells of one
    * that reads all in one pass. So it is on a new session and on one that holds the prompt already.
    */
  private def inParts(model: Transformer): Unit =
    def read(positions: LensPositions, rows: Int, cached: Boolean = false): LensReading =
      val taps = Lens.taps(model.config, LensAsk(positions = positions), ids.length).fold(why => fail(why), identity)
      Using.resource(fresh(model)) { session =>
        if cached then session.eval(prompt): Unit
        Lens.read(model)(session, LensPlan(prompt, taps, 3), held = 4L * rows * model.config.layers * model.config.dim)
      }
    val whole = read(LensPositions.All, rows = ids.length)
    val late  = whole.copy(cells = whole.cells.filter(_.position >= 3))
    assertEquals(read(LensPositions.Latest(5), rows = 2), late)
    assertEquals(read(LensPositions.Latest(5), rows = 2, cached = true), late)

  /** @param jacobian whether a Jacobian lens reads these models too */
  private def family(name: String, batch: Int = 8, jacobian: Boolean = true)(fixture: (GgufFile => Unit) => Unit): Unit =
    test(s"$name on CPU matches every logit at every position") {
      fixture(file => Using.resource(CpuBackend())(compare(_, file, batch, checkBatch = true, jacobian)))
    }
    for exact <- Seq(false, true) do test(s"$name on CUDA matches every next-token logit (exact=$exact)") {
      assume(Fixtures.hasCuda, "needs CUDA")
      fixture { file =>
        val config = ModelConfig.fromGguf(file)
        val dense = Option.when(config.experts.isDefined)(DenseRequest(file, config, batch, context, slots = 1))
        Using.resource(CudaBackend(exact = exact, kvCacheType = KvCacheType.Native, situ = config.looping.map(_.activation), dense = dense))(
          compare(_, file, batch, checkBatch = false, jacobian))
      }
    }

  private def resourceFile(resource: String)(run: GgufFile => Unit): Unit =
    val copy = Files.createTempFile("lens-fixture", ".gguf")
    try
      Using.resource(getClass.getResourceAsStream(resource))(Files.copy(_, copy, StandardCopyOption.REPLACE_EXISTING))
      Using.resource(GgufFile.open(copy))(run)
    finally Files.deleteIfExists(copy): Unit

  family("Qwen3.5 and Qwen3.8", batch = 3)(run => RecurrentModelFile.file(delta = true)(run))
  family("Qwen3.6 with routed and shared experts")(run => Qwen35MoeFixture(merged = true).withFile(run))
  family("Qwen4", batch = 3, jacobian = false)(Qwen4File(_))
  family("NemoChonk", batch = 3, jacobian = false)(resourceFile("/nemochonk/tiny.gguf"))
  family("Bonsai turned Qwen3.5", batch = 3)(resourceFile("/bonsai/tiny.gguf"))
  family("LFM2", batch = 3)(run => RecurrentModelFile.file(delta = false)(run))
  family("LFM2.5 with experts")(run => Lfm2MoeFixture().withFile(run))
  family("Gemma 4 with per-layer inputs and borrowed keys and values", jacobian = false)(GemmaLensFixture.withFile)
  family("Nemotron Lightning")(run => LightningFiles.tiny(run))
  family("Mistral 3")(run => Mistral3Fixture.withModel(run))
  family("Muse Glimmer")(run => MuseGlimmerFixture.ModelFixture().withModel(run))
  family("Inkling 2", batch = 3, jacobian = false)(run => Using.resource(GgufFile.open(Inkling2Fixtures.tiny))(run))
  family("Mixtral") { run =>
    val (metadata, tensors, _) = MixtralFixture.build(7)
    MadeUpGguf.withFile(metadata, tensors)(run)
  }
  family("Qwen3 with experts")(LensMixtures.qwen3)
  family("GPT-OSS")(LensMixtures.gptOss)
  family("Flint")(FlintFixture.withFile)
  family("Gemma 4 with dense blocks and experts")(Gemma4ExpertsSuite.withFile)

  test("Qwen4 intermediate layers match the streams passed through the output mixer") {
    Qwen4File { file =>
      Using.resource(CpuBackend()) { cpu =>
        val config = ModelConfig.fromGguf(file)
        val weights = Weights[cpu.type](cpu, file, config)
        val n = ids.length
        val stack = Layers[cpu.type](weights, config, n)
        val x = cpu.alloc(n * config.dim)
        ids.indices.foreach(i => weights.embed(ids(i), x, i * config.dim))
        val cache = cpu.kvCache(KvLayout.dense(n, config.kvWidths.toIndexedSeq))
        val memory = cpu.memory(config.recurrent.count(identity), Indexing.state(config, n).get)
        val ngrams = config.ngrams.get.rowsOfPass(n, Seq(NgramShape.Read(0, prompt, _ => None)))
        stack.begin(x, n, i => Some(ids(i)), ngrams)
        val index = config.indexMemory(n).map(cpu.memory(config.recurrent.count(!_), _))
        val run = stack.Run(cache, Some(memory), Span(0, n, 0), None, index = index)
        val streams = weights.streamed.get
        val mixed = cpu.alloc(n * config.dim)
        val shares = cpu.alloc(n * streams.size.count)
        val logits = cpu.alloc(n * config.vocabSize)
        val expected = (0 until config.layers).map { l =>
          stack(l, x, n, Seq(run))
          val state = stack.streamState(n).get
          cpu.mixStreams(state, n, streams.size, config.normEps, streams.beforeOutput, mixed, shares)
          cpu.matmul(mixed, n)(weights.output -> logits)
          ids.indices.map(r => bits(logits.slice(r * config.vocabSize, (r + 1) * config.vocabSize)))
        }
        assertNotEquals(expected(0)(0), expected(1)(0))
        assertNotEquals(expected(1)(0), expected.last(0))

        for batch <- Seq(n, 3) do
          val model = Transformer(cpu, file, maxBatch = batch, longPasses = Some(true), positions = context)
          val allTaps = Lens.taps(config, LensAsk(positions = LensPositions.All), n).fold(fail(_), identity)
          val (_, allCells) = Using.resource(fresh(model))(s => model.lensPass(s, prompt, allTaps)((_, _, logits) => bits(logits)))
          for (tap, actual) <- allTaps.lazyZip(allCells) do
            assertEquals(actual, expected(tap.layer)(tap.row), clues(batch, tap))

          val fewTaps = IndexedSeq(LensTap(1, 5), LensTap(1, 2), LensTap(1, 5), LensTap(2, 0))
          val (_, fewCells) = Using.resource(fresh(model))(s => model.lensPass(s, prompt, fewTaps)((_, _, logits) => bits(logits)))
          for (tap, actual) <- fewTaps.lazyZip(fewCells) do
            assertEquals(actual, expected(tap.layer)(tap.row), clues(batch, tap))
      }
    }
  }

  test("NemoChonk intermediate layers match the three streams read through the output head") {
    val reference = Using.resource(scala.io.Source.fromResource("nemochonk/reference.txt"))(_.getLines().map(_.split(" ")).toVector)
    val refTokens = reference.head.tail.map(_.toInt)
    val refPrompt = Input.tokens(refTokens)
    resourceFile("/nemochonk/tiny.gguf") { file =>
      Using.resource(CpuBackend()) { cpu =>
        val config = ModelConfig.fromGguf(file)
        val weights = Weights[cpu.type](cpu, file, config)
        val n = refTokens.length
        val stack = Layers[cpu.type](weights, config, n)
        val x = cpu.alloc(n * config.dim)
        refTokens.indices.foreach(i => weights.embed(refTokens(i), x, i * config.dim))
        val cache = cpu.kvCache(KvLayout.dense(n, config.kvWidths.toIndexedSeq))
        val memory = cpu.memory(config.recurrent.count(identity), config.memory.get)
        val index = config.indexMemory(n).map(cpu.memory(config.recurrent.count(!_), _))
        val run = stack.Run(cache, Some(memory), Span(0, n, 0), None, index = index)
        stack.begin(x, n, i => Some(refTokens(i)))
        val mixed = cpu.alloc(n * config.dim)
        val logits = cpu.alloc(n * config.vocabSize)
        val expected = (0 until config.layers).map { l =>
          stack(l, x, n, Seq(run))
          val state = stack.streamState(n).get
          cpu.nemoOps.get.read(state, 0, n, config.dim, weights.nano.get.head, mixed)
          cpu.rmsNorm(mixed, weights.outNorm.get, n, config.dim, config.normEps, mixed)
          cpu.matmul(mixed, n)(weights.output -> logits)
          refTokens.indices.map(r => bits(logits.slice(r * config.vocabSize, (r + 1) * config.vocabSize)))
        }
        assertNotEquals(expected(0)(0), expected(1)(0))
        assertNotEquals(expected(1)(0), expected.last(0))

        // Also check against the separate reference stream dumps in nemochonk/reference.txt.
        val fromDump = (0 until config.layers).map { l =>
          val raw = reference.find(_.head == s"l_out-$l").get.tail.map(_.toFloat)
          // reference.txt orders each row as (dim, stream); NemoOps.read expects (stream, dim).
          val state = Array.tabulate(raw.length) { i =>
            val row = i / (3 * config.dim)
            val stream = (i / config.dim) % 3
            val d = i % config.dim
            raw((row * config.dim + d) * 3 + stream)
          }
          cpu.nemoOps.get.read(state, 0, n, config.dim, weights.nano.get.head, mixed)
          cpu.rmsNorm(mixed, weights.outNorm.get, n, config.dim, config.normEps, mixed)
          cpu.matmul(mixed, n)(weights.output -> logits)
          refTokens.indices.map(r => logits.slice(r * config.vocabSize, (r + 1) * config.vocabSize))
        }

        for batch <- Seq(16, 4) do
          val model = Transformer(cpu, file, maxBatch = batch, longPasses = Some(true), positions = 64)
          val allTaps = Lens.taps(config, LensAsk(positions = LensPositions.All), n).fold(fail(_), identity)
          val (_, allCells) = Using.resource(model.newSession(64))(s => model.lensPass(s, refPrompt, allTaps)((_, _, logits) => logits.clone()))
          for (tap, actual) <- allTaps.lazyZip(allCells) do
            assertEquals(bits(actual), expected(tap.layer)(tap.row), clues(batch, tap))
            val dumpRow = fromDump(tap.layer)(tap.row)
            val maxDiff = actual.indices.map(i => Math.abs(actual(i) - dumpRow(i))).max
            assert(maxDiff <= 1e-5f, clues(batch, tap, maxDiff))

          val fewTaps = IndexedSeq(LensTap(1, 5), LensTap(1, 2), LensTap(1, 5), LensTap(2, 0))
          val (_, fewCells) = Using.resource(model.newSession(64))(s => model.lensPass(s, refPrompt, fewTaps)((_, _, logits) => bits(logits)))
          for (tap, actual) <- fewTaps.lazyZip(fewCells) do
            assertEquals(actual, expected(tap.layer)(tap.row), clues(batch, tap))
      }
    }
  }

  test("the lens needs a causal decoder with a vocabulary output") {
    RecurrentModelFile.file(delta = true) { file =>
      val config = ModelConfig.fromGguf(file)
      assert(Lens.refusal(config.copy(pooling = Some(Pooling.Last))).exists(_.contains("vectors")))
      assert(Lens.refusal(config.copy(causal = false)).exists(_.contains("causal")))
      val decision = DecisionHead(DecisionKind.Clef, Map.empty)
      assert(Lens.refusal(config.copy(decision = Some(decision), causal = false)).exists(_.contains("decision")))
    }
  }

  test("a Jacobian lens refuses a model with several residual streams while the logit lens reads it") {
    Qwen4File { file =>
      val config = ModelConfig.fromGguf(file)
      assertEquals(Lens.refusal(config, None), None)
      withIdentity(config) { lens =>
        val why = JacobianLens.refusal(config)
        assert(why.nonEmpty)
        assertEquals(Lens.refusal(config, Some(lens)), why)
      }
    }
  }

  test("direct lens calls refuse embedding, noncausal and decision models") {
    SlidingWindowFixture.modelFile(31, everywhere = true, family = "qwen3") { base =>
      val meta = base.metadata.toSeq.map((k, v) => k -> MadeUpGguf.meta(v))
      val tensors = base.tensors.values.toSeq.flatMap(ExpertFixture.stored)
      val cases = Seq(
        ("qwen3.pooling_type" -> MadeUpGguf.Meta.Num(3)) -> "vectors",
        ("qwen3.attention.causal" -> MadeUpGguf.Meta.Bool(false)) -> "causal",
        ("qwen3.decision.type" -> MadeUpGguf.Meta.Str("kev")) -> "decision",
      )
      for ((key, value), word) <- cases do
        MadeUpGguf.withFile(meta :+ (key -> value), tensors) { file =>
          Using.resource(CpuBackend()) { cpu =>
            val model = Transformer(cpu, file, maxBatch = context)
            val taps = IndexedSeq(LensTap(0, 0))
            val one = Input.tokens(Array(1))
            Using.resource(fresh(model)) { session =>
              val readErr = intercept[IllegalArgumentException](Lens.read(model)(session, LensPlan(one, taps, 1)))
              assert(readErr.getMessage.contains(word), clues(key, readErr.getMessage))
              val passErr = intercept[IllegalArgumentException](model.lensPass(session, one, taps)((_, _, logits) => logits))
              assert(passErr.getMessage.contains(word), clues(key, passErr.getMessage))
              assertEquals(session.position, 0)
            }
          }
        }
    }
  }

  test("ordinary evaluation does no extra backend work on single-stream and multi-stream models") {
    final case class Counts(allocs: Int, reads: List[Int], writes: Int, copies: Int, matmuls: Int,
        normalizedMatmuls: Int, rmsNorms: Int, mixes: List[Int], deltaNets: Int, outputRows: List[Int])
    class Counting(vocab: Int) extends CpuBackend:
      private val readsBuf = ArrayBuffer.empty[Int]
      private val mixesBuf = ArrayBuffer.empty[Int]
      private val outputRowsBuf = ArrayBuffer.empty[Int]
      private var allocCount = 0
      private var writeCount = 0
      private var copyCount = 0
      private var matmulCount = 0
      private var normMatmulCount = 0
      private var rmsNormCount = 0
      private var deltaCount = 0
      def reset(): Unit =
        readsBuf.clear(); mixesBuf.clear(); outputRowsBuf.clear()
        allocCount = 0; writeCount = 0; copyCount = 0; matmulCount = 0
        normMatmulCount = 0; rmsNormCount = 0; deltaCount = 0
      def snapshot(): Counts = Counts(allocCount, readsBuf.toList, writeCount, copyCount, matmulCount,
        normMatmulCount, rmsNormCount, mixesBuf.toList, deltaCount, outputRowsBuf.toList)
      override def alloc(elems: Int): Buf = { allocCount += 1; super.alloc(elems) }
      override def read(src: Buf, offset: Int, dst: Array[Float]): Unit = { readsBuf += dst.length; super.read(src, offset, dst) }
      override def write(dst: Buf, src: Array[Float], elems: Int): Unit = { writeCount += 1; super.write(dst, src, elems) }
      override def copy(src: Buf, srcOffset: Int, dst: Buf, dstOffset: Int, elems: Int): Unit = { copyCount += 1; super.copy(src, srcOffset, dst, dstOffset, elems) }
      override def matmul(x: Buf, n: Int)(products: (Weight, Buf)*): Unit =
        matmulCount += 1
        if products.exists(_._1.rows == vocab) then outputRowsBuf += n
        super.matmul(x, n)(products*)
      override def normalizedMatmul(x: Buf, gain: Weight, n: Int, dim: Int, eps: Float, normalized: Buf)(products: (Weight, Buf)*): Unit =
        normMatmulCount += 1
        super.normalizedMatmul(x, gain, n, dim, eps, normalized)(products*)
      override def rmsNorm(x: Buf, gain: Weight, n: Int, dim: Int, eps: Float, out: Buf, first: Int): Unit =
        rmsNormCount += 1
        super.rmsNorm(x, gain, n, dim, eps, out, first)
      override def mixStreams(state: Buf, n: Int, size: StreamSize, eps: Float, mixer: StreamMixer[Weight], mixed: Buf, into: Buf): Unit =
        mixesBuf += n
        super.mixStreams(state, n, size, eps, mixer, mixed, into)
      override def deltaNet(mixed: Buf, gate: Buf, beta: Buf, alpha: Buf, runs: Seq[Continued], slot: Int, weights: DeltaWeights, shape: DeltaShape, eps: Float, out: Buf): Unit =
        deltaCount += 1
        super.deltaNet(mixed, gate, beta, alpha, runs, slot, weights, shape, eps, out)

    // 1. Single-stream decoder: ordinary eval reads only logits, and lens projects final states one at a time.
    SlidingWindowFixture.modelFile(31, everywhere = true, family = "qwen3") { file =>
      val vocab = ModelConfig.fromGguf(file).vocabSize
      Using.resource(Counting(vocab)) { cpu =>
        val model = Transformer(cpu, file, maxBatch = context)
        def ordinary(): Counts = Using.resource(fresh(model)) { s => cpu.reset(); s.eval(prompt); cpu.snapshot() }
        val before = ordinary()
        assertEquals(before.outputRows, List(1))
        assertEquals(before.reads, List(vocab))
        assertEquals(before.allocs, 0)
        val taps = ids.indices.map(LensTap(model.config.layers - 1, _))
        val during = Using.resource(fresh(model)) { s => cpu.reset(); model.lensPass(s, prompt, taps)((_, _, logits) => bits(logits)); cpu.snapshot() }
        assertEquals(during.reads.count(_ == model.config.dim), ids.length)
        assertEquals(during.outputRows, List.fill(1 + ids.length)(1))
        assertEquals(ordinary(), before)
      }
    }

    // 2. Qwen4: ordinary eval runs only the model's own stream mixers; last-layer lens adds none; intermediate layers mix only tapped layers.
    Qwen4File { file =>
      val vocab = ModelConfig.fromGguf(file).vocabSize
      Using.resource(Counting(vocab)) { cpu =>
        val model = Transformer(cpu, file, maxBatch = context)
        val ownMixers = 2 * model.config.layers + 1
        def ordinary(): Counts = Using.resource(fresh(model)) { s => cpu.reset(); s.eval(prompt); cpu.snapshot() }
        val before = ordinary()
        assertEquals(before.mixes.size, ownMixers)
        assertEquals(before.reads, List(vocab))
        assertEquals(before.allocs, 0)

        val lastOnly = IndexedSeq(LensTap(model.config.layers - 1, ids.length - 1))
        val atLast = Using.resource(fresh(model)) { s => cpu.reset(); model.lensPass(s, prompt, lastOnly)((_, _, logits) => bits(logits)); cpu.snapshot() }
        assertEquals(atLast.mixes.size, ownMixers)
        assertEquals(atLast.reads.count(_ == model.config.dim), 1)

        val midOnly = IndexedSeq(LensTap(1, 2), LensTap(2, 2))
        val atMid = Using.resource(fresh(model)) { s => cpu.reset(); model.lensPass(s, prompt, midOnly)((_, _, logits) => bits(logits)); cpu.snapshot() }
        assertEquals(atMid.mixes.size, ownMixers + 2)
        assertEquals(atMid.mixes.count(_ == 1), 2)
        assertEquals(atMid.mixes.count(_ == ids.length), ownMixers)
        assertEquals(atMid.reads.count(_ == model.config.dim), 2)
        assertEquals(ordinary(), before)
      }
    }

    // 3. NemoChonk: ordinary eval does no extra allocations, reads or projections before or after lens.
    resourceFile("/nemochonk/tiny.gguf") { file =>
      val vocab = ModelConfig.fromGguf(file).vocabSize
      Using.resource(Counting(vocab)) { cpu =>
        val model = Transformer(cpu, file, maxBatch = context)
        def ordinary(): Counts = Using.resource(fresh(model)) { s => cpu.reset(); s.eval(prompt); cpu.snapshot() }
        val before = ordinary()
        assertEquals(before.reads, List(vocab))
        assertEquals(before.allocs, 0)

        val midOnly = IndexedSeq(LensTap(1, 2), LensTap(2, 2))
        val atMid = Using.resource(fresh(model)) { s => cpu.reset(); model.lensPass(s, prompt, midOnly)((_, _, logits) => bits(logits)); cpu.snapshot() }
        assertEquals(atMid.reads.count(_ == model.config.dim), 2)
        assertEquals(ordinary(), before)
      }
    }
  }

  test("a reading is one of the whole prompt, on a sequence that has dropped rows too, and is refused where it has no room") {
    SlidingWindowFixture.modelFile(45, everywhere = true, trained = 128) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 8)
        val held  = 24
        val text  = Input.tokens(SlidingWindowFixture.tokens(48, 0))
        def read(session: model.Session, length: Int, first: Int): LensReading =
          Lens.read(model)(session, LensPlan(text.take(length), (first until length).map(LensTap(1, _)), 3))
        def going(context: Int) = model.newSession(context, paged = false, first = 8, cuts = true, pages = false, hostFirst = 8, pageHostBytes = 0L,
          bound = Some(_.positions <= held), drafts = None)
        val expected = Using.resource(model.newSession(held))(read(_, held, first = held - 1))
        Using.resource(going(held)) { session =>
          session.keep(4)
          text.take(36).foreach(input => session.eval(Array(input)))
          assertEquals(session.truncate(held - 1), held - 1)
          assert(session.cutAway > 0, "the beginning of the prompt is still there without the rows dropped behind it")
          assertEquals(read(session, held, first = held - 1), expected)
          assertEquals(session.cutAway, 0)
        }
        Using.resource(going(2 * held)) { session =>
          session.keep(4)
          session.eval(text.take(20)): Unit
          def refused(length: Int): ContextOverflow = intercept[ContextOverflow](read(session, length, first = length - 5))
          val cut = refused(30)
          assertEquals((cut.needed, cut.available), (30, session.reservedPositions))
          assert(session.cutAway > 0, "room for these rows was there only without some of those before them")
          val long = refused(40)
          assert(long.needed == 40 && long.available <= held, long.toString)
        }
      }
    }
  }

  test("the rank at a layer is that of the token shown as the model's own, with punctuation hidden too") {
    SlidingWindowFixture.modelFile(45, everywhere = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 8)
        val taps  = (0 until model.config.layers).map(LensTap(_, prompt.length - 1))
        def read(keep: Option[Int => Boolean]) = Using.resource(fresh(model))(Lens.read(model)(_, LensPlan(prompt, taps, 3, keep)))
        val whole = read(None)
        assertEquals(whole.cells.last.outputRank, Some(1))
        val hidden = read(Some(_ != whole.output.head.id))
        assertEquals(hidden.output.head, whole.output(1))
        // Counted among the tokens that are listed, so the rank is the place in the list.
        for cell <- hidden.cells; place = cell.top.indexWhere(_.id == hidden.output.head.id) if place >= 0 do
          assertEquals(cell.outputRank, Some(place + 1))
        assertEquals(hidden.cells.last.outputRank, Some(1))
      }
    }
  }

  test("outputRank is given at the last position and missing at every earlier one") {
    SlidingWindowFixture.modelFile(45, everywhere = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 8)
        val taps  = Lens.taps(model.config, LensAsk(positions = LensPositions.All), prompt.length).fold(why => fail(why), identity)
        val reading = Using.resource(fresh(model))(Lens.read(model)(_, LensPlan(prompt, taps, 3)))
        val last = prompt.length - 1
        val earlier = reading.cells.filter(_.position < last)
        val atLast = reading.cells.filter(_.position == last)
        assert(earlier.nonEmpty && atLast.nonEmpty)
        assert(earlier.forall(_.outputRank.isEmpty))
        assert(atLast.forall(_.outputRank.isDefined))
      }
    }
  }

  test("equal logits rank the lower token id first in outputRank") {
    SlidingWindowFixture.modelFile(45, everywhere = true, constantOutput = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 8)
        val taps  = (0 until model.config.layers).map(LensTap(_, prompt.length - 1))
        def read(keep: Option[Int => Boolean]) = Using.resource(fresh(model))(Lens.read(model)(_, LensPlan(prompt, taps, 3, keep)))
        val whole = read(None)
        assertEquals(whole.output.take(2).map(_.id), Seq(0, 1))
        assertEquals(whole.cells.last.outputRank, Some(1))
        val hidden = read(Some(_ != whole.output.head.id))
        assertEquals(hidden.output.head.id, 1)
        assertEquals(hidden.cells.last.outputRank, Some(1))
      }
    }
  }

  test("a direct lens reading grows the session cache before writing the prompt") {
    RecurrentModelFile.file(delta = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = context)
        val expected = Using.resource(fresh(model))(_.eval(prompt).clone())
        Using.resource(model.newSession(context, paged = false, first = 2, cuts = false, pages = false)) { session =>
          val taps = IndexedSeq(LensTap(model.config.layers - 1, prompt.length - 1))
          val reading = Lens.read(model)(session, LensPlan(prompt, taps, 3))
          assertEquals(reading.cells.head.top, Lens.top(expected, 3))
        }
      }
    }
  }
