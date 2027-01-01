package scallama.model

import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.file.{Files, Path, StandardCopyOption}
import scala.util.Using
import scallama.{CardSuite, Device, Engine, EngineOptions, ExpertFixture, Fixtures, MadeUpGguf, PredictionDifference, Prompt}
import scallama.backend.{Backend, CpuBackend, EarlyLaunches, KvCacheType, KvPages, StartProgress}
import scallama.cuda.CudaBackend
import scallama.gguf.{Dequant, GgmlType, GgufFile}

class NemoCudaPassSuite extends CardSuite:
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")
  private lazy val path =
    val copy = Files.createTempFile(Path.of("target"), "nemochonk", ".gguf")
    Using.resource(getClass.getResourceAsStream("/nemochonk/tiny.gguf"))(Files.copy(_, copy, StandardCopyOption.REPLACE_EXISTING))
    copy
  override def afterAll(): Unit = Files.deleteIfExists(path): Unit

  private val tokens = Using.resource(scala.io.Source.fromResource("nemochonk/reference.txt")) { input =>
    input.getLines().next().split(" ").tail.map(_.toInt)
  }
  private val prompt = Input.tokens(tokens)

  private def reference(file: GgufFile, ids: Array[Int], from: Int = 0): IndexedSeq[Array[Float]] =
    Using.resource(CpuBackend()) { cpu =>
      val model = Transformer(cpu, file, maxBatch = ids.length)
      Using.resource(model.newSession(96)) { session =>
        if from > 0 then session.eval(Input.tokens(ids.take(from))): Unit
        session.evalEach(ids.drop(from)).map(_.clone())
      }
    }

  private def check(row: Array[Float], expected: Array[Float], exact: Boolean, label: String): Unit =
    val difference = PredictionDifference(expected, row)
    assert(difference.acceptedWithExperts, clues(label, difference))
    if exact then
      val error = row.indices.map(i => Math.abs(row(i) - expected(i))).max
      assert(error <= 1e-5f, clues(label, error))

  private def checkRows(actual: IndexedSeq[Array[Float]], expected: IndexedSeq[Array[Float]], exact: Boolean, label: String): Unit =
    assertEquals(actual.length, expected.length, label)
    for i <- actual.indices do check(actual(i), expected(i), exact, s"$label row $i")

  private enum Resident:
    case All, Half, None
    def bytes(total: Long): Long = this match
      case All => total
      case Half => total / 2
      case Resident.None => 0L

  private def expertBytes(file: GgufFile): Long =
    file.tensors.valuesIterator.filter(_.name.endsWith("_exps.weight")).map(_.data.byteSize()).sum

  private def withModel(exact: Boolean, resident: Resident, quantized: Boolean, batch: Int = 5,
      way: Option[String] = None)(run: (Transformer, GgufFile) => Unit): Unit =
    assume(Fixtures.hasCuda, "needs CUDA")
    def checkFile(file: GgufFile): Unit =
      val total = expertBytes(file)
      val cap = resident.bytes(total)
      val request = DenseRequest(file, ModelConfig.fromGguf(file), batch, positions = 96, slots = 3)
      Using.resource(CudaBackend(exact = exact, dense = Some(request), kvCacheType = KvCacheType.Native,
          expertCacheBytes = Some(cap), expertsBy = way)) { gpu =>
        val model = Transformer(gpu, file, maxBatch = batch, longPasses = Some(true))
        gpu.prefetchAtLoad(0L): Unit
        run(model, file)
        assertEquals(gpu.foreseenPasses, Some(EarlyLaunches(0L, 0L)))
        val pool = gpu.expertCache.getOrElse(fail("no expert cache"))
        assertEquals(pool.totalBytes, total)
        assertEquals(pool.cachedBytes, cap)
        if cap < total then assert(pool.cpuUses + pool.streamedUses > 0 && pool.hitRatio < 1.0, clues(pool))
        if way.contains("float") then assert(pool.cpuUses > 0, clues(pool))
      }
    if quantized then packed(checkFile) else Using.resource(GgufFile.open(path))(checkFile)

  private val modes = Seq("exact" -> true, "fast" -> false)
  for (mode, exact) <- modes; resident <- Resident.values; (format, quantized) <- Seq("F32" -> false, "MXFP4" -> true) do
    val name = s"$mode CUDA with $resident of the $format experts resident"
    test(s"$name reads the whole prompt in one batch and split at every token boundary") {
      withModel(exact, resident, quantized, batch = tokens.length) { (model, file) =>
        val expected = reference(file, tokens)
        for cut <- tokens.indices do
          Using.resource(model.newSession(64)) { session =>
            if cut > 0 then checkRows(session.evalEach(tokens.take(cut)), expected.take(cut), exact, s"before $cut")
            checkRows(session.evalEach(tokens.drop(cut)), expected.drop(cut), exact, s"from $cut")
          }
      }
    }

    test(s"$name agrees with the processor in batches, single steps and concurrent sequences") {
      withModel(exact, resident, quantized) { (model, file) =>
        val expected = reference(file, tokens)
        Using.resource(model.newSession(64)) { session =>
          checkRows(session.evalEach(tokens), expected, exact, "three batches")
        }
        Using.resource(model.newSession(64)) { session =>
          for i <- prompt.indices do check(session.eval(Array(prompt(i))), expected(i), exact, s"step $i")
        }
        // The first batch joins a sequence without an index to one already beyond the budget.
        Using.resources(model.newSession(3), model.newSession(64), model.newSession(64)) { (short, begun, whole) =>
          val other = tokens.takeRight(3)
          check(begun.eval(prompt.take(5)), expected(4), exact, "prefix")
          val rows = model.evalTogether(Seq(short -> Input.tokens(other), begun -> prompt.slice(5, 9), whole -> prompt))
          check(rows(0), reference(file, other).last, exact, "without index")
          check(rows(1), expected(8), exact, "continued")
          check(rows(2), expected.last, exact, "whole")
          checkRows(begun.evalEach(tokens.drop(9)), expected.drop(9), exact, "after sharing a pass")
        }
      }
    }

    test(s"$name grows the cache and index, then rewinds and forks at a mark") {
      withModel(exact, resident, quantized) { (model, file) =>
        val expected = reference(file, tokens)
        Using.resource(model.newSession(64)) { copy =>
          Using.resource(model.newSession(64, paged = false, first = 3, cuts = false, pages = false)) { original =>
            check(original.eval(prompt.take(3)), expected(2), exact, "before growth")
            assertEquals(original.reservedPositions, 3)
            check(original.eval(prompt.slice(3, 6)), expected(5), exact, "after growth")
            assert(original.reservedPositions >= 6)
            original.mark()
            original.eval(prompt.takeRight(3)): Unit
            assertEquals(Fork(model)(original, copy, prompt, 6), 6)
            assertEquals(original.truncate(7), 6)
            checkRows(original.evalEach(tokens.drop(6)), expected.drop(6), exact, "rewound")
          }
          checkRows(copy.evalEach(tokens.drop(6)), expected.drop(6), exact, "fork after source closed")
        }
      }
    }

    test(s"$name restores the recurrent state and full and partial pages of KV and index keys") {
      withModel(exact, resident, quantized) { (model, file) =>
        assume(Fixtures.parksOnHost, "needs host memory to park in")
        val parked = ParkedStates[model.type](model)(model.backend.stateParking(ParkedStates.shape(model, 96), 0L, Some(1L << 20)).fold(fail(_), identity))
        try
          for full <- Seq(0, 1) do
            val all = Array.tabulate(full * KvPages.BlockSize)(i => tokens(i % tokens.length)) ++ tokens
            val at = full * KvPages.BlockSize + 7
            val pages = IndexedSeq.fill(full + parked.via.pages(at))(parked.via.allocate().get)
            try
              val (whole, state) = pages.splitAt(full)
              val raw = pages.map {
                case page: MemorySegment => page
                case _ => fail("expected pinned CUDA pages")
              }
              def save(session: model.Session): Unit =
                // Unused bytes at the end of a partial page do not belong to the session.
                raw.foreach(_.fill(0.toByte))
                for i <- whole.indices do parked.out(session, i, whole(i))
                parked.out(session, at, state)
                parked.via.finish()
              val expected = Using.resource(model.newSession(96)) { source =>
                source.eval(Input.tokens(all.take(at))): Unit
                save(source)
                source.evalEach(all.drop(at)).map(_.clone())
              }
              val saved = raw.map(_.toArray(ValueLayout.JAVA_BYTE))
              Using.resource(model.newSession(96)) { resumed =>
                assertEquals(parked.back(resumed, Input.tokens(all), at)(Some(whole -> state)), at)
                save(resumed)
                for i <- raw.indices do assertEquals(raw(i).mismatch(MemorySegment.ofArray(saved(i))), -1L, clues(at, i))
                val got = resumed.evalEach(all.drop(at))
                // In a partial pool an expert may have moved between processor and card.
                if resident == Resident.All then assertEquals(got.map(_.toSeq), expected.map(_.toSeq))
                else checkRows(got, expected, exact, "after parking")
                checkRows(got, reference(file, all, at), exact, "resumed")
              }
            finally pages.foreach(parked.via.free)
        finally parked.via.close()
      }
    }

  for (name, exact) <- modes; resident <- Resident.values; format <- (if exact then Seq("F32", "MXFP4", "mixed") else Seq("F32")) do
    test(s"$name CUDA with $resident of the $format experts resident matches all three streams after each write") {
      assume(Fixtures.hasCuda, "needs CUDA")
      def compare(file: GgufFile): Unit =
        val dir = Files.createTempDirectory(Path.of("target"), "nemo-traces")
        val left = dir.resolve("cpu")
        val right = dir.resolve("cuda")
        def capture(to: Path, backend: Backend): Unit = Using.resource(backend) { b =>
          val seen = Vector.newBuilder[LayerTrace.Point]
          LayerTrace.write(to) { emit =>
            LayerCapture.run(b, file, tokens, residualsOnly = true) { record =>
              seen += record.at
              emit(record)
            }
          }
          val writes = Seq(0 -> "recurrent", 0 -> "ffn", 1 -> "recurrent", 2 -> "attention", 2 -> "experts", 3 -> "recurrent", 3 -> "experts")
          val points = seen.result()
          for i <- tokens.indices do
            val rows = points.filter(_.position == i)
            val wanted = for (layer, block) <- writes; stream <- 0 until 3 yield LayerTrace.Point(i, tokens(i), layer, layer, block, "residual", stream)
            assertEquals(rows.head, LayerTrace.Point(i, tokens(i), -1, -1, "input", "residual"))
            assertEquals(rows.tail.init, wanted.toVector)
            assertEquals(rows.last, LayerTrace.Point(i, tokens(i), -1, -1, "output", "logits"))
        }
        try
          capture(left, CpuBackend())
          val cap = resident.bytes(expertBytes(file))
          capture(right, CudaBackend(exact = exact, kvCacheType = KvCacheType.Native, expertCacheBytes = Some(cap)))
          LayerTrace.compare(left, right).foreach(reason => fail(reason))
        finally
          Files.deleteIfExists(left): Unit
          Files.deleteIfExists(right): Unit
          Files.delete(dir)
      format match
        case "mixed" => mixedLayers(compare)
        case "MXFP4" => packed(compare)
        case _       => Using.resource(GgufFile.open(path))(compare)
    }

  test("the CUDA engine reads the fixture's raw prompt and scores the whole vocabulary") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val logits = Using.resource(GgufFile.open(path))(file => reference(file, tokens).last)
    val normalizer = Math.log(logits.iterator.map(x => Math.exp(x.toDouble)).sum)
    val options = EngineOptions(device = Device.Cuda, contextSize = 64, exact = true)
    Using.resource(Engine.load(path.toString, options)) { engine =>
      val text = tokens.tail.map(id => (id + 30).toChar).mkString
      val answer = engine.nextTokenLogProbs(Prompt.Raw(text), logits.length).fold(e => fail(e.toString), identity)
      assertEquals(answer.map(_._1).sorted, logits.indices.toSeq)
      for (id, value) <- answer do assertEqualsDouble(value, logits(id) - normalizer, 1e-5, clues(id))
    }
  }

  // The fixture's latent width of 16 is too short for an MXFP4 block. Use 64 so the
  // latent vector is distinct from both the 32-wide residual and the 32 hidden units.
  private def packed(run: GgufFile => Unit): Unit = packedFixture(fixedPair = false)(run)

  /** @param predicts the file ends with a prediction block and stores the stream matrices as F16, as Ollama's does
    * @param up the format of the experts' up matrices, whose rows have the latent width
    * @param halves the vectors, the routers and the convolutions are BF16, as in some published files
    * @param formats matrices to fill with fresh blocks in the given formats
    */
  private def packedFixture(fixedPair: Boolean, predicts: Boolean = false, up: GgmlType = GgmlType.MXFP4, halves: Boolean = false,
      formats: Map[String, GgmlType] = Map.empty)(run: GgufFile => Unit): Unit =
    import MadeUpGguf.{Meta, Tensor}
    import GgmlType.{BF16, F16, MXFP4, Q8_0}
    Using.resources(GgufFile.open(path), Arena.ofConfined()) { (file, arena) =>
      val latent = up.blockElems.max(64)
      val metadata = file.metadata.map((k, v) => k -> MadeUpGguf.meta(v)).updated("nemochonk.moe_latent_size", Meta.Num(latent))
      def matrix(name: String, dims: Seq[Int], values: Array[Float], tpe: GgmlType): Tensor =
        val bytes = ByteBuffer.allocate(tpe.byteSize(values.length).toInt).order(ByteOrder.LITTLE_ENDIAN)
        if tpe == F16 then values.foreach(x => bytes.putShort(java.lang.Float.floatToFloat16(x)))
        else if tpe == BF16 then values.foreach(x => bytes.putShort((java.lang.Float.floatToRawIntBits(x) >>> 16).toShort))
        else for block <- values.grouped(32) do
          val scale = block.map(_.abs).max / 127f
          bytes.putShort(java.lang.Float.floatToFloat16(scale))
          block.foreach(x => bytes.put(Math.round(x / scale).toByte))
        Tensor(name, dims, tpe, raw = bytes.array().toIndexedSeq)
      val tensors = file.tensors.valuesIterator.map { t =>
        val name = t.name
        val dims = t.shape.toIndexedSeq
        def resized = dims.map(d => if d == 16 then latent else d)
        if formats.contains(name) || name.endsWith("_exps.weight") then
          val format = formats.getOrElse(name, if name.endsWith("_up_exps.weight") then up else MXFP4)
          ExpertFixture.stored(ExpertFixture.quantized(name, IArray.from(resized), format, name.hashCode.toLong, arena)).head
        else if fixedPair && name.endsWith("exp_probs_b.bias") then
          // Without prior counts ExpertTier starts with IDs 0, 1 and 2 of each layer.
          // A bias larger than the sigmoid range picks one cached ID and one missing ID.
          Tensor(name, dims, f32 = Seq(2f, 0f, 0f, 0f, 0f, 2f))
        else if name.endsWith("ffn_routed_norm.weight") then
          val ones = Array.fill(latent)(1f)
          if halves then matrix(name, resized, ones, BF16) else Tensor(name, resized, f32 = ones.toSeq)
        else if name.endsWith("_mix.weight") || name.endsWith("indexer.proj.weight") then
          matrix(name, dims, Dequant.all(t), if predicts then F16 else BF16)
        else if dims.size == 2 && !name.endsWith("ffn_gate_inp.weight") && !name.endsWith("ssm_conv1d.weight") then
          val values = Dequant.all(t)
          val expanded = if dims == resized then values else Array.tabulate(resized.product) { i =>
            values((i / resized.last % t.rows) * t.cols + i % t.cols)
          }
          matrix(name, resized, expanded, Q8_0)
        else if halves then matrix(name, dims, Dequant.all(t), BF16)
        else ExpertFixture.stored(t).head
      }.toVector
      if !predicts then MadeUpGguf.withFile(metadata.toSeq, tensors)(run)
      else
        // The block behind the last has the tensors of a block with experts, and four of its own.
        val more = tensors.collect { case t if t.name.startsWith("blk.3.") => t.copy(name = t.name.replace("blk.3.", "blk.4.")) } ++
          Seq("enorm", "hnorm", "shared_head_norm").map(n => Tensor(s"blk.4.nextn.$n.weight", Seq(32))) :+ Tensor("blk.4.nextn.eh_proj.weight", Seq(32, 64))
        val longer = metadata.map {
          case (k, Meta.Ints(values)) if values.length == 4 && k.startsWith("nemochonk.") => k -> Meta.Ints(values :+ values.last)
          case other => other
        } ++ Map("nemochonk.block_count" -> Meta.Num(5), "nemochonk.nextn_predict_layers" -> Meta.Num(1))
        MadeUpGguf.withFile(longer.toSeq, tensors ++ more)(run)
    }

  test("a prediction block at the end of the file changes nothing on the processor") {
    var plain = IndexedSeq.empty[Array[Float]]
    packedFixture(fixedPair = false, predicts = true) { file =>
      val config = ModelConfig.fromGguf(file)
      assertEquals((config.layers, config.nemo.get.routed.length, config.recurrent.length), (4, 4, 4))
      plain = reference(file, tokens)
      val bare = file.tensors.valuesIterator.filterNot(_.name.startsWith("blk.4.")).flatMap(t => ExpertFixture.stored(t)).toVector
      val metadata = file.metadata.map((k, v) => k -> MadeUpGguf.meta(v)).collect {
        case (k, MadeUpGguf.Meta.Ints(values)) if values.length == 5 && k.startsWith("nemochonk.") => k -> MadeUpGguf.Meta.Ints(values.take(4))
        case other => other
      } - "nemochonk.nextn_predict_layers" + ("nemochonk.block_count" -> MadeUpGguf.Meta.Num(4))
      MadeUpGguf.withFile(metadata.toSeq, bare)(f => checkRows(plain, reference(f, tokens), exact = true, "without the block"))
    }
  }

  for (mode, exact) <- modes do
    test(s"$mode CUDA leaves a prediction block at the end of the file alone") {
      assume(Fixtures.hasCuda, "needs CUDA")
      packedFixture(fixedPair = false, predicts = true) { file =>
        val expected = reference(file, tokens)
        val request = DenseRequest(file, ModelConfig.fromGguf(file), 5, positions = 96, slots = 1)
        Using.resource(CudaBackend(exact = exact, dense = Some(request), kvCacheType = KvCacheType.Native)) { gpu =>
          val model = Transformer(gpu, file, maxBatch = 5)
          Using.resource(model.newSession(64))(s => checkRows(s.evalEach(tokens), expected, exact, mode))
        }
      }
    }

  private val Mixed = Seq(GgmlType.Q2_K, GgmlType.Q3_K, GgmlType.IQ2_XXS)
  private def mixed(up: GgmlType)(run: GgufFile => Unit): Unit = packedFixture(fixedPair = false, up = up, halves = true)(run)

  private def mixedLayers(run: GgufFile => Unit): Unit =
    import GgmlType.{IQ2_XXS, IQ4_NL, Q2_K}
    val formats = Map(
      "blk.2.ffn_latent_up.weight" -> IQ4_NL,
      "blk.3.ffn_latent_down.weight" -> IQ4_NL,
      "blk.3.ffn_up_exps.weight" -> Q2_K,
    )
    packedFixture(fixedPair = true, up = IQ2_XXS, halves = true, formats = formats) { file =>
      for (name, format) <- formats do assertEquals(file.tensor(name).tpe, format, name)
      run(file)
    }

  test("the processor reads the packed fixtures mapped and decoded with the same scores") {
    def compare(file: GgufFile): Unit =
      val expected = reference(file, tokens)
      Using.resource(CpuBackend.forModel(Architecture.NemoChonk, file.tensors.values, KvCacheType.Native, StartProgress.Silent)) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 5)
        Using.resource(model.newSession(64))(s => checkRows(s.evalEach(tokens), expected, exact = true, "mapped"))
      }
    packed(compare)
    Mixed.foreach(mixed(_)(compare))
    mixedLayers(compare)
  }

  for (mode, exact) <- modes; up <- Mixed do
    test(s"$mode CUDA reads $up and MXFP4 experts beside vectors, routers and convolutions in BF16") {
      assume(Fixtures.hasCuda, "needs CUDA")
      mixed(up) { file =>
        val expected = reference(file, tokens)
        val request = DenseRequest(file, ModelConfig.fromGguf(file), 5, positions = 96, slots = 1)
        for resident <- Resident.values do
          val cap = resident.bytes(expertBytes(file))
          Using.resource(CudaBackend(exact = exact, dense = Some(request), kvCacheType = KvCacheType.Native,
              expertCacheBytes = Some(cap))) { gpu =>
            val model = Transformer(gpu, file, maxBatch = 5)
            gpu.prefetch(0L)
            Using.resource(model.newSession(64))(s => checkRows(s.evalEach(tokens), expected, exact, s"$up with $resident"))
            val pool = gpu.expertCache.getOrElse(fail("no expert cache"))
            assertEquals(pool.cachedBytes, cap)
            if resident == Resident.All then assertEquals(pool.chosen, 4L * tokens.length)
          }
      }
    }

  test("CUDA streams or shares IQ2_XXS and Q2_K experts between IQ4_NL projections") {
    assume(Fixtures.hasCuda, "needs CUDA")
    mixedLayers { file =>
      val expected = reference(file, tokens)
      val request = DenseRequest(file, ModelConfig.fromGguf(file), 5, positions = 96, slots = 1)
      val total = expertBytes(file)
      // Each of the two routed layers picks experts 0 and 5. Only 0 is resident in a half pool.
      val pairs = 2L * tokens.length
      for (mode, exact) <- modes do
        val cap = if exact then 0L else total / 2
        Using.resource(CudaBackend(exact = exact, dense = Some(request), kvCacheType = KvCacheType.Native,
            expertCacheBytes = Some(cap), expertsBy = Option.unless(exact)("float"))) { gpu =>
          val model = Transformer(gpu, file, maxBatch = 5)
          gpu.prefetch(0L)
          Using.resource(model.newSession(64))(s => checkRows(s.evalEach(tokens), expected, exact, mode))
          val pool = gpu.expertCache.getOrElse(fail("no expert cache"))
          assertEquals(pool.totalBytes, total)
          assertEquals(pool.cachedBytes, cap)
          assertEquals(pool.streamedUses, if exact then 2 * pairs else 0L)
          assertEquals(pool.residentUses, if exact then 0L else pairs)
          assertEquals(pool.cpuUses, if exact then 0L else pairs)
        }
    }
  }

  test("fast CUDA uses the processor for missing MXFP4 experts when requested") {
    withModel(exact = false, resident = Resident.None, quantized = true, way = Some("float")) { (model, file) =>
      val expected = reference(file, tokens)
      Using.resource(model.newSession(64))(s => checkRows(s.evalEach(tokens), expected, exact = false, "host products"))
    }
  }

  for format <- Seq("MXFP4", "mixed") do test(s"the fast CUDA engine serves both hits and misses with half the $format experts resident") {
    assume(Fixtures.hasCuda, "needs CUDA")
    def serve(file: GgufFile): Unit =
      val expected = reference(file, tokens)
      val total = expertBytes(file)
      val options = EngineOptions(device = Device.Cuda, contextSize = 96, kvCacheType = KvCacheType.Native)
      val request = DenseRequest(file, ModelConfig.fromGguf(file), Transformer.DefaultBatch, options.contextSize, options.parallel)
      // The engine worker opens the card, calibrates, places the experts and calls servingReady.
      lazy val gpu = CudaBackend(dense = Some(request), kvCacheType = KvCacheType.Native, expertCacheBytes = Some(total / 2))
      Using.resource(Engine("packed NemoChonk", GgufFile.open(file.path), _ => None, None, options, Some(() => gpu))) { engine =>
        val text = tokens.tail.map(id => (id + 30).toChar).mkString
        for n <- 1 to text.length do
          val answer = engine.nextTokenLogProbs(Prompt.Raw(text.take(n)), expected(n).length).fold(e => fail(e.toString), identity)
          val values = Array.fill(expected(n).length)(Float.NaN)
          for (id, value) <- answer do values(id) = value.toFloat
          check(values, expected(n), exact = false, s"engine prefix $n")
        val pool = gpu.expertCache.getOrElse(fail("no expert cache"))
        assertEquals(pool.totalBytes, total)
        assertEquals(pool.cachedBytes, total / 2)
        assert(pool.residentUses > 0 && pool.cpuUses + pool.streamedUses > 0, clues(pool))
        assertEquals(engine.backendEarlyPasses, Some(EarlyLaunches(0L, 0L)))
      }
    if format == "mixed" then mixedLayers(serve) else packedFixture(fixedPair = true)(serve)
  }
