package scallama.backend

import scallama.{CardSuite, Fixtures, MadeUpGguf}
import scallama.MadeUpGguf.{Meta, Tensor, decoderMetadata, denseDecoder}
import scallama.cuda.DenseBudget
import scallama.gguf.{GgmlType, GgufFile, Recode, TensorInfo}
import scallama.model.{DeviceNeeds, ModelConfig, ModelStore, SessionCache}
import java.lang.foreign.Arena
import scala.util.Using

/** What a model needs of a GPU's memory at the least, and what is said where it is more than
  * is free: the arithmetic without a device, the count of local models where they are there,
  * and that a backend says it before it compiles anything where there is a device.
  */
class FootprintSuite extends CardSuite:
  private val mb = 1_000_000L

  // Two layers of 1,000 bytes a position each, one of which keeps the last 512 positions only.
  private val windowed = Seq(Footprint.Cached(1000, ModelConfig.Unlimited), Footprint.Cached(1000, 512))

  test("a recurrent plane checks its element count in bytes"):
    intercept[ArithmeticException](MemorySize(Int.MaxValue, 1).devicePlanes(Int.MaxValue))

  test("the sum of cache layers cannot wrap"):
    val layer = Footprint.Cached(1L << 31, Int.MaxValue)
    intercept[ArithmeticException](Footprint(Nil, 0L, Seq(layer, layer), 1).cache(1 << 30))

  test("alignment cannot make an oversized tensor fit"):
    intercept[ArithmeticException](Footprint(Seq(Long.MaxValue), 0L, Nil, 1, page = 2L))

  test("cache element totals are checked before conversion to bytes"):
    intercept[ArithmeticException](KvLayout.dense(Int.MaxValue, Seq.fill(3)(Int.MaxValue)))

  test("the fused encoder projection checks its width before multiplying by rows"):
    intercept[ArithmeticException](EncoderLayout(1, 1, 1 << 30, 1, gated = true))

  test("the cache of one sequence counts keys and values of every layer, up to a layer's window") {
    val needs = Footprint(Seq(100 * mb), 10 * mb, windowed, 2048)
    assertEquals(needs.cache(256), 2L * 1000 * 256 * 2)
    assertEquals(needs.cache(2048), 2L * 1000 * 2048 + 2L * 1000 * 512)
    assertEquals(needs.needs(2048), 110 * mb + needs.cache(2048))
    assertEquals(Footprint(Seq.empty, 0, Seq(Footprint.Cached(0, ModelConfig.Unlimited)), 4096).cache(4096), 0L)
  }

  test("a weight larger than a page is counted in whole pages, a smaller one as it is") {
    val page = 2L << 20
    val needs = Footprint(Seq(page + 1, page, 1000), 0, Seq.empty, 1024)
    assertEquals(needs.weights, 2 * page + 1 + 1000)
    assertEquals(needs.copy(page = page).weights, 3 * page + 1000)
  }

  test("tensors of at most packed share blocks: their sizes are summed and counted as pages once") {
    val page = 2L << 20
    val needs = Footprint(Seq(1000L, 1000L, 40L << 20), 0, Seq.empty, 1024, page = page, packed = 32L << 20, padding = 16, alignment = 256)
    // The 40 MiB tensor's 16 bytes of upload padding take it into a 21st page (G16-002).
    assertEquals(needs.weights, page + (40L << 20) + page)
    // Unpacked, each tensor carries its padding; only the one larger than a page is rounded to pages.
    assertEquals(needs.copy(packed = 0).weights, 2 * (1000L + 16) + 21 * page)
  }

  test("a model that fits is let through, and one that does not is told what context may fit") {
    val needs = Footprint(Seq(100 * mb), 10 * mb, windowed, 4096)
    assertEquals(needs.refusal(MemoryUse(free = 200 * mb, total = 300 * mb)), None)
    // 110 MB and 4 kB a position up to 512, 2 kB a position beyond.
    val free = 110 * mb + needs.cache(1024)
    assertEquals(needs.largestContext(free), Some(1024))
    assertEquals(needs.largestContext(free - 1), Some(768))
    val said = needs.refusal(MemoryUse(free, 300 * mb)).getOrElse("")
    assert(said.startsWith("The model does not fit this GPU: with a context of 4096 it needs at least 0.12 GB"), said)
    assert(said.contains("A context of 1024 or less may fit (--context 1024)"), said)
    val none = needs.refusal(MemoryUse(100 * mb, 300 * mb)).getOrElse("")
    assert(none.contains("Even the weights and their scratch do not fit"), none)
  }

  test("admission reserves the last page of a padded dedicated weight") {
    val page = 2L << 20
    val weight = 40L << 20
    val needs = Footprint(Seq(weight), 0, Nil, 1, page = page, packed = 32L << 20, padding = 16, alignment = 256)
    val exact = MemoryUse(weight + page, weight + page)
    assertEquals(needs.refusal(exact), None)
    assert(needs.refusal(exact.copy(free = exact.free - 1)).isDefined)
  }

  test("the context proposed is below the one asked for, in steps, and never below one step") {
    val needs = Footprint(Seq.empty, 0, windowed, 1000)
    assertEquals(needs.largestContext(Long.MaxValue), Some(768))
    assertEquals(needs.largestContext(needs.cache(Footprint.Step) - 1), None)
    assertEquals(Footprint(Seq.empty, 0, windowed, Footprint.Step).largestContext(Long.MaxValue), None)
  }

  test("the IQ1, IQ2 and IQ3 formats are counted as the card holds them, not rewritten") {
    for tpe <- Seq(GgmlType.IQ1_M, GgmlType.IQ2_XXS, GgmlType.IQ2_XS, GgmlType.IQ2_S, GgmlType.IQ3_XXS, GgmlType.IQ3_S) do
      val elems = 4L * tpe.blockElems
      val t = TensorInfo("w", IArray(4, tpe.blockElems), tpe, Arena.global().allocate(tpe.byteSize(elems), 64))
      assertEquals(Recode.storedType(tpe, DeviceNeeds.nativeFormats), tpe, clues(tpe))
      assertEquals(DeviceNeeds.onDevice(t), tpe.byteSize(elems), clues(tpe))
  }

  test("a vector is counted as floats, as every kernel reads it, and its layer is not staged as the file stores it") {
    for tpe <- Seq(GgmlType.BF16, GgmlType.F16) do
      val vector = TensorInfo("v", IArray(8), tpe, Arena.global().allocate(16L))
      assertEquals((DeviceNeeds.onDevice(vector), DeviceNeeds.onDevice(vector.asRow)), (32L, 16L), clues(tpe))
      for (stored, staged) <- Seq(GgmlType.F32 -> true, tpe -> false) do
        val tensors = denseDecoder(8).map(t => if t.name == "blk.0.ffn_norm.weight" then t.copy(tpe = stored) else t)
        assert(tensors.exists(_.name == "blk.0.ffn_norm.weight"))
        MadeUpGguf.withFile(decoderMetadata("qwen3", 8, 1), tensors)(file => assertEquals(DenseBudget.stagesStored(file, 0), staged, clues(stored)))
  }

  test("the output norm is counted once under either tensor name") {
    val target = denseDecoder(8).filterNot(_.name == "output_norm.weight")
    val output = Tensor("output_norm.weight", Seq(8))
    val fallback = Tensor("token_embd_norm.weight", Seq(8))
    def weights(norms: Tensor*): Long =
      MadeUpGguf.withFile(decoderMetadata("qwen3", 8, 1), target ++ norms) { file =>
        DeviceNeeds(file, None, ModelConfig.fromGguf(file), 2, 8, _ * 2L).weights
      }
    val expected = weights() + 8 * 4
    assertEquals(weights(output), expected)
    assertEquals(weights(fallback), expected)
    assertEquals(weights(output, fallback), expected)
    assertEquals(weights(output, fallback.copy(tpe = GgmlType.F16)), expected)
  }

  test("skipped prediction weights do not increase target admission") {
    val target = denseDecoder(8)
    def weights(prediction: Seq[Tensor]): Long =
      val metadata = decoderMetadata("qwen3", 8, 1 + prediction.size,
        "qwen3.nextn_predict_layers" -> Meta.Num(prediction.size))
      MadeUpGguf.withFile(metadata, target ++ prediction) { file =>
        val config = ModelConfig.fromGguf(file)
        assertEquals(config.layers, 1)
        DeviceNeeds(file, None, config, 2, 8, _ * 2L).weights
      }
    val prediction = Tensor("blk.1.ffn_up.weight", Seq(8192, 8))
    assertEquals(weights(Seq(prediction)), weights(Nil))
  }

  test("KV admission reserves the producer rows that borrowers can still read") {
    val context = 256
    val metadata = Seq(
      "general.architecture" -> Meta.Str("gemma4"),
      "gemma4.block_count" -> Meta.Num(3),
      "gemma4.embedding_length" -> Meta.Num(128),
      "gemma4.feed_forward_length" -> Meta.Num(256),
      "gemma4.attention.head_count" -> Meta.Num(2),
      "gemma4.attention.head_count_kv" -> Meta.Num(1),
      "gemma4.attention.shared_kv_layers" -> Meta.Num(1),
      "gemma4.attention.sliding_window" -> Meta.Num(64),
      "gemma4.attention.sliding_window_pattern" -> Meta.Ints(Seq(1, 0, 1)),
      "gemma4.context_length" -> Meta.Num(context),
    )
    val blocks = Seq.tabulate(3)(i => Tensor(s"blk.$i.attn_norm.weight", Seq(128)))
    MadeUpGguf.withFile(metadata, Tensor("token_embd.weight", Seq(8, 128)) +: blocks) { file =>
      val config = ModelConfig.fromGguf(file)
      val batch = 16
      val layout = SessionCache.layout(config, batch, 64)(context)
      // FP16 keys and values: 127 rows at the local producer, 256 at the global layer.
      val expected = (127L + 256) * 64 * 2 * 2
      assertEquals(layout.elements * 4, expected)
      assertEquals(DeviceNeeds(file, None, config, batch, context, _ * 2L).cache(context), expected)
    }
  }

  /** Bytes a pass of one row more needs in buffers and the table of head indices, and the same as counted ahead. */
  private def perRow(file: scallama.gguf.GgufFile): (Long, Long) =
    val config = ModelConfig.fromGguf(file)
    def allocated(rows: Int): Long =
      val floats = java.util.concurrent.atomic.LongAdder()
      val cpu = CpuBackend()
      val backend = java.lang.reflect.Proxy.newProxyInstance(classOf[Backend].getClassLoader, Array(classOf[Backend]), (_, method, args) =>
        val arguments = Option(args).toSeq.flatten
        if method.getName == "alloc" then floats.add(arguments.head.asInstanceOf[Integer].longValue)
        if method.getName == "gatherRows" then floats.add(java.lang.reflect.Array.getLength(arguments.head).toLong)
        try method.invoke(cpu, arguments*)
        catch case wrapped: java.lang.reflect.InvocationTargetException => throw wrapped.getCause
      ).asInstanceOf[Backend]
      Using.resource(backend)(b => scallama.model.Transformer(b, file, maxBatch = rows, longPasses = Some(false)))
      4 * floats.sum
    // Every row more takes as much: the logits, which it does not add to, are in both.
    def grown(of: Int => Long) = (of(128) - of(64)) / 64
    (grown(allocated), grown(rows => DeviceNeeds(file, None, config, rows, 64, _ => 0L).scratch))

  test("the scratch of a pass is counted as the layers allocate it, with linear attention, gated queries and several streams") {
    val tiny = java.nio.file.Files.createTempFile("qwen4-tiny", ".gguf")
    try
      Using.resource(getClass.getResourceAsStream("/qwen4/tiny.gguf"))(java.nio.file.Files.copy(_, tiny, java.nio.file.StandardCopyOption.REPLACE_EXISTING))
      val found = scallama.Qwen35MoeFixture().withFile(perRow) +: Using.resource(scallama.gguf.GgufFile.open(tiny))(file => Seq(perRow(file)))
      for (allocated, counted) <- found do assertEqualsDouble(counted.toDouble, allocated.toDouble, allocated / 1000.0)
    finally java.nio.file.Files.delete(tiny)
  }

  test("turned inputs and the grouped head indices count towards the scratch of a batch") {
    Using.resource(GgufFile.open(java.nio.file.Path.of("src/test/resources/bonsai/tiny.gguf"))) { file =>
      val (allocated, counted) = perRow(file)
      assertEquals(counted, allocated)
    }
  }

  test("a local model's weights are counted as they will lie on the device, and less than its file") {
    val gguf = Fixtures.quantized
    assume(gguf.isDefined, "no local Qwen3 model")
    for file <- gguf do
      val needs = DeviceNeeds(file, None, ModelConfig.fromGguf(file), 1024, 4096, width => 2L * width)
      val all   = file.tensors.values.map(t => t.tpe.byteSize(t.elems)).sum
      val layers = file.tensors.values.filter(_.name.startsWith("blk.")).map(t => t.tpe.byteSize(t.elems)).sum
      assert(needs.weights > layers && needs.weights <= all, s"${needs.weights} of $all, layers $layers")
      // Qwen3 0.6B: 28 layers of 8 heads of 128 for keys and as many for values, two bytes each.
      assertEquals(needs.cache(4096), 28L * 2 * 8 * 128 * 2 * 4096)
  }

  test("packing the small weights gives back part of what the pages took on gemma3:4b") {
    val files = for model <- ModelStore.resolve("gemma3:4b").toOption; projector <- ModelStore.projector("gemma3:4b") yield (model, projector)
    assume(files.isDefined, "no local gemma3:4b with its projector")
    for (model, projector) <- files do
      Using.resources(GgufFile.open(model), GgufFile.open(projector)) { (file, encoder) =>
        val needs = DeviceNeeds(file, Some(encoder), ModelConfig.fromGguf(file), 1024, 1024, width => 2L * width).copy(page = 2L << 20, packed = 32L << 20)
        println(f"gemma3:4b at 1,024: weights ${needs.weights / 1e6}%.0f MB, cache ${needs.cache(1024) / 1e6}%.0f MB, scratch ${needs.scratch / 1e6}%.0f MB")
        assert(needs.needs(1024) < needs.copy(packed = 0).needs(1024))
        assert(needs.needs(1024) >= needs.copy(page = 1).needs(1024))
      }
  }

  test("a backend says that a model does not fit before it compiles anything") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val huge = Footprint(Seq(1L << 50), 0, Seq.empty, 1024)
    val started = System.nanoTime()
    val error = intercept[scallama.cuda.CudaError](scallama.cuda.CudaBackend(footprint = Some(huge)))
    assert(error.getMessage.startsWith("The model does not fit this GPU"), error.getMessage)
    assert(System.nanoTime() - started < 5_000_000_000L, "it took longer than a start that compiles nothing")
    val driver = scallama.cuda.Driver()
    try println(s"the device's page: ${scallama.cuda.Fits.page(driver)} bytes")
    finally driver.close()
  }
