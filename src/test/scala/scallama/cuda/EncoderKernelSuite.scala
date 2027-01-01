package scallama.cuda

import scallama.{CardSuite, Fixtures, SoftCard}
import scallama.backend.{Backend, Closing, CpuBackend, DeltaShape, EncoderLayout, EncoderSpans, KvCacheType, KvLayout, MemoryUse, RopePairing, Rotation, Span}
import scallama.model.Pooling
import scala.collection.mutable
import scala.concurrent.duration.*
import scala.util.Using

class EncoderKernelSuite extends CardSuite:
  override val cardLimit = 10.minutes

  private val lengths = Vector(1, 37, 2, 71, 33, 130, 128, 65)
  private val texts = lengths.zip(lengths.scanLeft(0)(_ + _)).map((n, at) => Span(at, n, 0, causal = false))
  private val rows = lengths.sum

  /** With zero logits the output is the arithmetic mean of exactly the visible values.
    * Query batches include a singleton and a middle batch with keys on both sides.
    */
  private def centered(b: Backend, width: Int, tolerance: Double, paged: Boolean): Unit =
    val (n, heads, kvHeads) = (77, 4, 2)
    val size = n * kvHeads * width
    val q = b.alloc(n * heads * width)
    b.write(q, new Array[Float](n * heads * width), n * heads * width)
    val k = b.alloc(size)
    b.write(k, new Array[Float](size), size)
    val v = b.alloc(size)
    def value(row: Int, head: Int, d: Int): Float = ((row * row + 7 * head + d) % 19) / 16f
    b.write(v, Array.tabulate(size)(i => value(i / (kvHeads * width), i / width % kvHeads, i % width)), size)
    val layout = KvLayout.dense(n, Seq(kvHeads * width))
    val cache = if paged then b.pagedKvCache(layout) else b.kvCache(layout)
    val out = b.alloc(n * heads * width)
    try
      if paged then b.prepareKvAppend(cache, 0, n)
      b.kvStore(cache, 0, Span(0, n, 0), k, v)
      for window <- Seq(8, 1, Int.MaxValue) do
        for (first, count) <- Seq((0, 13), (13, 1), (14, 49), (63, 1), (64, 13)) do
          b.attention(q, cache, 0, Span(first, count, first, causal = false, textEnd = Some(n)), heads, kvHeads, width, 1f, window, out)
        val got = new Array[Float](n * heads * width)
        b.read(out, 0, got)
        for row <- 0 until n; h <- 0 until heads; d <- Seq(0, width - 1) do
          val keys = (0 until n).filter(j => (row - j).abs <= window / 2)
          val mean = keys.map(j => value(j, h / 2, d).toDouble).sum / keys.length
          assertEqualsDouble(got((row * heads + h) * width + d), mean, tolerance, clues(window, row, h, d))
    finally b.releaseKv(cache)

  test("processor centered attention includes both radius endpoints and clips at the text boundary") {
    for format <- Seq(KvCacheType.Native, KvCacheType.Q8) do
      Using.resource(CpuBackend(format)) { b =>
        for paged <- Seq(false, true) do centered(b, 64, if format == KvCacheType.Q8 then 0.006 else 1e-6, paged)
      }
  }

  for way <- Seq("exact", "products", "kernel", "q8") do test(s"centered Gemma attention on CUDA agrees with the scalar mean, $way") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val format = if way == "q8" then KvCacheType.Q8 else KvCacheType.Native
    val tolerance = if way == "exact" then 1e-6 else if way == "q8" then 0.006 else 0.001
    Using.resource(CudaBackend(exact = way == "exact", kvCacheType = format, attentionBy = Option.when(Set("kernel", "products")(way))(way))) { b =>
      for width <- Seq(64, 72, 256, 512); paged <- Seq(false, true) do centered(b, width, tolerance, paged)
    }
  }

  test("tile groups cover every sentence once and leave its original offset intact") {
    val packed = EncoderSpans(texts, ())
    assertEquals(packed.rows, rows)
    assertEquals(packed.order.sorted, lengths.indices.toVector)
    assertEquals(packed.groups.map(_.tiles), Seq(1, 3, 5, 8, 9))
    packed.groups.foreach { group =>
      val ids = packed.order.slice(group.first, group.first + group.count)
      assertEquals(ids, texts.indices.filter(i => Math.ceilDiv(texts(i).n, 16) == group.tiles))
    }
  }

  private def compare(run: Backend => Array[Float], tolerance: Double, portable: Boolean = false): Unit =
    if sys.env.get("SCALLAMA_ENCODER_CUDA").contains("1") then assert(Fixtures.hasCuda, "card kernel parity requires CUDA")
    assume(Fixtures.hasCuda, "requires a CUDA device")
    val expected = Using.resource(CpuBackend())(run)
    val actual = Using.resource(CudaBackend(exact = portable))(run)
    assertEquals(expected.length, actual.length)
    expected.lazyZip(actual).foreach((a, b) => assertEqualsDouble(b, a, tolerance))

  test("NVRTC compiles the packed encoder kernels for every installed target") {
    assume(!SoftCard.present, SoftCard.Reason)
    try Nvrtc.version: Unit
    catch case e: CudaError if e.getMessage.startsWith("could not load any of:") =>
      assume(false, e.getMessage)
    val targets = Nvrtc.supportedArchs.getOrElse(Seq(52))
    assert(targets.nonEmpty, "NVRTC reported no compilation targets")
    targets.foreach { arch =>
      val file = "encoder.cu"
      val target = CompileTarget(arch / 10, arch % 10)
      val ptx = Nvrtc.compile(Kernels.sourceOf(file), file, target).ptx
      Seq("encoder_attention", "encoder_post_norm", "encoder_pool", "encoder_pool_sum", "encoder_pool_finish", "encoder_activate", "encoder_activate_half", "encoder_split_rotary").foreach(name => assert(ptx.contains(s".entry $name("), clues(target, name)))
      if target.hasAsyncCopies then
        val tiled = Nvrtc.compile(Kernels.sourceOf("attention.cu"), "attention.cu", target, Map("ENCODER_BATCH" -> "1")).ptx
        for width <- Seq(32, 64, 72, 80, 96, 128) do assert(tiled.contains(s".entry encoder_attention_d$width("), clues(target, width))
      if arch < 61 then assert(!ptx.contains("dp4a."), target)
    }
  }

  test("growing a delta pass releases its previous convolution scratch") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(Driver()) { driver =>
      val live = mutable.Set.empty[DevPtr]
      val blocks = new DeviceBlocks:
        def memory: MemoryUse = driver.memory
        def alloc(bytes: Long): DevPtr =
          val ptr = driver.alloc(bytes)
          live += ptr
          ptr
        def free(ptr: DevPtr): Unit =
          driver.free(ptr)
          val _ = live.remove(ptr)
        def synchronize(): Unit = driver.synchronize()
        def upload(dst: DevPtr, src: Array[Long] | Array[Int] | Array[Double]): Unit = driver.upload(dst, src)

      val arena = DeviceMemory(blocks)
      try
        val kernels = Kernels(driver, exact = true, FileStore.byDefault, arena)
        try
          val recurrent = Recurrent(driver, arena, kernels)
          val shape = DeltaShape(1, 1, 32, 2)
          val state = recurrent.state(1, shape.memory)
          // Every read-only input and weight can share zeros sized for the larger pass.
          val inputBytes = 2L * shape.mixedDim * 4
          val zero = arena.alloc(inputBytes)
          driver.zero(zero, inputBytes)
          val out = arena.alloc(2L * shape.valueDim * 4)
          val weights = Recurrent.Weights(zero, zero, zero, zero)
          def pass(rows: Int): Unit =
            recurrent.clear(state)
            val runs = Seq(Recurrent.Run(state, Span(0, rows, 0)))
            recurrent.delta(zero, zero, zero, zero, runs, 0, weights, shape, 1e-6f, out)
            driver.synchronize()

          pass(1)
          val afterFirst = live.size
          pass(2)
          assertEquals(live.size, afterFirst)
        finally Closing.inOrder(() => driver.synchronize(), () => kernels.unload())
      finally arena.release()
    }
  }

  // Widths above 128 take the portable kernel: 192 to 512 use strips 3 to 8 of 64 components,
  // and 576 is wider than the eight strips it keeps, so it reads a strip at a time.
  for headDim <- Seq(32, 64, 72, 80, 96, 128, 13, 95, 192, 256, 320, 384, 448, 512, 576); portable <- Seq(true, false) do test(s"masked unequal spans, head width $headDim, exact=$portable") {
    val heads = 3
    val dim = heads * headDim
    compare(b => {
      val ops = b.encoderOps
      val layout = EncoderLayout(rows, texts.size, dim, dim, false)
      ops.scratch(layout) { view =>
        def input(seed: Int, at: scallama.backend.EncoderRegion): b.Buf =
          val buf = view(at)
          val raw = Fixtures.randomVector(rows * dim, seed, 3f)
          // Exactly representable operands isolate the softmax weights narrowed inside the tensor-core tile.
          val values = if portable then raw else raw.map(f => java.lang.Float.float16ToFloat(java.lang.Float.floatToFloat16(f)))
          b.write(buf, values, values.length)
          buf
        val q = input(7, layout.q)
        val k = input(8, layout.k)
        val v = input(9, layout.v)
        val dst = view(layout.mixed)
        val spans = EncoderSpans(texts, view(layout.mask))
        ops.prepare(spans)
        val scale = if portable then (1 / math.sqrt(headDim)).toFloat else 0.125f
        ops.attention(q, k, v, spans, heads, headDim, scale, dst)
        val result = new Array[Float](rows * dim)
        b.read(dst, 0, result)
        result
      }
      // The portable kernel sums a whole head in float, and a head of 512 components adds eight
      // times the terms of one of 64: these widths take a wider absolute bound (a wrong strip
      // boundary is 1e-1 and more, as the chosen-block suites show).
    }, if CudaEncoderOps.TiledWidths(headDim) && !portable then 0.003 else if headDim > 128 then 2e-4 else 3e-5, portable)
  }

  for portable <- Seq(true, false) do test(s"direct span attention preserves the gaps, exact=$portable") {
    val dim = 32
    val elems = 17 * dim
    val portions = Vector(Span(2, 3, 0, causal = false), Span(8, 6, 0, causal = false))
    compare(b => {
      def input(seed: Int): b.Buf =
        val x = b.alloc(elems)
        b.write(x, Fixtures.randomVector(elems, seed), elems)
        x
      val out = input(101)
      b.encoderAttention(input(1), input(2), input(3), portions, 1, dim, 0.25f, out)
      val got = new Array[Float](elems)
      b.read(out, 0, got)
      val before = Fixtures.randomVector(elems, 101)
      for row <- 0 until 17 if !portions.exists(s => row >= s.row0 && row < s.row0 + s.n) do
        assertEquals(got.slice(row * dim, (row + 1) * dim).toVector, before.slice(row * dim, (row + 1) * dim).toVector)
      got
    }, if portable then 2e-6 else 0.003, portable)
  }

  test("the fused projection restarts rotary positions and copies every V component of an odd head") {
    val heads = 3
    val width = 13
    val dim = heads * width
    val rotation = Rotation(Array.tabulate(width / 2)(i => math.pow(1000d, -2d * i / width)), RopePairing.SplitHalf)
    compare(b => {
      val ops = b.encoderOps
      val layout = EncoderLayout(rows, texts.size, dim, dim, true)
      ops.scratch(layout) { view =>
        val values = Fixtures.randomVector(rows * 3 * dim, 27)
        val packed = view(layout.fused)
        b.write(packed, values, values.length)
        val spans = EncoderSpans(texts, view(layout.mask))
        ops.prepare(spans)
        val (q, k, v) = (view(layout.q), view(layout.k), view(layout.v))
        ops.splitRotary(packed, q, k, v, spans, heads, width, rotation)
        Seq(q, k, v).iterator.flatMap { projected =>
          val data = new Array[Float](rows * dim)
          b.read(projected, 0, data)
          data.iterator
        }.toArray
      }
    }, 2e-6)
  }

  for biased <- Seq(false, true) do test(s"affine post-normalization includes the residual, projection bias=$biased") {
    val dim = 513
    val count = 3 * dim
    val gain = Fixtures.f32Tensor("gain", 1, dim, Fixtures.randomVector(dim, 17))
    val bias = Fixtures.f32Tensor("bias", 1, dim, Fixtures.randomVector(dim, 18))
    val projected = Fixtures.f32Tensor("projection bias", 1, dim, Fixtures.randomVector(dim, 22))
    compare(b => {
      val x = b.alloc(count)
      val update = b.alloc(count)
      b.write(x, Fixtures.randomVector(count, 19).map(_ + 1.5f), count)
      b.write(update, Fixtures.randomVector(count, 20), count)
      b.encoderOps.postNorm(x, update, b.weight(gain), b.weight(bias), 3, dim, 1e-12f, Option.when(biased)(b.weight(projected)))
      val result = new Array[Float](count)
      b.read(x, 0, result)
      result
    }, 3e-6)
  }

  for kind <- Seq(Pooling.Mean, Pooling.First) do test(s"$kind pooling and L2, including a zero vector") {
    val dim = 387
    compare(b => {
      val ops = b.encoderOps
      val layout = EncoderLayout(rows, texts.size, dim, dim, false)
      ops.scratch(layout) { view =>
        val states = Fixtures.randomVector(rows * dim, 21)
        java.util.Arrays.fill(states, 0, dim, 0f)
        val x = view(layout.x)
        b.write(x, states, states.length)
        val spans = EncoderSpans(texts, view(layout.mask))
        ops.prepare(spans)
        ops.pool(x, spans, dim, kind, view(layout.pooled), view(layout.q))
      }
    }, 1e-6)
  }

  test("mean pooling splits a long text over blocks and still matches the processor") {
    val dim = 128
    val lengths = Vector(1000, 3, 257)
    val spans = lengths.zip(lengths.scanLeft(0)(_ + _)).map((n, at) => Span(at, n, 0, causal = false))
    compare(b => {
      val ops = b.encoderOps
      val layout = EncoderLayout(lengths.sum, spans.size, dim, dim, false)
      ops.scratch(layout) { view =>
        val states = Fixtures.randomVector(lengths.sum * dim, 31)
        val x = view(layout.x)
        b.write(x, states, states.length)
        val packed = EncoderSpans(spans, view(layout.mask))
        ops.prepare(packed)
        ops.pool(x, packed, dim, Pooling.Mean, view(layout.pooled), view(layout.q))
      }
    }, 1e-6)
  }

  test("mean pooling keeps a finite mean when a float partial sum overflows") {
    val dim = 8
    val rows = 128
    val spans = Vector(Span(0, rows, 0, causal = false))
    compare(b => {
      val ops = b.encoderOps
      val layout = EncoderLayout(rows, 1, dim, dim, false)
      ops.scratch(layout) { view =>
        val states = Array.tabulate(rows * dim)(i => if (i / dim) % 2 == 0 then 1e38f else -2e38f)
        val x = view(layout.x)
        b.write(x, states, states.length)
        val packed = EncoderSpans(spans, view(layout.mask))
        ops.prepare(packed)
        ops.pool(x, packed, dim, Pooling.Mean, view(layout.pooled), view(layout.q))
      }
    }, 1e-6)
  }

  test("mean pooling keeps large chunk sums that cancel later as exact as the processor") {
    // Chunk sums that are finite in float but cancel against a later chunk used to be narrowed
    // to float first: here the 15 small rows vanished and the mean came out as [0, 1].
    val (dim, rows) = (2, 128)
    val states = new Array[Float](rows * dim)
    states(0) = 1e10f; states(1) = 1f
    for r <- 1 until 16 do states(r * dim) = 1f
    states(16 * dim) = -1e10f
    compare(b => {
      val ops = b.encoderOps
      val layout = EncoderLayout(rows, 1, dim, dim, false)
      ops.scratch(layout) { view =>
        val x = view(layout.x)
        b.write(x, states, states.length)
        val packed = EncoderSpans(Vector(Span(0, rows, 0, causal = false)), view(layout.mask))
        ops.prepare(packed)
        ops.pool(x, packed, dim, Pooling.Mean, view(layout.pooled), view(layout.q))
      }
    }, 1e-5)
  }

  test("mean pooling keeps one block per text when the scratch cannot hold the chunk partials") {
    // One long text beside one-row texts: every text is a chunk at least, and a buffer of one
    // row's components is too short for their double partials. The fallback must read each text
    // in one block and leave that buffer alone; a split that ran anyway would write into it.
    assume(Fixtures.hasCuda, "requires a CUDA device")
    val dim = 8
    val lengths = Vector(1000) ++ Vector.fill(6)(1)
    val spans = lengths.zip(lengths.scanLeft(0)(_ + _)).map((n, at) => Span(at, n, 0, causal = false))
    val states = Fixtures.randomVector(lengths.sum * dim, 52)
    val expected = spans.iterator.flatMap(s => Pooling.Mean(states.slice(s.row0 * dim, (s.row0 + s.n) * dim), dim)).toArray
    Using.resource(CudaBackend()) { b =>
      val ops = b.encoderOps
      val layout = EncoderLayout(lengths.sum, spans.size, dim, dim, false)
      ops.scratch(layout) { view =>
        val x = view(layout.x)
        b.write(x, states, states.length)
        val spare = view(layout.projected)
        val sentinel = 12345f
        b.write(spare, Array.fill(dim)(sentinel), dim)
        val packed = EncoderSpans(spans, view(layout.mask))
        ops.prepare(packed)
        val pooled = ops.pool(x, packed, dim, Pooling.Mean, view(layout.pooled), CudaBackend.DevBuf(spare.ptr, Some(dim.toLong)))
        val untouched = new Array[Float](dim)
        b.read(spare, 0, untouched)
        assert(untouched.forall(_ == sentinel), clues(untouched.toSeq))
        expected.lazyZip(pooled).foreach((a, got) => assertEqualsDouble(got, a, 1e-6))
      }
    }
  }

  test("under stable batching a text's mean does not depend on the texts beside it") {
    assume(Fixtures.hasCuda, "requires a CUDA device")
    // Row 0 is 1e16, rows 1 to 15 are 1 and row 16 is -1e16: a 16-row chunk adds the large
    // values in one sum, where they cancel at once, and a 64-row chunk adds the -1e16 after the
    // ones; the two means differ in the small rows, so split pooling cannot pass as one block.
    val dim = 64
    val alone = Fixtures.randomVector(100 * dim, 41)
    java.util.Arrays.fill(alone, 0, dim, 1e16f)
    java.util.Arrays.fill(alone, dim, 16 * dim, 1f)
    java.util.Arrays.fill(alone, 16 * dim, 17 * dim, -1e16f)
    def pooled(lengths: Vector[Int]): Array[Float] = Using.resource(CudaBackend(stableBatching = true)) { b =>
      val spans = lengths.zip(lengths.scanLeft(0)(_ + _)).map((n, at) => Span(at, n, 0, causal = false))
      val ops = b.encoderOps
      val layout = EncoderLayout(lengths.sum, spans.size, dim, dim, false)
      ops.scratch(layout) { view =>
        val states = alone ++ Fixtures.randomVector((lengths.sum - 100) * dim, 42)
        val x = view(layout.x)
        b.write(x, states, states.length)
        val packed = EncoderSpans(spans, view(layout.mask))
        ops.prepare(packed)
        ops.pool(x, packed, dim, Pooling.Mean, view(layout.pooled), view(layout.q)).take(dim)
      }
    }
    val (single, beside) = (pooled(Vector(100)), pooled(Vector(100, 2048)))
    assert(single.sameElements(beside), clues(single.take(4).toSeq, beside.take(4).toSeq))
  }

  test("long texts split their mean over blocks, except in exact and stable passes or a full batch") {
    for sms <- Seq(14, 48, 132) do
      val ways = CudaEncoderOps.poolWays(sms)
      assert(CudaEncoderOps.poolChunk(Pooling.Mean, 2048, 1, sms, steady = false) > 0, clues(sms))
      assertEquals(CudaEncoderOps.poolChunk(Pooling.Mean, 2048, 1, sms, steady = true), 0, clues(sms))
      // As many texts as the card's target blocks already fill it: the one-block kernel is used.
      assertEquals(CudaEncoderOps.poolChunk(Pooling.Mean, 2048, ways, sms, steady = false), 0, clues(sms))
      assertEquals(CudaEncoderOps.poolChunk(Pooling.Mean, 2048, ways - 1, sms, steady = false),
        CudaEncoderOps.poolChunk(Pooling.Mean, 2048, 1, sms, steady = false), clues(sms))
    assertEquals(CudaEncoderOps.poolChunk(Pooling.Mean, 64, 1, 48, steady = false), 0)
    assertEquals(CudaEncoderOps.poolChunk(Pooling.First, 2048, 1, 48, steady = false), 0)
  }
