package scallama.cuda

import scallama.Fixtures
import scallama.backend.{CpuBackend, KvCacheType, KvLayout, Span}
import java.lang.Float.{float16ToFloat, floatToFloat16}
import scala.util.Using

/** The 8-bit decode attention for heads of 64, 128, 256 and 512 (`kv_q8_heads.cu`), which reads
  * a key head's rows once for several of its query heads, against attention computed in double
  * over the stored values (scale times code, as the CPU reads them), and against the CPU
  * backend's 8-bit cache.
  */
class Q8KeyHeadSuite extends munit.FunSuite:
  private val (positions, window) = (3100, 2600)
  // One slice to the most the device takes come along these ends (on the way the slices double),
  // and the ends of a chunk of every width (16, 32, 64 and 128 positions); the ring has 2,663
  // rows, so the later ones cross its seam.
  private val ends = Seq(1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 200, 777, 1500, 2600, 2601, 3100)

  test("a wrapped ring takes the way planned for the positions its kernels visit") {
    import AttentionPlan.Way
    import scallama.backend.{Closing, Heads}
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val blas = scala.util.Try(Cublas(driver)).toOption
      assume(blas.isDefined, "needs cuBLAS")
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, Kept.byDefault, memory)
      try
        val window = 128
        val shape = Heads(4, 2, 64, window)
        val (width, outputs) = (shape.kvHeads * shape.headDim, shape.heads * shape.headDim)
        // One row goes row by row on up to 256 positions and by batched products beyond.
        val store = Remembered(Kept(None), "test device")
        store(AttentionPlan.key(shape, 8192, 1)) = s"1:256:${Way.Rows.name},1:8192:${Way.Products.name}"
        val by = Attention(driver, memory, kernels, false, blas, 9, remembered = Some(store))
        by.calibrate(Seq(shape), 8192, 1)
        def floats(values: Array[Float]): DevPtr =
          val ptr = memory.alloc(values.length * 4L)
          driver.upload(ptr, values, values.length)
          ptr
        def halves(values: Array[Float]): DevPtr =
          val ptr = memory.alloc(values.length * 2L)
          kernels.convert(kernels.toHalf, floats(values), ptr, values.length.toLong)
          ptr
        // The 128 rows a window of 128 sees, oldest first: a wrapped ring's gathered view, or
        // the first rows of a cache.
        val keys = halves(Fixtures.randomVector(window * width, 61))
        val values = halves(Fixtures.randomVector(window * width, 67))
        val q = floats(Fixtures.randomVector(outputs, 71))
        val scale = (1 / math.sqrt(shape.headDim)).toFloat
        def attend(span: Span, origin: Int): Array[Int] =
          val out = floats(Array.fill(outputs)(Float.NaN))
          by(shape, Attention.Call(q, out, keys, values, width, window, span, shape.heads, shape.kvHeads, shape.headDim, scale, window, origin))
          val result = new Array[Float](outputs)
          driver.download(out, result)
          result.map(java.lang.Float.floatToRawIntBits)
        // At absolute position 5,000 the first visible row is 4,873; the kernels visit 128
        // positions in both calls.
        val wrapped = attend(Span(0, 1, 5000), origin = 5000 - (window - 1))
        val fresh = attend(Span(0, 1, window - 1), origin = 0)
        assertEquals(wrapped.indices.find(i => wrapped(i) != fresh(i)), None)

        // A pair can take a different route from either row alone.
        // The products selected for one row need contiguous keys.
        store(AttentionPlan.key(shape, 8192, 2)) = s"1:256:${Way.Products.name},2:256:${Way.Rows.name}"
        val checking = Attention(driver, memory, kernels, false, blas, 9, remembered = Some(store), predicting = () => true)
        val pair = Span(0, 2, 5000)
        val first = pair.firstKey(0, window)
        for reader <- Seq(by, checking) do reader.calibrate(Seq(shape), 8192, 2)
        assert(by.takesRing(shape, pair, first))
        assert(!by.takesRing(shape, pair.copy(n = 1), first))
        assert(!checking.takesRing(shape, pair, first))
      finally Closing.inOrder(() => blas.foreach(_.close()), () => kernels.unload(), () => memory.release())
    }
  }

  private def scale(block: Array[Float]): Float =
    val peak = block.map(math.abs).max
    if peak == 0 then 0f
    else float16ToFloat(floatToFloat16((peak / 127f).max(float16ToFloat(1.toShort)).min(65504f)))

  private def stored(data: Array[Float], width: Int): Array[Float] = data.grouped(width).flatMap(_.grouped(32).flatMap { block =>
    val delta = scale(block)
    block.map(x => if delta == 0 then 0f else Math.clamp(Math.rint((x / delta).toDouble), -127.0, 127.0).toFloat * delta)
  }).toArray

  // Keys with a few loud channels, as models have, and queries that make a peaked softmax.
  private def keys(width: Int, d: Int) = Fixtures.randomVector(positions * width, 211).zipWithIndex.map((x, i) => if i % d % 37 == 5 then 24 * x else x)
  private def values(width: Int) = Fixtures.randomVector(positions * width, 223)

  // Heads of 128 with 3, 5, 1 and 16 query heads to a key head (16 are two blocks of eight);
  // of 64 with 4 and with 1 on three key heads, whose rows begin on and off a multiple of 8
  // bytes in turn; of 80 with 4 and 5 on odd key heads; of 96 with 1 and 4; of 256 with 2 and 4; of 512 with 8.
  private val shapes = Seq((128, 6, 2), (128, 10, 2), (128, 2, 2), (128, 32, 2), (64, 8, 2), (64, 3, 3), (80, 8, 2), (80, 15, 3), (96, 8, 2), (96, 3, 3), (256, 4, 2), (256, 4, 1), (512, 8, 1))

  for (d, heads, kvHeads) <- shapes do
    test(s"${heads / kvHeads} query heads to each of $kvHeads key heads of $d agree with attention over the stored values, at every split, across the ring's seam") {
      assume(Fixtures.hasCuda, "needs CUDA")
      Using.resource(CudaBackend(kvCacheType = KvCacheType.Q8, attentionBy = Some("rows"))) { b =>
        val width = kvHeads * d
        val (k, v) = (keys(width, d), values(width))
        val (kRef, vRef) = (stored(k, width), stored(v, width))
        val cache = b.kvCache(KvLayout.windowed(positions, Vector(width), Vector(window))(_ => 64))
        val (kBuf, vBuf) = (b.alloc(k.length), b.alloc(v.length))
        b.write(kBuf, k, k.length)
        b.write(vBuf, v, v.length)
        val q = Fixtures.randomVector(heads * d, 227, 3f)
        val query = b.alloc(q.length)
        b.write(query, q, q.length)
        val out = b.alloc(q.length)
        val scoreScale = (1 / math.sqrt(d)).toFloat
        for (before, end) <- (0 +: ends).zip(ends) do
          for p <- before until end by 64 do b.kvStore(cache, 0, Span(p, 64.min(end - p), p), kBuf, vBuf)
          val span = Span(0, 1, end - 1)
          def read(): Array[Float] =
            b.attention(query, cache, 0, span, heads, kvHeads, d, scoreScale, window, out)
            val got = new Array[Float](heads * d)
            b.read(out, 0, got)
            got
          val got = read()
          assert(java.util.Arrays.equals(read(), got), clues(d, heads, end))
          val visible = (end - window).max(0) until end
          for h <- 0 until heads do
            def base(pos: Int) = pos * width + h / (heads / kvHeads) * d
            val scores = visible.map(p => (0 until d).map(j => kRef(base(p) + j).toDouble * q(h * d + j)).sum * scoreScale)
            val peak = scores.max
            val weights = scores.map(s => math.exp(s - peak))
            val total = weights.sum
            val expected = Array.tabulate(d)(j => (visible.indices.map(i => weights(i) * vRef(base(visible(i)) + j)).sum / total).toFloat)
            val error = Fixtures.relativeError(got.slice(h * d, (h + 1) * d), expected)
            // (Scores are float32 sums of products up to a few hundred, the softmax is peaked: the
            // worst head of nine shapes was 1.06e-5 off, of 64 at 777 positions; the others 1e-6 to 5e-6.)
            assert(error < 2e-5, clues(d, heads, end, h, error))
      }
    }

  test("the widths the engine takes the 8-bit cache for by itself are widths this kernel reads") {
    assertEquals(Kernels.Q8FastHeads, Set(64, 128, 256))
    assert(Kernels.Q8FastHeads.subsetOf(Kernels.Q8KeyHeadWidths))
    assertEquals(Kernels.Q8KeyHeadWidths.toSeq.sorted.map(Kernels.q8KeyHeadChunk), Seq(128, 64, 64, 64, 32, 16))
  }

  test("heads of 64, 80, 96, 128 and 256 agree with the CPU's 8-bit cache") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(kvCacheType = KvCacheType.Q8)) { gpu =>
      Using.resource(CpuBackend(kvCacheType = KvCacheType.Q8)) { cpu =>
        for (d, heads, kvHeads) <- Seq((128, 12, 4), (128, 40, 8), (64, 32, 8), (80, 15, 3), (96, 32, 32), (256, 8, 4)) do
          val width = kvHeads * d
          val (k, v) = (keys(width, d).take(1000 * width), values(width).take(1000 * width))
          val q = Fixtures.randomVector(heads * d, 229, 3f)
          def attend(backend: scallama.backend.Backend): Array[Float] =
            def upload(data: Array[Float]) =
              val buf = backend.alloc(data.length)
              backend.write(buf, data, data.length)
              buf
            val cache = backend.kvCache(1000, Seq(width))
            backend.kvStore(cache, 0, Span(0, 999, 0), upload(k), upload(v))
            val out = backend.alloc(q.length)
            backend.attention(upload(q), cache, 0, Span(0, 1, 998), heads, kvHeads, d, (1 / math.sqrt(d)).toFloat, 1000, out)
            val got = new Array[Float](q.length)
            backend.read(out, 0, got)
            got
          val (fromGpu, fromCpu) = (attend(gpu), attend(cpu))
          for h <- 0 until heads do
            val error = Fixtures.relativeError(fromGpu.slice(h * d, (h + 1) * d), fromCpu.slice(h * d, (h + 1) * d))
            // The CPU adds in float in its own order (1.1e-5 apart at most on 40 heads); the
            // kernel before this one, which rounded every value to float16, was 1e-3 from it.
            assert(error < 5e-5, clues(d, heads, h, error))
      }
    }
  }

  test("a rotary position table is not served from the block a failed replacement freed") {
    assume(Fixtures.hasCuda, "needs CUDA")
    import scallama.backend.{AxisPositions, RopePairing, Rotation}
    Using.resource(Driver()) { driver =>
      var refuse = false
      val blocks = new DeviceBlocks:
        def memory: scallama.backend.MemoryUse = driver.memory
        def alloc(bytes: Long): DevPtr = if refuse then throw CudaError("refused", outOfMemory = true) else driver.alloc(bytes)
        def free(ptr: DevPtr): Unit = driver.free(ptr)
        def synchronize(): Unit = driver.synchronize()
        def upload(dst: DevPtr, src: Array[Long] | Array[Int] | Array[Double]): Unit = driver.upload(dst, src)
      val arena = DeviceMemory(blocks)
      // As a split workspace's operand: growth frees the smaller block before it allocates.
      val places = arena.scratch(replace = true)
      val rotation = CudaRotation(driver, arena, places)
      val (frequencies, axes) = (Array(1.0, 0.5), Array(0, 1))
      def placed(at: Array[Int], rows: Int): DevPtr =
        rotation(Rotation(frequencies, RopePairing.SplitHalf, Some(AxisPositions(at, axes))), Span(0, rows, 0), 4).at
      try
        val small = Array(5, 6, 7)
        placed(small, 1)
        refuse = true
        intercept[CudaError](placed(Array.fill(3 * 4096)(1), 4096))
        refuse = false
        val again = placed(small, 1)
        // What is served is the operand's current block, not the one released above.
        assert(places.capacity >= small.length * 4L, clues(places.capacity))
        assertEquals(again, places(small.length * 4L))
      finally arena.release()
    }
  }
