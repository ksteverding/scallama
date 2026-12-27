package scallama.cuda

import scallama.{Device, EngineOptions, Fixtures}
import scallama.backend.{AxisPositions, Backend, CpuBackend, KvCacheType, KvLayout, RopePairing, Rotation, Span}
import java.lang.Float.{float16ToFloat, floatToFloat16}
import java.lang.foreign.{MemorySegment, ValueLayout}
import java.nio.{ByteBuffer, ByteOrder}
import scala.util.Using

class Q8KvSuite extends munit.FunSuite:
  test("exact Q8 is refused by engine options and before CUDA driver initialization") {
    for device <- Seq(Device.Cpu, Device.Cuda) do
      val options = EngineOptions(device = device, exact = true)
      val error = intercept[IllegalArgumentException](options.copy(kvCacheType = KvCacheType.Q8))
      assert(error.getMessage.contains("full-precision KV cache"))
      assertEquals(options.copy(exact = false, kvCacheType = KvCacheType.Q8).kvCacheType, KvCacheType.Q8)
    // An invalid device index also catches attempts to open the device before validating the options.
    val error = intercept[IllegalArgumentException](CudaBackend(deviceIndex = -1, exact = true, kvCacheType = KvCacheType.Q8))
    assert(error.getMessage.contains("exact CUDA requires a float32 KV cache"))
  }

  test("Q8 rejects malformed attention and overflowing dimensions before cache access") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(kvCacheType = KvCacheType.Q8)) { b =>
      val cache = b.kvCache(8, Seq(64))
      val buf = upload(b)(Array.fill(128)(0f))
      val one = Span(0, 1, 0)
      def attend(s: Span = one, heads: Int = 4, kvHeads: Int = 2, d: Int = 32, window: Int = 8): Unit =
        b.attention(buf, cache, 0, s, heads, kvHeads, d, 1f, window, buf)
      intercept[IllegalArgumentException](attend(heads = 3))
      intercept[IllegalArgumentException](attend(kvHeads = 0))
      intercept[IllegalArgumentException](attend(d = 31))
      intercept[IllegalArgumentException](attend(window = 0))
      intercept[IllegalArgumentException](attend(Span(0, 9, 0)))
      intercept[IllegalArgumentException](attend(Span(Int.MaxValue / 128, 1, 0)))
      intercept[ArithmeticException](attend(heads = Int.MaxValue - 1))
      for invalid <- Seq(Span(0, 0, 0), Span(-1, 1, 0), Span(0, 1, -1), Span(0, 1, Int.MaxValue)) do
        intercept[IllegalArgumentException](b.kvStore(cache, 0, invalid, buf, buf))
      intercept[IllegalArgumentException](b.kvCacheBytes(1, Seq(-1)))
      val huge = KvLayout.dense(Int.MaxValue, Seq(Int.MaxValue))
      // One plane fits in Long; both planes overflow. Two such layers also overflow a single plane.
      intercept[ArithmeticException](b.kvCacheBytes(huge))
      intercept[ArithmeticException](b.kvCache(huge))
      intercept[ArithmeticException](b.kvCacheBytes(Int.MaxValue, Seq.fill(2)(Int.MaxValue)))
    }
  }

  private def upload(b: Backend)(data: Array[Float]): b.Buf =
    val buf = b.alloc(data.length)
    b.write(buf, data, data.length)
    buf

  private def raw(b: CudaBackend, ptr: DevPtr, bytes: Int): ByteBuffer =
    require(bytes % 4 == 0)
    val words = new Array[Float](bytes / 4)
    b.read(CudaBackend.DevBuf(ptr), 0, words)
    ByteBuffer.wrap(MemorySegment.ofArray(words).toArray(ValueLayout.JAVA_BYTE)).order(ByteOrder.LITTLE_ENDIAN)

  private def code(x: Float, d: Float): Byte =
    if d == 0 then 0 else Math.clamp(Math.rint((x / d).toDouble).toInt, -127, 127).toByte

  private val widths = Vector(1, 0, 67)
  private val layout = KvLayout.windowed(32, widths, Vector.fill(3)(5))(_ => 4) // eight physical rows in each live layer

  private def checkStorage(b: CudaBackend, q8: Boolean): Unit =
    val (n, width, lead) = (8, widths.last, 2)
    def rowBytes(w: Int): Int = if q8 then Math.ceilDiv(w, 32) * 34 else 2 * w
    val bytes = widths.map(rowBytes).sum
    assertEquals(b.kvCacheBytes(32, widths), 2L * 32 * bytes)
    assertEquals(b.kvCacheBytes(32, Seq(0, 0)), 0L)
    if q8 then
      assertEquals(b.kvCacheBytes(9, Seq(Int.MaxValue)), 2L * 9 * 67108864 * 34)
      assertEquals(b.kvCache(8, Seq(0, 0)).offsets.toVector, Vector(0L, 0L, 0L))
    assertEquals(b.kvCacheBytes(layout), 2L * n * bytes)
    val cache = b.kvCache(layout)
    assertEquals(cache.offsets.toVector, Vector(0L, n.toLong * rowBytes(1), n.toLong * rowBytes(1), n.toLong * bytes))
    assert(cache.k != cache.v)
    def values(factor: Float) = Array.tabulate((n + lead) * width) { i =>
      val row = i / width - lead
      val lane = i % width
      if row < 0 then 19f
      else if lane < 32 then
        // Exactly representable scales give positive and negative halfway cases.
        val x = Array(-127f, 0.5f, 1.5f, 2.5f, -1.5f, -2.5f, 6.75f)(lane % 7)
        x * (row + 1) * factor
      else if lane < 64 then 0f
      else
        // Distinguish division by the rounded scale from division by maxAbs/127.
        val peak = row % 3 match
          case 0 => 5.3f
          case 1 => 1.2e7f
          case _ => 4e-8f
        val d = peak / 127f
        val nearHalf = (d + float16ToFloat(floatToFloat16(d.min(65504f)))) * 12.75f
        Array(-peak, nearHalf.min(peak), peak / 3f)(lane - 64) * factor
    }
    val keys = values(1f)
    val vals = values(-0.5f)
    val prefix = Array.tabulate(n)(r => 7f + r)
    b.kvStore(cache, 0, Span(0, n, 0), upload(b)(prefix), upload(b)(prefix))
    b.kvStore(cache, 2, Span(lead, n, 0), upload(b)(keys), upload(b)(vals))
    if q8 then b.kvStore(cache, 1, Span(0, n, 0), upload(b)(prefix), upload(b)(prefix))
    for (ptr, source) <- Seq(cache.k -> keys, cache.v -> vals) do
      val plane = raw(b, ptr, n * bytes)
      def checkRow(at: Int, expected: Array[Float]): Unit =
        if q8 then
          for (block, j) <- expected.grouped(32).zipWithIndex do
            val start = at + j * 34
            val d = Q8Scale.scale(block)
            assertEquals(plane.getShort(start), floatToFloat16(d), clues(at, j))
            for lane <- block.indices do assertEquals(plane.get(start + 2 + lane), code(block(lane), d), clues(at, j, lane))
            for lane <- block.length until 32 do assertEquals(plane.get(start + 2 + lane), 0.toByte, clues(at, j, lane))
        else
          for lane <- expected.indices do
            val bits = floatToFloat16(Math.clamp(expected(lane), -65504f, 65504f))
            assertEquals(plane.getShort(at + 2 * lane), bits, clues(at, lane))
      for row <- 0 until n do
        checkRow(row * rowBytes(1), Array(prefix(row)))
        checkRow(n * rowBytes(1) + row * rowBytes(width), source.slice((lead + row) * width, (lead + row + 1) * width))

  test("Q8 cache allocation and stored bytes agree for independent K/V planes, empty blocks and partial rows") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(kvCacheType = KvCacheType.Q8))(checkStorage(_, q8 = true))
  }

  test("default CUDA KV retains two-byte FP16 values, strides and byte accounting") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend())(checkStorage(_, q8 = false))
  }

  private val window = 5
  // A crosses the eight-slot ring during its bidirectional [6,10) pass. After reaching
  // eleven it can rewind to seven, retaining precisely the four keys preceding the new branch.
  private val passes = Vector(
    Seq(0 -> Span(2, 4, 0), 1 -> Span(8, 2, 0)),
    Seq(0 -> Span(6, 2, 4), 1 -> Span(1, 4, 2)),
    Seq(1 -> Span(1, 1, 6), 0 -> Span(4, 4, 6, causal = false)),
    Seq(0 -> Span(3, 1, 10), 1 -> Span(4, 1, 7)),
    Seq(0 -> Span(6, 3, 7), 1 -> Span(1, 3, 8)),
    Seq(1 -> Span(2, 1, 11), 0 -> Span(3, 1, 10)),
  )

  private def schedule(b: Backend, d: Int, compact: Boolean, separateStore: Boolean): Seq[Array[Float]] =
    val (heads, kvHeads) = (4, 2)
    val (outWidth, width) = (heads * d, kvHeads * d)
    val widths = Vector(1, 0, width)
    val dense = KvLayout.dense(32, widths)
    val ring = KvLayout.windowed(32, widths, Vector.fill(3)(window))(_ => 4)
    assertEquals(ring.rewindFloor(11), 7)
    val caches = Seq.fill(2)(b.kvCache(if compact then ring else dense))
    val freq = Array.tabulate(d / 2)(i => math.pow(10000, -2.0 * i / d))
    def gain(id: Int) = Some(b.weight(Fixtures.f32Tensor(s"gain$id", 1, d,
      Array.tabulate(d)(i => 0.6f + ((i * id) % 13) * 0.08f))))
    val (qGain, kGain, vGain) = (gain(2), gain(5), gain(7))
    val eps = 1e-6f
    val scoreScale = (1.0 / math.sqrt(d)).toFloat
    val sentinel = -277f
    passes.zipWithIndex.map { (runs, step) =>
      val rows = runs.map((_, s) => s.row0 + s.n).max + 1
      val q = upload(b)(Fixtures.randomVector(rows * outWidth, 40 + step))
      val staged = separateStore && step == 4
      def kv(seed: Int) =
        val data = Fixtures.randomVector(rows * width, seed + step)
        upload(b)(if staged then Array.fill(width)(-39f) ++ data else data)
      val (k, v) = (kv(70), kv(100))
      val out = upload(b)(Array.fill(rows * outWidth)(sentinel))
      val seqs = runs.map { (i, s) =>
        val axes = Option.when(!s.causal) {
          AxisPositions(Array.tabulate(s.n * 3)(j => 2 + 3 * (j / 3) + 7 * (j % 3)), Array.tabulate(d / 2)(_ % 3))
        }
        b.Sequence(caches(i), s, axes)
      }
      if staged then
        for b.Sequence(cache, span, axes, _) <- seqs do
          val rotation = Rotation(freq, RopePairing.SplitHalf, axes)
          b.storeKeysValues(cache, 2, span.copy(row0 = span.row0 + 1), k, v, kvHeads, d, kGain, vGain, eps, rotation)
          b.prepareQueries(q, span, heads, d, qGain, eps, rotation)
          b.attention(q, cache, 2, span, heads, kvHeads, d, scoreScale, window, out)
      else b.attend(q, k, v, out, 2, seqs, heads, kvHeads, d, freq, RopePairing.SplitHalf, qGain, kGain, vGain, eps, scoreScale, window)
      val result = new Array[Float](rows * outWidth)
      b.read(out, 0, result)
      val active = runs.flatMap((_, s) => s.row0 until s.row0 + s.n).toSet
      for r <- 0 until rows if !active(r) do
        assert(result.slice(r * outWidth, (r + 1) * outWidth).forall(_ == sentinel), clues(step, r))
      runs.flatMap((_, s) => result.slice(s.row0 * outWidth, (s.row0 + s.n) * outWidth)).toArray
    }

  test("Q8 grouped attention agrees with dense CPU Q8 across staggered rows, bidirectional wraps and a rewound branch") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(kvCacheType = KvCacheType.Q8)) { gpu =>
      Using.resource(CpuBackend(kvCacheType = KvCacheType.Q8)) { cpu =>
        for d <- Seq(40, 64) do
          val expected = schedule(cpu, d, compact = false, separateStore = false)
          for compact <- Seq(false, true) do
            val actual = schedule(gpu, d, compact, separateStore = true)
            for step <- passes.indices; (a, e) <- actual(step).grouped(d).zip(expected(step).grouped(d)) do
              val error = Fixtures.relativeError(a, e)
              assert(error < 0.002, clues(d, compact, step, error))
      }
    }
  }

  test("single-query GQA matches decoded Q8 around the 64-key split and across the ring seam") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(kvCacheType = KvCacheType.Q8, attentionBy = Some("rows"))) { b =>
      val (d, heads, kvHeads, window, positions) = (64, 4, 2, 65, 144)
      val width = kvHeads * d
      val cache = b.kvCache(KvLayout.windowed(positions, Vector(width), Vector(window))(_ => 8))
      val keys = Fixtures.randomVector(positions * width, 131)
      val vals = Fixtures.randomVector(positions * width, 157)
      def decode(data: Array[Float]) = data.grouped(32).flatMap { block =>
        val delta = Q8Scale.scale(block)
        // Direct decode takes scale times code in float, as the CPU does (`kv_q8_heads.cu`).
        block.map(x => code(x, delta) * delta)
      }.toArray
      val (kRef, vRef) = (decode(keys), decode(vals))
      val (k, v) = (upload(b)(keys), upload(b)(vals))
      val row0 = 2
      val q = Fixtures.randomVector((row0 + 1) * heads * d, 167)
      val query = upload(b)(q)
      val out = b.alloc(q.length)
      val scoreScale = 1f / 8
      val ends = Seq(0, 64, 65, 72, 73, 136, 137)
      for (before, end) <- ends.zip(ends.tail) do
        for p <- before until end by 8 do b.kvStore(cache, 0, Span(p, 8.min(end - p), p), k, v)
        val span = Span(row0, 1, end - 1)
        b.attention(query, cache, 0, span, heads, kvHeads, d, scoreScale, window, out)
        val got = new Array[Float](heads * d)
        b.read(out, row0 * heads * d, got)
        for h <- 0 until heads do
          val visible = (end - window).max(0) until end
          def base(pos: Int) = pos * width + h / (heads / kvHeads) * d
          val qAt = (row0 * heads + h) * d
          val scores = visible.map(p => (0 until d).map(j => kRef(base(p) + j).toDouble * q(qAt + j)).sum * scoreScale)
          val peak = scores.max
          val weights = scores.map(s => math.exp(s - peak))
          val total = weights.sum
          val expected = Array.tabulate(d)(j => (visible.indices.map(i => weights(i) * vRef(base(visible(i)) + j)).sum / total).toFloat)
          val error = Fixtures.relativeError(got.slice(h * d, (h + 1) * d), expected)
          assert(error < 2e-5, clues(end, h, error))
    }
  }

  test("direct and gathered Q8 attention retain a finite maximum FP16 value") {
    assume(Fixtures.hasCuda, "needs CUDA")
    for way <- Seq("rows", "products"); d <- Seq(32, 64, 80, 96, 128, 256) do
      Using.resource(CudaBackend(kvCacheType = KvCacheType.Q8, attentionBy = Some(way))) { b =>
        val zero = upload(b)(Array.fill(d)(0f))
        val cache = b.kvCache(8, Seq(d))
        val span = Span(0, 1, 0)
        val out = b.alloc(d)
        for value <- Seq(65504f, -65504f) do
          val v = Array.fill(d)(0f)
          v(17) = value // Stored scale 516 times code ±127 would round to FP16 infinity.
          b.kvStore(cache, 0, span, zero, upload(b)(v))
          b.attention(zero, cache, 0, span, 1, 1, d, 1f, 8, out)
          val got = new Array[Float](d)
          b.read(out, 0, got)
          // Heads read directly by `kv_q8_heads.cu` take scale times code in float, as the CPU does: 65,532.
          val delta = Q8Scale.scale(v.take(32))
          val wanted = if way == "rows" && Kernels.Q8KeyHeadWidths(d) then v.map(x => code(x, delta) * delta) else v
          assertEquals(got.toSeq, wanted.toSeq, clues(way, d, value))
      }
  }

  test("Q8 direct and paged attention stay finite when uncapped scores overflow to positive or negative infinity") {
    assume(Fixtures.hasCuda, "needs CUDA")
    // Both kv_q8_online.cuh (d=32) and kv_q8_heads.cu (d=64, d=128), single-slice and multi-slice,
    // plain and paged (exercising merge_paged_kv_q8 as well as attention_merge).
    Using.resource(CudaBackend(kvCacheType = KvCacheType.Q8, attentionBy = Some("rows"), pagedAttentionBy = Some("direct"))) { b =>
      for (d, count) <- Seq((32, 2), (32, 200), (64, 2), (64, 300), (80, 200), (96, 200), (128, 2), (128, 300)); paged <- Seq(false, true) do
        val (heads, kvHeads) = (4, 2)
        val width = kvHeads * d
        val layout = KvLayout.dense(count + 8, Seq(width))
        val cache = if paged then b.pagedKvCache(layout) else b.kvCache(layout)
        if paged then b.prepareKvAppend(cache, 0, count)
        // Stored key component 0 is 65,532 (scale 516 * code 127); multiplied by ±1e35f it overflows to ±Inf.
        val k = Array.tabulate(count * width)(i => if i % d == 0 then 65504f else 0f)
        val v = Array.tabulate(count * width)(i => ((i / width) % 5 + 1).toFloat)
        b.kvStore(cache, 0, Span(0, count, 0), upload(b)(k), upload(b)(v))
        val expected = (0 until count).map(p => (p % 5 + 1).toDouble).sum / count
        val out = b.alloc(heads * d)
        for qSign <- Seq(1e35f, -1e35f) do
          val q = upload(b)(Array.tabulate(heads * d)(i => if i % d == 0 then qSign else 0f))
          b.attention(q, cache, 0, Span(0, 1, count - 1), heads, kvHeads, d, 1f, count, out)
          val got = new Array[Float](heads * d)
          b.read(out, 0, got)
          assert(got.forall(x => x.isFinite && math.abs(x - expected) < 1e-3),
            clues(d, count, paged, qSign, expected, got.take(4).toSeq))
      // Chunk carry-over when an earlier chunk scores -Inf and a later chunk scores 0 (and vice versa).
      for (firstKey, secondKey, want) <- Seq((65504f, 0f, 2f), (0f, 65504f, 1f)) do
        val (d, heads, kvHeads, count) = (128, 4, 2, 200)
        val width = kvHeads * d
        val cache = b.kvCache(KvLayout.dense(count, Seq(width)))
        val k = Array.tabulate(count * width) { i =>
          if i % d != 0 then 0f else if i / width < 100 then firstKey else secondKey
        }
        val v = Array.tabulate(count * width)(i => if i / width < 100 then 1f else 2f)
        b.kvStore(cache, 0, Span(0, count, 0), upload(b)(k), upload(b)(v))
        val q = upload(b)(Array.tabulate(heads * d)(i => if i % d == 0 then -1e35f else 0f))
        val out = b.alloc(heads * d)
        b.attention(q, cache, 0, Span(0, 1, count - 1), heads, kvHeads, d, 1f, count, out)
        val got = new Array[Float](heads * d)
        b.read(out, 0, got)
        assert(got.forall(x => x.isFinite && math.abs(x - want) < 1e-3), clues(firstKey, secondKey, want, got.take(4).toSeq))
    }
  }

  test("position-sliced Q8 kernels handle heads of 80 and 96 including odd key-head half-block offsets") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, Kept.byDefault, memory)
      try
        for (d, heads, kvHeads) <- Seq((80, 6, 3), (96, 6, 3)) do
          val (count, width) = (73, kvHeads * d)
          val rowBytes = Math.ceilDiv(width, 32) * 34
          val k = Fixtures.randomVector(count * width, 307 + d)
          val v = Fixtures.randomVector(count * width, 311 + d)
          val q = Fixtures.randomVector(heads * d, 313 + d)
          def put(data: Array[Float]): DevPtr =
            val p = memory.alloc(data.length * 4L)
            driver.upload(p, data, data.length)
            p
          val (kRaw, vRaw) = (memory.alloc(count.toLong * rowBytes), memory.alloc(count.toLong * rowBytes))
          kernels.storeQ8(put(k), kRaw, width, count)
          kernels.storeQ8(put(v), vRaw, width, count)
          val qPtr = put(q)
          val out = memory.alloc(heads.toLong * d * 4L)
          val slices = 2
          val partial = memory.alloc(slices.toLong * heads * (d + 2) * 4L)
          val scale = (1.0 / math.sqrt(d)).toFloat
          kernels.q8Attention(d).launch(heads, slices, 4 * Kernels.Warp)(
            qPtr, kRaw, vRaw, out, partial, heads, kvHeads, 0, count, count, scale, DevPtr.Null)
          val stripes = Q8Geometry.q8MergeStripes(d)
          kernels.attentionMerge.launch(heads, 1, d * stripes)(partial, out, heads, heads, d, slices, stripes, DevPtr.Null)
          val got = new Array[Float](heads * d)
          driver.download(out, got)
          def decode(data: Array[Float]): Array[Float] = data.grouped(width).flatMap(_.grouped(32).flatMap { block =>
            val delta = Q8Scale.scale(block)
            block.map(x => float16ToFloat(floatToFloat16(Math.clamp(code(x, delta) * delta, -65504f, 65504f))))
          }).toArray
          val (kRef, vRef) = (decode(k), decode(v))
          for h <- 0 until heads do
            val kvh = h / (heads / kvHeads)
            val scores = (0 until count).map(p => (0 until d).map(j => kRef(p * width + kvh * d + j).toDouble * q(h * d + j)).sum * scale)
            val peak = scores.max
            val weights = scores.map(s => math.exp(s - peak))
            val total = weights.sum
            val expected = Array.tabulate(d)(j => (0 until count).map(p => weights(p) * vRef(p * width + kvh * d + j)).sum / total).map(_.toFloat)
            val error = Fixtures.relativeError(got.slice(h * d, (h + 1) * d), expected)
            assert(error < 1e-4, clues(d, h, error))
      finally
        kernels.unload()
        memory.release()
    }
  }

/** The FP16 scale of one 32-value Q8 block, as the kernels store it. */
private[cuda] object Q8Scale:
  def scale(block: Array[Float]): Float =
    val peak = block.map(math.abs).max
    if peak == 0 then 0f
    else float16ToFloat(floatToFloat16((peak / 127f).max(float16ToFloat(1.toShort)).min(65504f)))
