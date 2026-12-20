package scallama

import scallama.backend.{CpuBackend, KvCacheType, KvLayout, Span}

class CpuQ8KvSuite extends munit.FunSuite:
  private val q8 = CpuBackend(KvCacheType.Q8)

  private def block(scaleBits: Int, codes: Int*): Array[Byte] =
    Array(scaleBits.toByte, (scaleBits >>> 8).toByte) ++ codes.map(_.toByte).padTo(32, 0.toByte)

  test("actual CPU K and V allocations match the padded, per-layer Q8 byte count") {
    val widths = Vector(0, 1, 31, 32, 33, 65)
    val layout = KvLayout.windowed(19, widths, Vector(2, 1, 3, 19, 5, 19))(_ => 3)
    val cache = q8.kvCache(layout)
    val p = cache.packed.get
    val expected = List(0, 3 * 34, 5 * 34, 19 * 34, 7 * 68, 19 * 102)
    assertEquals(p.k.map(_.length).toList, expected)
    assertEquals(p.v.map(_.length).toList, expected)
    assert(p.k.indices.forall(i => p.k(i) ne p.v(i)))
    assert(cache.k.isEmpty && cache.v.isEmpty)
    assertEquals(q8.kvCacheBytes(layout), p.k.foldLeft(0L)(_ + _.length) + p.v.foldLeft(0L)(_ + _.length))
    assertEquals(q8.kvCacheBytes(2, Seq(33)), 272L)
    assertEquals(q8.kvCacheBytes(100000000, Seq(65)), 20400000000L)
    intercept[ArithmeticException](q8.kvCache(100000000, Seq(65)))

    val cpu = classOf[CpuBackend].getConstructor().newInstance()
    val native = cpu.kvCache(layout)
    assert(native.packed.isEmpty)
    assertEquals(native.k.map(_.length).toList, layout.layers.map(l => l.width * l.capacity).toList)
    assertEquals(native.v.map(_.length).toList, native.k.map(_.length).toList)
    assertEquals(cpu.kvCacheBytes(layout), 8L * layout.elements)
    val f = 1.0000001f
    cpu.kvStore(native, 1, Span(0, 1, 1), Array(f), Array(-f))
    assertEquals(native.k(1)(1), f)
    assertEquals(native.v(1)(1), -f)
  }

  test("Q8 bytes use the rounded scale, nearest-even signed codes, zero blocks and cleared padding") {
    val width = 35
    val c = q8.kvCache(3, Seq(width))
    val packed = c.packed.get
    val k = Array.fill(3 * width)(0f)
    // 127.05 / 127 rounds to the half 1.0. Using the original scale would encode 63.52 as 63.
    val data = Seq(127.05f, -127.05f, 63.52f, -63.52f, 0.5f, -0.5f, 1.5f, -1.5f, 2.5f, -2.5f)
    data.copyToArray(k, width)
    Seq(31.75f, -15.875f, 0.375f).copyToArray(k, width + 32)
    val v = k.map(-_)
    java.util.Arrays.fill(packed.k(0), 99.toByte)
    java.util.Arrays.fill(packed.v(0), 99.toByte)
    q8.kvStore(c, 0, Span(1, 2, 1), k, v)
    val codes = Seq(127, -127, 64, -64, 0, 0, 2, -2, 2, -2)
    def expected(sign: Int) = Array.fill(68)(99.toByte) ++ block(0x3c00, codes.map(_ * sign)*) ++
      block(0x3400, 127 * sign, -64 * sign, 2 * sign) ++ Array.fill(68)(0.toByte)
    assertEquals(packed.k(0).toList, expected(1).toList)
    assertEquals(packed.v(0).toList, expected(-1).toList)
  }

  test("nonfinite values, scale underflow and overflow have deterministic finite Q8 blocks") {
    val x = new Array[Float](129)
    Seq(Float.PositiveInfinity, Float.NegativeInfinity, Float.NaN, 65504f, -65504f).copyToArray(x)
    val tiny = Math.scalb(1f, -24)
    Seq(tiny, 2f * tiny, -2f * tiny, tiny / 2, 1.5f * tiny).copyToArray(x, 32)
    Seq(Float.NaN, -0f).copyToArray(x, 64)
    Seq(Float.MaxValue, -Float.MaxValue).copyToArray(x, 96)
    x(128) = Float.MinPositiveValue
    val c = q8.kvCache(1, Seq(x.length))
    q8.kvStore(c, 0, Span(0, 1, 0), x, x)
    val expected = block(0x7bff, 127, -127, 0, 1, -1) ++ block(1, 1, 2, -2, 0, 2) ++
      block(0) ++ block(0x7bff, 127, -127) ++ block(1, 0)
    assertEquals(c.packed.get.k(0).toList, expected.toList)
    val out = new Array[Float](x.length)
    q8.attention(new Array[Float](x.length), c, 0, Span(0, 1, 0), 1, 1, x.length, 1f, 1, out)
    assertEquals(out.take(5).toList, List(65504f * 127, -65504f * 127, 0f, 65504f, -65504f))
    assertEquals(out.slice(32, 37).toList, List(tiny, 2 * tiny, -2 * tiny, 0f, 2 * tiny))
    assert(out.forall(_.isFinite))
  }

  test("Q8 grouped attention agrees with known dequantized rows across ring seams and head boundaries") {
    val native = CpuBackend()
    val heads = 4
    val kvHeads = 2
    val positions = 29
    val steps = List(3, 4, 3, 1, 4, 4, 3, 4, 3)
    for headDim <- Seq(17, 33); window <- Seq(1, 5, Int.MaxValue) do
      val width = kvHeads * headDim
      val layout = KvLayout.windowed(positions, Vector(0, width), Vector(Int.MaxValue, window))(_ => steps.max)
      val packed = q8.kvCache(layout)
      val dense = native.kvCache(positions, Seq(0, width))
      for ((n, pos), step) <- steps.zip(steps.scanLeft(0)(_ + _)).zipWithIndex do
        val span = Span(2, n, pos, causal = step % 2 == 0)
        val rows = span.row0 + n + 1
        // A multiple of a power of two sets each block's scale. The other values
        // are all 3/8 of one step above their known signed integer code.
        def plane(seed: Int, decoded: Boolean) = Array.tabulate(rows * width) { i =>
          val col = i % width
          val row = pos + i / width
          val gain = Math.scalb(1f, (row + col / 32 + seed) % 4 - 4)
          val code = if col % 32 == 0 then 127 else (i * 31 + row * 13 + seed) % 137 - 68
          gain * (code + (if decoded || col % 32 == 0 then 0f else 0.375f))
        }
        q8.kvStore(packed, 1, span, plane(7, false), plane(13, false))
        native.kvStore(dense, 1, span, plane(7, true), plane(13, true))
        val q = Array.tabulate(rows * heads * headDim)(i => ((i * 7 + pos) % 23 - 11) / 19f)
        val actual = Array.fill(q.length)(101f)
        val expected = actual.clone()
        q8.attention(q, packed, 1, span, heads, kvHeads, headDim, 0.017f, window, actual)
        native.attention(q, dense, 1, span, heads, kvHeads, headDim, 0.017f, window, expected)
        assertEquals(actual.toSeq, expected.toSeq, clues(headDim, window, span))
  }
