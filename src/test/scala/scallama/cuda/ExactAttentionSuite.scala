package scallama.cuda

import scallama.Fixtures
import scallama.backend.{Backend, CpuBackend, KvLayout, RopePairing, Span}
import scala.util.Using

class ExactAttentionSuite extends munit.FunSuite:
  // The first test compiles its kernels in a fresh checkout, which took 49 s on a rented host.
  override val munitTimeout = scala.concurrent.duration.Duration(5, "min")

  private val (heads, kvHeads, d) = (6, 2, 40)
  private val width = kvHeads * d
  private val outputWidth = heads * d
  private val scale = 0.13f

  private def upload(b: Backend)(data: Array[Float]): b.Buf =
    val buf = b.alloc(data.length)
    b.write(buf, data, data.length)
    buf

  /** End the writes at 293. A window of 17 with room for 19 queries wraps during the
    * span, and its earliest visible key is precisely the oldest key left in the ring.
    */
  private def outputs(b: Backend, window: Int, causal: Boolean, compact: Boolean, split: Boolean): Array[Float] =
    val (start, rows) = (274, 19)
    val end = start + rows
    val layout = if compact then KvLayout.windowed(397, Vector(3, width), Vector(1, window))(_ => rows)
      else KvLayout.dense(401, Seq(3, width))
    val cache = b.kvCache(layout)
    def history(seed: Int): b.Buf =
      val data = Fixtures.randomVector(end * width, seed)
      // Reading masked values would poison a dense product even if their weight is zero.
      java.util.Arrays.fill(data, 0, (start + 1 - window).max(0) * width, Float.NaN)
      upload(b)(data)
    val k = history(16)
    val v = history(23)
    for pos <- 0 until end by rows do b.kvStore(cache, 1, Span(pos, rows.min(end - pos), pos), k, v)
    val lead = if split then 3 else 1
    val query = Fixtures.randomVector(rows * outputWidth, 113)
    val q = upload(b)(Array.fill(lead * outputWidth)(0f) ++ query)
    val out = upload(b)(Array.fill((lead + rows) * outputWidth)(Float.NaN))
    def attend(first: Int, n: Int): Unit =
      b.attention(q, cache, 1, Span(lead + first, n, start + first, causal), heads, kvHeads, d, scale, window, out)
    if !split then attend(0, rows)
    else if causal then
      for first <- 0 until rows by 3 do attend(first, 3.min(rows - first))
    else
      // Each query must still see the same future. Re-evaluate overlapping suffixes ending
      // at the original right edge; this exercises every row offset down to a single query.
      for first <- 0 until rows do attend(first, rows - first)
    val result = new Array[Float](query.length)
    b.read(out, lead * outputWidth, result)
    result

  private def checkMasks(b: Backend): Unit =
    for window <- Seq(Int.MaxValue, 17, 1); causal <- Seq(true, false) do
      val expected = outputs(CpuBackend(), window, causal, compact = false, split = false)
      val dense = outputs(b, window, causal, compact = false, split = false)
      assert(Fixtures.relativeError(dense, expected) < 2e-5, clues(window, causal))
      for (compact, split) <- Seq((false, true), (true, false), (true, true)) do
        val actual = outputs(b, window, causal, compact, split)
        assert(java.util.Arrays.equals(actual, dense), clues(window, causal, compact, split))

  test("CPU reference windows and bidirectional suffixes agree across cache layouts") {
    checkMasks(CpuBackend())
  }

  test("CPU mask boundaries give the expected equal-score means across a page seam") {
    Using.resource(CpuBackend()) { cpu =>
      // Positions 61 through 67 straddle the seam between keys 63 and 64.
      val values = new Array[Float](61) ++ Array(1f, 4f, 9f, 16f, 25f, 36f, 49f)
      val cache = cpu.pagedKvCache(KvLayout.dense(values.length, Seq(1)))
      cpu.prepareKvAppend(cache, 0, values.length)
      cpu.kvStore(cache, 0, Span(0, values.length, 0), new Array[Float](values.length), values)
      def means(span: Span, window: Int): List[Float] =
        val out = new Array[Float](span.n)
        cpu.attention(new Array[Float](span.n), cache, 0, span, 1, 1, 1, 1f, window, out)
        out.toList

      val causal = Span(0, 3, 63)
      val suffix = causal.copy(causal = false)
      assertEquals(means(causal, 3), List(14f / 3, 29f / 3, 50f / 3))
      assertEquals(means(suffix, 3), List(11f, 13.5f, 50f / 3))
      assertEquals(means(suffix.copy(textEnd = Some(67)), 4), List(11f, 18f, 21.5f))
    }
  }

  test("exact CUDA query results are bit-identical across spans, cache strides and wrapped windows") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(exact = true, attentionBy = Some("products"))) { b =>
      assert(b.describe.contains("attention: float32 scores with overflow recovery and a float64 weighted sum per query head"))
      checkMasks(b)
    }
  }

  /** Run the same sequences as a mixed pass or one at a time. The latter takes each causal
    * row separately. Query/key preparation and storage go through the model's attend API.
    */
  private def mixed(b: Backend, together: Boolean, window: Int): Array[Float] =
    val counts = Vector(14, 4, 1)
    val starts = Vector(31, 47, 53)
    val layout = KvLayout.windowed(96, Vector(width), Vector(window))(_ => counts.max)
    val caches = starts.zipWithIndex.map { (start, i) =>
      val c = b.kvCache(layout)
      val k = upload(b)(Fixtures.randomVector(start * width, 33 + i))
      val v = upload(b)(Fixtures.randomVector(start * width, 91 + i))
      for first <- 0 until start by counts.max do b.kvStore(c, 0, Span(first, counts.max.min(start - first), first), k, v)
      c
    }
    val rows = counts.sum
    val q = upload(b)(Fixtures.randomVector(rows * outputWidth, 27))
    val k = upload(b)(Fixtures.randomVector(rows * width, 29))
    val v = upload(b)(Fixtures.randomVector(rows * width, 31))
    val out = upload(b)(Array.fill(rows * outputWidth)(Float.NaN))
    val freq = Array.tabulate(d / 2)(i => math.pow(10000, -2.0 * i / d))
    def attend(sequences: Seq[b.Sequence]): Unit =
      b.attend(q, k, v, out, 0, sequences, heads, kvHeads, d, freq, RopePairing.SplitHalf,
        None, None, None, 1e-6f, scale, window)
    val groups = counts.indices.map(i => b.Sequence(caches(i), Span(counts.take(i).sum, counts(i), starts(i), causal = i != 1), None))
    if together then attend(groups)
    else groups.reverse.foreach { s =>
      if s.span.causal then
        for j <- 0 until s.span.n do attend(Seq(s.copy(span = Span(s.span.row0 + j, 1, s.span.pos0 + j))))
      else attend(Seq(s))
    }
    val result = new Array[Float](rows * outputWidth)
    b.read(out, 0, result)
    result

  test("exact CUDA attention of mixed sequences matches isolated rows and the CPU reference") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(exact = true, attentionBy = Some("rows"))) { b =>
      for window <- Seq(Int.MaxValue, 11) do
        val isolated = mixed(b, together = false, window)
        val batched = mixed(b, together = true, window)
        assert(java.util.Arrays.equals(batched, isolated), clues(window))
        assert(Fixtures.relativeError(batched, mixed(CpuBackend(), true, window)) < 2e-5, clues(window))
    }
  }

  test("an oversized bidirectional span is rejected before compact cache preparation") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(exact = true)) { b =>
      val window = 9
      val layout = KvLayout.windowed(64, Vector(width), Vector(window))(_ => 3)
      val capacity = layout.layers.head.capacity
      val cache = b.kvCache(layout)
      val history = Fixtures.randomVector(capacity * width, 17)
      val stored = upload(b)(history)
      b.kvStore(cache, 0, Span(0, capacity, 0), stored, stored)
      val n = 4
      val q = upload(b)(Fixtures.randomVector(n * outputWidth, 19))
      val kv = upload(b)(Fixtures.randomVector(n * width, 23))
      val out = b.alloc(n * outputWidth)
      val failure = intercept[IllegalArgumentException] {
        b.attend(q, kv, kv, out, 0, Seq(b.Sequence(cache, Span(0, n, capacity, causal = false), None)),
          heads, kvHeads, d, Array.fill(d / 2)(0.0), RopePairing.SplitHalf, None, None, None, 1e-6f, scale, window)
      }
      assert(failure.getMessage.contains("needs 12 cached rows"))
      for ptr <- Seq(cache.k, cache.v) do
        val observed = new Array[Float](history.length)
        b.read(CudaBackend.DevBuf(ptr), 0, observed)
        assert(java.util.Arrays.equals(observed, history))
    }
  }

  test("exact CUDA keeps finite dot products distinct after FP32 overflow and cancellation") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val big = Float.MaxValue
    val queries = Array(big, 0f, 0f, -big, 0f, 0f, big, 0f, 0f, big, 1f, big)
    val sinks = Array(Float.NegativeInfinity, Float.NegativeInfinity, Float.PositiveInfinity, 0f)
    val keys = Array(2f, 1f, -2f, 3f, -1f, -3f)
    val values = Array(4f, 0f, 0f, 8f, 0f, 0f)
    def run(b: Backend, cap: Option[Float]): Array[Float] =
      val cache = b.kvCache(2, Seq(3))
      b.kvStore(cache, 0, Span(0, 2, 0), upload(b)(keys), upload(b)(values))
      val scores = b.weight(Fixtures.f32Tensor("sinks", 1, 4, sinks))
      val out = b.alloc(queries.length)
      b.attention(upload(b)(queries), cache, 0, Span(0, 1, 1), 4, 1, 3, 1f, Int.MaxValue, out, Some(scores), cap)
      val result = new Array[Float](queries.length)
      b.read(out, 0, result)
      result
    for cap <- Seq(None, Some(50f)) do
      val expected = Using.resource(CpuBackend())(run(_, cap))
      val actual = Using.resource(CudaBackend(exact = true, scoreCap = cap))(run(_, cap))
      if cap.isEmpty then assertEquals(expected.take(9).toList, List(8f, 0f, 0f, 4f, 0f, 0f, 0f, 0f, 0f))
      for i <- expected.indices do assertEqualsDouble(actual(i), expected(i), 1e-6, clues(cap, i))
  }

  test("exact CUDA retains representable weighted values from very small probabilities") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(exact = true)) { b =>
      val cache = b.kvCache(2, Seq(1))
      b.kvStore(cache, 0, Span(0, 2, 0), upload(b)(Array(0f, -104f)), upload(b)(Array(0f, Float.MaxValue)))
      val out = b.alloc(1)
      b.attention(upload(b)(Array(1f)), cache, 0, Span(0, 1, 1), 1, 1, 1, 1f, Int.MaxValue, out)
      val got = new Array[Float](1)
      b.read(out, 0, got)
      val expected = Math.exp(-104.0) * Float.MaxValue
      assertEqualsDouble(got(0), expected, expected * 1e-6)
    }
  }

  test("overflow recovery keeps the unit left after cancellation at two different exponents") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val high = Math.scalb(1f, 65)
    val middle = Math.scalb(1f, 38)
    val q = Array(high, middle, 1f, high, middle)
    val k = Array(high, 2 * middle, 1f, -high, -2 * middle)
    // The first dot is 2^130 + 2^77 + 1 - 2^130 - 2^77, the second is zero.
    Using.resource(CudaBackend(exact = true)) { b =>
      val cache = b.kvCache(2, Seq(5))
      for shift <- q.indices do
        def turn(xs: Array[Float]) = xs.drop(shift) ++ xs.take(shift)
        b.kvStore(cache, 0, Span(0, 2, 0), upload(b)(turn(k) ++ new Array[Float](5)),
          upload(b)(Array.fill(5)(1f) ++ new Array[Float](5)))
        val out = b.alloc(5)
        b.attention(upload(b)(turn(q)), cache, 0, Span(0, 1, 1), 1, 1, 5, 1f, Int.MaxValue, out)
        val got = new Array[Float](1)
        b.read(out, 0, got)
        assertEqualsDouble(got(0), 1.0 / (1 + Math.exp(-1)), 1e-6, clues(shift))
    }
  }
