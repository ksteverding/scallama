package scallama.cuda

import scallama.{CardSuite, Fixtures}
import scallama.Fixtures.upload
import scallama.backend.{Backend, CpuBackend, Span}
import scala.util.Using

class ProductScoresSuite extends CardSuite:
  test("each head's last score fits both planes, including a partial chunk and a shifted view") {
    for
      capacity <- Seq(8193, 85215, 131072, 1 << 20, Int.MaxValue)
      heads <- Seq(1, 15, 32, 64, 96)
      n <- Seq(1, 17, 2048)
      end <- Seq(n, 4097, capacity)
    do
      val shape = Attention.productScores(heads, capacity, Span(0, n, end - n), Int.MaxValue, 0)
      val fullRow = heads * 4L * capacity
      val old = Math.clamp(Attention.ScoreBudgetBytes / fullRow, 1, n)
      assert(shape.rows >= old && shape.rows <= n && shape.stride >= end && shape.stride <= capacity)
      assert(shape.bytes <= old * fullRow)
      assert(shape.rows.toLong * shape.stride * heads * 4 <= shape.bytes)
      if n == 1 then assertEquals(shape.stride, capacity)

    val shifted = Span(3, 35, 119965, causal = false, textEnd = Some(121000))
    // The centered window looks ahead 100 keys. The first key of the view is at 119865.
    val centered = Attention.productScores(32, 131072, shifted, 200, 119865)
    assertEquals(centered.stride, 256)
    val whole = Attention.productScores(32, 131072, shifted, Int.MaxValue, 0)
    assertEquals(whole.stride, 131072)
    assertEquals(whole.rows, 16)
  }

  private val heads = 32
  private val dim = 128
  private val width = 2 * dim
  private val capacity = 131072
  private val causal = Span(3, 35, 127)
  private val spans = Seq(causal -> Int.MaxValue, causal -> 19,
    causal.copy(causal = false) -> Int.MaxValue, causal.copy(causal = false, textEnd = Some(271)) -> 32)

  private def outputs(b: Backend, positions: Int, span: Span, window: Int, chunk: Int): Array[Float] =
    val cache = b.kvCache(positions, Seq(width))
    val stored = 271
    b.kvStore(cache, 0, Span(0, stored, 0), upload(b, Fixtures.randomVector(stored * width, 41)),
      upload(b, Fixtures.randomVector(stored * width, 42)))
    val count = (span.row0 + span.n) * heads * dim
    val q = upload(b, Fixtures.randomVector(count, 43, 0.25f))
    val out = upload(b, new Array[Float](count))
    for first <- 0 until span.n by chunk do
      val part = span.copy(row0 = span.row0 + first, pos0 = span.pos0 + first, n = chunk.min(span.n - first),
        textEnd = if span.causal then None else span.textEnd.orElse(Some(span.pos0 + span.n)))
      b.attention(q, cache, 0, part, heads, 2, dim, (1 / math.sqrt(dim)).toFloat, window, out)
    val result = new Array[Float](count)
    b.read(out, 0, result)
    b.releaseKv(cache)
    result

  test("packing queries into a single product preserves each processor row and its mask") {
    Using.resource(CpuBackend()) { cpu =>
      for (span, window) <- spans do
        val shape = Attention.productScores(heads, capacity, span, window, 0)
        assertEquals(shape.rows, span.n)
        val old = outputs(cpu, 271, span, window, 16)
        val packed = outputs(cpu, 271, span, window, shape.rows)
        assert(java.util.Arrays.equals(old, packed), clues(span, window))
    }
  }

  test("cuBLAS on a long reservation agrees with processor attention at the visible positions") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CudaBackend(attentionBy = Some("products")), CpuBackend()) { (gpu, cpu) =>
      assume(gpu.setup.blas.isDefined, "needs cuBLAS")
      for (span, window) <- spans do
        val expected = outputs(cpu, 271, span, window, span.n)
        val actual = outputs(gpu, capacity, span, window, span.n)
        val error = Fixtures.relativeError(actual, expected)
        assert(error < 2e-3, clues(span, window, error))
    }
  }
