package scallama.backend

import scallama.Fixtures

/** Soft-capped attention scores (Gemma 2): a scaled score `s` counts as `cap · tanh(s / cap)`
  * in the softmax. The CPU backend is held against the formula written out here, with scores
  * large enough that the cap changes the weights.
  */
class SoftCapAttentionSuite extends munit.FunSuite:
  import SoftCapAttentionSuite.*

  test("the CPU backend bends every scaled score to the cap before the softmax"):
    val shape = Shape(heads = 4, kvHeads = 2, headDim = 8, positions = 23, rows = 5)
    for window <- Seq(Int.MaxValue, 7) do
      val capped = attend(CpuBackend(), shape, window, Some(Cap))
      assert(Fixtures.relativeError(capped, expected(shape, window, Some(Cap))) < 1e-5, clues(window))

  test("the cap changes what attention gives where scores are of its size, and nothing without it"):
    val shape  = Shape(heads = 4, kvHeads = 2, headDim = 8, positions = 23, rows = 5)
    val plain  = attend(CpuBackend(), shape, Int.MaxValue, None)
    val capped = attend(CpuBackend(), shape, Int.MaxValue, Some(Cap))
    assert(Fixtures.relativeError(plain, expected(shape, Int.MaxValue, None)) < 1e-5)
    assert(Fixtures.relativeError(capped, plain) > 0.01, "the scores of this fixture are too small to show a cap")

private[scallama] object SoftCapAttentionSuite:
  /** Of the size of the fixture's scores, so that some bend a little and some nearly to the
    * cap: Gemma 2's 50 is so against scores of some tens.
    */
  val Cap = 3f

  /** `rows` queries at the end of a sequence of `positions`, each seeing up to itself. */
  final case class Shape(heads: Int, kvHeads: Int, headDim: Int, positions: Int, rows: Int):
    val width: Int = kvHeads * headDim
    val start: Int = positions - rows
    /** Queries and keys are three times a standard normal: the scaled scores then spread about as far as the cap. */
    val scale: Float = (1 / (3 * Math.sqrt(headDim))).toFloat
    def queries: Array[Float] = Fixtures.randomVector(rows * heads * headDim, 31).map(_ * 3)
    def keys: Array[Float]    = Fixtures.randomVector(positions * width, 37).map(_ * 3)
    def values: Array[Float]  = Fixtures.randomVector(positions * width, 41)

  /** What `backend` attends to: the queries of the last rows over a cache of all positions,
    * in one piece or (`paged`) in pages that the attention reads through their table.
    */
  def attend(backend: Backend, shape: Shape, window: Int, cap: Option[Float], paged: Boolean = false): Array[Float] =
    import shape.*
    def upload(data: Array[Float]): backend.Buf =
      val buf = backend.alloc(data.length)
      backend.write(buf, data, data.length)
      buf
    val layout = KvLayout.dense(positions, Seq(width))
    val cache  = if paged then backend.pagedKvCache(layout) else backend.kvCache(layout)
    backend.prepareKvAppend(cache, 0, positions)
    val (k, v) = (upload(keys), upload(shape.values))
    backend.kvStore(cache, 0, Span(0, positions, 0), k, v)
    val q   = upload(queries)
    val out = upload(Array.fill(rows * heads * headDim)(Float.NaN))
    backend.attention(q, cache, 0, Span(0, rows, start), heads, kvHeads, headDim, scale, window, out, cap = cap)
    val result = new Array[Float](rows * heads * headDim)
    backend.read(out, 0, result)
    result

  /** The same by the formula, in double. */
  def expected(shape: Shape, window: Int, cap: Option[Float]): Array[Float] =
    import shape.*
    val (q, k, v) = (queries, keys, shape.values)
    val out = new Array[Float](rows * heads * headDim)
    for row <- 0 until rows; head <- 0 until heads do
      val at     = (row * heads + head) * headDim
      val column = head / (heads / kvHeads) * headDim
      val last   = start + row
      val seen   = Math.max(0, last + 1 - window.toLong).toInt to last
      val scores = seen.map { position =>
        val scaled = scale * (0 until headDim).map(d => q(at + d).toDouble * k(position * width + column + d)).sum
        cap.fold(scaled)(bound => bound * Math.tanh(scaled / bound))
      }
      val weights = scores.map(score => Math.exp(score - scores.max))
      for d <- 0 until headDim do
        out(at + d) = (seen.zip(weights).map((position, weight) => weight * v(position * width + column + d)).sum / weights.sum).toFloat
    out
