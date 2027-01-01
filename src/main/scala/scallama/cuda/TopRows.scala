package scallama.cuda

import scallama.Sizes
import scallama.Top

/** Greedy decoding reads a single (index, score) pair for each row. For larger k, at least k
  * scores reach the k-th largest chunk maximum, so only the scores at or above it need to
  * be ranked. A row is read whole if it has too many or too few candidates for the fixed
  * buffer, or if its chunks cannot be ranked.
  */
private final class TopRows(driver: Driver, memory: DeviceMemory, kernels: Kernels):
  import TopRows.*

  // One block of scratch, cut into three regions that do not overlap, so a kernel never reads
  // what another is writing. The regions are the largest value of every chunk of a row, what
  // a value has to reach to be among a row's largest, and the values that reach it with where
  // they are. They grow together. A failed grow leaves the old block whole and holds no
  // memory that a smaller retry needs (for example, a verification of drafts retried as a
  // plain pass).
  private val scratch = kernels.operand(DenseWorkspace.Operand.Top)

  def claim(width: Int, k: Int): Unit =
    if width > 0 && k > 0 && shortlist(k, Kernels.blocks(width, chunkSize(width, k))) then scratch.claim()

  private def recover(row: DevPtr, width: Int, k: Int): Top =
    val values = new Array[Float](width)
    driver.download(row, values)
    if values.exists(_.isNaN) then
      val places = values.indices.iterator.filterNot(i => values(i).isNaN).toArray
      val ranked = Top.ordered(places, places.map(values(_)), k)
      if places.length < k then Top.incomplete(ranked) else ranked
    else Top.of(values, k)

  /** The `k` largest values of each of the `n` rows of `width` values at `x`.
    *
    * @param whole the same for that many rows from an address on, by reading them whole
    */
  def apply(x: DevPtr, n: Int, width: Int, k: Int)(whole: (DevPtr, Int) => IndexedSeq[Top]): IndexedSeq[Top] =
    if n <= 0 then IndexedSeq.empty
    else if k <= 0 || width <= 0 then IndexedSeq.fill(n)(Top(Array.emptyIntArray, Array.emptyFloatArray))
    else if n > Kernels.MaxGridY then
      (0 until n by Kernels.MaxGridY).flatMap { first =>
        val count = Math.min(Kernels.MaxGridY, n - first)
        apply(x.floats(first.toLong * width), count, width, k)(whole)
      }
    else
      val chunk = chunkSize(width, k)
      val chunks = Kernels.blocks(width, chunk)
      if !shortlist(k, chunks) then whole(x, n)
      else
        val maxima = scratch(workspace(width, n), retirePrevious = true)
        val threshold = maxima.floats(n.toLong * chunks)
        val found = threshold.floats(n)
        kernels.topMaxima.launch(chunks, n, TopChunk)(x, maxima, width, chunks, chunk)
        if k == 1 then
          kernels.topWinner.launch(1, n, TopChunk)(x, maxima, found, width, chunks, chunk)
          val pairs = new Array[Int](Sizes.elements(2, n))
          driver.download(found, pairs)
          (0 until n).map { row =>
            val index = pairs(2 * row)
            if index == width then recover(x.floats(row.toLong * width), width, 1)
            else Top(Array(index), Array(java.lang.Float.intBitsToFloat(pairs(2 * row + 1))))
          }
        else
          val stride = 2 + 2 * TopRoom
          val rankBlocks = Kernels.blocks(chunks, TopRanking)
          kernels.topThreshold.launch(rankBlocks, n, TopRanking)(maxima, threshold, found, chunks, k, stride)
          kernels.topGather.launch(chunks, n, TopChunk)(x, maxima, threshold, found, width, chunks, chunk, TopRoom, stride)
          val words = new Array[Int](Sizes.elements(n, stride))
          driver.download(found, words)
          (0 until n).map { row =>
            val count = words(row * stride)
            if count < k || count > TopRoom then recover(x.floats(row.toLong * width), width, k)
            else
              val places = Array.tabulate(count)(i => words(row * stride + 2 + 2 * i))
              val values = Array.tabulate(count)(i => java.lang.Float.intBitsToFloat(words(row * stride + 3 + 2 * i)))
              Top.ordered(places, values, k)
          }

private object TopRows:
  private def shortlist(k: Int, chunks: Int): Boolean = k <= TopMost && chunks <= TopChunks && chunks >= k

  /** The threads per chunk block (`TOP_CHUNK` in kernels.cu), the most chunks a row may have
    * for them to be ranked (`TOP_CHUNKS`), the threads of a block that ranks them, how many
    * found values a row has room for, and the most that are looked for in this way. Large
    * vocabularies (including 262,145+ tokens) widen the chunk to a multiple of `TOP_CHUNK`,
    * so the chunk count stays at or below `TOP_CHUNKS` and `top_maxima` reads vectorized
    * float4s.
    */
  private def chunkSize(width: Int, k: Int): Int =
    val minMult = Math.ceilDiv(width.toLong, TopChunk.toLong * TopChunks).max(1L)
    val mult    = Math.max(minMult, if width.toLong >= 4L * TopChunk * k then 4L else 1L)
    Math.toIntExact(mult * TopChunk)

  def workspace(width: Int, rows: Int): Long =
    if width <= 0 || rows <= 0 then 0L
    else
      val chunks = Kernels.blocks(width, TopChunk).min(TopChunks)
      rows.toLong * (chunks + 3 + 2 * TopRoom) * 4

  private[cuda] val TopChunk   = 256
  private[cuda] val TopChunks  = 1024
  private val TopRanking = 64
  private val TopRoom    = 255
  private val TopMost    = 64
