package scallama.cuda

private[cuda] object Q8Geometry:
  val Q8HeadDims: Set[Int] = Set(32, 64, 80, 96, 128, 256, 512)

  /** The head widths that `kv_q8_heads.cu` reads (its `Q8_WIDTH`), and the number of
    * positions it takes at a time for each width (its `C`). That is 64 for the triple-block
    * 80 and 96 heads, and `8192 / headDim` for the power-of-two widths.
    */
  val Q8KeyHeadWidths: Set[Int] = Set(64, 80, 96, 128, 256, 512)
  def q8KeyHeadChunk(headDim: Int): Int = if headDim == 80 || headDim == 96 then 64 else 8192 / headDim

  /** The fewest positions in a slice, for the kernel that gives each query head blocks of its
    * own (`Q8_POSITION_CHUNK` of `kv_q8_paged.cu`).
    */
  val Q8PositionChunk = 64

  /** Threads per block (`THREADS` in `kv_q8_heads.cu`, four warps in `kv_q8_online.cuh`). */
  inline val ReadThreads = 128

  /** The key-head reader aims for one wave of resident blocks. */
  def mostKeySlices(sms: Int, blocks: Int, resident: Int): Int = Math.max(1, resident * sms / blocks)

  /** The position reader aims for four blocks per multiprocessor and at least two slices (chosen, not measured). */
  def mostPositionSlices(sms: Int, heads: Int): Int = Math.max(2, Math.ceilDiv(4 * sms, heads))

  /** The head widths whose 8-bit cache is read about as fast as float16 or faster. The engine
    * chooses the 8-bit cache by itself only for a model whose heads are all of these: 64, 128
    * and 256 (`docs/performance.md`, "The new 8-bit decode attention at work" and "The 8-bit
    * decode attention for heads of 64 and 256"). The same kernel reads heads of 512, 2.3 to
    * 3.6 times faster than the kernel before it. But where eight or sixteen query heads share
    * a key head of 512 (Gemma 4), the arithmetic limits the 8-bit kernel, and float16's kernel
    * on the tensor cores is 2.1 to 2.6 times faster. There the engine keeps float16.
    */
  val Q8FastHeads: Set[Int] = Set(64, 128, 256)

  /** How many slices the 8-bit decode attention cuts `count` positions into, where the device
    * takes at most `most` and the kernel takes `chunk` positions at a time (`q8_slices` of
    * `kv_q8_pages.cuh`). It returns `most` where there are at least `most` chunks. On the way
    * there it returns the largest power of two that does not exceed the number of chunks. A context
    * that grows token by token then changes the shape of its launch a few times and not at
    * every chunk, and the same holds for float16 (`Attention.fusedSlices`). A launch that keeps
    * its shape is one the device can be given before the host reaches it (`Foresight`). At each
    * change the host walks through one pass twice, and three more passes are not given ahead.
    */
  def q8Slices(count: Int, chunk: Int, most: Int): Int =
    val chunks = Math.ceilDiv(count, chunk)
    if chunks >= most then most else Integer.highestOneBit(chunks)

  /** The most query heads that a block of `kv_q8_heads.cu` takes. With eight, a thread has
    * 224 registers (sm_86, heads of 128) and none spilled. With sixteen it has 255.
    */
  private val Q8MostBlockHeads = 8

  /** How many of a key head's `group` query heads one block of `kv_q8_heads.cu` takes: the
    * largest number up to `Q8MostBlockHeads` that divides the group.
    */
  def q8BlockHeads(group: Int): Int = (1 to group.min(Q8MostBlockHeads)).filter(group % _ == 0).max

  /** Fixed stripe count for Q8 slice merges, independent of other rows in a paged batch. */
  def q8MergeStripes(headDim: Int): Int = if headDim > Attention.MergeStripedWidth then 1 else Math.min(4, Kernels.MaxBlockThreads / headDim)

  /** Maximum head width supported by the fused Q8 preparation kernels (`prepared[512]` in `kv_q8.cu`). */
  val Q8FusedMostWidth = scallama.backend.KvCacheType.MaxPreparedWidth

  /** Whether a Q8 head of `headDim` components fits the fused prepare/store kernels. */
  def q8FusedHead(headDim: Int): Boolean = scallama.backend.KvCacheType.rotatesQ8(headDim)

  /** A backend reuses its selected entry, including a fallback, across head counts with the same bounds. */
  final class Q8PagedEntries[K]:
    private val selected = scala.collection.mutable.Map.empty[(Int, Int, Int), K]
    def entry(headDim: Int, each: Int, resident: Int)(plain: => K, bounded: => K)(blocks: K => Int): K =
      selected.getOrElseUpdate((headDim, each, resident), {
        val fallback = plain
        if blocks(fallback) >= resident then fallback
        else scala.util.Try(bounded).filter(k => blocks(k) >= resident).getOrElse(fallback)
      })

  final class Q8Read[K](val single: K, page: => K, val blocks: Int, val chunk: Int, val most: Int):
    // Readers that do not use pages need neither the merge module nor a different occupancy limit.
    lazy val paged: K = page

  final class Reads[K](load: (Int, Int, Int) => Q8Read[K], sms: Int, threadsPerSm: => Int, keyHeads: Int => Boolean):
    private val entries = scala.collection.mutable.Map.empty[(Int, Int, Int), Q8Read[K]]
    def apply(heads: Int, kvHeads: Int, dim: Int): Q8Read[K] =
      entries.getOrElseUpdate((heads, kvHeads, dim), load(heads, kvHeads, dim))
    def room(heads: Int, kvHeads: Int, dim: Int, count: Int, rows: Int): Long =
      def bytes(most: Int, slices: Int): Long =
        if slices <= 1 then 0L else most.toLong.max(CacheStorage.bucket(rows.toLong * slices)) * heads * (dim + 2) * 4L
      entries.get((heads, kvHeads, dim)) match
        case Some(read) => bytes(read.most, q8Slices(count, read.chunk, read.most))
        // A hint for another grouping has no measured occupancy. Bound the number of resident
        // four-warp blocks by the thread limit of the SM, without resolving a kernel.
        case None if keyHeads(dim) =>
          val blocks = heads / q8BlockHeads(heads / kvHeads)
          val most = mostKeySlices(sms, blocks, threadsPerSm / ReadThreads)
          bytes(most, most.min(Math.ceilDiv(count, q8KeyHeadChunk(dim))))
        case None =>
          val most = mostPositionSlices(sms, heads)
          bytes(most, q8Slices(count, Q8PositionChunk, most))
