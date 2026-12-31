package scallama.cuda

import scallama.backend.{RelativeHeads, Span}
import scallama.cuda.KernelCache.Input
import Kernels.{MaxGridY, Warp}

/** Attention for a looped model's layers on a cache of half-precision values, using the
  * kernels in `loop_attend.cu` for heads of one shape.
  *
  * For fewer than `TileRows` rows, each row has a block for the query heads of a key head
  * and a slice of the positions. Every key is read once for its query heads, the queries
  * stay float32, and the slices keep a card busy that one row would leave idle. From
  * `TileRows` rows on, 16 rows are a warp on the tensor cores, with the queries in
  * float16 as the keys are. The tiles are for cards that copy into shared memory while
  * a kernel computes. Cards without such copies keep the first kernel for any number of
  * rows. When requests write together, their few rows share one launch of a third kernel,
  * which computes them as the first one does (`together`).
  *
  * Measured on an RTX PRO 4000 Blackwell against the plain kernel of `loop.cu`
  * (research/experiments/inkling2/attend_probe.cu, 24 heads on 8 of 128), for one launch:
  * one row over a window of 1,024 positions took 0.018 ms against 0.17, and over 19,000
  * positions it took 0.15 against 4.9. 1,024 rows under the window took 0.66 against
  * 17.4, and at 18,000 positions without one took 7.5 against 376.
  *
  * @param counters `Counters` zeroed ints in which the blocks of a launch's slices count
  *                 themselves
  */
private[cuda] final class LoopAttention(memory: DeviceMemory, kernels: Kernels, heads: LoopAttention.Heads, counters: DevPtr):
  import LoopAttention.*
  import heads.{group, headDim, numbers}

  private val driver = kernels.driver
  // The file is already loaded at startup (`DenseEntries.loopAttention`).
  private val module = kernels.load(heads.input(driver.hasAsyncCopies))
  private val byRows = module.kernel("loop_attend_rows")
  private val byRuns = module.kernel("loop_attend_runs")

  /** The kernel for many rows and its 16-row tiles per block, as many as its registers allow. */
  private final case class Tiled(kernel: kernels.Kernel, tiles: Int)
  private val byTiles = Option.when(heads.tiled && driver.hasAsyncCopies)(module.kernel("loop_attend_tiles"))
    .map(kernel => Tiled(kernel, Math.min(BlockTiles, kernel.maxBlockThreads / (group * Warp)))).filter(_.tiles > 0)

  // The sums of a launch's slices, which its last block puts together: a later launch may write over them.
  private val partials = memory.scratch()

  /** Returns as many of `wanted` slices as have room for their sums for `rows` rows of
    * `heads` heads, and the room for those sums. The room is null for one slice.
    */
  private def sliced(wanted: Int, rows: Int, heads: Int): Sliced =
    val slices = Math.clamp(RelativeHeads.SlicedValues / (rows.toLong * heads * (headDim + 2)), 1, wanted)
    Sliced(slices, if slices == 1 then DevPtr.Null else partials(RelativeHeads.SlicedValues * 4L))
  private final case class Sliced(slices: Int, sums: DevPtr)

  /** Computes attention for the rows of `span` against the keys and values that `plane`
    * holds for their sequence.
    *
    * @param q        the queries of a pass, with `heads` vectors of `headDim` values per row
    * @param relative the numbers that weigh a distance, with `numbers` values per head
    * @param sinks    the score a head gives to reading nothing
    * @param bias     the weights of `extent` distances, with `numbers` values each, as float32
    */
  def apply(q: DevPtr, relative: DevPtr, sinks: DevPtr, out: DevPtr, span: Span, plane: Plane, shape: RelativeHeads, bias: DevPtr): Unit =
    import shape.{extent, kvHeads, window}
    require(shape.heads == kvHeads * group && shape.headDim == headDim && shape.relative == numbers, s"$shape for kernels of $heads")
    require(Seq(plane.keys, plane.values, bias).forall(_.address % 16 == 0), "the kernels read keys, values and weights 16 bytes at a time")
    val (floor, alpha) = shape.growth.fold((1f, 0f))(g => (g.floor.toFloat, g.alpha))
    val sms = driver.multiprocessors
    /** The rows of the span from row `first` onward: their queries, relative numbers and sinks. */
    def rows(first: Int): Seq[DevPtr] =
      val row = (span.row0 + first).toLong * shape.heads
      Seq(q.floats(row * headDim), relative.floats(row * numbers), sinks.floats(row))
    def results(first: Int): DevPtr = out.floats((span.row0 + first).toLong * shape.heads * headDim)
    byTiles.filter(_ => span.n >= TileRows) match
      case Some(tiled) =>
        val tiles  = if span.n > TileOf then tiled.tiles else 1
        val groups = Math.ceilDiv(span.n, TileOf * tiles)
        // What a block processes: the positions its rows see together.
        val reach  = Math.min(span.pos0.toLong + span.n, window.toLong + TileOf * tiles).toInt
        val Sliced(slices, sums) = sliced(tileSlices(groups * kvHeads, reach, sms), span.n, shape.heads)
        val Seq(queries, numbered, sinking) = rows(0)
        tiled.kernel.launch(groups * slices, kvHeads, tiles * group * Warp)(
          queries, numbered, sinking, plane.keys, plane.values, bias, results(0), sums, counters, span.n, span.pos0, shape.heads, extent, window,
          plane.capacity, plane.width, slices, floor, alpha)
      case None =>
        val stretches =
          if few(span.n) then asWritten(span, shape, sms)
          else (0 until span.n by MaxGridY).map { first =>
            val n = Math.min(MaxGridY, span.n - first)
            LaunchRows(first, n, rowSlices(n * kvHeads, Math.min(span.pos0.toLong + first + n, window.toLong).toInt, sms))
          }
        for LaunchRows(first, n, wanted) <- stretches do
          val Sliced(slices, sums) = sliced(wanted, n, shape.heads)
          val Seq(queries, numbered, sinking) = rows(first)
          byRows.launch(kvHeads * slices, n, RowWarps * Warp)(
            queries, numbered, sinking, plane.keys, plane.values, bias, results(first), sums, counters, span.pos0 + first, kvHeads, extent, window,
            plane.capacity, plane.width, slices, floor, alpha)

  /** Whether a span of so many rows shares a launch (`together`) with other short spans.
    * The limit is always `TileRows`, including on cards without async copies. So a large
    * prompt piece never starves a long decode row in the same launch.
    */
  def few(rows: Int): Boolean = rows < TileRows

  /** Computes attention for a few rows of each of several sequences in one launch. The
    * requests write together and would otherwise launch once each. Each run gets its own
    * slice count (`runSlices`), so short rows next to a long one stay at one slice and
    * leave the card's multiprocessors for the long row. The results match a launch per
    * run, bit for bit, where both cut the positions into as many slices.
    *
    * @param spans the rows of each sequence (at most `MaxRuns`)
    * @param runs  the words of `LoopAttention.run` for each, in the same order, on the GPU
    * @param pos0  the position the runs count theirs from
    * @param width float16 values per position in the layer's keys and values
    */
  def together(q: DevPtr, relative: DevPtr, sinks: DevPtr, out: DevPtr, spans: Seq[Span], runs: DevPtr, pos0: Int, width: Int, shape: RelativeHeads, bias: DevPtr): Unit =
    import shape.{extent, kvHeads, window}
    require(shape.heads == kvHeads * group && shape.headDim == headDim && shape.relative == numbers, s"$shape for kernels of $heads")
    require(spans.nonEmpty && spans.size <= MaxRuns && kvHeads < 65536, s"${spans.size} runs with $kvHeads KV heads")
    require(bias.address % 16 == 0, "the kernels read weights 16 bytes at a time")
    val (floor, alpha) = shape.growth.fold((1f, 0f))(g => (g.floor.toFloat, g.alpha))
    val perRun    = runSlices(spans, window, kvHeads, shape.heads, headDim, driver.multiprocessors)
    val totalWork = spans.indices.map(i => spans(i).n * perRun(i)).sum
    val sums      = if perRun.exists(_ > 1) then partials(RelativeHeads.SlicedValues * 4L) else DevPtr.Null
    val packed    = packSlices(perRun)
    byRuns.launch(totalWork, kvHeads, RowWarps * Warp)(
      q, relative, sinks, runs, bias, out, sums, counters, pos0, kvHeads | (spans.size << 16), extent, window, width,
      packed(0), packed(1), packed(2), floor, alpha)

private[cuda] object LoopAttention:
  val File = "loop_attend.cu"

  /** A sequence's part of a launch of `together`, as `struct LoopAttendRun` in the kernel
    * file has it: where the layer's keys and values lie, its first row of the pass and
    * how many rows it has, how far its first position is from the launch's, and the
    * positions the layer keeps.
    */
  def run(plane: Plane, row0: Int, n: Int, deltaPos: Int): Iterator[Long] =
    require(plane.keys.address % 16 == 0 && plane.values.address % 16 == 0, "the kernels read keys and values 16 bytes at a time")
    Iterator(plane.keys.address, plane.values.address, (row0.toLong & 0xffffffffL) | (n.toLong << 32), (deltaPos.toLong & 0xffffffffL) | (plane.capacity.toLong << 32))
  /** Two addresses and two pairs of 32-bit fields in LoopAttendRun. */
  inline val RunWords = 4
  inline val RunBytes = RunWords * 8L

  /** A layer's keys and values for one sequence, with `width` float16 values per position.
    * A position lies in row `position`, or in row `position % capacity` from `capacity` on.
    */
  final case class Plane(keys: DevPtr, values: DevPtr, width: Int, capacity: Int)

  /** The head shape the kernels are compiled for: `group` query heads per key head, with
    * `headDim` values each, and `numbers` weights by distance.
    */
  final case class Heads(headDim: Int, group: Int, numbers: Int):
    // The lanes of a warp that share a key in `loop_attend_rows`: LANES there.
    private[cuda] def lanes = if headDim >= 256 then 32 else if headDim >= 96 then 16 else 8

    /** Whether `loop_attend_rows` can serve them: each lane holds whole values of a head,
      * and what a block combines fits in its shared memory.
      */
    def rowed: Boolean =
      group > 0 && numbers > 0 && headDim % lanes == 0 && (1L + RowWarps * group * (2 + headDim) + group * (2 + MostSlices)) * 4L <= SharedBytes

    /** Whether `loop_attend_tiles` can serve them: it loads 8 values and 4 weights at a
      * time, and two chunks of keys and values fit in its shared memory.
      */
    def tiled: Boolean = headDim % 8 == 0 && numbers % 4 == 0 && 2L * 2 * Chunk * ((headDim + 15) / 16 * 8 + 4) * 4L <= SharedBytes

    /** The file as compiled for them. It has the kernel for many rows where that kernel can serve
      * them (`tiled`) and the card has `async` copies.
      */
    def input(async: Boolean): Input =
      val defines = Map("LOOP_HEAD" -> headDim.toString, "LOOP_GROUP" -> group.toString, "LOOP_NUMBERS" -> numbers.toString)
      Input(File, if tiled && async then defines.updated("LOOP_TILES", "1") else defines)

  object Heads:
    /** The heads of a layer, if the kernels support them. */
    def of(heads: Int, kvHeads: Int, headDim: Int, numbers: Int): Option[Heads] =
      Option.when(kvHeads > 0 && heads % kvHeads == 0)(Heads(headDim, heads / kvHeads, numbers)).filter(_.rowed)

  /** Ints for the counters of a launch. There is one counter for a row and key head, or
    * for a group of rows and a key head, wherever there are slices.
    */
  val Counters = 4096

  /** The counters, zeroed; each launch leaves them zeroed. */
  def counters(memory: DeviceMemory, driver: Driver): DevPtr =
    val block = memory.allocPersistent(Counters * 4L)
    driver.zero(block, Counters * 4L)
    block

  /** How many slices `loop_attend_rows` cuts the `reach` positions its rows see into. The
    * count gives every multiprocessor four blocks, and no slice is shorter than
    * `ShortestRowSlice` positions. As `reach` grows, the number doubles, so a context that
    * grows token by token changes the shape of its launch a few times and not at every
    * step (`Foresight`). On a card of 70 multiprocessors, one row took 0.018 ms in 16
    * slices over 1,024 positions, 0.023 in 32 slices, and 0.086 in one slice. Over 19,000
    * positions it took 0.149 ms in 32 slices, 0.167 in 64, and 2.0 in one.
    *
    * @param blocks the blocks of one slice: one for each row and key head
    */
  def rowSlices(blocks: Int, reach: Int, multiprocessors: Int): Int =
    filled(Math.clamp(4L * multiprocessors / blocks, 1, MostSlices), reach / ShortestRowSlice, blocks)

  /** Rows of a span that share a launch: the first row, how many rows, and the slices for each. */
  final case class LaunchRows(first: Int, n: Int, slices: Int)

  /** The few rows of a sequence, each with the slices it has when it runs alone, so a
    * check of drafted tokens matches a plain step for every row, to the last bit
    * (docs/server-reference.md). Rows share a launch while they have as many slices and their sums
    * have room. Eight rows under a window took 0.050 ms, where slices cut for the eight
    * took 0.034.
    */
  def asWritten(span: Span, shape: RelativeHeads, multiprocessors: Int): Seq[LaunchRows] =
    import shape.{headDim, heads, kvHeads, window}
    val sums = RelativeHeads.SlicedValues / (heads.toLong * (headDim + 2))
    (0 until span.n).foldLeft(Vector.empty[LaunchRows]) { (made, row) =>
      val slices = rowSlices(kvHeads, Math.min(span.pos0 + row + 1L, window.toLong).toInt, multiprocessors).toLong.min(sums).max(1L).toInt
      made.lastOption.filter(last => last.slices == slices && (slices == 1 || (last.n + 1L) * slices <= sums && (last.n + 1) * kvHeads <= Counters)) match
        case Some(last) => made.init :+ last.copy(n = last.n + 1)
        case None       => made :+ LaunchRows(row, 1, slices)
    }

  /** How many slices `loop_attend_tiles` cuts the `reach` positions a block processes into.
    * The count gives every multiprocessor one block, and no slice is shorter than
    * `ShortestTileSlice` positions. For 32 rows under a window of 1,024 on a card of 70
    * multiprocessors: 0.050 ms in 8 slices, 0.059 in 4 slices, 0.077 in 16 slices, and
    * 0.157 in one slice. 256 rows are best in one slice.
    *
    * @param blocks the blocks of one slice: one for each group of rows and key head
    */
  def tileSlices(blocks: Int, reach: Int, multiprocessors: Int): Int =
    filled(Math.clamp(multiprocessors.toLong / blocks, 1, SlicedRows), reach / ShortestTileSlice, blocks)

  // `most` slices if there are enough positions for them, else the power of two that fits;
  // one if there are more blocks than counters.
  private def filled(most: Int, fit: Int, blocks: Int): Int =
    if blocks > Counters then 1 else if fit >= most then most else Math.max(1, Integer.highestOneBit(fit))

  /** The number of rows from which the tiles take over a span: one tile. With fewer
    * rows, the kernel for rows is as fast or faster under a window (8 rows: 0.032 ms
    * against 0.031), and it keeps the queries in float32.
    */
  val TileRows = 16
  val TileOf             = 16 // rows of a warp of `loop_attend_tiles`
  private val BlockTiles = 2  // 1,024 rows under a window: 0.66 ms with two tiles to a block, 0.75 with one
  private val SlicedRows = 64 // the most slices of the tiles
  private val SharedBytes = 48L * 1024

  /** Slice counts for each run of `loop_attend_runs`. Each row gets at least one slice. The
    * remaining blocks, up to four per multiprocessor (capped by `RelativeHeads.SlicedValues`),
    * are shared in proportion to each run's rows and its reach, in power-of-two buckets
    * (stable for `Foresight`). Equal runs match `rowSlices`. Short runs next to a long one
    * stay at one slice and leave the card for the long run.
    */
  def runSlices(spans: Seq[Span], window: Int, kvHeads: Int, heads: Int, headDim: Int, multiprocessors: Int): IndexedSeq[Int] =
    val totalRows = spans.map(_.n).sum
    val fits      = spans.iterator.map(span => Math.min(span.pos0.toLong + span.n, window.toLong).toInt / ShortestRowSlice).toIndexedSeq
    val weights   = fits.map(fit => Math.max(1, Integer.highestOneBit(Math.max(1, fit))))
    val maxWork   = (RelativeHeads.SlicedValues / (heads.toLong * (headDim + 2))).min(Int.MaxValue).toInt
    val budget    = Math.min((4L * multiprocessors / kvHeads).toInt, maxWork)
    if budget <= totalRows || kvHeads > Counters then IndexedSeq.fill(spans.size)(1)
    else
      val remaining   = budget - totalRows
      val totalWeight = spans.indices.map(i => spans(i).n.toLong * weights(i)).sum
      val initial = spans.indices.map { i =>
        val share = 1 + (remaining.toLong * weights(i) / totalWeight).toInt
        val cap   = if fits(i) >= share then MostSlices else Math.clamp(Integer.highestOneBit(fits(i)), 1, MostSlices)
        Math.clamp(share, 1, cap)
      }
      val maxSlicedRows = Counters / kvHeads
      val order = spans.indices.filter(initial(_) > 1).sortBy(i => (-fits(i), i))
      val (_, allowed) = order.foldLeft((0, Set.empty[Int])) { case ((used, keep), i) =>
        if used + spans(i).n <= maxSlicedRows then (used + spans(i).n, keep + i) else (used, keep)
      }
      spans.indices.map(i => if allowed(i) then initial(i) else 1)

  /** Packs up to `MaxRuns` slice counts (`1..MostSlices`) into three 64-bit words, using 6 bits for each count. */
  def packSlices(slices: Seq[Int]): IArray[Long] =
    require(slices.size <= MaxRuns && slices.forall(s => s >= 1 && s <= MostSlices))
    IArray.tabulate(3) { word =>
      val from = word * 10
      (0 until Math.min(10, Math.max(0, slices.size - from))).foldLeft(0L) { (acc, k) =>
        acc | ((slices(from + k) - 1L) << (k * 6))
      }
    }

  // LOOP_ROW_WARPS, LOOP_MOST_SLICES, LOOP_CHUNK and LOOP_MAX_RUNS of loop_attend.cu.
  val RowWarps   = 4
  val MostSlices = 64
  val Chunk      = 32
  val MaxRuns    = 30
  private val ShortestRowSlice  = 64
  private val ShortestTileSlice = 128
