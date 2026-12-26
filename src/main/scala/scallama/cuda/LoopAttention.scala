package scallama.cuda

import scallama.backend.{RelativeHeads, Span}
import scallama.cuda.KernelCache.Input
import Kernels.Warp

/** The attention of a looped model's layers on a cache of halves, by the two kernels of
  * `loop_attend.cu` for heads of one shape.
  *
  * Fewer than `TileRows` rows have a block each for the query heads of a key head and a slice
  * of the positions: every key is read once for its query heads, the queries stay float32,
  * and the slices occupy a card that one row would leave idle. From `TileRows` rows on, where
  * the card copies into shared memory while a kernel computes, 16 rows are a warp on the
  * tensor cores, with the queries in float16 as the keys are. Cards without such copies keep
  * the first kernel for any number of rows. Sequences with rows for the first kernel share a
  * launch of it (`together`): requests that write side by side.
  *
  * Measured on an RTX PRO 4000 Blackwell against the plain kernel of `loop.cu`, a launch
  * (research/experiments/inkling2/attend_probe.cu, 24 heads on 8 of 128): one row over a
  * window of 1,024 positions 0.018 ms against 0.17, over 19,000 positions 0.15 against 4.9;
  * 1,024 rows under the window 0.66 against 17.4, at 18,000 positions without one 7.5
  * against 376.
  *
  * @param counters `Counters` zeroed ints, which the blocks of a launch's slices count themselves in
  */
private[cuda] final class LoopAttention(memory: DeviceMemory, kernels: Kernels, heads: LoopAttention.Heads, counters: DevPtr):
  import LoopAttention.*
  import heads.{group, headDim, numbers}

  private val driver = kernels.driver
  // A start has the file already (`DenseEntries.layers`).
  private val module = kernels.load(heads.input(driver.hasAsyncCopies))
  private val byRows = module.kernel("loop_attend_rows")
  private val byRuns = module.kernel("loop_attend_runs")

  /** The kernel for many rows and the tiles of 16 rows a block of it has: as many as its registers leave a block threads for. */
  private final case class Tiled(kernel: kernels.Kernel, tiles: Int)
  private val byTiles = Option.when(heads.tiled && driver.hasAsyncCopies)(module.kernel("loop_attend_tiles"))
    .map(kernel => Tiled(kernel, Math.min(BlockTiles, kernel.maxBlockThreads / (group * Warp)))).filter(_.tiles > 0)

  // The sums of a launch's slices, which its last block puts together: a later launch may write over them.
  private val partials = memory.scratch()

  /** As many of `wanted` slices as `rows` rows of `heads` heads have room for the sums of, and that room; none for one slice. */
  private def sliced(wanted: Int, rows: Int, heads: Int): Sliced =
    val slices = Math.clamp(RelativeHeads.SlicedValues / (rows.toLong * heads * (headDim + 2)), 1, wanted)
    Sliced(slices, if slices == 1 then DevPtr.Null else partials(RelativeHeads.SlicedValues * 4L))
  private final case class Sliced(slices: Int, sums: DevPtr)

  /** Attends the rows of `span` to the keys and values `plane` has of their sequence.
    *
    * @param q        the queries of a pass, `heads` vectors of `headDim` a row
    * @param relative the numbers that weigh a distance, `numbers` a head
    * @param sinks    the score a head gives to reading nothing
    * @param bias     the weights of `extent` distances, `numbers` each, as float32
    */
  def apply(q: DevPtr, relative: DevPtr, sinks: DevPtr, out: DevPtr, span: Span, plane: Plane, shape: RelativeHeads, bias: DevPtr): Unit =
    import shape.{extent, kvHeads, window}
    require(shape.heads == kvHeads * group && shape.headDim == headDim && shape.relative == numbers, s"$shape for kernels of $heads")
    require(Seq(plane.keys, plane.values, bias).forall(_.address % 16 == 0), "the kernels read keys, values and weights 16 bytes at a time")
    val (floor, alpha) = shape.growth.fold((1f, 0f))(g => (g.floor.toFloat, g.alpha))
    val sms = driver.multiprocessors
    /** The rows from row `first` of the span on: their queries, numbers, sinks and results. */
    def rows(first: Int): Seq[DevPtr] =
      val row = (span.row0 + first).toLong * shape.heads
      Seq(q.floats(row * headDim), relative.floats(row * numbers), sinks.floats(row))
    def results(first: Int): DevPtr = out.floats((span.row0 + first).toLong * shape.heads * headDim)
    byTiles.filter(_ => span.n >= TileRows) match
      case Some(tiled) =>
        val tiles  = if span.n > TileOf then tiled.tiles else 1
        val groups = Math.ceilDiv(span.n, TileOf * tiles)
        // What a block goes through: the positions its rows see between them.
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
            Stretch(first, n, rowSlices(n * kvHeads, Math.min(span.pos0.toLong + first + n, window.toLong).toInt, sms))
          }
        for Stretch(first, n, wanted) <- stretches do
          val Sliced(slices, sums) = sliced(wanted, n, shape.heads)
          val Seq(queries, numbered, sinking) = rows(first)
          byRows.launch(kvHeads * slices, n, RowWarps * Warp)(
            queries, numbered, sinking, plane.keys, plane.values, bias, results(first), sums, counters, span.pos0 + first, kvHeads, extent, window,
            plane.capacity, plane.width, slices, floor, alpha)

  /** Whether a span of so many rows shares a launch (`together`) with other short spans:
    * always bounded by `TileRows`, including on cards without async copies, so a large prompt
    * piece never starves a long decode row in the same launch.
    */
  def few(rows: Int): Boolean = rows < TileRows

  /** Attends a few rows of each of several sequences in one launch: requests that write together, which would else
    * launch once each. Each run gets its own slice count (`runSlices`) so short rows beside a long one stay at one
    * slice and leave the card's multiprocessors for the long row. The results are those of a launch each, to the last
    * bit where both cut the positions into as many slices.
    *
    * @param spans the rows of each sequence (at most `MaxRuns`)
    * @param runs  the words of `LoopAttention.run` for each, in the same order, on the device
    * @param pos0  the position the runs count theirs from
    * @param width halves of a position in the layer's keys and values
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

  /** A sequence's stretch in a launch of `together`, as `struct LoopAttendRun` of the kernel file has it: where its keys
    * and values of the layer lie, its first row of the pass and how many, how far its first position is from the
    * launch's, and the positions the layer keeps.
    */
  def run(plane: Plane, row0: Int, n: Int, deltaPos: Int): Iterator[Long] =
    require(plane.keys.address % 16 == 0 && plane.values.address % 16 == 0, "the kernels read keys and values 16 bytes at a time")
    Iterator(plane.keys.address, plane.values.address, (row0.toLong & 0xffffffffL) | (n.toLong << 32), (deltaPos.toLong & 0xffffffffL) | (plane.capacity.toLong << 32))
  /** Bytes of one. */
  val RunBytes = 32L

  /** A layer's keys and values of one sequence, `width` halves a position: a position is in
    * row `position` of them, or `position % capacity` from `capacity` on.
    */
  final case class Plane(keys: DevPtr, values: DevPtr, width: Int, capacity: Int)

  /** Heads as the kernels are compiled for them: `group` query heads to a key head of
    * `headDim` values, and `numbers` weights by distance.
    */
  final case class Heads(headDim: Int, group: Int, numbers: Int):
    // The lanes of a warp that share a key in `loop_attend_rows`: LANES there.
    private def lanes = if headDim >= 256 then 32 else if headDim >= 96 then 16 else 8

    /** Whether `loop_attend_rows` is for them: a lane has whole values of a head, and what a block puts together fits its shared memory. */
    def rowed: Boolean =
      group > 0 && numbers > 0 && headDim % lanes == 0 && (1L + RowWarps * group * (2 + headDim) + group * (2 + MostSlices)) * 4L <= SharedBytes

    /** Whether `loop_attend_tiles` is for them: its loads are of 8 values and of 4 weights, and two chunks of keys and values fit its shared memory. */
    def tiled: Boolean = headDim % 8 == 0 && numbers % 4 == 0 && 2L * 2 * Chunk * ((headDim + 15) / 16 * 8 + 4) * 4L <= SharedBytes

    /** The file as it is compiled for them, with the kernel for many rows where the card has `async` copies. */
    def input(async: Boolean): Input =
      val defines = Map("LOOP_HEAD" -> headDim.toString, "LOOP_GROUP" -> group.toString, "LOOP_NUMBERS" -> numbers.toString)
      Input(File, if tiled && async then defines.updated("LOOP_TILES", "1") else defines)

  object Heads:
    /** The heads of a layer, where the kernels are for them. */
    def of(heads: Int, kvHeads: Int, headDim: Int, numbers: Int): Option[Heads] =
      Option.when(kvHeads > 0 && heads % kvHeads == 0)(Heads(headDim, heads / kvHeads, numbers)).filter(_.rowed)

  /** Ints of a launch's counters: a counter for a row and key head, or for a group of rows and a key head, wherever there are slices. */
  val Counters = 4096

  /** The counters, zeroed: a launch leaves them so. */
  def counters(memory: DeviceMemory, driver: Driver): DevPtr =
    val block = memory.allocPersistent(Counters * 4L)
    driver.zero(block, Counters * 4L)
    block

  /** Into how many slices `loop_attend_rows` cuts the `reach` positions its rows see: four
    * blocks to a multiprocessor, none shorter than `ShortestRowSlice` positions, and on the way
    * there the number doubles, so that a context that grows token by token changes the
    * shape of its launch a few times and not at every step (`Foresight`). One row on a card
    * of 70 multiprocessors: 0.018 ms in 16 slices over 1,024 positions, 0.023 in 32, 0.086 in
    * one; 0.149 in 32 over 19,000 positions, 0.167 in 64, 2.0 in one.
    *
    * @param blocks the blocks of one slice: a row and key head each
    */
  def rowSlices(blocks: Int, reach: Int, multiprocessors: Int): Int =
    filled(Math.clamp(4L * multiprocessors / blocks, 1, MostSlices), reach / ShortestRowSlice, blocks)

  /** Rows of a span that share a launch: the first of them, how many, and the slices of each. */
  final case class Stretch(first: Int, n: Int, slices: Int)

  /** The few rows of a sequence, each in the slices it has when it is written alone, so that a check of drafted tokens
    * gives every row to the last bit what a plain step gives it (docs/server.md). Rows share a launch while they have as many
    * slices and their sums have room. Eight rows under a window: 0.050 ms where slices cut for the eight take 0.034.
    */
  def asWritten(span: Span, shape: RelativeHeads, multiprocessors: Int): Seq[Stretch] =
    import shape.{headDim, heads, kvHeads, window}
    val sums = RelativeHeads.SlicedValues / (heads.toLong * (headDim + 2))
    (0 until span.n).foldLeft(Vector.empty[Stretch]) { (made, row) =>
      val slices = rowSlices(kvHeads, Math.min(span.pos0 + row + 1L, window.toLong).toInt, multiprocessors).toLong.min(sums).max(1L).toInt
      made.lastOption.filter(last => last.slices == slices && (slices == 1 || (last.n + 1L) * slices <= sums && (last.n + 1) * kvHeads <= Counters)) match
        case Some(last) => made.init :+ last.copy(n = last.n + 1)
        case None       => made :+ Stretch(row, 1, slices)
    }

  /** Into how many slices `loop_attend_tiles` cuts the `reach` positions a block goes through:
    * a block to a multiprocessor, none shorter than `ShortestTileSlice` positions. 32 rows
    * under a window of 1,024 on a card of 70 multiprocessors: 0.050 ms in 8 slices, 0.059 in
    * 4, 0.077 in 16, 0.157 in one; 256 rows are best in one.
    *
    * @param blocks the blocks of one slice: a group of rows and a key head each
    */
  def tileSlices(blocks: Int, reach: Int, multiprocessors: Int): Int =
    filled(Math.clamp(multiprocessors.toLong / blocks, 1, SlicedRows), reach / ShortestTileSlice, blocks)

  // `most` slices where the positions fill them, else the power of two they fill; one where the blocks have no counters.
  private def filled(most: Int, fit: Int, blocks: Int): Int =
    if blocks > Counters then 1 else if fit >= most then most else Math.max(1, Integer.highestOneBit(fit))

  /** Rows from which the tiles take a span: a tile of them. With fewer, the kernel for rows is
    * as fast or faster under a window (8 rows: 0.032 ms against 0.031), and it leaves the
    * queries as they are.
    */
  val TileRows = 16
  private val TileOf     = 16 // rows of a warp of `loop_attend_tiles`
  private val BlockTiles = 2  // 1,024 rows under a window: 0.66 ms with two tiles to a block, 0.75 with one
  private val SlicedRows = 64 // the most slices of the tiles
  private val MaxGridY   = 65535
  private val SharedBytes = 48L * 1024

  /** Per-run slices for `loop_attend_runs`: each row gets at least one slice, and the remaining
    * blocks up to four per multiprocessor (capped by `RelativeHeads.SlicedValues`) are shared in
    * proportion to each run's rows and power-of-two bucketed reach (`Foresight`-stable). Equal
    * runs match `rowSlices`; short runs beside a long one stay at one slice and leave the card
    * for the long run.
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

  /** Packs up to `MaxRuns` slice counts (`1..MostSlices`) into three 64-bit words, 6 bits each. */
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
