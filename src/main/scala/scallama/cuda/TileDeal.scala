package scallama.cuda

import scallama.cuda.CudaBackend.DevWeight
import scallama.gguf.GgmlType

/** How the tiles of a product in larger tiles can be dealt to the blocks a card runs at a time.
  *
  * A block of those kernels has a multiprocessor to itself, so a launch takes as long as its
  * tiles rounded up to a multiple of the multiprocessors: 416 tiles on the 128 of an RTX 4090
  * as long as 512, the last quarter of the time with three quarters of the card idle. In a
  * deal the tiles of the last weight rows go in parts instead (`tensor.cu`): each of them has
  * several blocks, a block for a stretch of the columns, and a second kernel adds the sums of
  * the stretches. All inputs of a batch are treated alike, and a product of one shape and one
  * number of tiles of inputs is always dealt alike, so a row has the same sums wherever it
  * stands in a batch and whatever stands beside it. What is reckoned here only says which deals
  * are worth timing: `TileDeals` takes one where the card was faster with it.
  */
private object TileDeal:
  /** The first `wide` tiles of weight rows keep a block to a tile; of the `narrow` others,
    * each tile of the `down` tiles of inputs has `parts` blocks.
    */
  final case class Deal(wide: Int, narrow: Int, down: Int, parts: Int):
    /** The tiles in parts, and the blocks they are. */
    def count: Int = narrow * down
    def blocks: Int = count * parts
    /** What the sums of the parts after the first take, until they are added. */
    def partialBytes: Long = count.toLong * (parts - 1) * TileSums * 4

  /** Sums of a tile: 128 weight rows by 128 inputs. */
  val TileSums: Int = Kernels.TileRows * Kernels.LaidInputs.last

  inline val Threads = 256 // The input copy stride in tensor.cu.
  /** The most parts of a tile. */
  val MostParts = 8

  /** What a block costs beside its steps of columns, in steps: its first copies and the
    * writing of its sums; and what the two launches more and each sum read cost. As an
    * RTX 4090 has them, where a step takes 2.0 to 2.3 µs (`research/experiments/engines/tile_tail.cu`);
    * an RTX A4000 pays more for the launches, which is why a deal is timed before it is taken.
    */
  private val BlockSteps = 5.7
  private def summing(count: Int, parts: Int): Double = 3 + 0.04 * count * (parts - 1)

  /** A deal is tried where it is reckoned to take at most this much of the grid's time. */
  private val Tried = 0.97

  /** Steps of the launches of `blocks` blocks of `steps` steps, `slots` at a time. */
  private def waves(blocks: Int, slots: Int, steps: Int): Double = Math.ceilDiv(blocks, slots) * (steps + BlockSteps)

  /** The steps of the longest part of `steps` steps in `parts`: parts begin at even steps. */
  def longest(steps: Int, parts: Int): Int = 2 * Math.ceilDiv(steps / 2, parts)

  /** The deal in `parts` parts of `across` tiles of weight rows by `down` tiles of inputs on
    * a card that runs `slots` blocks at a time: the tiles of whole tiles of weight rows go in
    * parts, as many as hold what the tiles are more than a multiple of the slots. None where
    * nothing is left over.
    */
  def of(across: Int, down: Int, slots: Int, parts: Int): Option[Deal] =
    val narrow = Math.ceilDiv(across * down % slots, down)
    Option.when(narrow > 0 && parts > 1)(Deal(across - narrow, narrow, down, parts))

  /** The deals of tiles of `steps` steps of columns that are worth trying against the grid,
    * the two reckoned fastest, the faster first.
    */
  def candidates(across: Int, down: Int, steps: Int, slots: Int): Seq[Deal] =
    val grid = waves(across * down, slots, steps)
    val reckoned = for parts <- 2 to MostParts.min(steps / 2); deal <- of(across, down, slots, parts) yield
      deal -> (waves(deal.wide * down, slots, steps) + waves(deal.blocks, slots, longest(steps, parts)) + summing(deal.count, parts))
    reckoned.filter(_(1) <= Tried * grid).sortBy(_(1)).take(2).map(_(0))

/** The products in larger tiles of the formats that have a kernel for tiles in parts, dealt
  * where that was the faster way when the shape was measured (`choose`): Q4_K and Q5_K with
  * tiles of 128 inputs, where no workspace binds the scratch of the passes (a split model
  * keeps the grid) and `dealing` is asked for. What was chosen is kept with the measurements
  * of the products, by format, shape and tiles of inputs.
  */
private final class TileDeals(driver: Driver, memory: DeviceMemory, kernels: Kernels, dealing: Boolean, remembered: Option[Remembered]):
  import Kernels.{blocks, LaidColumns, TileRows}
  import TileDeal.{Deal, Threads}

  // The sums of the parts after the first, between the product and their adding.
  private val partial = memory.scratch(replace = true)
  private val inParts = Seq(GgmlType.Q4_K, GgmlType.Q5_K).flatMap(tpe => kernels.tensorKernel(s"tiled_${KernelRows.symbol(tpe)}_parts").map(tpe -> _)).toMap
  private val sum     = kernels.tensorKernel("tiles_parts_sum")
  private val able    = dealing && kernels.workspace.isEmpty && sum.isDefined
  // What was chosen for a format, a shape and a number of tiles of inputs, or is being tried.
  private val chosen = scala.collection.mutable.HashMap.empty[(GgmlType, Int, Int, Int), Option[Deal]]

  private def takes(w: DevWeight): Boolean = able && inParts.contains(w.tpe)
  private def slots(tpe: GgmlType): Int = driver.multiprocessors * kernels.laid(tpe).short.residentBlocks(Threads)
  private def kept(w: DevWeight, down: Int): String = s"deal ${w.tpe} ${w.rows} ${w.cols} $down"
  private def ofParts(w: DevWeight, down: Int, parts: Int): Option[Deal] =
    TileDeal.of(blocks(w.rows, TileRows), down, slots(w.tpe), parts).filter(_ => parts <= TileDeal.MostParts.min(blocks(w.cols, LaidColumns) / 2))

  /** Has products of the shape of `w` with `down` tiles of inputs go in `parts` parts from now on, or by the grid: a trial's way, and a test's. */
  private[cuda] def take(w: DevWeight, down: Int, parts: Option[Int]): Unit =
    chosen((w.tpe, w.rows, w.cols, down)) = parts.flatMap(ofParts(w, down, _))

  /** The deal of `w` with `n` rows in tiles of `inputs`, where one was chosen. */
  def deal(w: DevWeight, n: Int, inputs: Int): Option[Deal] =
    if !takes(w) || inputs != Kernels.LaidInputs.last then None
    else
      val down = blocks(n, inputs)
      chosen.getOrElseUpdate((w.tpe, w.rows, w.cols, down), remembered.flatMap(_(kept(w, down))).flatMap(_.toIntOption).flatMap(ofParts(w, down, _)))

  /** Chooses, for weights of the shape of `w` and every number of tiles of inputs up to
    * those of `most` rows, between the grid and the deals worth trying, by `seconds`: the
    * time a product of so many rows in larger tiles takes as it is launched now, if it can be.
    * A deal has to be faster by more than two timings of one thing differ.
    */
  def choose(w: DevWeight, most: Int)(seconds: Int => Option[Double]): Unit =
    if takes(w) then
      val choices = for down <- 1 to blocks(most, Kernels.LaidInputs.last) yield
        val n = Math.min(most, down * Kernels.LaidInputs.last)
        def timed(parts: Option[Int]): Option[Double] =
          take(w, down, parts)
          seconds(n)
        val ways = TileDeal.candidates(blocks(w.rows, TileRows), down, blocks(w.cols, LaidColumns), slots(w.tpe)).map(_.parts)
        val best = for
          grid <- if ways.isEmpty then None else timed(None)
          (parts, time) <- ways.flatMap(parts => timed(Some(parts)).map(parts -> _)).minByOption(_(1)) if time <= Faster * grid
        yield parts
        take(w, down, best)
        kept(w, down) -> best.getOrElse(0).toString
      remembered.foreach(_.updateAll(choices))

  /** `out = x · wᵀ` for the `n` rows laid out in `tiles`, by `grid` where nothing is dealt or nothing may be
    * (`mayDeal`): a deal adds in another order, and how a product is dealt depends on its tiles of inputs.
    */
  def launch(grid: Driver#Kernel, w: DevWeight, tiles: DevPtr, out: DevPtr, n: Int, inputs: Int, mayDeal: Boolean): Unit =
    Option.when(mayDeal)(deal(w, n, inputs)).flatten match
      case None => grid.launch(blocks(w.rows, TileRows), blocks(n, inputs), Threads)(w.ptr, tiles, out, w.rows, w.cols, n)
      case Some(dealt) =>
        val sums = partial(dealt.partialBytes)
        if dealt.wide > 0 then grid.launch(dealt.wide, dealt.down, Threads)(w.ptr, tiles, out, w.rows, w.cols, n)
        inParts(w.tpe).launch(dealt.blocks, 1, Threads)(w.ptr, tiles, out, sums, w.rows, w.cols, n, dealt.wide, dealt.parts)
        sum.foreach(_.launch(blocks(dealt.count.toLong * TileDeal.TileSums, 256), 1, 256)(sums, out, w.rows, n, dealt.wide, dealt.parts, dealt.count))

  private val Faster  = 0.97
