package scallama.cuda

import scallama.backend.Measuring
import scallama.cuda.CudaBackend.DevWeight
import scallama.gguf.GgmlType
import scala.collection.mutable

/** How the tiles of a product in larger tiles can be dealt to the blocks a card runs at a
  * time.
  *
  * A block of these kernels has a multiprocessor to itself, so a launch takes as long as
  * its tiles rounded up to a multiple of the multiprocessors: 416 tiles on the 128
  * multiprocessors of an RTX 4090 take as long as 512 tiles. A launch thus runs the last quarter
  * of the time with three quarters of the card idle. In a deal, the tiles of the last
  * weight rows go in parts instead (`tensor.cu`). Each of these tiles has several blocks,
  * one block for a range of the columns, and a second kernel adds the sums of the ranges.
  * All inputs of a batch are treated alike, and a product of one shape and one number of
  * tiles of inputs is always dealt alike. So a row has the same sums wherever it sits in a
  * batch and whatever sits next to it. What is calculated here only says which deals are
  * worth timing: `TileDeals` takes one where the card was faster with it.
  */
private object TileDeal:
  /** The first `wide` tiles of weight rows keep one block per tile. For the `narrow` other
    * tiles of weight rows, each tile with one of the `down` tiles of inputs has `parts`
    * blocks.
    */
  final case class Deal(wide: Int, narrow: Int, down: Int, parts: Int):
    /** The number of tiles in parts, and the number of blocks they use. */
    def count: Int = narrow * down
    def blocks: Int = count * parts
    /** The memory the sums of the parts after the first occupy until they are added. */
    def partialBytes: Long = count.toLong * (parts - 1) * TileSums * 4

  /** Sums of a tile: 128 weight rows by 128 inputs. */
  val TileSums: Int = Kernels.TileRows * Kernels.LaidInputs.last

  inline val Threads = 256 // The input copy stride in tensor.cu.

  /** Each format has one short kernel with a fixed block size, shared by all its deals. */
  def slots(multiprocessors: Int)(resident: GgmlType => Int): GgmlType => Int =
    val counts = scala.collection.mutable.Map.empty[GgmlType, Int]
    tpe => counts.getOrElseUpdate(tpe, multiprocessors * resident(tpe))

  /** The most parts of a tile. */
  val MostParts = 8

  /** What a block costs in steps, beyond its steps of columns: its first copies and the
    * writing of its sums. `summing` is what the extra launches and each sum that is read cost.
    * These are the values on an RTX 4090, where a step takes 2.0 to 2.3 µs
    * (`research/experiments/engines/tile_tail.cu`). An RTX A4000 pays more for the
    * launches, which is why a deal is timed before it is taken.
    */
  private val BlockSteps = 5.7
  private def summing(count: Int, parts: Int): Double = 3 + 0.04 * count * (parts - 1)

  /** A deal is tried where it is estimated to take at most this much of the grid's time. */
  private val Tried = 0.97

  /** The steps taken by the launches of `blocks` blocks of `steps` steps, `slots` blocks at a time. */
  private def waves(blocks: Int, slots: Int, steps: Int): Double = Math.ceilDiv(blocks, slots) * (steps + BlockSteps)

  /** The steps of the longest part when `steps` steps are split into `parts`. Parts begin
    * at even steps.
    */
  def longest(steps: Int, parts: Int): Int = 2 * Math.ceilDiv(steps / 2, parts)

  /** The deal with `parts` parts for `across` tiles of weight rows by `down` tiles of inputs
    * on a card that runs `slots` blocks at a time. Whole tiles of weight rows go in parts:
    * as many as hold the tiles left over beyond a multiple of `slots`. None where nothing
    * is left over.
    */
  def of(across: Int, down: Int, slots: Int, parts: Int): Option[Deal] =
    val narrow = Math.ceilDiv(across * down % slots, down)
    Option.when(narrow > 0 && parts > 1)(Deal(across - narrow, narrow, down, parts))

  /** The deals for tiles of `steps` steps of columns that are worth trying against the
    * grid: the two fastest by estimate, the faster first.
    */
  def candidates(across: Int, down: Int, steps: Int, slots: Int): Seq[Deal] =
    val grid = waves(across * down, slots, steps)
    val reckoned = for parts <- 2 to MostParts.min(steps / 2); deal <- of(across, down, slots, parts) yield
      deal -> (waves(deal.wide * down, slots, steps) + waves(deal.blocks, slots, longest(steps, parts)) + summing(deal.count, parts))
    reckoned.filter(_(1) <= Tried * grid).sortBy(_(1)).take(2).map(_(0))

  private val Faster = 0.97
  def kept(w: DevWeight, down: Int): String = s"deal ${w.tpe} ${w.rows} ${w.cols} $down"

  /** Chooses, for weights of the shape of `w` and every number of tiles of inputs up to
    * those of `most` rows, between the grid and the deals worth trying. The grid comes
    * first in a tie. Even a clear winner must save at least 3% to justify splitting.
    */
  def choose(w: DevWeight, most: Int, slots: Int, laid: Kernels.Laid[?], remembered: Option[Remembered],
             measuring: Measuring, savedProduct: Boolean, timer: Trials.Timer)(
      take: (Int, Option[Int]) => Unit, launch: Int => Option[() => Unit], before: () => Unit,
  ): Unit =
    import Kernels.{blocks, TileRows}
    val choices = for
      down <- 1 to blocks(most, Kernels.LaidInputs.last)
      n = Math.min(most, down * Kernels.LaidInputs.last)
      // At 192 rows the launch uses two tiles of 96. Only tiles of 128 can go in parts.
      if laid.forRows(n)._2 == Kernels.LaidInputs.last
      // A report times a saved product as it runs, including the grid if there is no deal.
      // Even a new product maximum can share a tile count with a previous measurement.
      if measuring == Measuring.Anew || (!savedProduct && remembered.flatMap(_(kept(w, down))).isEmpty)
    yield
      val ways = candidates(blocks(w.rows, TileRows), down, blocks(w.cols, Kernels.LaidColumns), slots).map(d => Some(d.parts))
      val best = Option.when(ways.nonEmpty)(launch(n)).flatten.flatMap { run =>
        val times = try timer.compare[Option[Int]](None +: ways, _ => before(), take(down, _))(_ => run())
        finally take(down, None)
        val eligible = times.filter(t => t.way.isEmpty || t.seconds <= Faster * times.head.seconds)
        Trials.preferred(eligible, Seq(None)).way
      }
      take(down, best)
      kept(w, down) -> best.getOrElse(0).toString
    if choices.nonEmpty then remembered.foreach(_.updateAll(choices))

/** The deals for products in larger tiles, for formats that have a kernel for tiles in
  * parts. A product is dealt where that was the faster way when its shape was measured
  * (`choose`): Q4_K and Q5_K with tiles of 128 inputs, where no workspace binds the
  * scratch of the passes (a split model keeps the grid) and `dealing` is asked for.
  * The choice is kept with the measurements of the products, by format, shape and number
  * of tiles of inputs.
  */
private final class TileDeals(driver: Driver, memory: DeviceMemory, kernels: Kernels, dealing: Boolean, remembered: Option[Remembered]):
  import Kernels.{blocks, LaidColumns, TileRows}
  import TileDeal.{Deal, Threads, kept}

  // The sums of the parts after the first, held between the product and the kernel that adds them.
  private val partial = memory.scratch(replace = true)
  private val inParts = Seq(GgmlType.Q4_K, GgmlType.Q5_K).flatMap(tpe => kernels.tensorKernel(s"tiled_${KernelRows.symbol(tpe)}_parts").map(tpe -> _)).toMap
  private val sum     = kernels.tensorKernel("tiles_parts_sum")
  private val able    = dealing && kernels.workspace.isEmpty && sum.isDefined
  // What was chosen for a format, a shape and a number of tiles of inputs, or what is being tried.
  private val chosen = mutable.HashMap.empty[(GgmlType, Int, Int, Int), Option[Deal]]

  private def takes(w: DevWeight): Boolean = able && inParts.contains(w.tpe)
  private val slots = TileDeal.slots(driver.multiprocessors)(tpe => kernels.laid(tpe).short.residentBlocks(Threads))
  private def ofParts(w: DevWeight, down: Int, parts: Int): Option[Deal] =
    TileDeal.of(blocks(w.rows, TileRows), down, slots(w.tpe), parts).filter(_ => parts <= TileDeal.MostParts.min(blocks(w.cols, LaidColumns) / 2))

  /** Makes products of the shape of `w` with `down` tiles of inputs go in `parts` parts
    * from now on, or by the grid. This is how a trial and a test set it.
    */
  private[cuda] def take(w: DevWeight, down: Int, parts: Option[Int]): Unit =
    chosen((w.tpe, w.rows, w.cols, down)) = parts.flatMap(ofParts(w, down, _))

  /** The deal for `w` with `n` rows in tiles of `inputs`, if one was chosen. */
  def deal(w: DevWeight, n: Int, inputs: Int): Option[Deal] =
    if !takes(w) || inputs != Kernels.LaidInputs.last then None
    else
      val down = blocks(n, inputs)
      chosen.getOrElseUpdate((w.tpe, w.rows, w.cols, down), remembered.flatMap(_(kept(w, down))).flatMap(_.toIntOption).flatMap(ofParts(w, down, _)))

  def choose(w: DevWeight, most: Int, measuring: Measuring, savedProduct: Boolean, trials: Trials, queued: Int, away: Option[DevPtr])(
      launch: Int => Option[() => Unit],
  ): Unit =
    if takes(w) then TileDeal.choose(w, most, slots(w.tpe), kernels.laid(w.tpe), remembered, measuring, savedProduct, trials.timer)(
      take(w, _, _), n => launch(n).map(run => () => scallama.loop(queued)(_ => run())), () => trials.away(away))

  /** Computes `out = x · wᵀ` for the `n` rows laid out in `tiles`, by `grid` where nothing
    * is dealt or nothing may be dealt (`mayDeal`). A deal adds in another order, and how a
    * product is dealt depends on its tiles of inputs.
    */
  def launch(grid: Driver#Kernel, w: DevWeight, tiles: DevPtr, out: DevPtr, n: Int, inputs: Int, mayDeal: Boolean): Unit =
    Option.when(mayDeal)(deal(w, n, inputs)).flatten match
      case None => grid.launch(blocks(w.rows, TileRows), blocks(n, inputs), Threads)(w.ptr, tiles, out, w.rows, w.cols, n)
      case Some(dealt) =>
        val sums = partial(dealt.partialBytes)
        if dealt.wide > 0 then grid.launch(dealt.wide, dealt.down, Threads)(w.ptr, tiles, out, w.rows, w.cols, n)
        inParts(w.tpe).launch(dealt.blocks, 1, Threads)(w.ptr, tiles, out, sums, w.rows, w.cols, n, dealt.wide, dealt.parts)
        sum.foreach(_.launch(blocks(dealt.count.toLong * TileDeal.TileSums, 256), 1, 256)(sums, out, w.rows, n, dealt.wide, dealt.parts, dealt.count))
