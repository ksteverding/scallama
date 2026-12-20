package scallama.cuda

import scallama.gguf.GgmlType
import ExpertFfn.MaxGridY
import Kernels.{blocks, MaxTileRows, RowsPerBlock, TileRows, Warp}
import Products.Quantized

/** Products over groups of slots that belong to the same expert.
  * A group is a base address, the first slot and a count. Either the router
  * kernel or the host can write this table. Both split an expert into as many
  * groups as it takes to cover its rows.
  */
private final class ExpertTiles(val kernels: Kernels, products: Products):
  import kernels.Kernel
  import ExpertBatchTrials.Method

  private val kRows = 64 // two column groups in grouped_k
  private val mxRows = 128 // grouped_mxfp4

  /** Exact products use the same arithmetic as the plain kernels. The table
    * takes a pair of rows, or a single row where an expert has an odd count.
    */
  def pairs(set: DevExperts): Boolean =
    val ways = kernels.expertPairs
    set.dim >= Kernels.PairOutputs && set.hidden >= Kernels.PairOutputs &&
      ways.contains(set.gate.tpe) && ways.contains(set.up.tpe) && ways.contains(set.down.tpe)

  def paired(tpe: GgmlType, groups: DevPtr, count: Int, offset: Long, x: DevPtr, y: DevPtr, rows: Int, cols: Int): Unit =
    val kernel = kernels.expertPairs(tpe)
    val outputs = if tpe == GgmlType.MXFP4 then 1 else Kernels.PairOutputs
    val grid = blocks(rows, Kernels.PairWarps * outputs)
    for first <- 0 until count by MaxGridY do
      val n = Math.min(MaxGridY, count - first)
      kernel.launch(grid, n, Kernels.PairWarps * Warp)(groups + first * 16L, offset, x, y, rows, cols)

  /** The bias addresses follow the activation rows. The small device-routed
    * batches may instead pass one group descriptor per slot.
    */
  def activate(set: DevExperts, activation: Int, slots: Int, g: DevPtr, u: DevPtr, q: Quantized, bases: DevPtr, groups: DevPtr = DevPtr.Null): Unit =
    val width = set.hidden
    val grid = blocks(width, 256)
    for first <- 0 until slots by MaxGridY do
      val n = Math.min(MaxGridY, slots - first)
      val offset = first.toLong * width
      val gate = g.floats(offset)
      val up = u.floats(offset)
      val values = q.values + offset * kernels.codeBytes
      val scales = q.scales.floats(offset / Warp)
      val sums = q.sums.floats(offset / Warp)
      if set.bias.isDefined then
        val rows = if groups == DevPtr.Null then groups else groups + first * 16L
        kernels.expertGatedQuantize.launch(grid, n, 256)(gate, up, values, scales, sums, width, activation, bases + first * 8L, rows, set.gateBiasAt, set.upBiasAt)
      else kernels.gatedQuantize.launch(grid, n, 256)(gate, up, values, scales, sums, width, activation)

  sealed trait Layout:
    def rows: Int

  case object Pairs extends Layout:
    val rows = Kernels.PairInputs

  final class Plan(val rows: Int, gate: Kernel, up: Kernel, down: Kernel) extends Layout:
    /** Gate and up consume the same quantized input. After both products,
      * the activation writes over that input for the down product.
      */
    def multiply(set: DevExperts, groups: DevPtr, count: Int, q: Quantized, g: DevPtr, u: DevPtr, y: DevPtr)(activate: => Unit): Unit =
      def run(k: Kernel, format: GgmlType, a: Long, b: Long, first: DevPtr, second: DevPtr, height: Int, cols: Int): Unit =
        // With many active groups the 16-bit Q4_K and Q5_K tiles already have work
        // for the whole device. Q6_K at eight rows and Q8_0 benefit from a second warp.
        val split = if kernels.wideExperts then (format == GgmlType.Q6_K && rows == 8) || format == GgmlType.Q8_0 else rows <= 16
        val share = if split && cols >= 512 then 2 else 1
        val inner = blocks(height, if rows <= MaxTileRows then RowsPerBlock / share * 16 else TileRows)
        val grid = if a == b then inner else 2 * inner
        for start <- 0 until count by MaxGridY do
          val n = Math.min(MaxGridY, count - start)
          val table = groups + start * 16L
          if format == GgmlType.MXFP4 then k.launch(grid, n, 256)(table, a, b, q.values, q.scales, first, second, height, cols, inner)
          else k.launch(grid, n, 256)(table, a, b, q.values, q.scales, q.sums, first, second, height, cols, inner, share)
      if set.gate.tpe == set.up.tpe then run(gate, set.gate.tpe, 0L, set.upAt, g, u, set.hidden, set.dim)
      else
        run(gate, set.gate.tpe, 0L, 0L, g, g, set.hidden, set.dim)
        run(up, set.up.tpe, set.upAt, set.upAt, u, u, set.hidden, set.dim)
      activate
      run(down, set.down.tpe, set.downAt, set.downAt, y, y, set.dim, set.hidden)

  private def aligns(cols: Int, tpe: GgmlType): Boolean = cols % Warp == 0 && cols % tpe.blockElems == 0

  def eligible(set: DevExperts): Boolean =
    val ways = if kernels.wideExperts then kernels.fewGrouped.keySet else kernels.groupedK.keySet
    products.groupedK && aligns(set.dim, set.gate.tpe) && aligns(set.dim, set.up.tpe) && aligns(set.hidden, set.down.tpe) &&
      ways(set.gate.tpe) && ways(set.up.tpe) && ways(set.down.tpe)

  /** Only a fully resident pool can route and group without a host read. */
  def resident(set: DevExperts, slots: Long): Option[Layout] =
    if kernels.exact then Option.when(pairs(set))(Pairs)
    else if set.gate.tpe != GgmlType.MXFP4 then
      if !eligible(set) then None
      else choice(set, slots.toDouble / set.count).flatMap(plan(set, _))
    else for
      tile <- kernels.groupedMx if slots >= 24L * set.count && set.dim % Warp == 0 && set.hidden % Warp == 0
      if set.up.tpe == GgmlType.MXFP4 && set.down.tpe == GgmlType.MXFP4
      if products.allowsGroupedTiles(set.dim, set.hidden)
    yield Plan(mxRows, tile, tile, tile)

  private def few(average: Double): Method =
    Method.Group(if average <= 8 then 8 else if average <= 16 then 16 else MaxTileRows)

  // Wide inputs have no 64-slot kernel. Keep them in integer tiles if the
  // card did not have room for trials. Ordinary rows retain the host fallback.
  private def choice(set: DevExperts, average: Double): Option[Method] =
    val selected =
      if !eligible(set) then None
      else if products.forceGroupedK && !kernels.wideExperts then Some(Method.Group(kRows))
      else products.expertBatches.choice(set, average).orElse(Option.when(kernels.wideExperts)(few(average)))
    // Below half the smallest measured load, only keep an eight-row
    // winner. Wider tiles can do more padding work than useful work.
    selected.filter(method => average >= 4 || method == Method.Group(8))

  def host(set: DevExperts, average: Double, trial: Option[Method], hasBlas: Boolean): Option[Plan] =
    def fallback = if average <= MaxTileRows then few(average) else Method.Blas
    trial.orElse(choice(set, average)).orElse(Option.when(hasBlas)(fallback)).flatMap(plan(set, _))

  private def plan(set: DevExperts, method: Method): Option[Plan] =
    method match
      case Method.Blas => None
      case Method.Group(`kRows`) =>
        require(!kernels.wideExperts, "64-slot expert tiles require 8-bit inputs")
        val grid = kernels.groupedK
        Option.when(eligible(set))(Plan(kRows, grid(set.gate.tpe), grid(set.up.tpe), grid(set.down.tpe)))
      case Method.Group(rows) =>
        for
          gate <- kernels.fewGrouped.get(set.gate.tpe) if aligns(set.dim, set.gate.tpe) && aligns(set.dim, set.up.tpe) && aligns(set.hidden, set.down.tpe)
          up <- kernels.fewGrouped.get(set.up.tpe)
          down <- kernels.fewGrouped.get(set.down.tpe)
        yield Plan(rows, gate.forRows(rows), up.forRows(rows), down.forRows(rows))
