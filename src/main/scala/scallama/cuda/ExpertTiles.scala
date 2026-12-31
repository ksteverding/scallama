package scallama.cuda

import scallama.gguf.GgmlType
import KernelRows.HalfExperts
import Kernels.{blocks, MaxGridY, MaxTileRows, RowsPerBlock, TileRows, Warp}
import Products.Quantized

/** Products over groups of expert slots that belong to the same expert.
  * A group has a base address, the first expert slot it covers and a count of slots.
  * Either the router kernel or the host can write this table. Both split an expert
  * into as many groups as it takes to cover its rows.
  */
private final class ExpertTiles(val kernels: Kernels, products: Products):
  import kernels.Kernel
  import ExpertBatchTrials.Method
  import ExpertTiles.{SliceSlots, KInputs}

  /** The bias addresses are in the same order as the activation rows. Small
    * batches routed on the device may instead pass one group descriptor per expert slot.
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
        val rows = if groups == DevPtr.Null then groups else groups + first * GroupedSlots.Group.Bytes
        kernels.expertGatedQuantize.launch(grid, n, 256)(gate, up, values, scales, sums, width, activation, bases + first * 8L, rows, set.gateBiasAt, set.upBiasAt)
      else kernels.gatedQuantize.launch(grid, n, 256)(gate, up, values, scales, sums, width, activation)

  /** Adds biases from addresses in group order, where the bias has not already been added. */
  def activateRows(set: DevExperts, activation: Int, slots: Int, g: DevPtr, u: DevPtr, bases: DevPtr): Unit =
    val hidden = set.hidden
    if set.bias.isDefined && bases != DevPtr.Null then for first <- 0 until slots by MaxGridY do
      val offset = first.toLong * hidden
      kernels.expertGatedBias.launch(blocks(hidden, 256), Math.min(MaxGridY, slots - first), 256)(
        g.floats(offset), u.floats(offset), hidden, activation, bases + first * 8L, set.gateBiasAt, set.upBiasAt)
    else kernels.gated.launch(blocks(slots.toLong * hidden, 256), 1, 256)(g, u, slots * hidden, activation)

  /** A null table of bias addresses means any biases were already added per group. */
  def mix(set: DevExperts, n: Int, used: Int, y: DevPtr, shares: DevPtr, places: DevPtr, out: DevPtr, adding: Boolean, bases: DevPtr): Unit =
    val add = if adding then 1 else 0
    val dim = set.dim
    if bases != DevPtr.Null && set.bias.isDefined then
      kernels.expertMixBias.launch(blocks(dim, 256), n, 256)(y, shares, places, out, dim, used, add, bases, set.downBiasAt)
    else kernels.expertMix.launch(blocks(dim, 256), n, 256)(y, shares, places, out, dim, used, add)

  sealed trait Layout:
    def rows: Int
    /** The number of expert slots that a pass of `slots` handles at a time when its results may be mixed in parts. */
    def slice(slots: Int): Int = slots
    /** Whether it produces the sum of a row's experts instead of each expert's own result. */
    def mixes: Boolean = false
  sealed trait Grouped extends Layout

  case object Pairs extends Layout:
    val rows = Kernels.PairInputs

  final class Plan(val rows: Int, gate: Kernel, up: Kernel, down: Kernel) extends Grouped:
    /** The gate and up products read the same quantized input. After both products,
      * the activation writes over that input for the down product.
      */
    def multiply(set: DevExperts, groups: DevPtr, count: Int, q: Quantized, g: DevPtr, u: DevPtr, y: DevPtr)(activate: => Unit): Unit =
      def run(k: Kernel, format: GgmlType, a: Long, b: Long, first: DevPtr, second: DevPtr, height: Int, cols: Int): Unit =
        // With many active groups, the 16-bit Q4_K and Q5_K tiles already have enough
        // work to fill the device. Q6_K at eight rows and Q8_0 benefit from a second warp.
        val split = if kernels.wideExperts then (format == GgmlType.Q6_K && rows == 8) || format == GgmlType.Q8_0 else rows <= 16
        val share = if split && cols >= 512 then 2 else 1
        val inner = blocks(height, if rows <= MaxTileRows then RowsPerBlock / share * RowProducts.TileRows else TileRows)
        val grid = if a == b then inner else 2 * inner
        for start <- 0 until count by MaxGridY do
          val n = Math.min(MaxGridY, count - start)
          val table = groups + start * GroupedSlots.Group.Bytes
          if format == GgmlType.MXFP4 then k.launch(grid, n, 256)(table, a, b, q.values, q.scales, first, second, height, cols, inner)
          else k.launch(grid, n, 256)(table, a, b, q.values, q.scales, q.sums, first, second, height, cols, inner, share)
      if set.gate.tpe == set.up.tpe then run(gate, set.gate.tpe, 0L, set.upAt, g, u, set.hidden, set.dim)
      else
        run(gate, set.gate.tpe, 0L, 0L, g, g, set.hidden, set.dim)
        run(up, set.up.tpe, set.upAt, set.upAt, u, u, set.hidden, set.dim)
      activate
      run(down, set.down.tpe, set.downAt, set.downAt, y, y, set.dim, set.hidden)

  /** Products in float16. A few experts have most rows of a prompt and many have some, so there
    * may be a tile for the small groups in addition to the tile for the others.
    */
  final class Float16Tiles(tiles: Seq[Int], gate: HalfExperts[Kernel], up: HalfExperts[Kernel], down: HalfExperts[Kernel]) extends Grouped:
    val rows: Int = tiles.last
    // The scratch of a pass does not grow beyond the scratch for that many expert slots.
    override def slice(slots: Int): Int = slots.min(SliceSlots)
    override def mixes: Boolean = true

    /** Multiplies the expert slots at places [lo, hi) in the groups' order. No group lies on both
      * sides of lo or of hi, and place `i` reads row `rowOf(i)` of `x`. The operands hold only these places.
      */
    def multiply(set: DevExperts, groups: DevPtr, count: Int, x: DevPtr, rowOf: DevPtr, lo: Int, hi: Int, activation: Int, g: DevPtr, u: DevPtr, y: DevPtr): Unit =
      import set.{dim, hidden}
      val slots = hi - lo
      val inputs = products.quantized(slots, dim.max(hidden)).values // each float16 takes two bytes, like a wide code
      for first <- 0 until slots by MaxGridY do
        gate.inputs.launch(blocks(dim, 256), Math.min(MaxGridY, slots - first), 256)(x, rowOf + (lo + first) * 4L, inputs.halves(first.toLong * dim), dim)
      def run(k: HalfExperts[Kernel], a: Long, b: Long, first: DevPtr, second: DevPtr, height: Int, cols: Int): Unit =
        val inner = blocks(height, TileRows)
        def placed(results: DevPtr) = results.floats(-lo.toLong * height)
        for (tile, least) <- tiles.zip(1 +: tiles.map(_ + 1)); start <- 0 until count by MaxGridY do
          k.byRows(tile).launch(if a == b then inner else 2 * inner, Math.min(MaxGridY, count - start), 256)(
            groups + start * GroupedSlots.Group.Bytes, a, b, inputs.halves(-lo.toLong * cols), placed(first), placed(second), height, cols, inner, least, lo, hi)
      if set.gate.tpe == set.up.tpe then run(gate, 0L, set.upAt, g, u, hidden, dim)
      else
        run(gate, 0L, 0L, g, g, hidden, dim)
        run(up, set.upAt, set.upAt, u, u, hidden, dim)
      kernels.gatedHalf.launch(blocks(slots.toLong * hidden, 256), 1, 256)(g, u, inputs, slots.toLong * hidden, activation)
      run(down, set.downAt, set.downAt, y, y, dim, hidden)

    /** Does the same for all expert slots of `n` rows, `slice` at a time, and mixes their results into `out`. */
    def sliced(set: DevExperts, groups: DevPtr, count: Int, x: DevPtr, rowOf: DevPtr, slotOf: DevPtr, shares: DevPtr, n: Int, used: Int, slice: Int,
        activation: Int, g: DevPtr, u: DevPtr, y: DevPtr, out: DevPtr): Unit =
      for lo <- 0 until n * used by slice do
        val hi = (n * used).min(lo + slice)
        multiply(set, groups, count, x, rowOf, lo, hi, activation, g, u, y)
        gate.mix.launch(blocks(set.dim, 256), n, 256)(y, shares, slotOf, out, set.dim, used, lo, hi)

  private def aligns(cols: Int, tpe: GgmlType): Boolean = cols % Warp == 0 && cols % tpe.blockElems == 0

  def eligible(set: DevExperts): Boolean =
    val ways = if kernels.wideExperts then kernels.fewGrouped.keySet else kernels.groupedK.keySet
    products.groupedK && aligns(set.dim, set.gate.tpe) && aligns(set.dim, set.up.tpe) && aligns(set.hidden, set.down.tpe) &&
      ways(set.gate.tpe) && ways(set.up.tpe) && ways(set.down.tpe)

  /** Only a fully resident pool can route and group without a host read. */
  def resident(set: DevExperts, slots: Long): Option[Layout] =
    if kernels.exact then Option.when(ExpertTiles.pairs(set))(Pairs)
    else if set.gate.tpe != GgmlType.MXFP4 then
      if !eligible(set) then None
      else choice(set, slots.toDouble / set.count).flatMap(plan(set, _))
    else for
      tile <- kernels.groupedMx if slots >= 24L * set.count && set.dim % Warp == 0 && set.hidden % Warp == 0
      if set.up.tpe == GgmlType.MXFP4 && set.down.tpe == GgmlType.MXFP4
      if products.allowsGroupedTiles(set.dim, set.hidden)
    yield Plan(ExpertTiles.MxInputs, tile, tile, tile)

  /** The layout for a batch of `slots` expert slots. Its `distinct` experts all have an address
    * on the card for this pass, though not to stay there.
    */
  def batch(set: DevExperts, slots: Int, distinct: Int, hasBlas: Boolean): Option[Layout] =
    if set.gate.tpe == GgmlType.MXFP4 then resident(set, slots) else host(set, slots.toDouble / distinct, None, hasBlas)

  /** Whether the card can choose and group for such a batch. For MXFP4 experts, it finds the
    * biases by the same addresses.
    */
  def groupsMissing(set: DevExperts, slots: Long): Boolean = !kernels.exact &&
    (if set.gate.tpe == GgmlType.MXFP4 then resident(set, slots).isDefined else set.bias.isEmpty && eligible(set))

  private def few(set: DevExperts, average: Double): Method =
    if average > 8 && kernels.usesFloat16(set) then Method.Half(Seq(KernelRows.DefaultHalfTile))
    else Method.Group(if average <= 8 then 8 else if average <= 16 then 16 else MaxTileRows)

  // Wide inputs have no 64-slot kernel. If the card did not have room for trials, they still
  // take tiles (`few`): float16 tiles above eight rows per expert where the formats have them,
  // else integer tiles. Ordinary rows keep the host fallback.
  private def choice(set: DevExperts, average: Double): Option[Method] =
    val selected =
      if !eligible(set) then None
      else if products.forceGroupedK && !kernels.wideExperts then Some(Method.Group(KInputs))
      else products.expertBatches.choice(set, average).orElse(Option.when(kernels.wideExperts)(few(set, average)))
    // Below half of the smallest measured load, keep only an eight-row winner.
    // Wider tiles can do more padding work than useful work.
    selected.filter(method => average >= 4 || method == Method.Group(8))

  def host(set: DevExperts, average: Double, trial: Option[Method], hasBlas: Boolean): Option[Grouped] =
    def fallback = if average <= MaxTileRows || set.uncapped then few(set, average) else Method.Blas
    trial.orElse(choice(set, average)).orElse(Option.when(hasBlas)(fallback)).flatMap(plan(set, _))

  private def plan(set: DevExperts, method: Method): Option[Grouped] =
    method match
      case Method.Blas => None
      case Method.Half(tiles) =>
        val of = kernels.halfExperts
        Option.when(kernels.usesFloat16(set))(Float16Tiles(tiles, of(set.gate.tpe), of(set.up.tpe), of(set.down.tpe)))
      case Method.Group(KInputs) =>
        require(!kernels.wideExperts, "64-slot expert tiles require 8-bit inputs")
        val grid = kernels.groupedK
        Option.when(eligible(set))(Plan(KInputs, grid(set.gate.tpe), grid(set.up.tpe), grid(set.down.tpe)))
      case Method.Group(rows) =>
        for
          gate <- kernels.fewGrouped.get(set.gate.tpe) if aligns(set.dim, set.gate.tpe) && aligns(set.dim, set.up.tpe) && aligns(set.hidden, set.down.tpe)
          up <- kernels.fewGrouped.get(set.up.tpe)
          down <- kernels.fewGrouped.get(set.down.tpe)
        yield Plan(rows, gate.forRows(rows), up.forRows(rows), down.forRows(rows))

private object ExpertTiles:
  inline val KInputs = 64 // two column groups in grouped_k
  /** Input rows in a full grouped_mxfp4 tile, the second dimension of async_nib. */
  inline val MxInputs = 128
  /** The expert slots that a pass multiplies at a time in float16: those of 1,024 rows with eight experts each. */
  val SliceSlots = 8192

  /** Whether all matrices of `set` have FP32 products for groups of one or two rows. */
  def pairs(set: DevExperts): Boolean =
    set.dim >= Kernels.PairOutputs && set.hidden >= Kernels.PairOutputs &&
      Seq(set.gate, set.up, set.down).forall(t => KernelRows.PairFormats.contains(t.tpe))

  /** The FP32 products of `count` groups with the matrices at `offset` from their addresses, by the
    * same arithmetic as the plain kernels. The table takes rows in pairs, or a single row where
    * an expert has an odd count.
    */
  def paired(kernels: Kernels, tpe: GgmlType, groups: DevPtr, count: Int, offset: Long, x: DevPtr, y: DevPtr, rows: Int, cols: Int): Unit =
    val kernel = kernels.expertPairs(tpe)
    val outputs = if tpe == GgmlType.MXFP4 then 1 else Kernels.PairOutputs
    val grid = blocks(rows, Kernels.PairWarps * outputs)
    for first <- 0 until count by MaxGridY do
      val n = Math.min(MaxGridY, count - first)
      kernel.launch(grid, n, Kernels.PairWarps * Warp)(groups + first * GroupedSlots.Group.Bytes, offset, x, y, rows, cols)
