package scallama.cuda

import java.lang.foreign.MemorySegment
import scala.annotation.threadUnsafe
import scallama.Run
import scallama.Sizes
import scallama.backend.Routes
import scallama.gguf.{GgmlType, TensorInfo}
import ExpertFfn.{afterAddresses, afterGroups, afterIndices, form}
import GroupedSlots.Group
import Kernels.{blocks, MaxGridY, MaxRowsPerPass, RowsPerBlock, Warp}
import Products.Quantized

/** Products for expert slots that the host groups by expert. These buffers also serve
  * the passes that the device groups itself.
  */
private final class GroupedExperts(driver: Driver, kernels: Kernels, products: Products, expertStore: ExpertCache, tiles: ExpertTiles)(
    expertTables: DeviceMemory#Scratch, expertInput: DeviceMemory#Scratch, expertGate: DeviceMemory#Scratch,
    expertUp: DeviceMemory#Scratch, expertOut: DeviceMemory#Scratch, expertHalf: DeviceMemory#Scratch,
):
  import kernels.convert
  private type Product = KernelRows.Experts[kernels.Kernel]
  private final case class IntegerProducts(gate: Product, up: Product, down: Product)

  /** Computes the products of one pass and their sum for each row. A partial pool can leave
    * some of the expert slots to the CPU.
    */
  def run(x: DevPtr, n: Int, set: DevExperts, used: Int, activation: Int, out: DevPtr, adding: Boolean)(
      picks: Routes, active: Array[Int], locate: Seq[Int] => Map[Int, DevPtr],
      prepared: Option[Quantized], candidate: Option[ExpertBatchTrials.Method]): Unit =
    Pass(x, n, set, used, activation, out, adding)(picks, active, locate, prepared, candidate).run()

  /** The products of one pass share the same groups, input rows and output buffers. The next
    * pass uses the same buffers, so a pass has to run before another one is made.
    */
  private final class Pass(
      x: DevPtr, n: Int, set: DevExperts, used: Int, activation: Int, out: DevPtr, adding: Boolean,
  )(
      picks: Routes, active: Array[Int], locate: Seq[Int] => Map[Int, DevPtr],
      prepared: Option[Quantized], candidate: Option[ExpertBatchTrials.Method],
  ):
    private val dim = set.dim
    private val hidden = set.hidden
    private val slots = active.length
    private val all = n * used
    private val layout = GroupedSlots(picks.experts, active, used)
    import layout.{served, slotOf, slotRow}

    private def integerProduct(t: TensorInfo): Option[Product] = kernels.integer.get(t.tpe).flatMap(_.experts)

    private val integer = (integerProduct(set.gate), integerProduct(set.up), integerProduct(set.down)) match
      case (Some(gate), Some(up), Some(down)) if hidden % Warp == 0 => Some(new IntegerProducts(gate, up, down))
      case _ => None
    private val mx = set.gate.tpe == GgmlType.MXFP4 && set.up.tpe == GgmlType.MXFP4 && set.down.tpe == GgmlType.MXFP4 && integer.isDefined
    private val measured = mx && !set.uncapped && served.exists(s => products.isBatch(s.until - s.from))

    // The host knows how many experts got slots. Reading that number back from the device
    // would serialize the entire layer.
    private val avgRows = if served.isEmpty then 0.0 else slots.toDouble / served.length
    private val blasBatched = products.batched(n)
    private val grid =
      if !mx && (products.isBatch(n) || candidate.isDefined) then tiles.host(set, avgRows, candidate, blasBatched.isDefined)
      else None
    private val useSmallInt = !mx && blasBatched.isDefined && grid.isEmpty && integer.isDefined && avgRows <= MaxRowsPerPass
    private val batched = blasBatched.filterNot(_ => mx || set.uncapped || grid.isDefined || useSmallInt)
    candidate match
      // Without tiles, an expert with at most eight rows uses the row kernels, and a larger one uses cuBLAS.
      case Some(ExpertBatchTrials.Method.Blas) => require(batched.isDefined || useSmallInt || set.uncapped, "missing cuBLAS product for grouped trial")
      case Some(tile) => require(grid.isDefined, s"missing tile for ${tile.label}")
      case None => ()

    // An exact partial pool needs only one live address. It uses the same permutations
    // and routing weights as a resident pool.
    private val exact = expertStore.placement(set) match
      case Some(stream: expertStore.ExactStream) => Some(stream)
      case _ => None
    private val paired = kernels.exact && exact.isEmpty && integer.isEmpty && batched.isEmpty && grid.isEmpty && ExpertTiles.pairs(set)
    private val groups = if exact.isDefined then Seq.empty else
      val address = locate(served.map(_.value))
      val perGroup =
        if paired then Kernels.PairInputs
        else if measured || batched.isDefined then Int.MaxValue
        else grid.fold(MaxRowsPerPass)(_.rows)
      for
        Run(expert, from, until) <- served
        first <- from until until by perGroup
      yield Group(address(expert), first, Math.min(perGroup, until - first))

    // The activation and the sum read bias addresses in group and router order respectively.
    // CPU slots point at a row of zeros and have no bias address.
    private val biased = set.bias.isDefined && groups.nonEmpty && slots == all
    private val longs = layout.descriptors(groups, biased)
    private val tables      = expertTables(all * (Group.Bytes + 32L))
    private val placeTable  = afterGroups(tables, groups.length)
    private val routerTable = if biased then afterAddresses(placeTable, slots) else placeTable
    private val rowTable    = afterAddresses(tables, longs.length)
    private val slotTable   = afterIndices(rowTable, slots)
    private val shareTable  = afterIndices(slotTable, all)
    val packed = GroupedExperts.packTables(longs, slotRow, slotOf, picks.weights, all)
    if packed.nonEmpty then driver.upload(tables, packed)

    private val g = expertGate(all.toLong * hidden * 4L)
    private val u = if set.ungated then g else expertUp(all.toLong * hidden * 4L)
    private val y = expertOut((all.toLong + 1) * dim * 4L)
    if slots < all then driver.zero(y.floats(slots.toLong * dim), dim * 4L)

    private def rowOffset(first: Int): Long = first.toLong * dim
    private def hiddenOffset(first: Int): Long = first.toLong * hidden

    // Only the thread launching this pass reads these rows. Gather on first use, after
    // the first streamed expert arrives, or skip the gather if the products use codes.
    @threadUnsafe private lazy val xs: DevPtr =
      val gathered = expertInput(all.toLong * dim * 4L)
      for first <- 0 until slots by MaxGridY do
        val m = Math.min(MaxGridY, slots - first)
        kernels.expertGather.launch(blocks(dim, 256), m, 256)(x, afterIndices(rowTable, first), gathered.floats(rowOffset(first)), dim)
      gathered

    def run(): Unit =
      if measured then measuredProducts()
      else grid match
        case Some(tile) => tiledProducts(tile)
        case None => batched match
          case Some(gemm) => halfProducts(gemm)
          case None => integer match
            case Some(k) => integerProducts(k)
            case None => exact match
              case Some(stream) => streamedProducts(stream)
              case None         => floatProducts()
      mixRows()

    private def biasRows(base: DevPtr, first: Int, m: Int, offset: Long, result: DevPtr, width: Int): Unit =
      if set.bias.isDefined then kernels.addBias.launch(blocks(m.toLong * width, 256), 1, 256)(
        result.floats(first.toLong * width), base + offset, m.toLong * width, width)

    private def activateInner(): Unit =
      if !biased && set.bias.isDefined then for Group(base, first, rows) <- groups do
        biasRows(base, first, rows, set.gateBiasAt, g, hidden)
        biasRows(base, first, rows, set.upBiasAt, u, hidden)
      tiles.activateRows(set, activation, slots, g, u, if biased then placeTable else DevPtr.Null)

    private val threads = RowsPerBlock * Warp
    private def quantizeRows(src: DevPtr, q: Quantized, rows: Int, cols: Int): Unit =
      val scaleStride = (cols / Warp) * 4L
      for first <- 0 until rows by MaxGridY do
        val m = Math.min(MaxGridY, rows - first)
        val start = first.toLong * cols
        val scaleOffset = first.toLong * scaleStride
        kernels.quantize.launch(blocks(cols / Warp, RowsPerBlock), m, threads)(
          src.floats(start), q.values + start * kernels.codeBytes, q.scales + scaleOffset, q.sums + scaleOffset, cols)

    // When several experts use a row, quantize the row once and permute its smaller
    // representation. A partial pool can have fewer expert slots than input rows.
    private def integerInputs(): Quantized =
      val q = products.quantized(all, Math.max(dim, hidden))
      if slots <= n && prepared.isEmpty then quantizeRows(xs, q, slots, dim)
      else
        val rows = prepared.getOrElse {
          val input = form(kernels, expertInput, n, dim)
          quantizeRows(x, input, n, dim)
          input
        }
        for first <- 0 until slots by MaxGridY do
          val m = Math.min(MaxGridY, slots - first)
          val offset = rowOffset(first)
          kernels.expertGatherForms.launch(blocks(dim / 16, 256), m, 256)(
            rows.values, rows.scales, rows.sums, afterIndices(rowTable, first), q.values + offset * kernels.codeBytes,
            q.scales.floats(offset / Warp), q.sums.floats(offset / Warp), dim)
      q

    private def activateQuantized(q: Quantized): Unit =
      if biased || set.bias.isEmpty then tiles.activate(set, activation, slots, g, u, q, placeTable)
      else
        activateInner()
        quantizeRows(g, q, slots, hidden)

    private def measuredProducts(): Unit =
      def matrix(base: DevPtr, t: TensorInfo) = CudaBackend.DevWeight(base, t.tpe, t.shape(1), t.cols, staged = true)
      for Group(base, first, m) <- groups do
        products.matmul(xs.floats(rowOffset(first)), m, Seq(matrix(base, set.gate) -> g.floats(hiddenOffset(first)),
          matrix(base + set.upAt, set.up) -> u.floats(hiddenOffset(first))))
      activateInner()
      for Group(base, first, m) <- groups do
        products.matmul(g.floats(hiddenOffset(first)), m, Seq(matrix(base + set.downAt, set.down) -> y.floats(rowOffset(first))))

    private def tiledProducts(tile: tiles.Grouped): Unit = tile match
      case halves: tiles.Float16Tiles => halves.multiply(set, tables, groups.length, x, rowTable, 0, slots, activation, g, u, y)
      case tile: tiles.Plan =>
        val q = integerInputs()
        tile.multiply(set, tables, groups.length, q, g, u, y)(activateQuantized(q))

    private def halfProducts(gemm: Cublas): Unit =
      val half = expertHalf(all.toLong * Math.max(dim, hidden) * 2L)
      convert(kernels.toHalf, xs, half, slots.toLong * dim)
      for Group(base, first, rows) <- groups do
        val in = half.halves(rowOffset(first))
        gemm.halfMatmul(products.halfWeights(set.gate.tpe, base, hidden.toLong * dim), hidden, dim, in, rows, g.floats(hiddenOffset(first)))
        gemm.halfMatmul(products.halfWeights(set.up.tpe, base + set.upAt, hidden.toLong * dim), hidden, dim, in, rows, u.floats(hiddenOffset(first)))
      if set.bias.isEmpty then kernels.gatedHalf.launch(blocks(slots.toLong * hidden, 256), 1, 256)(g, u, half, slots.toLong * hidden, activation)
      else
        activateInner()
        convert(kernels.toHalf, g, half, slots.toLong * hidden)
      for Group(base, first, rows) <- groups do
        gemm.halfMatmul(products.halfWeights(set.down.tpe, base + set.downAt, hidden.toLong * dim), dim, hidden, half.halves(hiddenOffset(first)), rows, y.floats(rowOffset(first)))

    private def integerProducts(k: IntegerProducts): Unit =
      import k.{gate, up, down}
      // One launch per product for all groups. A gate and up pair shares one launch when
      // they have the same format.
      val q = integerInputs()
      def runGrouped(kernel: kernels.Kernel, o0: Long, o1: Long, y0: DevPtr, y1: DevPtr, r: Int, c: Int, pair: Boolean): Unit =
        val b0 = blocks(r, RowsPerBlock)
        for first <- 0 until groups.length by MaxGridY do
          val m = Math.min(MaxGridY, groups.length - first)
          kernel.launch(if pair then 2 * b0 else b0, m, threads)(afterGroups(tables, first), o0, o1, q.values, q.scales, q.sums, y0, y1, r, c, b0)
      if set.gate.tpe == set.up.tpe then runGrouped(gate.grouped, 0L, set.upAt, g, u, hidden, dim, pair = !set.ungated)
      else
        runGrouped(gate.grouped, 0L, 0L, g, g, hidden, dim, pair = false)
        runGrouped(up.grouped, set.upAt, set.upAt, u, u, hidden, dim, pair = false)
      activateQuantized(q)
      runGrouped(down.grouped, set.downAt, set.downAt, y, y, dim, hidden, pair = false)

    private def streamedProducts(stream: expertStore.ExactStream): Unit =
      for Run(expert, from, until) <- served do
        val base = stream.address(set, expert, until - from)
        for first <- from until until by MaxRowsPerPass do
          val m = MaxRowsPerPass.min(until - first)
          val in = xs.floats(rowOffset(first))
          val gate = g.floats(hiddenOffset(first))
          val up = u.floats(hiddenOffset(first))
          kernels.floatMatmul(set.gate.tpe, base, in, gate, hidden, dim, m)
          if !set.ungated then kernels.floatMatmul(set.up.tpe, base + set.upAt, in, up, hidden, dim, m)
          biasRows(base, first, m, set.gateBiasAt, g, hidden)
          biasRows(base, first, m, set.upBiasAt, u, hidden)
          kernels.gated.launch(blocks(m.toLong * hidden, 256), 1, 256)(gate, up, m * hidden, activation)
          kernels.floatMatmul(set.down.tpe, base + set.downAt, gate, y.floats(rowOffset(first)), dim, hidden, m)
          biasRows(base, first, m, set.downBiasAt, y, dim)

    private def floatProducts(): Unit =
      def product(t: TensorInfo, at: Long, in: DevPtr, to: DevPtr, rows: Int, cols: Int): Unit =
        if paired then ExpertTiles.paired(kernels, t.tpe, tables, groups.size, at, in, to, rows, cols)
        else for Group(base, first, m) <- groups do
          kernels.floatMatmul(t.tpe, base + at, in.floats(first.toLong * cols), to.floats(first.toLong * rows), rows, cols, m)
      product(set.gate, 0L, xs, g, hidden, dim)
      if !set.ungated then product(set.up, set.upAt, xs, u, hidden, dim)
      activateInner()
      product(set.down, set.downAt, g, y, dim, hidden)

    private def mixRows(): Unit =
      if !biased && set.bias.isDefined then for Group(base, first, rows) <- groups do
        biasRows(base, first, rows, set.downBiasAt, y, dim)
      for first <- 0 until n by MaxGridY do
        val m = Math.min(MaxGridY, n - first)
        val slotOffset = first.toLong * used * 4L
        val biases = if biased then routerTable + 2 * slotOffset else DevPtr.Null
        tiles.mix(set, m, used, y, shareTable + slotOffset, slotTable + slotOffset, out.floats(rowOffset(first)), adding, biases)

private[cuda] object GroupedExperts:
  /** Packs descriptors, input-row indices, expert-slot indices and routing weights into one
    * contiguous 32-bit array matching `tables`, `rowTable`, `slotTable` and `shareTable`.
    */
  def packTables(longs: Array[Long], slotRow: Array[Int], slotOf: Array[Int], weights: Array[Float], all: Int): Array[Int] =
    val slots = slotRow.length
    val words = longs.length * 2
    val packed = new Array[Int](words + slots + Sizes.elements(2, all))
    val dst = MemorySegment.ofArray(packed)
    if longs.nonEmpty then MemorySegment.copy(MemorySegment.ofArray(longs), 0L, dst, 0L, longs.length * 8L)
    if slots > 0 then System.arraycopy(slotRow, 0, packed, words, slots)
    if all > 0 then
      System.arraycopy(slotOf, 0, packed, words + slots, all)
      MemorySegment.copy(MemorySegment.ofArray(weights), 0L, dst, (words + slots + all).toLong * 4L, all * 4L)
    packed
