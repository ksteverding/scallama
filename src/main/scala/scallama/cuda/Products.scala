package scallama.cuda

import scallama.backend.Closing
import scallama.backend.Measuring
import scallama.cuda.Calibration.{Plan, Route}
import scallama.cuda.CudaBackend.DevWeight
import scallama.gguf.GgmlType

/** Multiplies weight matrices by the rows of a pass.
  *
  * A few rows go to the row-wise kernels, which are limited by how fast they read the weights.
  * A batch goes to the tensor-core products, which read the weights as they are stored. A large
  * batch goes to cuBLAS, for which weights and inputs are converted to float16. `calibrate`
  * measures where one route takes over from the other, for each matrix shape. It measures
  * once for weights whose float16 form is cached and once for weights that have to be decoded
  * for the batch. The same measurement says which weights' float16 forms are worth the spare
  * device memory. Until then, and for shapes it was not told about, only the row-wise kernels
  * and cuBLAS are used.
  *
  * @param gemmMinBatch fewest rows that count as a batch. Below it the row-wise kernels are
  *                     used without asking, and attention and experts take the same line.
  * @param tiledRows    if given, the most rows for which a batch goes to the tensor-core
  *                     products, in place of measuring
  * @param largerTilesFrom if given, the fewest rows of a weight matrix that may be multiplied
  *                     in the larger tiles (for tests that want one kind of tile)
  * @param only         a route to take for every batch for which it exists, in place of what
  *                     was measured
  * @param remembered   what was measured on this device in earlier runs, and where this run's
  *                     measurements are kept for the next
  * @param rowWarps     how many warps share a weight row in the row-wise integer kernels, in
  *                     place of what was measured (`RowSharing`)
  * @param rowTiles     the fewest input rows from which a product goes to the tensor cores in
  *                     tiles, in place of what was measured (more than eight: never)
  * @param throttled    whether the card is throttled by its power limit while serving (`PowerLimit`)
  * @param tried        whether what was tried while serving in an earlier run is taken
  *                     (`RowProducts`, `BatchRoutes`)
  * @param encoder      whether the caller issues packed encoder passes, where a cuBLAS call
  *                     never interrupts a captured decode graph.
  * @param adaptive     the comparison of the two sets while serving for a few requests, if it
  *                     is on (`Adaptive`). A number of warps or tiles asked for leaves nothing
  *                     to compare
  */
private final class Products(
    driver: Driver, memory: DeviceMemory, val kernels: Kernels, blas: Option[Cublas], gemmMinBatch: Int, tiledRows: Option[Int], largerTilesFrom: Option[Int], kept: DecodedWeights,
    only: Option[Route] = None, remembered: Option[Remembered] = None, rowWarps: Option[Int] = None, rowTiles: Option[Int] = None, throttled: Boolean = false,
    tried: Boolean = true, adaptive: Option[Adaptive] = None, halfRows: Option[Boolean] = None, split: Boolean = false, encoder: Boolean = false,
):
  import Kernels.{blocks, tileWords, LaidColumns, MaxGridY, MaxRowsPerPass, RowsPerBlock, TileRows, Warp}
  import Products.*
  import kernels.convert

  // Scratch memory, one block for each purpose, so that no kernel reads what another kernel is writing.
  val quantized = QuantizedInput(memory, kernels.codeBytes, kernels.operand(_, replace = true))
  // A weight matrix decoded to float16, for cuBLAS. It is decoded anew at every use, so a cache
  // that grows may take its memory. This does not hold for a split, whose passes the arena does
  // not see, nor for an encoder, whose workspace gives its operands back.
  private val decoded     = kernels.operand(DenseWorkspace.Operand.Temporary, replace = true, yielding = !split && !encoder)
  private val inputHalf   = kernels.operand(DenseWorkspace.Operand.HalfInput, replace = true) // the input batch as float16
  private val inputTiles  = kernels.operand(DenseWorkspace.Operand.Tiles, replace = true) // the 8-bit input batch laid out tile by tile
  // The larger tiles, split into parts where the card was faster that way.
  private[cuda] val deals = TileDeals(driver, memory, kernels, dealing = !encoder, remembered)

  /** Releases every replaceable operand at a failed pass or between passes when memory is short.
    */
  def discardEncoderOperands(): Unit =
    if encoder then Closing.inOrder(() => quantized.discard(), () => decoded.discard(), () => inputHalf.discard(), () => inputTiles.discard())

  /** The `n` rows of `x`, `cols` wide, in quantized form. */
  def quantize(x: DevPtr, n: Int, cols: Int): Quantized =
    val input = quantized(n, cols)
    kernels.quantize.launch(blocks(cols / Warp, RowsPerBlock), n, RowsPerBlock * Warp)(x, input.values, input.scales, input.sums, cols)
    input

  def isBatch(n: Int): Boolean = n >= gemmMinBatch

  // A grouped grid serves all the experts together, including the short tails. Trials on one
  // dense matrix do not include the cost of switching experts.
  def groupedK: Boolean = tiledRows.isEmpty && only.forall(r => r == Route.Tiled || r == Route.Laid)

  def forceGroupedK: Boolean = groupedK && only.isDefined

  /** The resident expert grid uses a full tile even for the last few inputs. Use it only when
    * the plan for a full tile selects this kernel family. A staged matrix never looks at the
    * pointer.
    */
  def allowsGroupedTiles(dim: Int, hidden: Int): Boolean =
    def accepts(rows: Int, cols: Int) =
      route(DevWeight(DevPtr.Null, GgmlType.MXFP4, rows, cols, staged = true), ExpertTiles.MxInputs) == Route.Laid
    tiledRows.isEmpty && accepts(dim, hidden) && (dim == hidden || accepts(hidden, dim))

  /** cuBLAS, for a pass of `n` rows that counts as a batch and where the library works. */
  def batched(n: Int): Option[Cublas] = blas.filter(_ => isBatch(n))

  /** The weights at `ptr` as float16: themselves, or decoded into scratch that the next call
    * reuses. This is for weights whose address may hold other weights later (experts in their
    * cache), and for measuring what a product costs together with its decoding.
    */
  def halfWeights(tpe: GgmlType, ptr: DevPtr, elems: Long): DevPtr =
    kernels.dequant.get(tpe).fold(ptr) { decoder =>
      val half = decoded(elems * 2)
      convert(decoder.kernel, ptr, half, elems, decoder.perThread)
      half
    }

  /** A model's weight as float16: itself, or its decoded form. The decoded form is kept where
    * there is memory for it, and decoded now where it is not kept yet.
    */
  private def half(w: DevWeight): DevPtr =
    val elems = w.rows.toLong * w.cols
    kernels.dequant.get(w.tpe).fold(w.ptr) { decoder =>
      def fill(at: DevPtr): Boolean =
        convert(decoder.kernel, w.ptr, at, elems, decoder.perThread)
        driver.submittingDirectly
      val slot = if w.staged then None else kept.place(w.ptr, elems * 2, fill)
      slot.fold(halfWeights(w.tpe, w.ptr, elems))(_._1)
    }

  private val unmeasured                                   = Plan.unmeasured(tiledRows.getOrElse(0))
  private var plans: Map[Shape, Plans]                     = Map.empty
  private var measured: Seq[(Shape, Calibration.Measured)] = Seq.empty
  private var detailed                                     = false
  // The timings a report shows when they are not the timings used to choose: every route, timed for the report.
  private val shown = scala.collection.mutable.HashMap.empty[Shape, Calibration.Measured]
  private var following                                    = 1
  val pass = ProductPass()
  def independentRows: Boolean = pass.independentRows

  /** What makes two steps the same to a device that is given them before the host launches them
    * (`Foresight`), in addition to their sequences: whether rows go by themselves, and the sets
    * being compared.
    */
  def passKind: PassKind = Products.passKind(independentRows, adapting)

  /** Runs `step`, a pass of `sequences` sequences with one row each. */
  def stepping[A](sequences: Int)(step: => A): A = adapting.fold(step)(_.stepping(sequences)(step))

  private val adapting = adaptive.filter(_ => rowWarps.isEmpty && rowTiles.isEmpty)
  private val rows   = RowProducts(driver, kernels, rowWarps, rowTiles, throttled, tried, adapting, halfRows, () => pass.checking)
  def singletonReport: String = rows.singletonReport
  def cappedPass: Boolean = rows.cappedPass

  private val pending = scala.collection.mutable.Set.empty[Shape]
  def complete: Boolean = rows.complete && pending.isEmpty
  private val trials = Trials(driver, kernels, remembered)
  val expertBatches = ExpertBatchTrials(driver, memory, trials, remembered, throttled, kernels.wideExperts, kernels.halves, kernels.fewGrouped.keySet)
  // The routes of batches tried while serving, and one weight of each measured shape, to ask
  // which route is current for it.
  private val atWork = BatchRoutes(remembered)
  private val weightOf = scala.collection.mutable.HashMap.empty[Shape, DevWeight]

  /** Runs a pass in which `batches` batches follow each other through every weight. A weight
    * decoded for the first of them is cached for the others. A batch within a long pass
    * may name a count of its own while it runs.
    */
  def repeating[A](batches: Int)(pass: => A): A =
    val outer = following
    following = batches
    try pass
    finally following = outer

  private def hasTiles(w: DevWeight): Boolean = kernels.tiled.contains(w.tpe) && w.cols % w.tpe.blockElems == 0
  private def hasLaid(w: DevWeight): Boolean  =
    largerTilesFrom.forall(w.rows >= _) && kernels.laid.contains(w.tpe) && kernels.toTiles.isDefined && w.cols % w.tpe.blockElems == 0

  // Each Q4_K row starts with a 16-byte header. The kernel reads 128 whole rows.
  private def hasHalfTiles(w: DevWeight, n: Int): Boolean =
    kernels.packedHalf.isDefined && w.tpe == GgmlType.Q4_K && w.rows % KernelRows.HalfTileRows == 0 && w.cols % 256 == 0 &&
      w.ptr.address % 16 == 0 && n <= MaxGridY * KernelRows.HalfTileInputs

  private val shortRoutes = new EncoderPassTrials.Routes[Shape, Route]
  def shortPass[A](n: Int)(pass: => A): A = shortRoutes.during(n)(pass)
  def encoderChoices(n: Int): Seq[EncoderPassTrials.Choice] =
    if !encoder || only.isDefined || tiledRows.isDefined || n < gemmMinBatch then Nil
    else measured.flatMap { (shape, _) =>
      weightOf.get(shape).filterNot(_.rowOnly).map { w =>
        val ways = Route.values.toVector.map(usable(w, n, _)).distinct
        EncoderPassTrials.Choice(s"$shape at $n rows", "load" +: ways.map(_.name), name =>
          shortRoutes.choose(shape, ways.find(_.name == name)))
      }
    }

  // Keep small batches of Qwen4, Gemma 4 MoE and Qwen3.5 MoE on their wide integer tiles, or, on
  // a card without wide integer tiles (before compute capability 8.0), on the wide integer rows
  // of the same formats. Float16 inputs moved Qwen4's prediction on short prompts past its
  // bound on a Quadro RTX 6000. Larger batches can amortize the cost of converting a dense
  // matrix to half precision.
  private[cuda] def rowsThrough(tpe: GgmlType): Int =
    val wideReader = kernels.few.contains(tpe) ||
      (!driver.hasIntegerTensorCores && KernelRows.wideTileFormats(kernels.extendedWide)(tpe) && kernels.integer.contains(tpe))
    if kernels.wideExperts && wideReader then 96 else 0

  /** The way to multiply `w` with `n` rows under the current pass: what was asked for, else
    * what was tried while serving, else the device's plan. A pass whose rows are computed the
    * same way whatever their number takes the integer tiles. Those tiles add in the same order
    * for every number of rows.
    */
  def route(w: DevWeight, n: Int): Route =
    if pass.alike && only.isEmpty && multipliesAlike(w) then usable(w, n, Route.Laid)
    else if w.rowOnly || independentRows || (n < gemmMinBatch && n <= MaxRowsPerPass) then Route.RowWise
    else if only.isEmpty && tiledRows.isEmpty && n <= rowsThrough(w.tpe) then Route.RowWise
    else
      val shape = Shape.of(w)
      def measured = plans.get(shape).fold(unmeasured)(of => if w.staged then of.fresh(1) else pass.plan(of, following, kept.holds(w.ptr)))
      usable(w, n, only.orElse(if encoder then shortRoutes.get(shape) else None).orElse(atWork.route(shape, n)).getOrElse(measured.route(n)))

  /** Whether `w` has integer tiles. A float16 matrix has none, and cuBLAS adds in an order that
    * depends on the number of rows. With qwen3:14b, whose value projections are such matrices, a
    * logit moved by up to 4.5 of 30.
    */
  def multipliesAlike(w: DevWeight): Boolean =
    !w.rowOnly && !only.exists(_.usesHalfInput) && (hasLaid(w) || hasTiles(w))

  /** `route` where it exists for `w` and `n` rows, else the route that takes its place. */
  private def usable(w: DevWeight, n: Int, route: Route): Route = route match
    case Route.Laid if hasLaid(w)                => Route.Laid
    case Route.Laid | Route.Tiled if hasTiles(w) => Route.Tiled
    case Route.HalfTiles if hasHalfTiles(w, n)   => Route.HalfTiles
    case Route.Laid | Route.Tiled | Route.HalfTiles => if batched(n).isDefined && kept.affords(w, kernels.dequant.contains(w.tpe), decoded) then Route.Float16 else Route.RowWise
    case Route.Float16 if batched(n).isEmpty || !kept.affords(w, kernels.dequant.contains(w.tpe), decoded) => Route.RowWise
    // Float16 weights with a few rows have a kernel that reads them once (`floats`).
    case Route.Float16 if !encoder && only.isEmpty && w.tpe == GgmlType.F16 && rows.halfTiles(n, w.cols).isDefined => Route.RowWise
    case other                                   => other

  /** The top experts can differ by less than one step of half precision. Keep both inputs of a
    * float router in float, even for a long prompt.
    */
  def router(x: DevPtr, n: Int, w: DevWeight, scores: DevPtr): Unit =
    if w.tpe != GgmlType.F32 then matmul(x, n, Seq(w -> scores))
    else routerGemm(n) match
      case Some(gemm) if !w.rowOnly => gemm.floatMatmul(w.ptr, w.rows, w.cols, x, n, scores)
      case _ => floatRows(x, n, Seq(w -> scores))

  private def routerGemm(n: Int): Option[Cublas] =
    batched(n).filter(_ => !independentRows && !only.contains(Route.RowWise))

  /** `out = x · wᵀ` for every `(w, out)`, with `x` of `n` rows; each by its fastest route. */
  def matmul(x: DevPtr, n: Int, products: Seq[Product]): Unit =
    val cols   = products.head(0).cols
    val routes = products.groupBy((w, _) => route(w, n))
    routes.get(Route.RowWise).foreach(rowWise(x, n, cols, _))
    if routes.contains(Route.Tiled) || routes.contains(Route.Laid) then
      val input = quantize(x, n, cols)
      routes.get(Route.Tiled).foreach(tiled(n, _)(input))
      routes.get(Route.Laid).foreach(laid(n, _)(input))
    if routes.contains(Route.Float16) || routes.contains(Route.HalfTiles) then
      val xHalf = halfInput(n, cols)
      convert(kernels.toHalf, x, xHalf, n.toLong * cols)
      for group <- routes.get(Route.HalfTiles); (w, out) <- group do packedHalf(w, xHalf, n, out)
      for group <- routes.get(Route.Float16); gemm <- blas; (w, out) <- group do gemm.halfMatmul(half(w), w.rows, w.cols, xHalf, n, out)

  /** Room for `n` rows of width `cols` in float16, to be filled by a kernel that converts while
    * it normalizes or activates.
    */
  def halfInput(n: Int, cols: Int): DevPtr = inputHalf(n.toLong * cols * 2)

  private def packedHalf(w: DevWeight, x: DevPtr, n: Int, out: DevPtr, adding: Boolean = false): Unit =
    require(x.address % 16 == 0, "Q4_K tiles need a 16-byte aligned half input")
    kernels.packedHalf.get.launch(w.rows / KernelRows.HalfTileRows, blocks(n, KernelRows.HalfTileInputs), TileThreads)(w.ptr, x, out, w.rows, w.cols, n, if adding then 1 else 0)

  /** Products that can share the same half input, even with different weight formats. */
  def float16(n: Int, products: Seq[Product]): Option[DevPtr => Unit] =
    val runs = products.flatMap((w, out) => halfProduct(n, w, out, route(w, n)))
    Option.when(runs.size == products.size)(input => runs.foreach(_(input)))

  private def halfProduct(n: Int, w: DevWeight, out: DevPtr, selected: Route, adding: Boolean = false): Option[DevPtr => Unit] =
    selected match
      case Route.HalfTiles => Some(x => packedHalf(w, x, n, out, adding))
      case Route.Float16 if !adding => blas.map(gemm => x => gemm.halfMatmul(half(w), w.rows, w.cols, x, n, out))
      case _               => None

  /** How `products` are multiplied with a pass of `n` rows once it is in quantized form, if all
    * of them are. Callers that quantize while they normalize or activate ask this first.
    */
  def integer(n: Int, products: Seq[Product]): Option[Quantized => Unit] =
    val cols = products.head(0).cols
    products.map((w, _) => route(w, n)).distinct match
      case Seq(Route.RowWise) if cols % Warp == 0 && products.forall((w, _) => kernels.integer.contains(w.tpe)) && (independentRows || n <= mostRows(products)) =>
        Some(input => rows.launches(n, input, products, independentRows))
      case tiles if tiles.forall(route => route == Route.Tiled || route == Route.Laid) =>
        val (larger, smaller) = products.partition((w, _) => route(w, n) == Route.Laid)
        Some { input =>
          if smaller.nonEmpty then tiled(n, smaller)(input)
          if larger.nonEmpty then laid(n, larger)(input)
        }
      case _ => None

  /** The most rows one launch of the kernels for a few rows can take, across all of `products`. */
  private def mostRows(products: Seq[Product]): Int = products.map((w, _) => rows.most(w)).min

  /** How `products` are multiplied with a pass of `n` rows that is present as floats and in
    * quantized form. This is used when all products go to the row-wise kernels, and some take
    * one form and some the other: a layer with float16 weights together with quantized ones.
    * The caller then makes both forms in one step.
    */
  def rowWiseBoth(n: Int, products: Seq[Product]): Option[(DevPtr, Quantized) => Unit] =
    val cols             = products.head(0).cols
    val (whole, floated) = products.partition((w, _) => kernels.integer.contains(w.tpe))
    Option.when(cols % Warp == 0 && whole.nonEmpty && floated.nonEmpty && (independentRows || n <= mostRows(whole)) && products.forall((w, _) => route(w, n) == Route.RowWise)) { (x, input) =>
      rows.launches(n, input, whole, independentRows)
      floats(x, n, cols, floated)
    }

  /** Products of weights that are multiplied as floats with `n` rows of floats. Exact K-quant
    * formats let a pair of inputs share the weights of four outputs. Float16 weights with
    * several rows go to the tensor cores and are read once for all of them, with the rows in
    * float16 as well (`few_f16`): for eight rows a third of the time, for four half of it.
    */
  private def floats(x: DevPtr, n: Int, cols: Int, products: Seq[Product]): Unit =
    val shared = if pass.floatsApart then None else rows.halfTiles(n, cols)
    val (tiles, apart) = products.partition((w, _) => w.tpe == GgmlType.F16 && shared.isDefined)
    for warps <- shared if tiles.nonEmpty do halfTiles(x, n, cols, tiles, warps)
    floatRows(x, n, apart)

  /** Float16 weights on the tensor cores, with sixteen weight rows per tile that `shared` warps share. */
  private def halfTiles(x: DevPtr, n: Int, cols: Int, products: Seq[Product], shared: Int): Unit =
    val xHalf = halfInput(n, cols)
    convert(kernels.toHalf, x, xHalf, n.toLong * cols)
    for (w, out) <- products do multiplyHalfTile(xHalf, n, w, out, shared)

  private def multiplyHalfTile(xHalf: DevPtr, n: Int, w: DevWeight, out: DevPtr, shared: Int): Unit =
    val kernel = kernels.fewHalf.get.forRows(n)
    kernel.launch(blocks(blocks(w.rows, RowProducts.TileRows), RowsPerBlock / shared), 1, RowsPerBlock * Warp)(w.ptr, xHalf, out, w.rows, w.cols, n, 0, shared)

  /** An activation can write the FP16 operand directly. */
  def preparedHalf(n: Int, w: DevWeight, out: DevPtr): Option[DevPtr => Unit] = route(w, n) match
    case Route.RowWise if !pass.floatsApart && w.tpe == GgmlType.F16 =>
      rows.halfTiles(n, w.cols).map(shared => x => multiplyHalfTile(x, n, w, out, shared))
    case selected => halfProduct(n, w, out, selected)

  /** Products of stored weights with FP32 activations, in the fixed reduction order. */
  private def floatRows(x: DevPtr, n: Int, products: Seq[Product]): Unit =
    for (w, out) <- products do
      if w.tpe == GgmlType.F16 && !pass.floatsApart && rows.halfStacked(n, w.cols) then kernels.halfRowsMatmul(w.ptr, x, out, w.rows, w.cols, n)
      else if w.tpe == GgmlType.BF16 && !pass.floatsApart && rows.bf16Stacked(n, w.rows, w.cols) then kernels.bf16RowsMatmul(w.ptr, x, out, w.rows, w.cols, n)
      else if n <= MaxGridY then kernels.floatMatmul(w.tpe, w.ptr, x, out, w.rows, w.cols, n, pass.floatsApart)
      else
        for first <- 0 until n by MaxGridY do
          kernels.floatMatmul(w.tpe, w.ptr, x.floats(first.toLong * w.cols), out.floats(first.toLong * w.rows), w.rows, w.cols, (n - first).min(MaxGridY), pass.floatsApart)

  private def launch(kernel: kernels.Kernel, gridX: Int, gridY: Int, threads: Int, input: Quantized, w: DevWeight, out: DevPtr, n: Int): Unit =
    kernel.launch(gridX, gridY, threads)(w.ptr, input.values, input.scales, input.sums, out, w.rows, w.cols, n)

  /** How the product of `w` with a pass of `n` rows in quantized form is added to what `into`
    * holds, where the row-wise integer kernels multiply it. Those kernels then add as they
    * write.
    */
  def integerAdding(n: Int, w: DevWeight, into: DevPtr): Option[Quantized => Unit] =
    Option.when(kernels.integer.contains(w.tpe) && route(w, n) == Route.RowWise && (independentRows || n <= rows.most(w)) && w.cols % Warp == 0) { input =>
      rows.launch(n, input, Seq((w, into)), adding = true, independent = independentRows)
    }

  /** Packed Q4_K tiles can add a residual directly. Library products must be safe to overwrite
    * when they refuse, so the caller adds their result separately.
    */
  def float16Adding(n: Int, w: DevWeight, into: DevPtr): Option[DevPtr => Unit] =
    halfProduct(n, w, into, route(w, n), adding = true)

  /** On the tensor cores: a block per `TileRows` weight rows and per tile of input rows. */
  private def tiled(n: Int, products: Seq[Product])(input: Quantized): Unit =
    for (w, out) <- products do
      val (kernel, inputs) = kernels.tiled(w.tpe).forRows(n)
      // At least TileThreads threads: extra threads beyond what a small tile multiplies with still help it copy.
      launch(kernel, blocks(w.rows, TileRows), blocks(n, inputs), Math.max(inputs * (TileRows / Warp), TileThreads), input, w, out, n)

  /** On the tensor cores in larger tiles: `DirectTiles` take the inputs as they are quantized.
    * K-quant formats that need input sums lay the inputs out once with `to_tiles`.
    */
  private def laid(n: Int, products: Seq[Product])(input: Quantized): Unit =
    val (direct, packed) = products.partition((w, _) => kernels.directTiles.takes(w.tpe, w.cols))
    for (w, out) <- direct do kernels.directTiles.launch(w, input, out, n)
    for (first, _) <- packed.headOption; toTiles <- kernels.toTiles do
      val cols        = first.cols
      val (_, inputs) = kernels.laid(first.tpe).forRows(n)
      val words       = blocks(n, inputs).toLong * blocks(cols, LaidColumns) * tileWords(inputs)
      val tiles       = inputTiles(words * 4)
      toTiles.launch(blocks(cols, LaidColumns), blocks(n, inputs), 256)(input.values, input.scales, input.sums, tiles, cols, n, inputs)
      for (w, out) <- packed do deals.launch(kernels.laid(w.tpe).forRows(n)._1, w, tiles, out, n, inputs, mayDeal = !pass.alike)

  /** A weight row to a warp or to a few warps, the right shape for decoding one or a few rows.
    * The integer kernels take all rows in one pass over the weights. The exact K-quant kernels
    * share weights across pairs of input rows.
    */
  private def rowWise(x: DevPtr, n: Int, cols: Int, products: Seq[Product]): Unit =
    val threads = RowsPerBlock * Warp
    val integer = cols % Warp == 0 && products.exists((w, _) => kernels.integer.contains(w.tpe))
    // The integer kernels take so many rows at most; larger batches go in slices.
    val slice = if integer && !independentRows then mostRows(products.filter((w, _) => kernels.integer.contains(w.tpe))) else n
    for first <- 0 until n by slice do
      val m          = Math.min(slice, n - first)
      val xSlice     = x.floats(first.toLong * cols)
      lazy val input = quantized(m, cols)
      if integer then kernels.quantize.launch(blocks(cols / Warp, RowsPerBlock), m, threads)(xSlice, input.values, input.scales, input.sums, cols)
      val (whole, floated) = products.map((w, out) => (w, out.floats(first.toLong * w.rows))).partition((w, _) => integer && kernels.integer.contains(w.tpe))
      if whole.nonEmpty then rows.launches(m, input, whole, independentRows)
      floats(xSlice, m, cols, floated)

  def calibrate(groups: Seq[Seq[(DevWeight, Int)]], measuring: Measuring, store: ExpertCache, mixtures: => ExpertFfn): Unit =
    val most = groups.flatten.map(_._2).maxOption.getOrElse(1)
    // Load the FP32 product before the expert pool takes the spare device memory.
    if store.registered then routerGemm(most).foreach(_.warmFloat())
    store.withTrialWeights(most)(samples => calibrate(groups ++ samples, measuring))
    if store.registered && only.isEmpty && groupedK && (kernels.wideExperts || kernels.groupedK.nonEmpty) then
      expertBatches.calibrate(store.fresh.filter(mixtures.eligible), measuring, n => batched(n).isDefined, store.deliver)(mixtures.trial)

  /** Measures where each route is the fastest for the shapes of weights that have a tensor-core
    * product, and multiplies accordingly from then on. Each weight comes with the most rows it
    * is multiplied with. Of the weights of one shape, one is measured, up to the most rows any
    * of them sees. A group is the set of weights a pass goes through before it reaches the
    * next (a layer's). `measuring` says whether every route is measured at every size for a
    * report, and whether what is found replaces what was kept.
    */
  def calibrate(groups: Seq[Seq[(DevWeight, Int)]], measuring: Measuring = Measuring.AsKept): Unit =
    val thorough = measuring.everything
    val weights = groups.flatten
    // The weights that meet batches are the ones whose decoded form is worth keeping.
    def decodedBytes(of: Seq[(DevWeight, Int)]): Seq[(DevWeight, Long)] =
      of.collect { case (w, rows) if !w.staged && !w.rowOnly && rows > MaxRowsPerPass && kernels.dequant.contains(w.tpe) => w -> 2L * w.rows * w.cols }
    val decodable = decodedBytes(weights)
    kept.expect(decodable.map(_(1)).sum)
    rows.calibrate(weights.map(_(0)), remembered, measuring, trials)(quantize)
    rows.calibrateFloatRows(weights.map(_(0)), remembered, again = measuring == Measuring.Anew, trials) { (w, x, out, n, stacked) =>
      if stacked && w.tpe == GgmlType.BF16 then kernels.bf16RowsMatmul(w.ptr, x, out, w.rows, w.cols, n)
      else if stacked then kernels.halfRowsMatmul(w.ptr, x, out, w.rows, w.cols, n)
      else kernels.floatMatmul(w.tpe, w.ptr, x, out, w.rows, w.cols, n, independentRows)
    }
    rows.calibrateHalf(weights.map(_(0)), remembered, again = measuring == Measuring.Anew, trials) { (w, x, out, n, tiles) =>
      tiles.fold(floatRows(x, n, Seq((w, out))))(halfTiles(x, n, w.cols, Seq((w, out)), _))
    }
    rows.compare()
    // A forced encoder route still uses measured costs to pin the same weights.
    val automatic = tiledRows.isEmpty && (only.isEmpty || encoder)
    if automatic || thorough then
      detailed = thorough
      val byShape = weights.filter { (w, rows) =>
        val library = blas.isDefined && (kernels.wideInputs || KernelRows.LowBitK(w.tpe) ||
          w.tpe == GgmlType.MXFP4 || (encoder && w.tpe == GgmlType.F16))
        !w.rowOnly && rows > MaxRowsPerPass.max(rowsThrough(w.tpe)) && (hasTiles(w) || hasLaid(w) || hasHalfTiles(w, rows) || library)
      }.groupBy((w, _) => Shape.of(w))
      // What an earlier run measured for a shape still holds, unless everything is asked for
      // again or the kinds of tile were chosen by hand.
      val known = remembered.filter(_ => largerTilesFrom.isEmpty)
      pending ++= byShape.keys
      measured = weights.map((w, _) => Shape.of(w)).distinct.flatMap { shape =>
        byShape.get(shape).filter(_ => rows.ready(shape.tpe, shape.cols)).flatMap { same =>
          val most = same.map(_(1)).max
          val what = s"product ${shape.tpe} ${shape.rows} ${shape.cols} $most"
          // For a report, everything is timed and shown, but choices are made from what was kept.
          def fresh(saved: Boolean): Calibration.Measured =
            val made = measure(same.map(_(0)), most, measuring, saved)
            if thorough then shown(shape) = made
            made
          known.filterNot(_ => measuring == Measuring.Anew).flatMap(_(what)).flatMap(Calibration.Measured.read) match
            case Some(before) =>
              if measuring == Measuring.ForReport then Trials.accepted(what)(fresh(saved = true)): Unit
              Some(shape -> before)
            case None => Trials.accepted(what) {
              val made = fresh(saved = false)
              known.foreach(_(what) = made.written)
              shape -> made
            }
        }
      }
      for (shape, _) <- measured; same <- byShape.get(shape) do
        pending -= shape
        val w = same.head(0)
        weightOf(shape) = if w.staged then w.copy(ptr = DevPtr.Null) else w
    // A later start runs no trials. The memory the trials took is given back before the cache
    // of decoded weights is sized, so that both starts place the same. A split plans with
    // these operands.
    if !split && !encoder then memory.settle()
    // Permanent places: for all weights if all fit, else for those where a byte saves the most
    // time. The part that goes round keeps room for the weights of one group.
    val (room, all) = kept.room
    val gains       = measured.map((shape, timings) => shape -> timings.gain(foreseen = !encoder)).toMap
    val ranked      = decodable.sortBy((w, bytes) => -gains.getOrElse(Shape.of(w), 0.0) / bytes)
    // (A group that the whole cache could not hold is not waited for: the output projection,
    // where it meets batches.)
    val group       = groups.map(decodedBytes(_).map(_(1)).sum * RoundMargin / 100).filter(_ <= room).maxOption
    val budget      = if room >= all then room else room - group.getOrElse(0L)
    val within      = ranked.scanLeft(0L)(_ + _(1)).tail
    if room >= all || gains.nonEmpty then kept.pin(ranked.zip(within).takeWhile(_(1) <= budget).map { case ((w, bytes), _) => w.ptr -> bytes })
    // A weight decoded for the first batch of several is cached for the others if the part that
    // goes round holds a group. If not, every batch pays for the whole decoding.
    // A comparison of two plans checks by this line that both ran with the same measurements.
    if encoder && sys.env.contains("SCALLAMA_ENCODER_PLAN") then
      val costs = Kept.key(measured.map((shape, m) => s"$shape ${m.written}")*)
      val pinned = weights.indices.filter(i => kept.holds(weights(i)._1.ptr))
      Console.err.println(s"encoder calibration costs=$costs pinned=${Kept.key(pinned.mkString(","))} bytes=${kept.forGood}")
    val shared = group.exists(room - kept.forGood >= _)
    if tried && remembered.isDefined && largerTilesFrom.isEmpty && automatic then atWork.installed(measured.map(_(0)), decodable, kept, shared)
    if tiledRows.isEmpty then useMeasurements(measured, shared)

  /** Installs the measured arithmetic plans. A group that fits can share one decoding across
    * its successive batches.
    */
  def useMeasurements(timings: Seq[(Shape, Calibration.Measured)], shared: Boolean): Unit =
    plans = timings.map { (shape, result) =>
      shape -> Plans(IArray.tabulate(MostBatches)(i => result.plan(if shared then 1.0 / (i + 1) else 1.0, foreseen = !encoder)), result.plan(0, foreseen = !encoder))
    }.toMap

  /** Times the routes on weights like `same`, all of one shape, for up to `rows` rows.
    *
    * A trial reads like real work, as in `RowProducts.measure`. Each product uses another of
    * the weights, so none comes from the card's cache, and the card is kept busy for a moment
    * first. A run has as many products as fill the size the trials use: one of a large matrix
    * and up to eight of a small one. A single product of a small matrix is mostly the wait for
    * its launch. Timed that way, the routes of a 0.6B model were closer to each other than that
    * wait differs from one time to the next, so its plan changed from start to start. The
    * float16 forms that cuBLAS multiplies are those of as many weights as a run has products.
    */
  private def measure(same: Seq[DevWeight], rows: Int, measuring: Measuring, saved: Boolean): Calibration.Measured =
    driver.temporary { alloc =>
      val w       = same.head
      val most    = Calibration.Ladder.find(_ >= rows).getOrElse(Calibration.Ladder.last)
      val elems   = w.rows.toLong * w.cols
      val queued  = if split || w.staged then 1 else trials.products(w.tpe.byteSize(elems))
      // A batch to multiply and room for the result, for the time of the measurement only.
      val x       = trials.input(most, w.cols, alloc)
      val out     = alloc(most.toLong * w.rows * 4)
      val turn    = Iterator.continually(same).flatten
      def product = Seq((turn.next(), out))
      // The float16 forms: the weights themselves, or decoded side by side into scratch.
      val forms = kernels.dequant.get(w.tpe).fold(same.take(queued).map(_.ptr)) { decoder =>
        val base = decoded(queued * elems * 2)
        (0 until queued).map { i =>
          convert(decoder.kernel, turn.next().ptr, base + i * elems * 2, elems, decoder.perThread)
          base + i * elems * 2
        }
      }
      val form              = Iterator.continually(forms).flatten
      val (apart, formsApart) = (trials.elsewhere(same.size * w.tpe.byteSize(elems), alloc), trials.elsewhere(forms.size * elems * 2, alloc))
      def seconds(between: Option[DevPtr])(one: => Unit): Double = trials.seconds(scallama.loop(queued)(_ => one), trials.away(between)) / queued
      // A product by a route, where the route exists for these weights.
      def launching(route: Route, n: Int): Option[() => Unit] = route match
        case Route.RowWise => Some(() => rowWise(x, n, w.cols, product))
        case Route.Tiled | Route.Laid =>
          Option.when(if route == Route.Laid then hasLaid(w) else hasTiles(w)) { () =>
            val input = quantized(n, w.cols)
            kernels.quantize.launch(blocks(w.cols / Warp, RowsPerBlock), n, RowsPerBlock * Warp)(x, input.values, input.scales, input.sums, w.cols)
            if route == Route.Laid then laid(n, product)(input) else tiled(n, product)(input)
          }
        case Route.HalfTiles =>
          Option.when(same.forall(hasHalfTiles(_, n))) { () =>
            val xHalf = halfInput(n, w.cols)
            convert(kernels.toHalf, x, xHalf, n.toLong * w.cols)
            packedHalf(turn.next(), xHalf, n, out)
          }
        case Route.Float16 =>
          blas.map { gemm => () =>
            val xHalf = halfInput(n, w.cols)
            convert(kernels.toHalf, x, xHalf, n.toLong * w.cols)
            gemm.halfMatmul(form.next(), w.rows, w.cols, xHalf, n, out)
          }
      trials.warm(rowWise(x, Calibration.Ladder.head, w.cols, product))
      deals.choose(w, most, measuring, saved, trials, queued, apart)(launching(Route.Laid, _))
      // Decoding is timed by itself: a pass finds the float16 form kept or has to make it.
      val decoding = kernels.dequant.get(w.tpe).fold(0.0)(decoder => seconds(apart)(convert(decoder.kernel, turn.next().ptr, forms.head, elems, decoder.perThread)))
      Calibration.compare(trials, queued, launching, route => trials.away(if route == Route.Float16 then formsApart else apart),
        decoding, most, measuring.everything, rowsThrough(w.tpe))
    }

  /** What the cache of decoded weights holds, for `describe`. */
  private def keeping: String =
    val (room, all) = kept.room
    f"decoded weights: ${kept.forGood / 1e9}%.2f of ${all / 1e9}%.2f GB kept for good, ${(room - kept.forGood) / 1e9}%.2f GB for the others in turn"

  /** The choices that can be tried while serving, how one of them is taken, and how what was
    * taken is kept: the ways for a few rows (`RowProducts`), and the routes of a larger batch
    * (`BatchRoutes`), unless the routes or the tiles were asked for.
    */
  def tunables: Seq[scallama.backend.Tunable] =
    val routes = Option.when(complete && only.isEmpty && tiledRows.isEmpty) {
      val shapes = measured.filter((shape, _) => weightOf.contains(shape))
      atWork.tunables(shapes, (shape, n) => Route.values.toSeq.map(usable(weightOf(shape), n, _)).distinct, (shape, n) => route(weightOf(shape), n))
    }
    if rows.complete then rows.tunables ++ routes.getOrElse(Seq.empty) else Seq.empty

  /** Takes a displayed choice and says whether a later pass can compute differently than before.
    * What is stored decides this, never what a pass would find cached now. A batch route
    * replaces the route taken before it or, where there was none, every plan of the shape. The
    * plan for decoded weights is among them unless their cache can hold none any more. Saying
    * yes too often costs a saved row; saying no once too often keeps a stale one.
    */
  def take(choice: scallama.backend.Tunable, way: String): Boolean =
    weightOf.keysIterator.find(BatchRoutes.said(_) == choice.what) match
      case None => rows.take(choice.what, choice.rows, way)
      case Some(shape) =>
        choice.ways.contains(way) && Route.values.find(_.described == way).exists { selected =>
          val w = weightOf(shape)
          val replaced = atWork.take(shape, choice.rows, selected)
          val reachable = plans.get(shape).fold(Seq(unmeasured))(_.reachable(cached = kept.mayHold))
          (1 to choice.rows).filter(BatchRoutes.covering(_).contains(choice.rows)).exists { n =>
            replaced.fold(reachable.map(_.route(n)))(Seq(_)).exists(route => usable(w, n, route) != usable(w, n, selected))
          }
        }

  def take(what: String, inputs: Int, way: String, trial: Boolean = false): Unit =
    if !atWork.take(what, inputs, way, measured.map(_(0))) then rows.take(what, inputs, way, trial): Unit

  def keepTaken(): Unit =
    rows.keepTaken(remembered)
    if tried && rowWarps.isEmpty && rowTiles.isEmpty then atWork.keep()

  /** What was measured: a line per shape and, after a thorough calibration, the timings. */
  def describe: Seq[String] =
    val family = kernels.q4Singleton match
      case Kernels.Q4Singleton.Canonical if kernels.wideInputs => "canonical, 16-bit inputs"
      case other => other.key
    val timings = measured.flatMap { (shape, result) =>
      val (fresh, decoded) = (result.plan(1, foreseen = !encoder), result.plan(0, foreseen = !encoder))
      val summary = s"${shape.tpe} ${shape.rows} x ${shape.cols}: ${fresh.described}" +
        (if decoded == fresh then "" else s"; with the weights at hand as float16: ${decoded.described}") + atWork.described(shape)
      val table =
        if !detailed then Seq.empty
        else
          ("        rows" + Route.values.map(route => f"${route.described}%30s").mkString) +:
            shown.getOrElse(shape, result).samples.groupBy(_.rows).toSeq.sortBy(_(0)).map { (rows, samples) =>
              f"  $rows%5d rows" + Route.values.map(route => samples.find(_.route == route).fold(f"${"-"}%30s")(s => f"${s.seconds * 1e3}%27.3f ms")).mkString
            } :+ f"  decoding the weights to float16: ${shown.getOrElse(shape, result).decoding * 1e3}%.3f ms (not in the float16 column)"
      summary +: table
    }
    s"Q4_K single-row kernels: $family" +: (timings ++ expertBatches.describe ++ rows.describe :+ trials.described :+ keeping)

private object Products:
  def passKind(independent: Boolean, adaptive: Option[Adaptive]): PassKind = PassKind(independent, adaptive.map(_.profiles))

  /** A weight and where its product goes. */
  type Product = (DevWeight, DevPtr)

  /** Signed codes with the scale and the sum of each group of 32. */
  final case class Quantized(values: DevPtr, scales: DevPtr, sums: DevPtr)

  /** The plans of a shape: for weights that have to be decoded, by how many batches then go
    * through them one after the other; and for weights whose float16 form is cached.
    */
  final case class Plans(byBatches: IArray[Plan], decoded: Plan):
    def fresh(batches: Int): Plan = byBatches(Math.clamp(batches, 1, byBatches.length) - 1)

    /** Every plan a pass can come to use, whatever is cached when it runs: a weight not held
      * now can be decoded a batch later, and one held now can lose its place.
      *
      * @param cached whether the cache of decoded weights may hold a weight at all, now or later
      */
    def reachable(cached: Boolean): Seq[Plan] = byBatches.toSeq ++ Option.when(cached)(decoded)

  /** The most batches of a pass that are told apart: a pass with more batches shares the decoding the same way. */
  private val MostBatches = 4

  /** What decides how long a product takes: the format and the size of the matrix. */
  final case class Shape(tpe: GgmlType, rows: Int, cols: Int)
  object Shape:
    def of(w: DevWeight): Shape = Shape(w.tpe, w.rows, w.cols)

  /** The fewest threads in a block of the tensor-core kernels. */
  val TileThreads = 256

  /** What the part of the cache that goes round is left, in percent of the decoded weights of
    * the largest group: a little more than they take, because the places are aligned.
    */
  private val RoundMargin = 105L
