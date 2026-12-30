package scallama.cuda

import scallama.backend.{Measuring, MemoryFault, Tunable}
import scallama.cuda.CudaBackend.DevWeight
import scallama.cuda.Products.{Product, Quantized}
import scallama.gguf.GgmlType

/** Integer products read each weight once for up to eight input rows or up to
  * thirty-two in a tile. Qwen4 can use several tiles of 16-bit inputs per launch.
  *
  * One warp, or as many warps as were found best for the width, takes a weight row and
  * multiplies it with every input row.
  * Or the tensor cores take sixteen weight rows and all the input rows in one instruction
  * (`few_*` in `tensor.cu`). Either way a launch takes up to three matrices of one format
  * and width (the queries, keys and values of a layer; its gate and up projections). Which
  * way is measured for every format and width when a model is loaded (`RowSharing`).
  *
  * @param fixed     how many warps share a row, instead of the measured number; nothing
  *                  goes to the tensor cores then unless `tilesFrom` says so
  * @param tilesFrom from how many input rows on a product goes to the tensor cores,
  *                  instead of the measured number (more than eight: never)
  * @param throttled whether the card is throttled by its power limit while serving:
  *                  then some choices come from a preset, where a measurement at load
  *                  misleads
  * @param tried     whether what an earlier run tried while serving (`scallama tune`)
  *                  is taken instead of what is measured at load or the presets say
  * @param adaptive  the comparison of the two sets while serving, if it is on: then
  *                  both are measured, and a step of several sequences takes the one it
  *                  names
  */
private final class RowProducts(driver: Driver, kernels: Kernels, fixed: Option[Int], tilesFrom: Option[Int], throttled: Boolean, tried: Boolean = true,
                                adaptive: Option[Adaptive] = None, halfRows: Option[Boolean] = None, checking: () => Boolean = () => false):
  import Kernels.{blocks, MaxGridY, MaxRowsPerPass, MaxTileRows, RowsPerBlock, Warp}
  import RowProducts.*
  import RowPlans.rowsOf
  import RowSharing.Way

  private val tileWarps = sys.env.get("SCALLAMA_ROW_TILE_WARPS").filter(_.nonEmpty).map { raw =>
    require(tilesFrom.isDefined, "SCALLAMA_ROW_TILE_WARPS needs SCALLAMA_ROW_TILES")
    raw.toIntOption.filter(RowSharing.TileWarps.contains).getOrElse(throw IllegalArgumentException(s"Expected 1, 2, 4 or 8 tile warps, got '$raw'"))
  }

  private val plans = RowPlans(throttled, adaptive, fixed, tilesFrom, tileWarps,
    if kernels.wideInputs then KernelRows.wideTileFormats(kernels.extendedWide) else Kernels.FewNames.contains)
  // A later batch trial must not price the row route using a temporary fallback.
  private val missing = scala.collection.mutable.Set.empty[(GgmlType, Int)]
  def complete: Boolean = missing.isEmpty
  def ready(tpe: GgmlType, cols: Int): Boolean = !missing(tpe -> cols)

  // The number of input rows from which float16 weights of a width go to tiles, where measured.
  private val halfFrom = scala.collection.mutable.HashMap.empty[Int, Int]
  // The numbers of input rows from which float16 or bfloat16 weights of a width go to
  // multi-row kernels, where measured.
  private val halfRowsFrom = scala.collection.mutable.HashMap.empty[Int, Int]
  private val bf16RowsFrom = scala.collection.mutable.HashMap.empty[Int, Int]
  // What a calibration that was asked for again timed, for its report: the way, the number
  // of input rows, and the seconds of one launch.
  private val timed = scala.collection.mutable.HashMap.empty[(GgmlType, Int), Seq[(Way, Int, Double)]]

  /** Launches `products` of one width with `n` rows. Products of one format go in one
    * launch, three at a time, which saves the time between two launches.
    */
  def launches(n: Int, input: Quantized, products: Seq[Product], independent: Boolean): Unit =
    products.headOption.foreach { (first, _) =>
      // A single matrix and the usual QKV and gate/up pairs already
      // form a launch. Only mixed formats or longer lists need grouping.
      if products.sizeIs <= Joined && products.forall(_._1.tpe == first.tpe) then
        launch(n, input, products, adding = false, independent = independent)
      else
        val (same, others) = products.partition(_._1.tpe == first.tpe)
        same.grouped(Joined).foreach(launch(n, input, _, adding = false, independent = independent))
        launches(n, input, others, independent)
    }

  /** Up to three products of one format and width with `n` rows. The sums go to each
    * product's output or, with `adding`, are added to what is there. `as` names a way in
    * place of the best one, for measuring.
    */
  def launch(n: Int, input: Quantized, products: Seq[Product], adding: Boolean, as: Option[Way] = None, independent: Boolean = false): Unit =
    for (first, _) <- products.headOption; byRows <- kernels.integer.get(first.tpe) do
      // The rows of a check share one launch, which takes the way for one row. So their sums
      // are the same to the bit as those of one row alone.
      def measured = as.getOrElse(plans.way(first.tpe, first.cols, if checking() then 1 else n, independent, canonicalQ4(first.tpe)))
      val (selected, tile) =
        if independent || as.isDefined || !acrossTiles(first.tpe) then measured -> (if independent then 1 else n)
        else
          def tiles(least: Int) = wideTiles(n, products.iterator.map(_._1.rows.toLong).sum, driver.multiprocessors, least)
          if n > MaxRowsPerPass then tiles(1)
          else measured match
            case Way.Tiles(warps) if !plans.tuned(first.tpe, first.cols, n) => tiles(warps)
            case other => other -> n
      // In a stable decode pass, grid.y assigns a single-row reduction to each input.
      // Keep its physical row sharing. A tile override applies only to ordinary passes.
      // A check does the same for 16-bit inputs and Q4_0, where the kernels for several rows add
      // in another order than the kernel for one.
      val apart = independent || (selected match
        case Way.Tiles(_) if kernels.few.contains(first.tpe) => false
        case _ => checking() && kernels.wideInputs && first.tpe == GgmlType.Q4_0)
      // This tuple holds the kernel, the weight rows and threads of one block, the warps
      // that share a row or a tile, and whether the kernel receives the number of input rows.
      val (kernel, rows, threads, shared, counted) = (selected, kernels.few.get(first.tpe)) match
        case (Way.Tiles(warps), Some(tiles)) =>
          val shared = Math.min(warps, Math.max(1, first.cols / 256))
          val held   = RowsPerBlock / shared
          (tiles.forRows(tile), held * TileRows, held * shared * Warp, shared, true)
        case (byRow, _) =>
          // A stack of weight rows multiplies the number of rows a block takes by the
          // number of rows in the stack.
          val inputs = if apart then 1 else n
          val (kernel, warps, stack) = byRow match
            case Way.Groups(w) if inputs == 1 => (byRows.singletonGroups.getOrElse(throw IllegalArgumentException(s"No single-row group kernel for ${first.tpe}")), w, 1)
            case Way.Rows(w)             => (byRows.forRows(inputs), w, 1)
            case Way.Stacked(w, k) if inputs > 1 && byRows.stacked.contains(k) => (byRows.forRows(inputs, k), w, k)
            case _                       => (byRows.forRows(inputs), 1, 1)
          val shared = Math.min(warps, kernel.maxBlockThreads / Warp)
          val held   = RowSharing.rowsOfBlock(shared)
          (kernel, held * stack, held * shared * Warp, shared, false)
      // Unused product entries repeat a valid address with zero rows. Only the
      // tensor-core entry takes the number of input rows as an argument.
      val size = products.size
      val (w0, y0) = products.head
      val (w1, y1) = if size > 1 then products(1) else products.head
      val (w2, y2) = if size > 2 then products(2) else products.head
      val rows1 = if size > 1 then w1.rows else 0
      val rows2 = if size > 2 then w2.rows else 0
      val blocks0 = blocks(w0.rows, rows)
      val blocks1 = blocks(rows1, rows)
      val grid = blocks0 + blocks1 + blocks(rows2, rows)
      val batches = if apart then n else if counted then blocks(n, tile) else 1
      val add = if adding then 1 else 0
      if counted then
        kernel.launch(grid, batches, threads)(w0.ptr, w1.ptr, w2.ptr, y0, y1, y2, w0.rows, rows1, rows2,
          blocks0, blocks1, input.values, input.scales, input.sums, first.cols, n, add, shared)
      else
        kernel.launch(grid, batches, threads)(w0.ptr, w1.ptr, w2.ptr, y0, y1, y2, w0.rows, rows1, rows2,
          blocks0, blocks1, input.values, input.scales, input.sums, first.cols, add, shared)

  // Whether one launch takes a whole batch in tiles. Each row of blocks then takes several inputs
  // (`wideTiles`). The quantization launch before it still needs one grid row for each input.
  private def acrossTiles(tpe: GgmlType): Boolean =
    kernels.wideExperts && fixed.isEmpty && tilesFrom.isEmpty && kernels.few.contains(tpe)

  /** The most input rows a launch takes for `w`. Where one launch takes a whole batch
    * (`acrossTiles`), only the grid limits it. When products of several rows go to tiles, this
    * is as many rows as a warp has tiles of inputs for. Otherwise it is the eight rows of the
    * row-wise kernels.
    */
  def most(w: DevWeight): Int =
    if acrossTiles(w.tpe) then MaxGridY
    else if fixed.isEmpty && tilesFrom.isEmpty then plans.chosen(w.tpe, w.cols).most
    else
      plans.way(w.tpe, w.cols, MaxRowsPerPass, independent = false, canonicalQ4(w.tpe)) match
        case Way.Tiles(_) if kernels.few.contains(w.tpe) => MaxTileRows
        case _                                           => MaxRowsPerPass

  /** Returns how many warps share a tile of float16 weights `cols` wide with `n` rows
    * of float16, if such a product goes to the tensor cores. Tiles start at the number of
    * rows measured for the width, or the number asked for; otherwise they start where a
    * preset starts the integer products on the tensor cores.
    */
  def halfTiles(n: Int, cols: Int): Option[Int] =
    // An override of the row kernel turns tiles off, so a comparison measures the way it names.
    if halfRows.isDefined then None
    else
      val measured = adaptive.flatMap(_.profileFor(n)).getOrElse(if throttled then Profile.Rules else Profile.Measured) == Profile.Measured
      val from     = tilesFrom.orElse(Option.when(fixed.isEmpty)(halfFrom.get(cols).filter(_ => measured).getOrElse(RowSharing.TilesFrom)))
      from.filter(from => kernels.fewHalf.isDefined && n <= MaxTileRows && n >= from && cols % Warp == 0).map(_ => HalfTileWarps)

  /** Returns whether float16 weights `cols` wide with `n` rows go to `halfRowsMatmul`,
    * by override or by measurement where one exists. Either override also turns tiles
    * off. When there is no measurement and no override, the product is not stacked.
    * TODO.md names this debt: the presets of a throttled card have no measurement of it.
    */
  def halfStacked(n: Int, cols: Int): Boolean =
    kernels.halfRows.nonEmpty && (2 to MaxRowsPerPass).contains(n) && (halfRows match
      case Some(true)  => true
      case Some(false) => false
      case None        => halfRowsFrom.get(cols).exists(from => n >= from))

  /** Returns whether bfloat16 weights with `rows` output rows and width `cols` go to
    * `bf16RowsMatmul`. It needs enough output rows to give every SM at least one block,
    * which keeps small routers on the `grid.y = n` path. It also follows the calibration
    * at load where one was measured.
    */
  def bf16Stacked(n: Int, rows: Int, cols: Int): Boolean =
    kernels.bf16Rows.nonEmpty && (2 to MaxRowsPerPass).contains(n) && rows >= RowsPerBlock * driver.multiprocessors &&
      bf16RowsFrom.get(cols).forall(from => n >= from)

  /** Finds, for each width among `weights`, the number of input rows from which float16
    * weights of that width go to tiles. It runs on a card whose power limit does not throttle
    * it, and on any card where the two sets are compared while serving. It uses what an
    * earlier run found unless `again` asks for a new measurement, and it keeps a new
    * measurement. A warp that takes a row reads such weights once for every input row; tiles
    * read them once for all rows. The number of rows from which tiles pay off is a matter of
    * the card's cache. On an RTX 4090 the cache holds a whole matrix of 10 MB after the first
    * row: with eight rows, a warp to a row took 26 µs and tiles took 23 µs, where the A4000
    * took 122 µs and 36 µs.
    *
    * @param multiply launches the product of a weight with that many rows of an input
    *                 into an output: (the weight, the input, the output, the rows, the
    *                 warps on a tile or none for a warp to a row)
    */
  def calibrateHalf(weights: Seq[DevWeight], remembered: Option[Remembered], again: Boolean, trials: Trials)(
      multiply: (DevWeight, DevPtr, DevPtr, Int, Option[Int]) => Unit,
  ): Unit =
    if (!throttled || adaptive.isDefined) && fixed.isEmpty && tilesFrom.isEmpty && kernels.fewHalf.isDefined then
      for (cols, same) <- weights.filter(w => w.tpe == GgmlType.F16 && w.cols % Warp == 0).groupBy(_.cols) do
        val what = s"float16 tiles from, $cols wide"
        val saved = remembered.filterNot(_ => again).flatMap(_(what)).flatMap(_.toIntOption)
        def measure = Trials.accepted(what) {
          val made = floatThreshold(same, trials) { (w, x, out, n, tiled) =>
            multiply(w, x, out, n, Option.when(tiled)(HalfTileWarps))
          }
          remembered.foreach(_(what) = made.toString)
          made
        }
        if ready(GgmlType.F16, cols) then
          saved.orElse(measure) match
            case Some(from) => halfFrom(cols) = from
            case None       => missing += GgmlType.F16 -> cols

  /** Finds the number of input rows from which float16 and bfloat16 weights of a width go
    * to their multi-row kernels instead of `floatMatmul`. Those kernels read each weight
    * row once for all input rows. It is modelled on `calibrateHalf`: it uses the same
    * trial and keeps the result under its own key.
    */
  def calibrateFloatRows(weights: Seq[DevWeight], remembered: Option[Remembered], again: Boolean, trials: Trials)(
      multiply: (DevWeight, DevPtr, DevPtr, Int, Boolean) => Unit,
  ): Unit =
    def measureFormat(same: Seq[DevWeight], cols: Int, what: String, dest: scala.collection.mutable.HashMap[Int, Int]): Unit =
      val saved = remembered.filterNot(_ => again).flatMap(_(what)).flatMap(_.toIntOption)
      saved.orElse(Trials.accepted(what) {
        val made = floatThreshold(same, trials)(multiply)
        remembered.foreach(_(what) = made.toString)
        made
      }) match
        case Some(from) =>
          dest(cols) = from
          missing -= same.head.tpe -> cols
        case None => missing += same.head.tpe -> cols
    if (!throttled || adaptive.isDefined) && fixed.isEmpty && tilesFrom.isEmpty then
      if halfRows.isEmpty && kernels.halfRows.nonEmpty then
        for (cols, same) <- weights.filter(_.tpe == GgmlType.F16).groupBy(_.cols) do
          measureFormat(same, cols, s"float16 rows from, $cols wide", halfRowsFrom)
      if kernels.bf16Rows.nonEmpty then
        val enough = RowsPerBlock * driver.multiprocessors
        for (cols, same) <- weights.filter(w => w.tpe == GgmlType.BF16 && w.rows >= enough).groupBy(_.cols) do
          measureFormat(same, cols, s"bfloat16 rows from, $cols wide", bf16RowsFrom)

  private def floatThreshold(same: Seq[DevWeight], trials: Trials)(
      multiply: (DevWeight, DevPtr, DevPtr, Int, Boolean) => Unit,
  ): Int = driver.temporary { alloc =>
    val x = trials.input(MaxRowsPerPass, same.head.cols, alloc)
    val out = alloc(MaxRowsPerPass.toLong * same.map(_.rows).max * 4)
    val sample = floatWeights(same)
    val between = trials.elsewhere(sample.bytes, alloc)
    val warm = Iterator.continually(same).flatten
    trials.warm(multiply(warm.next(), x, out, 1, false))
    RowSharing.tilesFrom { n =>
      val times = trials.compare(Seq(false, true), _ => trials.away(between)) { way =>
        scallama.loop(sample.launches)(_ => multiply(sample.next(), x, out, n, way))
      }
      Trials.preferred(times).way
    }
  }

  /** Finds the way for every format and width in `weights` where there is a choice. It
    * uses what an earlier run found (`remembered`), or measures the weights of that kind
    * with the most rows and keeps the result. `measuring` says whether everything is also
    * timed for a report, or timed anew to replace what was kept. Where the two sets are
    * compared while serving, both are found; when neither was kept, one measurement
    * serves both.
    *
    * @param quantize converts rows from floats to integer codes: (the rows, how many,
    *                 their width)
    */
  def calibrate(weights: Seq[DevWeight], remembered: Option[Remembered], measuring: Measuring, trials: Trials)(quantize: (DevPtr, Int, Int) => Quantized): Unit =
    for ((tpe, cols), same) <- weights.filter(w => kernels.integer.contains(w.tpe) && w.cols % Warp == 0).groupBy(w => (w.tpe, w.cols)) do
      val candidates = choices(tpe, cols)
      if fixed.isEmpty && candidates.hasChoice then
        val most = same.map(_.rows).max
        val rowBytes = tpe.byteSize(cols)
        val short = trial(most, rowBytes, trials.stretch, tiled = false)
        val sample = trial(most, rowBytes, trials.stretch, candidates.tiles.nonEmpty)
        def calibrateGrid(grid: Sample): Unit =
          val changed = Option.when(grid != short)(grid.rows)
          plans.calibrate(tpe, cols, most, candidates, remembered.filter(_ => tilesFrom.isEmpty), measuring, tried, changed) { (wanted, stood, report) =>
            val (made, timings) = measure(same, grid, candidates, trials, quantize, wanted, stood, report)
            if measuring.everything then timed((tpe, cols)) = timings
            made
          }
        // On a full card the larger output scratch might not fit.
        missing += tpe -> cols
        Trials.accepted(s"$tpe rows of width $cols") {
          try calibrateGrid(sample)
          catch case e: CudaError if MemoryFault.allocationFailed(e) && sample.rows > short.rows => calibrateGrid(short)
          missing -= tpe -> cols
        }: Unit

  def compare(): Unit =
    if adaptive.isDefined then plans.compare(halfFrom.values, comparisonBasis)

  private def comparisonBasis: String =
    val build = RowProducts.build(kernels.sources, Nvrtc.version, Nvrtc.Options, driver.target.toString,
      kernels.q4Singleton.key, kernels.wideInputs, kernels.wideExperts)
    Comparing.basis(build, plans.choicesWritten ++ RowProducts.thresholds(halfFrom, halfRowsFrom, bf16RowsFrom))

  def cappedPass: Boolean = plans.restrictedPass(kernels.q4Singleton == Kernels.Q4Singleton.Canonical)

  def singletonReport: String = plans.singletonReport(kernels.q4Singleton == Kernels.Q4Singleton.Canonical)

  private def canonicalQ4(tpe: GgmlType): Boolean = tpe == GgmlType.Q4_K && kernels.q4Singleton == Kernels.Q4Singleton.Canonical

  private def choices(tpe: GgmlType, cols: Int): RowSharing.Candidates =
    val family = kernels.integer(tpe)
    // A tiles override leaves only the row kernels to measure.
    val tiles = if kernels.few.contains(tpe) && tilesFrom.isEmpty then RowSharing.tileCandidates(cols) else Seq.empty
    RowSharing.Candidates(RowSharing.candidates(tpe, cols), tiles,
      family.forRows(1).maxBlockThreads / Warp, family.singletonGroups.fold(0)(_.maxBlockThreads / Warp), rowOnlySingleton = canonicalQ4(tpe),
      stacks = family.stacked.keys.toSeq.sorted, stableSingleton = kernels.q4Singleton == Kernels.Q4Singleton.Canonical,
      // A 16-bit input has two tensor products per tile. A warp can still win at four or
      // eight rows, even on a card that runs at its power limit.
      compareWhenThrottled = kernels.wideInputs && (tpe == GgmlType.Q4_0 || (kernels.extendedWide && tpe == GgmlType.Q8_0)) && tiles.nonEmpty, batchGrid = acrossTiles(tpe))

  /** The choices that can be tried while serving: for every format and width that had a
    * choice and every measured number of input rows, the ways that a short test at load
    * did not find much slower than its fastest. Where the short test timed none, this
    * includes all ways.
    */
  def tunables: Seq[Tunable] =
    plans.tunables(choices, kind => timed.getOrElse(kind, Seq.empty))

  /** Takes `way` for `what` with `inputs` input rows, as `tunables` names them. */
  def take(what: String, inputs: Int, way: String, trial: Boolean = false): Boolean =
    plans.takeNamed(what, inputs, way, trial)(choices)

  def keepTaken(remembered: Option[Remembered]): Unit = plans.keepTaken(remembered)

  /** The fastest way to multiply weights like `same`, by the number of input rows.
    *
    * A trial has to read the weights from memory, as serving does: a model is many times
    * the size of a card's cache, so while serving no weight is found there. Every launch
    * therefore has another range of the weights of this kind, and the ranges come round.
    * Where they are too few to be more than a cache holds, something else is written
    * between two runs, and a run has no more launches than there are ranges. (An RTX 4090
    * has a cache of 72 MB. A trial that read the same 24 MB every time found the tiles
    * faster there, because they need less arithmetic. While serving, a warp to a row
    * wins on the wide matrices, because it reads faster. On an RTX A4000, with 4 MB, it
    * made no difference.)
    *
    * A small slice can also change which tile width wins. Keep a matrix whole when it
    * fits in the bytes of a trial, and reduce the number of launches instead. Larger
    * projections still rotate through aligned ranges. (A slice of an NVFP4 matrix has
    * codes where the factor would be: its products are wrong and just as fast.)
    */
  private def measure(
      same: Seq[DevWeight], shape: Sample, candidates: RowSharing.Candidates, trials: Trials, quantize: (DevPtr, Int, Int) => Quantized, wanted: Seq[Boolean],
      saved: Map[Boolean, RowSharing.Chosen], report: Boolean,
  ): (Map[Boolean, RowSharing.Chosen], Seq[(Way, Int, Double)]) =
    val (tpe, cols) = (same.head.tpe, same.head.cols)
    val most        = same.map(_.rows).max
    val rowBytes    = tpe.byteSize(cols)
    val rows        = shape.rows
    val stretches   = for w <- same.filter(_.rows == most); at <- 0 until w.rows / rows yield DevWeight(w.ptr + at.toLong * rows * rowBytes, tpe, rows, cols)
    val turn        = Iterator.continually(stretches).flatten
    driver.temporary { alloc =>
      val x           = trials.input(MaxTileRows, cols, alloc)
      val out         = alloc(MaxTileRows.toLong * rows * 4)
      val between     = trials.elsewhere(stretches.size.toLong * rows * rowBytes, alloc)
      val launches    = Math.min(shape.launches, stretches.size)
      val timings     = Seq.newBuilder[(Way, Int, Double)]
      val one         = quantize(x, 1, cols)
      trials.warm(launch(1, one, Seq((turn.next(), out)), adding = false, Some(Way.Rows(1))))
      val chosen = RowSharing.measureEach(
        candidates,
        wanted,
        (ways, n) =>
          val input = quantize(x, n, cols)
          val times = trials.compare(ways, _ => trials.away(between)) { way =>
            scallama.loop(launches)(_ => launch(n, input, Seq((turn.next(), out)), adding = false, Some(way)))
          }
          times.foreach(t => timings += ((t.way, n, t.seconds / launches)))
          times,
        saved, report,
      )
      (chosen, timings.result())
    }

  /** What was found, with one line for each format and width that had a choice. Where a
    * report was asked for, it also gives what was timed for it: one launch of each way,
    * by the number of input rows.
    */
  def describe: Seq[String] =
    plans.sharing.toSeq.sortBy((key, _) => (key(0).toString, key(1))).flatMap { case (kind @ (tpe, cols), chosen) =>
      val timings = timed.getOrElse(kind, Seq.empty)
      val ways    = timings.map(_(0)).distinct
      def named(way: Way) = way match
        case Way.Rows(warps)  => s"$warps to a row"
        case Way.Groups(warps) => s"groups $warps warps"
        case Way.Tiles(warps) => s"tiles of $warps"
        case Way.Stacked(w, k) => s"$w to $k rows"
        case Way.InEights     => "eight at a time"
      val table = Option.when(ways.nonEmpty)("  input rows" + ways.map(way => f"${named(way)}%13s").mkString).toSeq ++
        timings.map(_(1)).distinct.sorted.map { inputs =>
          f"  $inputs%10d" + ways.map(way => timings.collectFirst { case (`way`, `inputs`, seconds) => f"${seconds * 1e6}%10.1f µs" }.getOrElse(f"${"-"}%13s")).mkString
        }
      val layout = chosen.way(1) match
        case Way.Rows(_) if kernels.wideInputs && KernelRows.groupedSingleton(tpe) && kernels.q4Singleton == Kernels.Q4Singleton.Canonical => ", one row with one group per lane"
        case Way.Rows(_) if canonicalQ4(tpe) => ", one row with two groups per lane"
        case Way.Rows(_) if tpe == GgmlType.Q6_K && kernels.q4Singleton == Kernels.Q4Singleton.Canonical => ", one row with distributed groups"
        case _                                  => ""
      val plan = if acrossTiles(tpe) then
        val short = RowSharing.Chosen(chosen.byInputs.take(MaxRowsPerPass))
        s"${short.described}, more warps for small matrices, tiles of 8 or 16 inputs above $MaxRowsPerPass"
      else chosen.described
      val tuned = if plans.triedRows(kind).nonEmpty then ", measured while serving requests" else ""
      s"${rowsOf(tpe, cols)}, a few input rows: $plan$layout$tuned" +: table
    } ++ halfFrom.toSeq.sorted.map { (cols, from) =>
      s"rows of $cols float16 weights, a few input rows: a warp to a row" + (if from > MaxRowsPerPass then "" else s" (tiles from $from input rows)")
    }

private object RowProducts:
  /** The part of a comparison basis that the installed calibration thresholds make. */
  def thresholds(halfFrom: collection.Map[Int, Int], halfRowsFrom: collection.Map[Int, Int], bf16RowsFrom: collection.Map[Int, Int]): Seq[String] =
    (halfFrom.toSeq.map((cols, from) => s"halfFrom $cols $from") ++
      halfRowsFrom.toSeq.map((cols, from) => s"halfRowsFrom $cols $from") ++
      bf16RowsFrom.toSeq.map((cols, from) => s"bf16RowsFrom $cols $from")).sorted

  /** The kernels, compiler and target that run the compared products. */
  def build(sources: String, nvrtc: String, options: Seq[String], target: String, q4Singleton: String, wideInputs: Boolean, wideExperts: Boolean): String =
    Seq(sources, nvrtc, options.mkString(" "), target, q4Singleton, wideInputs.toString, wideExperts.toString).mkString("|")

  /** The most products a launch takes. */
  private val Joined = 3

  /** The weight rows of a tile on the tensor cores. */
  val TileRows = 16

  /** Chooses the number of warps sharing the columns and the number of inputs per tile.
    * A warp takes sixteen weight rows. The aim is one block per SM, and it uses the
    * smaller tile when a larger tile would leave SMs idle. With up to eight inputs, the
    * measured plan already covers the tallest matrix of this width. It raises the plan's
    * warp count only below half of that grid.
    */
  def wideTiles(n: Int, height: Long, sms: Int, least: Int): (RowSharing.Way, Int) =
    import Kernels.{blocks, MaxRowsPerPass, RowsPerBlock}
    val full = sms.toLong * RowsPerBlock * TileRows
    val size = if n <= MaxRowsPerPass || height * blocks(n, 8) <= full then 8 else 16
    val work = height * blocks(n, size)
    val target = if n <= MaxRowsPerPass then full / 2 else full
    val warps = RowSharing.TileWarps.find(w => w >= least && work * w >= target)
    RowSharing.Way.Tiles(warps.getOrElse(RowSharing.TileWarps.last)) -> size

  /** Every run sees the same mix of heights, so a tall matrix cannot look like
    * timing noise. Sample the middle height of each equal-sized part of the sorted
    * weights and rotate through matrices of that height between launches.
    */
  final case class FloatSample(launches: Int, bytes: Long, next: () => DevWeight)
  def floatWeights(same: Seq[DevWeight]): FloatSample =
    val rows = same.map(_.rows).sorted
    val count = Math.min(TrialLaunches, same.size)
    val heights = Vector.tabulate(count)(i => rows((2 * i + 1) * rows.size / (2 * count)))
    val weights = same.filter(w => heights.contains(w.rows))
    val turns = weights.groupBy(_.rows).map((n, ws) => n -> Iterator.continually(ws).flatten)
    val order = Iterator.continually(heights).flatten
    FloatSample(count, weights.map(w => 2L * w.rows * w.cols).sum, () => turns(order.next()).next())

  /** The number of warps that share a tile of float16 weights. With fewer warps, a warp
    * waits for one load after another. With eight warps, a product of eight rows took
    * 36 µs, where four warps took 37 µs.
    */
  private val HalfTileWarps = 4

  /** The most products queued per run, each normally one range of weights. */
  private val TrialLaunches = 4

  final case class Sample(rows: Int, launches: Int)
  def trial(most: Int, rowBytes: Long, stretch: Long, tiled: Boolean): Sample =
    val budget = TrialLaunches * stretch
    val limit = if tiled then budget else stretch
    val enough = Math.clamp(limit / rowBytes, 1, most)
    val rows = if enough < TileRows || (tiled && enough == most) then enough else enough / TileRows * TileRows
    Sample(rows, Math.clamp(budget / (rows * rowBytes), 1, TrialLaunches))
