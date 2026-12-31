package scallama.cuda

import scallama.backend.{Heads, Span}
import scallama.cuda.AttentionPlan.Way

/** Looks up attention plans at load time and times them. A device implementation supplies
  * launches that use temporary buffers. The buffers stay alive until the last timed cell
  * has finished.
  */
private abstract class AttentionCalibration(exact: Boolean, remembered: Option[MeasureStore], protected val timer: Trials.Timer):
  protected def withSamples(shape: Heads, positions: Int, mostRows: Int)(score: AttentionPlan.Sample => AttentionPlan.Plan): AttentionPlan.Plan
  protected def settle(): Unit = ()

  private var measured = Map.empty[Heads, AttentionPlan.Plan]

  /** The plan for a kind of heads, for tests and the report. */
  def plan(heads: Heads): Option[AttentionPlan.Plan] = measured.get(heads)

  protected final def plans: Map[Heads, AttentionPlan.Plan] = measured

  /** Measures the fastest way for each of these heads on a cache of `positions` positions.
    * It does this for each number of rows up to `mostRows` and each number of positions,
    * and then uses that way from then on. It reuses a measurement from an earlier run for
    * the same heads, positions and row limit.
    */
  final def calibrate(heads: Seq[Heads], positions: Int, mostRows: Int): Unit =
    if !exact then
      val reach = Math.min(positions, AttentionPlan.ReachLadder.last)
      measured = heads.distinct.flatMap { shape =>
        val what = AttentionPlan.key(shape, reach, mostRows)
        val saved = remembered.flatMap(_(what)).flatMap(AttentionPlan.Plan.read)
        saved.orElse {
          val made = Trials.accepted(what)(withSamples(shape, reach, mostRows)(AttentionPlan.trial(mostRows, reach, timer)))
          settle()
          made.foreach(plan => remembered.foreach(_(what) = plan.written))
          made
        }.map(shape -> _)
      }.toMap

/** Attention on the GPU. With a float16 cache, there are three ways to compute it:
  * row by row, batched products with a softmax between them, or the kernel that does a
  * whole batch at once (`AttentionPlan`). For a model's heads, the fastest way is measured
  * for each number of rows and positions when the model has been loaded (`calibrate`).
  *
  * @param exact      whether to use float32 keys and values and fixed reductions for each
  *                   query head
  * @param blas       cuBLAS, where the library works
  * @param fewRows    the number of rows below which a causal span goes row by row when
  *                   nothing was measured
  * @param only       a way to take wherever it exists, instead of what was measured
  * @param remembered what was measured on this GPU in earlier runs, and where this run
  *                   keeps its measurements for the next
  */
private final class Attention(
    driver: Driver, memory: DeviceMemory, val kernels: Kernels, exact: Boolean, blas: Option[Cublas], fewRows: Int, only: Option[Way] = None,
    remembered: Option[MeasureStore] = None, apart: () => Boolean = () => false, q8: Boolean = false,
) extends AttentionCalibration(exact, remembered, Trials.Timer(driver.synchronize)):
  import Attention.*
  import Kernels.{MaxBlockThreads, MaxGridY, MaxRowsPerPass, Warp}
  import kernels.convert

  private val scores      = kernels.operand(DenseWorkspace.Operand.Temporary) // attention scores
  private val partials    = kernels.operand(DenseWorkspace.Operand.Temporary) // per-slice results of sliced attention
  private val pointers    = kernels.operand(DenseWorkspace.Operand.Pointers) // pointer arrays for batched products
  private val queriesHalf = kernels.operand(DenseWorkspace.Operand.HalfInput) // queries as float16, for batched products with a float16 cache
  private val weightsHalf = memory.scratch() // and the attention weights of those products

  /** One counter for each group of rows and heads where every slice has a block of its own.
    * The kernel for batches counts its blocks in the counter and leaves it at zero.
    */
  private val counters = if exact then DevPtr.Null else
    val block = memory.alloc(SliceCounters * 4L)
    driver.zero(block, SliceCounters * 4L)
    block

  /** The kernel that does a batch at once, where there is one for the heads of a call. */
  private def batchKernel(c: Call): Option[Kernels.Fused[kernels.Kernel]] = batchKernel(c.heads, c.kvHeads, c.headDim)
  private def batchKernel(heads: Int, kvHeads: Int, headDim: Int): Option[Kernels.Fused[kernels.Kernel]] =
    kernels.attendBatch.get(headDim).filter(_ => heads % kvHeads == 0)

  /** Whether a way exists for a call. Rows that also see later rows cannot go row by row. */
  private def exists(way: Way, shape: Heads, span: Span): Boolean = way match
    case Way.Rows     => span.causal && shape.headDim <= MaxBlockThreads
    case Way.Products => blas.isDefined
    case Way.Kernel   => batchKernel(shape.heads, shape.kvHeads, shape.headDim).isDefined

  /** Whether the rows of `span` attend one by one because they are checked. */
  def checksSeparately(span: Span): Boolean = span.n > 1 && span.causal && apart()

  /** Computes attention for a span. It uses the way that was asked for, or else the
    * fastest way measured for that many rows and positions, or else the default: row by
    * row for a few rows, and the kernel for batches for many.
    */
  def apply(shape: Heads, call: Call): Unit =
    if exact then attendExact(call)
    else if call.pages.isEmpty && checksSeparately(call.span) then
      // Verification uses the reduction of one generated row for both scores.
      // Verification keeps the two rows together through the recurrent layers.
      for first <- 0 until call.span.n do
        val at = first.toLong * call.heads * call.headDim
        val span = call.span.copy(n = 1, pos0 = call.span.pos0 + first)
        apply(shape, call.copy(q = call.q.floats(at), out = call.out.floats(at), span = span))
    else
      val way = chosen(shape, call.span, call.origin)
      require(way.isDefined, s"no attention route for $shape and ${call.span}")
      require(call.pages.isEmpty || way.contains(Way.Kernel), "only the kernel for batches reads a cache through its pages")
      val tiles = plan(shape).fold(0)(_.headTiles(call.span.pos0 - call.origin + call.span.n))
      val wide  = plan(shape).flatMap(_.wide)
      way.foreach(run(_, call, tiles, wide))

  /** Whether a prompt batch on a Q8 cache reads keys directly, without gathering them as float16. */
  def usesDirectQ8K(shape: Heads, span: Span, origin: Int): Boolean =
    !exact && q8 && !checksSeparately(span) && shape.headDim == WideBatch.HeadDim && span.n >= WideBatch.MinRows &&
      chosen(shape, span, origin).contains(Way.Kernel) && plan(shape).flatMap(_.wide).exists(_.route.directQ8K)

  private def chosen(shape: Heads, span: Span, origin: Int = 0): Option[Way] =
    def available(way: Way): Boolean = exists(way, shape, span)
    only.filter(available).orElse {
      plan(shape).flatMap(_.way(span.n, span.pos0 - origin + span.n)).filter(available)
    }.orElse {
      val defaults = if span.n < fewRows then RowFirst else BatchFirst
      defaults.find(available)
    }

  /** Whether there is a way for heads of `shape` over `span`: `apply` needs one. */
  def takes(shape: Heads, span: Span): Boolean = exact || chosen(shape, span).isDefined

  /** Whether a span of a paged cache is read through its page table without a copy. This
    * is true when the way that `apply` takes for the span is the kernel for batches. The
    * other ways read a cache in one piece, so the caller gathers the pages into one piece.
    */
  def takesPages(shape: Heads, span: Span): Boolean = !exact && chosen(shape, span).contains(Way.Kernel)

  /** Whether both the fused batch kernel and the whole-row kernels can read a wrapped
    * view directly. For a verification pair, gather the view once. Each row of the pair
    * can choose a different way to read the view than the way planned for the pair.
    */
  def takesRing(shape: Heads, span: Span, origin: Int): Boolean =
    !exact && !checksSeparately(span) && chosen(shape, span, origin).exists {
      case Way.Kernel   => true
      case Way.Rows     => kernels.onceShape(shape.heads, shape.kvHeads, shape.headDim).isDefined
      case Way.Products => false
    }

  private def run(way: Way, call: Call, headTiles: Int = 0, wide: Option[WideBatch.Choice] = None): Unit = way match
    case Way.Kernel   => batchKernel(call).foreach(attendFused(_, call, headTiles, wide))
    case Way.Products => blas.foreach(attendBatched(_, call))
    case Way.Rows if call.span.n > MaxRowsPerPass =>
      for first <- 0 until call.span.n by MaxRowsPerPass do
        val at = first.toLong * call.heads * call.headDim
        val span = call.span.copy(n = MaxRowsPerPass.min(call.span.n - first), pos0 = call.span.pos0 + first)
        attendRows(call.copy(q = call.q.floats(at), out = call.out.floats(at), span = span))
    case Way.Rows     => attendRows(call)

  protected def withSamples(shape: Heads, positions: Int, mostRows: Int)(score: AttentionPlan.Sample => AttentionPlan.Plan): AttentionPlan.Plan =
    import shape.{headDim, heads, kvHeads, window}
    val width = kvHeads * headDim
    // Every way reads the same zero-filled queries and FP16 cache throughout its trials.
    val sizes  = Seq(mostRows.toLong * heads * headDim * 4, mostRows.toLong * heads * headDim * 4) ++ Seq.fill(2)(positions.toLong * width * 2)
    driver.temporary { alloc =>
      val blocks = sizes.map { bytes =>
        val block = alloc(bytes)
        driver.zero(block, bytes)
        block
      }
      val Seq(q, out, keys, values) = blocks
      def call(rows: Int, reach: Int) =
        Call(q, out, keys, values, width, positions, Span(0, rows, reach - rows), heads, kvHeads, headDim, (1 / Math.sqrt(headDim)).toFloat, window)
      val ways = score { (way, rows, reach) =>
        // Row by row is tried up to the number of rows its kernels take in one pass.
        Option.when(exists(way, shape, Span(0, rows, reach - rows)) && (way != Way.Rows || rows <= MaxRowsPerPass))(() => run(way, call(rows, reach)))
      }
      // The kernel for batches in each of its block shapes, where these heads and rows have one.
      val shapes = AttentionPlan.headBlocks(ways, mostRows, positions, timer) { (tiles, reach) =>
        batchKernel(heads, kvHeads, headDim).filter(tiles == 0 || shaped(_, tiles, call(mostRows, reach)).isDefined).map(_ => () => run(Way.Kernel, call(mostRows, reach), tiles))
      }
      WideBatch.trial(ways.copy(blocks = shapes), shape, positions, mostRows, q8, driver, kernels, timer, q, out, keys, values, alloc, partials(_), counters,
        c => batchKernel(c).foreach(attendFused(_, c, 0, None)))
    }

  override protected def settle(): Unit =
    // The first sequence slot needs the memory that the trials took: about 770 MiB for
    // gemma4:31b, which has no room for that on a 24 GB card. A split model plans with
    // these operands.
    if kernels.workspace.isEmpty then memory.settle()

  /** The causal route for each kind of head, including any override that applies. */
  def describe: Seq[String] =
    if exact then Seq("attention: float32 scores with overflow recovery and a float64 weighted sum per query head")
    else plans.toSeq.sortBy((shape, _) => (shape.headDim, shape.heads, shape.kvHeads)).map { (shape, plan) =>
      val window = if shape.window == Int.MaxValue then "" else s", window of ${shape.window}"
      val forced = only.filter(exists(_, shape, Span(0, 1, 0)))
      val route = forced.fold(plan.described)(way => s"${way.described} (forced)")
      s"attention, ${shape.heads} heads on ${shape.kvHeads} of ${shape.headDim}$window: $route"
    }

  /** Computes attention row by row. It uses the kernel that reads each key once if one
    * exists for these heads; otherwise it uses the striped kernel.
    */
  private def attendRows(c: Call): Unit =
    import c.{headDim, heads, kvHeads, span}
    kernels.attentionOnce(heads, kvHeads, headDim) match
      case Some(once) => attendOnce(once, c, Math.min(span.pos0 + span.n, c.window))
      case None       => attendStriped(c)

  /** Uses one block for each (query, head). Its reduction starts at the first visible
    * key, whatever the origin of the cache view is. Chunking changes only which blocks
    * share the score buffer. A bidirectional span keeps its original right edge across
    * all chunks.
    */
  private def attendExact(c: Call): Unit =
    import c.*
    val end = span.untilKey(span.n - 1, window) - origin
    // A one-token pass may be launched early, before the host reaches it. Its score stride
    // and allocation must still fit the next token when its context grows.
    val reach =
      if span.textEnd.nonEmpty then Math.min(end.toLong, 2L * span.lookback(window) - 1).toInt
      else if span.n == 1 then Math.min(positions, window)
      else if span.causal then Math.min(end, window)
      else end - Math.max(0, pos0 + 1 - window)
    val rowBytes = heads.toLong * reach * ExactScoreBytes
    val chunk = Math.clamp(ScoreBudgetBytes / rowBytes, 1, Math.min(span.n, MaxGridY))
    // The scratch keeps earlier allocations. Growing the requested sizes in power-of-two
    // steps bounds their total when a sequence advances one token at a time.
    val scratch = scores(CacheStorage.bucket(chunk * rowBytes))
    for first <- 0 until span.n by chunk do
      val at = first.toLong * heads * headDim
      kernels.attention.launch(heads, Math.min(chunk, span.n - first), ExactThreads)(
        q.floats(at), keys, values, scratch, out.floats(at), pos0 + first, heads, kvHeads, headDim,
        reach, scoreScale, span.lookback(window), maskEnd, sinks,
      )

  /** Computes a batch of rows in one kernel on the tensor cores. It computes the scores,
    * the softmax and the sum of the values one chunk of positions at a time, and the
    * scores never leave the registers. With batched products and a softmax between them
    * (`attendBatched`), the scores are a matrix in GPU memory. That matrix is written
    * and read three times each. For 1,024 rows on 3,072 positions that way took five
    * times as long (7.0 ms against 1.4 on an RTX A4000, 40 heads of 128), and for 16
    * rows ten times. The reason is that the products have a cost that does not depend
    * on their size.
    */
  private def attendFused(linear: Kernels.Fused[kernels.Kernel], c: Call, headTiles: Int, wide: Option[WideBatch.Choice]): Unit =
    import c.*
    val sliced  = wide.exists(_.sliced)
    val batch16 = wide.filter(w => w.route == WideBatch.Route.Batch16 && headDim == WideBatch.HeadDim && span.n >= WideBatch.MinRows)
      .flatMap(_ => pages.fold(kernels.wideBatch.batch16)(_ => kernels.wideBatch.batch16Paged))
    (directQ8K, batch16) match
      case (Some(direct), _) =>
        // No other kernel reads keys stored as Q8, so without this kernel the result keeps its old contents.
        val kernel = kernels.wideBatch.q8k.getOrElse(throw IllegalStateException(s"no kernel for the Q8 keys of $span"))
        WideBatch.launchQ8K(driver.multiprocessors, kernel, c, direct, sliced, partials(_), counters)
      case (None, Some(kernel)) =>
        WideBatch.launchBatch16(driver.multiprocessors, kernel, c, sliced, partials(_), counters)
      case _ =>
        val fused  = pages.fold(linear)(_ => kernels.attendBatchPaged(headDim))
        val block  = shaped(fused, headTiles, c).getOrElse(usualBlock(fused, c))
        val groups = Math.ceilDiv(span.n, fused.tile * block.tiles)
        val blocks = groups * (heads / block.share)
        val slices = slicesOf(fused, block, c)
        // There is room for as many slices as these blocks can ever have. Asking for memory
        // in the middle of a pass, when a context has grown into one more slice, would end a
        // pass that was given to the device early, before the host launched it (`Foresight`).
        val most   = fusedSlices(fused.wide, blocks, Int.MaxValue, driver.multiprocessors)
        val part   = if slices > 1 then partials(span.n.toLong * heads * most * (headDim + 2) * 4L) else DevPtr.Null
        val (grid, threads) = (groups * slices, block.warps * Warp)
        // The rows of a cache in one piece, or through its page table and the layer's offset in each page.
        pages match
          case None       =>
            fused.kernel.launch(grid, heads / block.share, threads)(q, keys, values, out, span.n, pos0, heads, kvHeads, width, scoreScale, span.lookback(window), maskEnd, block.share, slices, part, counters, sinks, firstSlot, positions)
          case Some(from) =>
            fused.kernel.launch(grid, heads / block.share, threads)(q, from.table, from.keys, from.values, out, span.n, pos0, heads, kvHeads, width, scoreScale, span.lookback(window), maskEnd, block.share, slices, part, counters, sinks)

  private def headBlockOf(fused: Kernels.Fused[kernels.Kernel], tiles: Int, rows: Int, heads: Int): Option[FusedBlock] =
    headBlock(tiles, fused.wide, fused.kernel.maxBlockThreads / Warp, Math.ceilDiv(rows, fused.tile), heads, driver.multiprocessors)

  private def usualBlock(fused: Kernels.Fused[kernels.Kernel], c: Call): FusedBlock =
    import c.*
    val reach = Math.min(span.untilKey(span.n - 1, window), window.toLong + fused.tile * (fused.kernel.maxBlockThreads / Warp)).toInt
    fusedBlock(fused.wide, heads / kvHeads, fused.kernel.maxBlockThreads / Warp, Math.ceilDiv(span.n, fused.tile), heads, driver.multiprocessors, reach)

  /** The block of shape `tiles` (`AttentionPlan.HeadBlocks`) for a call, where the call
    * has that shape. A block walks the positions in chunks from the first position its
    * first row can see. Under a window that cuts the view, a block with other rows has
    * other chunks, and other bits in its sums. So blocks of one head are for rows that
    * see from the first position on. The usual rows with fewer heads are for all rows.
    */
  private def shaped(fused: Kernels.Fused[kernels.Kernel], tiles: Int, c: Call): Option[FusedBlock] =
    if tiles == AttentionPlan.FewerHeads then
      // Each slice of positions has its own sums. So a block with fewer heads is taken
      // only if the slices stay the same.
      val usual = usualBlock(fused, c)
      fewerHeads(usual, c.heads / c.kvHeads, fused.wide).filter(slicesOf(fused, _, c) == slicesOf(fused, usual, c))
    else headBlockOf(fused, tiles, c.span.n, c.heads).filter(_ => c.pos0 + c.span.n <= c.span.lookback(c.window))

  /** How many slices the positions of a call are cut into for blocks of shape `block`.
    * The count depends on how far its rows look back at most and on how few blocks there
    * are.
    */
  private def slicesOf(fused: Kernels.Fused[kernels.Kernel], block: FusedBlock, c: Call): Int =
    import c.*
    val spanReach = Math.min(span.untilKey(span.n - 1, window), window.toLong + fused.tile * block.tiles).toInt
    fusedSlices(fused.wide, Math.ceilDiv(span.n, fused.tile * block.tiles) * (heads / block.share), spanReach, driver.multiprocessors)

  /** For each query head h, K and V are the cached rows of its key/value head (headDim ×
    * total, strided). `S_h (total × rows) = scale · Kᵀ · Q_h`, `P_h` is the softmax of
    * `S_h` over what a row may see, and `O_h (headDim × rows) = V · P_h`. Query rows are
    * taken in chunks so the score matrices stay within a fixed budget.
    *
    * Keys and values are multiplied in the form the cache holds them. With a float16
    * cache, the queries are converted to float16 to match, and the softmax writes `P_h`
    * as float16. Products of float16 run on the tensor cores, twice as fast here as those
    * of float32, and are still summed in float32.
    */
  private def attendBatched(gemm: Cublas, c: Call): Unit =
    import c.*
    import span.n
    val group   = heads / kvHeads
    val ProductScores(stride, chunk, scoreBytes) = productScores(heads, positions, span, window, origin)
    val scratch = scores(if kernels.workspace.isDefined then DenseWorkspace.aligned(scoreBytes) + scoreBytes / 2 else scoreBytes)
    val precision = Cublas.Precision.Half
    val elems = n.toLong * heads * headDim
    val queries = queriesHalf(elems * 2L)
    val weights = if kernels.workspace.isDefined then scratch + DenseWorkspace.aligned(scoreBytes) else weightsHalf(scoreBytes / 2)
    convert(kernels.toHalf, q, queries, elems)
    /** The address `elems` elements past the start of the buffer the products read. */
    def read(base: DevPtr, elems: Long): DevPtr = base + elems * precision.bytes
    // Six columns of one pointer per head: keys, queries, scores, weights, values, outputs.
    val ptrs                   = pointers(6L * heads * 8L)
    def column(i: Int): DevPtr = ptrs + i.toLong * heads * 8L
    for first <- 0 until n by chunk do
      val rows     = Math.min(chunk, n - first)
      val total    = if span.causal then pos0 + first + rows else Math.abs(maskEnd)
      val rowsAt   = first.toLong * heads * headDim
      val perHead  = (0 until heads).map { h =>
        val kvAt     = (h / group).toLong * headDim
        val (at, of) = (rowsAt + h.toLong * headDim, h.toLong * rows * stride)
        Seq(read(keys, kvAt), read(queries, at), scratch.floats(of), read(weights, of), read(values, kvAt), out.floats(at))
      }
      driver.upload(ptrs, perHead.transpose.flatten.map(_.address).toArray)
      gemm.batched(precision, true, total, rows, headDim, scoreScale, column(0), width, column(1), heads * headDim, column(2), stride, heads)
      kernels.softmaxHalf.launch(rows, heads, 256)(scratch, weights, rows, pos0 + first, stride, span.lookback(window), maskEnd, sinks)
      gemm.batched(precision, false, headDim, rows, total, 1f, column(4), width, column(3), stride, column(5), heads * headDim, heads)

  /** The kernel that reads keys and values in whole rows. It cuts the cached positions
    * into slices. The slices are small enough to keep the GPU busy even for a short
    * context.
    */
  private def attendOnce(once: Kernels.Once[kernels.Kernel], c: Call, reach: Int): Unit =
    import c.*
    sliced(once.heads, span.n, reach, heads, headDim, out, sinks) { (grid, threads, part, slices) =>
      once.kernel.launch(grid, span.n, threads)(q, keys, values, part, out, pos0, heads, kvHeads, scoreScale, window, slices, once.share, sinks, firstSlot, positions)
    }

  /** Whether there is a kernel for rows that each belong to another sequence, with these heads. */
  def hasRows(heads: Int, kvHeads: Int, headDim: Int): Boolean =
    kernels.onceShape(heads, kvHeads, headDim).isDefined || jointBatch(heads, kvHeads, headDim).isDefined

  // A forced row route without a joint kernel (e.g. width 80) must run each sequence separately.
  private def jointBatch(heads: Int, kvHeads: Int, headDim: Int): Option[Kernels.Fused[kernels.Kernel]] =
    if only.forall(_ == Way.Kernel) then batchKernel(heads, kvHeads, headDim) else None

  /** A single paged decode row prefers the kernel that reads each key once when the way
    * chosen for its visible reach is row by row. Other cells of the plan, and batches of
    * several sequences, prefer the batch kernel. Either kernel can read the pages when
    * the preferred one is unavailable. Forced products need a contiguous view, and forced
    * rows require the once kernel.
    */
  private def pagedKernel(shape: Heads, n: Int, reach: Int): Option[PagedKernel] =
    val batch = Option.when(batchKernel(shape.heads, shape.kvHeads, shape.headDim).isDefined)(PagedKernel.Batch)
    val once  = kernels.onceShape(shape.heads, shape.kvHeads, shape.headDim).map(_ => PagedKernel.Once)
    only match
      case Some(Way.Products) => None
      case Some(Way.Rows)     => once
      case _                  =>
        val rowByRow = n == 1 && chosen(shape, Span(0, 1, reach - 1)).contains(Way.Rows)
        if rowByRow then once.orElse(batch) else batch.orElse(once)

  def hasPagedRows(shape: Heads): Boolean = !exact && pagedKernel(shape, 1, 1).isDefined

  /** Reserves every partial sum before a decode batch writes its new KV rows. It also
    * builds the kernel when it is first used.
    */
  def preparePagedRows(n: Int, reach: Int, shape: Heads): Unit =
    import shape.{headDim, heads, kvHeads}
    require(n >= 1 && n <= MaxGridY && reach > 0)
    pagedKernel(shape, n, reach) match
      case Some(PagedKernel.Batch) => rowBlocks(kernels.attendBatchPaged(headDim), n, reach, heads, kvHeads, headDim): Unit
      case Some(PagedKernel.Once)  =>
        for once <- kernels.onceShape(heads, kvHeads, headDim) do
          val _ = kernels.attentionOncePaged(once)
          rowPartials(n, heads, headDim, rowSlices(reach, n, heads / once.group)): Unit
      case None                    => throw IllegalArgumentException("unsupported paged FP16 attention")

  /** Computes one causal query for each slot. The input and output start at the first
    * participating row. Each slot supplies its GPU page table and its inclusive absolute
    * position. Both byte offsets are relative to the base of each page, and `reach` is the
    * largest number of positions any row can see.
    */
  def pagedRows(q: DevPtr, out: DevPtr, slots: DevPtr, kOffset: Long, vOffset: Long, n: Int, reach: Int, shape: Heads, scoreScale: Float, sinks: DevPtr = DevPtr.Null): Unit =
    import shape.{headDim, heads, kvHeads, window}
    require(n >= 1 && n <= MaxGridY && reach > 0 && reach <= window)
    pagedKernel(shape, n, reach) match
      case Some(PagedKernel.Batch) =>
        val fused = kernels.attendBatchPaged(headDim)
        val (share, slices, part) = rowBlocks(fused, n, reach, heads, kvHeads, headDim)
        fused.rows.launch(n * slices, heads / share, share * Warp)(
          q, slots, kOffset, vOffset, out, heads, kvHeads, kvHeads * headDim, scoreScale, window, share, slices, part, counters, sinks,
        )
      case Some(PagedKernel.Once)  =>
        for once <- kernels.onceShape(heads, kvHeads, headDim) do
          val kernel = kernels.attentionOncePaged(once)
          sliced(once.group, n, reach, heads, headDim, out, sinks) { (grid, threads, part, slices) =>
            kernel.launch(grid, n, threads)(q, slots, kOffset, vOffset, part, out, heads, kvHeads, scoreScale, window, slices, heads / kvHeads / once.group, sinks)
          }
      case None                    => throw IllegalArgumentException("unsupported paged FP16 attention")

  /** What the kernel for batches uses for `n` rows that each belong to another sequence:
    * how many query heads of a key head a block takes, how many slices the positions are
    * cut into, and the room for the slices' sums. The room is sized for the most slices
    * there can be, as in `attendFused`.
    */
  private def rowBlocks(fused: Kernels.Fused[kernels.Kernel], n: Int, reach: Int, heads: Int, kvHeads: Int, headDim: Int): (Int, Int, DevPtr) =
    val share  = fusedBlock(fused.wide, heads / kvHeads, fused.rows.maxBlockThreads / Warp, 1, heads, driver.multiprocessors, reach).share
    val slices = fusedSlices(fused.wide, n * (heads / share), reach, driver.multiprocessors)
    val most   = fusedSlices(fused.wide, n * (heads / share), Int.MaxValue, driver.multiprocessors)
    (share, slices, if slices > 1 then partials(n.toLong * heads * most * (headDim + 2) * 4L) else DevPtr.Null)

  /** Attention for `n` rows that each belong to another sequence, in one launch. `places`
    * says where the cache of each row is and how far it reaches (`RowPlace` in common.cu).
    * `layer` says where the layer starts in every cache, and `reach` is the most positions
    * any row looks back on. It uses the kernel for batches if one exists for these heads,
    * with a group of blocks for each row; otherwise it uses the kernel that reads each key
    * once.
    */
  def rows(q: DevPtr, out: DevPtr, places: DevPtr, layer: Long, n: Int, reach: Int, heads: Int, kvHeads: Int, headDim: Int, scoreScale: Float, window: Int, sinks: DevPtr = DevPtr.Null): Unit =
    jointBatch(heads, kvHeads, headDim) match
      case Some(fused) =>
        val (share, slices, part) = rowBlocks(fused, n, reach, heads, kvHeads, headDim)
        fused.rows.launch(n * slices, heads / share, share * Warp)(q, places, layer, out, heads, kvHeads, kvHeads * headDim, scoreScale, window, share, slices, part, counters, sinks)
      case None =>
        val once = kernels.attentionOnce(heads, kvHeads, headDim).getOrElse(throw IllegalArgumentException("unsupported joint FP16 attention"))
        sliced(once.heads, n, reach, heads, headDim, out, sinks) { (grid, threads, part, slices) =>
          once.rows.launch(grid, n, threads)(q, places, layer, part, out, heads, kvHeads, scoreScale, window, slices, once.share, sinks)
        }

  /** Cuts `reach` positions into slices and calls `launch` to start the kernel on them.
    * It passes the grid width, the number of threads per block, the scratch for the
    * results of the slices, and the number of slices. It merges the slices if there are
    * several.
    */
  private def sliced(group: Int, n: Int, reach: Int, heads: Int, headDim: Int, out: DevPtr, sinks: DevPtr)(
      launch: (Int, Int, DevPtr, Int) => Unit,
  ): Unit =
    val blocks = heads / group // per row and slice
    val slices = rowSlices(reach, n, blocks)
    val width  = group * headDim // components a block produces
    val part   = rowPartials(n, heads, headDim, slices)
    launch(blocks * slices, Kernels.OnceWarps * Warp, part, slices)
    if slices > 1 then
      // Narrow outputs leave spare threads to process the slices in stripes.
      val stripes = if width > MergeStripedWidth then 1 else Math.clamp(slices / 4, 1, MaxBlockThreads / width)
      val threads = if stripes > 1 then width * stripes else Math.min(MaxBlockThreads, width)
      kernels.attentionMerge.launch(blocks, n, threads)(part, out, heads, blocks, headDim, slices, stripes, sinks)

  private def rowSlices(reach: Int, n: Int, blocks: Int): Int =
    val slices = Attention.onceSlices(reach, Math.multiplyExact(n, blocks), driver.multiprocessors)
    require(slices <= Int.MaxValue / blocks, "attention slice grid exceeds CUDA grid width")
    slices

  // A single slice writes directly to the output. With several slices, the scratch keeps
  // each allocation that was outgrown, so reserve sizes that grow in power-of-two steps
  // as the longest sequence advances.
  private def rowPartials(n: Int, heads: Int, headDim: Int, slices: Int): DevPtr =
    if slices == 1 then DevPtr.Null
    else partials(CacheStorage.bucket(n.toLong * heads * slices * (headDim + 2) * 4L))

  /** One block for each query head and row, with its threads in stripes over the positions. */
  private def attendStriped(c: Call): Unit =
    import c.*
    import span.n
    require(headDim <= MaxBlockThreads, s"head dimension $headDim exceeds $MaxBlockThreads")
    val stride = positions.min(window)
    val scratch = scores(n.toLong * heads * stride * 4L)
    // The launch and the reduction order stay fixed as the context or the batch grows.
    kernels.attention.launch(heads, n, MaxBlockThreads)(q, keys, values, scratch, out, pos0, heads, kvHeads, headDim, stride, scoreScale, window, sinks)

private object Attention:
  private val RowFirst = Seq(Way.Rows, Way.Kernel, Way.Products)
  private val BatchFirst = Seq(Way.Kernel, Way.Products, Way.Rows)

  private val ExactThreads = 256
  val ExactScoreBytes = 8L

  /** The data an attention kernel works on: queries and outputs for the rows of the span,
    * and the cached keys and values of the layer, with `width` values per position.
    */
  final case class Call(
      q: DevPtr,
      out: DevPtr,
      keys: DevPtr,
      values: DevPtr,
      width: Int,
      positions: Int,
      span: Span,
      heads: Int,
      kvHeads: Int,
      headDim: Int,
      scoreScale: Float,
      window: Int,
      origin: Int = 0,
      pages: Option[Pages] = None,
      sinks: DevPtr = DevPtr.Null,
      firstSlot: Int = 0,
      directQ8K: Option[WideBatch.DirectQ8K] = None,
  ):
    def pos0: Int = span.pos0 - origin
    // The GPU kernel interface uses zero for causal attention and a positive fixed right
    // edge for a prefix. A negative text end stands for a right edge that moves with the
    // centered window.
    def maskEnd: Int =
      if span.causal then 0
      else
        val end = span.untilKey(span.n - 1, window) - origin
        if span.textEnd.isDefined && window != Int.MaxValue then -end else end

  /** The kernels that read rows of paged sequences through their tables. */
  private enum PagedKernel:
    case Batch, Once

  /** A paged cache as the kernel for batches reads it: the page table of the sequence on
    * the GPU, and where the layer's keys and values begin in each page. A call with pages
    * has no `keys` and `values`, and its positions are the sequence's own.
    */
  final case class Pages(table: DevPtr, keys: Long, values: Long)

  final case class ProductScores(stride: Int, rows: Int, bytes: Long)

  /** The cache can already have room for the whole prompt. Keep the same scratch allocation
    * throughout it, but pack more queries into each product while the scores reach only part
    * of the cache. As for a gathered cache, round the stride up to a power of two. Every
    * chunk of a bidirectional span must keep the original right edge.
    */
  def productScores(heads: Int, positions: Int, span: Span, window: Int, origin: Int): ProductScores =
    val full = Math.clamp(ScoreBudgetBytes / (heads * 4L * positions), 1, span.n)
    val cells = full.toLong * positions
    val end = span.untilKey(span.n - 1, window) - origin
    val stride = if full == span.n then positions else CacheStorage.bucket(end).min(positions).toInt
    ProductScores(stride, (cells / stride).min(span.n).toInt, cells * heads * 4L)

  /** How many slices the single-pass row kernel cuts `reach` positions into. The count
    * gives every multiprocessor `OnceBlocksPerMultiprocessor` blocks. No slice is shorter
    * than `OnceShortestSlice`, and there are no more than `OnceMaxSlices` merge terms. As
    * `reach` grows, the count doubles, so growing decode contexts keep their launch shape
    * (`Foresight`).
    *
    * @param blocksPerSlice the blocks in one slice: key heads, shares and rows multiplied
    *                      together
    */
  def onceSlices(reach: Int, blocksPerSlice: Int, multiprocessors: Int): Int =
    val most = Math.clamp(OnceBlocksPerMultiprocessor.toLong * multiprocessors / blocksPerSlice, 1, OnceMaxSlices)
    val fit  = reach / OnceShortestSlice
    if fit >= most then most else Math.max(1, Integer.highestOneBit(fit))

  /** A block of the one-kernel attention: one warp for each combination of one of the
    * `share` query heads of a key head and one of the `tiles` tiles of positions. The
    * block reads keys and values once.
    */
  final case class FusedBlock(share: Int, tiles: Int):
    def warps: Int = share * tiles

  /** The block the one-kernel attention takes for `group` query heads per key head and
    * `rowTiles` tiles of rows. The kernel's registers limit a block to `most` warps.
    *
    * More warps mean less reading for the same arithmetic. The kernel for heads up to 128
    * runs best with about `FusedWarps` warps to a block. A block includes all query heads
    * of a key head among its warps if it can have so many. The kernel for wide heads
    * fills a multiprocessor with two blocks where each still has `WideLeastWarps` warps;
    * otherwise it fills the multiprocessor with one block. On prompts, it gives a block
    * at least `WideLeastTiles` tiles. On single-tile decode over a long context, every
    * warp serves a query head instead, so wide-GQA layers halve their DRAM reads. That
    * happens where `reach` is long enough for at least three chunks per slice at full
    * `most` sharing.
    *
    * It uses fewer tiles where the blocks would otherwise not be twice as many as the
    * multiprocessors. It uses no fewer than `FusedLeastWarps` warps, with which a block
    * mostly waits for what it reads.
    */
  def fusedBlock(wide: Boolean, group: Int, most: Int, rowTiles: Int, heads: Int, multiprocessors: Int, reach: Int = Int.MaxValue): FusedBlock =
    val warps  = if !wide then Math.min(FusedWarps, most) else if most / 2 >= WideLeastWarps then most / 2 else most
    val wideMaxShare = (Math.min(group, most) to 1 by -1).find(group % _ == 0).getOrElse(1)
    val fullWideDecode = wide && rowTiles == 1 &&
      reach.toLong >= 3L * FusedChunk * Math.max(1, multiprocessors / Math.max(1, heads / wideMaxShare))
    val shareCap = if !wide || fullWideDecode then most else Math.max(1, warps / WideLeastTiles)
    val share  = (Math.min(group, shareCap) to 1 by -1).find(group % _ == 0).getOrElse(1)
    val wanted = Math.clamp(Math.round(warps.toDouble / share), 1, most / share)
    val least  = Math.min(wanted, Math.ceilDiv(FusedLeastWarps, share))
    val tiles  = (wanted to least by -1).find(tiles => Math.ceilDiv(rowTiles, tiles) * (heads / share) >= 2 * multiprocessors).getOrElse(least)
    // And no more tiles than the rows fill: a warp without rows still multiplies.
    FusedBlock(share, Math.min(tiles, rowTiles))

  /** A block of `tiles` tiles of rows of one query head, where the kernel for heads up to
    * 128 can use it. That takes three conditions. The warps of the block fit in a
    * multiprocessor. The blocks are twice as many as the multiprocessors, so the positions
    * need no slices and there is one launch, as with the usual block. And the last block of
    * a head has at most an eighth of the rows' tiles empty. Warps without rows still
    * multiply; 1,024 rows are 64 tiles and leave 8 of 72 empty in blocks of 12, which the
    * figures include.
    *
    * The usual block reads keys and values once for all query heads of a key head. But a
    * multiprocessor assigns the warps of a block to its four quarters by their number. A
    * quarter multiplies or does other arithmetic, and all warps wait for each other at the
    * barrier of every chunk of positions. The 10 warps of five query heads and two tiles
    * lie 3, 3, 2, 2 and run at the pace of three. Twelve warps divide evenly among the
    * quarters: 1,024 rows of 40 heads on 8 of 128 at 8,192 positions take 4.52 ms against
    * 5.10 on an RTX A4000, and at 1,024 positions they take 0.50 against 0.48. Four warps
    * put one warp in each quarter and several blocks on a multiprocessor, with none
    * waiting for another. That takes 2.30 ms against 2.89 on an RTX 4080 at every length,
    * where 12 warps give a speedup of 1.04 times, and 5.19 against 5.10 on the A4000. The
    * shape a card takes is measured for each number of positions
    * (`AttentionPlan.headBlocks`). A row's sums do not depend on its block where every
    * block begins at the first position: the bits are the same. Rows whose window no longer
    * reaches back to the first position keep the usual block (`attendFused`).
    *
    * @param tiles 0 for the usual block: none of these
    */
  def headBlock(tiles: Int, wide: Boolean, most: Int, rowTiles: Int, heads: Int, multiprocessors: Int): Option[FusedBlock] =
    val blocks = if tiles > 0 then Math.ceilDiv(rowTiles, tiles) else 0
    Option.when(tiles > 0 && !wide && most >= tiles && (blocks * tiles - rowTiles) * 8 <= rowTiles && blocks.toLong * heads >= 2L * multiprocessors):
      FusedBlock(1, tiles)

  /** The tiles of rows of the block `usual`, with fewer of the `group` query heads of a key
    * head and `FewerWarps` warps to a block. Each quarter of a multiprocessor gets one
    * warp, as with blocks of four tiles of one head. It keeps the rows of the usual block,
    * and so its bits wherever a row begins to see. For 1,024 rows of 32 heads on 2 of 128
    * on an RTX 4090, four heads to a block instead of eight take 0.288 ms against 0.353
    * under a window of 2,048. At 8,192 positions without a window they take 1.066 against
    * 1.265. It returns None where the usual block has at most `FewerWarps` warps, where
    * `FewerWarps` is not a multiple of its tiles, or where the resulting number of query
    * heads per block does not divide `group`.
    */
  def fewerHeads(usual: FusedBlock, group: Int, wide: Boolean): Option[FusedBlock] =
    val share = FewerWarps / usual.tiles
    Option.when(!wide && usual.warps > FewerWarps && share * usual.tiles == FewerWarps && group % share == 0)(FusedBlock(share, usual.tiles))

  /** How many slices the kernel for batches uses to cut the positions its rows look back
    * on. Each slice has blocks of its own. Without slices, a few rows have only a few
    * blocks, and each block walks all the positions while most of the GPU is idle. One
    * row on 3,350 positions (40 heads on 8 of 128, an RTX A4000) took 0.32 ms without
    * slices, and takes 0.060 ms in 12 slices, where the kernel for a few rows takes 0.137.
    *
    * The count gives every multiprocessor two blocks, or one block for the kernel for wide
    * heads (16 rows of 16 heads of 512 on 4,000 positions: 0.138 ms with a block to a
    * multiprocessor, 0.205 with two). No slice is shorter than a chunk of positions. As
    * `reach` grows, the number doubles. So a context that grows token by token changes the
    * shape of its launch a few times and not at every chunk. A launch that keeps its shape
    * is one the device can be given before the host launches it (`Foresight`).
    *
    * @param blocks the blocks there are without slices
    */
  def fusedSlices(wide: Boolean, blocks: Int, reach: Int, multiprocessors: Int): Int =
    val most = Math.clamp((if wide then 1 else 2) * multiprocessors / blocks, 1, Math.max(1, SliceCounters / blocks))
    val fit  = reach / FusedChunk
    if fit >= most then most else Math.max(1, Integer.highestOneBit(fit))

  /** Positions the kernel for batches takes in one step: CHUNK in attention.cu. */
  private[cuda] val FusedChunk      = 32
  private[cuda] val SliceCounters   = 4096

  private val FusedWarps      = 8
  inline val FewerWarps       = 4 // One warp per quarter of a multiprocessor.
  private val FusedLeastWarps = 4
  private val WideLeastWarps  = 6
  private val WideLeastTiles  = 2

  private val OnceBlocksPerMultiprocessor = 4
  val OnceShortestSlice           = 32
  val OnceMaxSlices               = 64

  // Shapes of blocks, set by how the kernels are written, not by the device.
  inline val MergeStripedWidth = Kernels.MaxBlockThreads / 2 // At least two stripes must fit in a block.

  /** Upper bound for the score matrices of one batched attention call. */
  val ScoreBudgetBytes = 256L << 20
