package scallama.cuda

import scallama.backend.{Heads, Span}
import scallama.cuda.AttentionPlan.Way

/** The load-time plan lookup and trial. A device supplies launches over temporary buffers
  * that stay alive until the last timed cell has finished.
  */
private abstract class AttentionCalibration(exact: Boolean, remembered: Option[Remembered], timer: Trials.Timer):
  protected def withSamples(shape: Heads, positions: Int, mostRows: Int)(score: AttentionPlan.Sample => AttentionPlan.Plan): AttentionPlan.Plan

  private var measured = Map.empty[Heads, AttentionPlan.Plan]

  /** The plan for a kind of heads, for tests and the report. */
  def plan(heads: Heads): Option[AttentionPlan.Plan] = measured.get(heads)

  protected final def plans: Map[Heads, AttentionPlan.Plan] = measured

  /** Measures, for each of these heads on a cache of `positions` positions, which way is
    * the fastest for how many rows, up to `mostRows`, on how many positions, and takes
    * that way from then on. What an earlier run measured for the same holds, unless it is
    * asked for `again`.
    */
  final def calibrate(heads: Seq[Heads], positions: Int, mostRows: Int, again: Boolean = false): Unit =
    if !exact then
      val reach = Math.min(positions, AttentionPlan.ReachLadder.last)
      measured = heads.distinct.map { shape =>
        val what = AttentionPlan.key(shape, reach, mostRows)
        shape -> remembered.filterNot(_ => again).flatMap(_(what)).flatMap(AttentionPlan.Plan.read).getOrElse {
          val made = withSamples(shape, reach, mostRows)(AttentionPlan.trial(mostRows, reach, timer))
          remembered.foreach(_(what) = made.written)
          made
        }
      }.toMap

/** Attention on the device. With a float16 cache it can be computed row by row, as batched
  * products with a softmax between them, or by the kernel that does a batch at once
  * (`AttentionPlan`), and which is the fastest for how many rows on how many positions is
  * measured for a model's heads when it has been loaded (`calibrate`).
  *
  * @param exact   whether to use float32 keys and values and fixed reductions per query head
  * @param blas    cuBLAS, where the library works
  * @param fewRows below how many rows a causal span goes row by row where nothing was measured
  * @param only    a way to take wherever it exists, in place of what was measured
  * @param remembered what was measured on this device in earlier runs, and where this run's
  *                measurements are kept for the next
  */
private final class Attention(
    driver: Driver, memory: DeviceMemory, val kernels: Kernels, exact: Boolean, blas: Option[Cublas], fewRows: Int, only: Option[Way] = None,
    remembered: Option[Remembered] = None, apart: () => Boolean = () => false,
) extends AttentionCalibration(exact, remembered, Trials.Timer(driver.synchronize)):
  import Attention.*
  import Kernels.{MaxBlockThreads, MaxRowsPerPass, Warp}
  import kernels.convert

  private val scores      = kernels.operand(DenseWorkspace.Operand.Temporary) // attention scores
  private val partials    = kernels.operand(DenseWorkspace.Operand.Temporary) // per-slice results of sliced attention
  private val pointers    = kernels.operand(DenseWorkspace.Operand.Pointers) // pointer arrays for batched products
  private val queriesHalf = kernels.operand(DenseWorkspace.Operand.HalfInput) // queries as float16, for batched products with a float16 cache
  private val weightsHalf = memory.scratch() // and the attention weights of those products

  /** A counter for every group of rows and heads whose slices have a block each: the
    * kernel for batches counts its blocks in there and leaves it at zero.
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

  /** The attention of a span, by the way that was asked for, else by the one measured to
    * be the fastest for so many rows on so many positions, else by default: a few rows one by
    * one, a batch at once.
    */
  def apply(shape: Heads, call: Call): Unit =
    if exact then attendExact(call)
    else if call.pages.isEmpty && checksSeparately(call.span) then
      // Verification uses the reduction of one generated row for both scores.
      // Keep the two rows together through the recurrent layers.
      for first <- 0 until call.span.n do
        val at = first.toLong * call.heads * call.headDim
        val span = call.span.copy(n = 1, pos0 = call.span.pos0 + first)
        apply(shape, call.copy(q = call.q.floats(at), out = call.out.floats(at), span = span))
    else
      val way = chosen(shape, call.span, call.origin)
      require(way.isDefined, s"no attention route for $shape and ${call.span}")
      require(call.pages.isEmpty || way.contains(Way.Kernel), "only the kernel for batches reads a cache through its pages")
      way.foreach(run(_, call))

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

  /** Whether a span of a paged cache is read through the table of its pages, with no copy:
    * where the way `apply` takes for the span is the kernel for batches. The other ways
    * read a cache in one piece, which the caller gathers the pages into.
    */
  def takesPages(shape: Heads, span: Span): Boolean = !exact && chosen(shape, span).contains(Way.Kernel)

  /** Both the fused batch and whole-row kernels can read a wrapped view
    * directly. For a verification pair, gather once. Each row can
    * select a different reader from the one planned for the pair.
    */
  def takesRing(shape: Heads, span: Span, origin: Int): Boolean =
    !exact && !checksSeparately(span) && chosen(shape, span, origin).exists {
      case Way.Kernel   => true
      case Way.Rows     => kernels.onceShape(shape.heads, shape.kvHeads, shape.headDim).isDefined
      case Way.Products => false
    }

  private def run(way: Way, call: Call): Unit = way match
    case Way.Kernel   => batchKernel(call).foreach(attendFused(_, call))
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
    val plan = driver.temporary { alloc =>
      val blocks = sizes.map { bytes =>
        val block = alloc(bytes)
        driver.zero(block, bytes)
        block
      }
      val Seq(q, out, keys, values) = blocks
      score { (way, rows, reach) =>
        val span = Span(0, rows, reach - rows)
        // Row by row is tried up to the number of rows its kernels take in one pass.
        Option.when(exists(way, shape, span) && (way != Way.Rows || rows <= MaxRowsPerPass)) {
          val call = Call(q, out, keys, values, width, positions, span, heads, kvHeads, headDim, (1 / Math.sqrt(headDim)).toFloat, window)
          () => run(way, call)
        }
      }
    }
    // The first sequence slot needs what the trials took: about 770 MiB for gemma4:31b, which has
    // no such room on a card of 24 GB. A split plans with these operands.
    if kernels.workspace.isEmpty then memory.settle()
    plan

  /** The causal route for each kind of head, including any applicable override. */
  def describe: Seq[String] =
    if exact then Seq("attention: float32 scores with overflow recovery and a float64 weighted sum per query head")
    else plans.toSeq.sortBy((shape, _) => (shape.headDim, shape.heads, shape.kvHeads)).map { (shape, plan) =>
      val window = if shape.window == Int.MaxValue then "" else s", window of ${shape.window}"
      val forced = only.filter(exists(_, shape, Span(0, 1, 0)))
      val route = forced.fold(plan.described)(way => s"${way.described} (forced)")
      s"attention, ${shape.heads} heads on ${shape.kvHeads} of ${shape.headDim}$window: $route"
    }

  /** Row by row: the kernel that reads each key once where there is one for these heads,
    * else the striped one.
    */
  private def attendRows(c: Call): Unit =
    import c.{headDim, heads, kvHeads, span}
    kernels.attentionOnce(heads, kvHeads, headDim) match
      case Some(once) => attendOnce(once, c, Math.min(span.pos0 + span.n, c.window))
      case None       => attendStriped(c)

  /** One block per (query, head). Its reduction starts at the first visible key, regardless
    * of the cache view's origin. Chunking changes only which blocks share the score buffer.
    * A bidirectional span keeps its original right edge across all chunks.
    */
  private def attendExact(c: Call): Unit =
    import c.*
    val end = span.untilKey(span.n - 1, window) - origin
    // A one-token pass may be launched ahead. Its score stride and allocation must still
    // fit the following token when its context grows.
    val reach =
      if span.textEnd.nonEmpty then Math.min(end.toLong, 2L * span.lookback(window) - 1).toInt
      else if span.n == 1 then Math.min(positions, window)
      else if span.causal then Math.min(end, window)
      else end - Math.max(0, pos0 + 1 - window)
    val rowBytes = heads.toLong * reach * ExactScoreBytes
    val chunk = Math.clamp(ScoreBudgetBytes / rowBytes, 1, Math.min(span.n, 65535))
    // Scratch retains old allocations. Growing geometrically bounds their total when a
    // sequence advances one token at a time.
    val scratch = scores(CacheStorage.bucket(chunk * rowBytes))
    for first <- 0 until span.n by chunk do
      val at = first.toLong * heads * headDim
      kernels.attention.launch(heads, Math.min(chunk, span.n - first), ExactThreads)(
        q.floats(at), keys, values, scratch, out.floats(at), pos0 + first, heads, kvHeads, headDim,
        reach, scoreScale, span.lookback(window), maskEnd, sinks,
      )

  /** A batch of rows in one kernel on the tensor cores. Scores, softmax and the sum of the
    * values are computed a chunk of positions at a time and the scores never leave the
    * registers; as products with a softmax between them (`attendBatched`) they are a matrix
    * in device memory that is written once and read three times, which for 1,024 rows on
    * 3,072 positions took five times as long (7.0 ms against 1.4 on an RTX A4000, 40 heads
    * of 128), and for 16 rows ten times, because the products have a cost that does not
    * depend on their size.
    */
  private def attendFused(linear: Kernels.Fused[kernels.Kernel], c: Call): Unit =
    import c.*
    val fused  = pages.fold(linear)(_ => kernels.attendBatchPaged(headDim))
    val reach  = Math.min(span.untilKey(span.n - 1, window), window.toLong + fused.tile * (fused.kernel.maxBlockThreads / Warp)).toInt
    val block  = fusedBlock(fused.wide, heads / kvHeads, fused.kernel.maxBlockThreads / Warp, Math.ceilDiv(span.n, fused.tile), heads, driver.multiprocessors, reach)
    val groups = Math.ceilDiv(span.n, fused.tile * block.tiles)
    // What the rows of a block look back on at most, cut into slices where the blocks are few.
    val spanReach = Math.min(span.untilKey(span.n - 1, window), window.toLong + fused.tile * block.tiles).toInt
    val blocks = groups * (heads / block.share)
    val slices = fusedSlices(fused.wide, blocks, spanReach, driver.multiprocessors)
    // Room for as many slices as these blocks can ever have: memory asked for in the middle
    // of a pass, when a context has grown into one more slice, would end a pass that the
    // device was given ahead (`Foresight`).
    val most   = fusedSlices(fused.wide, blocks, Int.MaxValue, driver.multiprocessors)
    val part   = if slices > 1 then partials(span.n.toLong * heads * most * (headDim + 2) * 4L) else DevPtr.Null
    val (grid, threads) = (groups * slices, block.warps * Warp)
    // The rows of a cache in one piece, or of the table of its pages and the layer's place in every page.
    pages match
      case None       =>
        fused.kernel.launch(grid, heads / block.share, threads)(q, keys, values, out, span.n, pos0, heads, kvHeads, width, scoreScale, span.lookback(window), maskEnd, block.share, slices, part, counters, sinks, firstSlot, positions)
      case Some(from) =>
        fused.kernel.launch(grid, heads / block.share, threads)(q, from.table, from.keys, from.values, out, span.n, pos0, heads, kvHeads, width, scoreScale, span.lookback(window), maskEnd, block.share, slices, part, counters, sinks)

  /** Per head h, with K and V the cached rows of its key/value head (headDim × total, strided):
    * `S_h (total × rows) = scale · Kᵀ · Q_h`, `P_h` = softmax of `S_h` over what a row may see,
    * `O_h (headDim × rows) = V · P_h`. Query rows are taken in chunks so the score matrices stay
    * within a fixed budget.
    *
    * Keys and values are multiplied as the cache holds them. With a float16 cache the queries
    * are narrowed to match and the softmax writes `P_h` as float16: products of float16 run on
    * the tensor cores, twice as fast here as those of float32, and are still summed in float32.
    */
  private def attendBatched(gemm: Cublas, c: Call): Unit =
    import c.*
    import span.n
    val group   = heads / kvHeads
    val chunk   = Math.clamp(ScoreBudgetBytes / (heads.toLong * positions * 4L), 1, n)
    val scoreBytes = chunk.toLong * heads * positions * 4L
    val scratch = scores(if kernels.workspace.isDefined then DenseWorkspace.aligned(scoreBytes) + scoreBytes / 2 else scoreBytes)
    val precision = Cublas.Precision.Half
    val elems = n.toLong * heads * headDim
    val queries = queriesHalf(elems * 2L)
    val weights = if kernels.workspace.isDefined then scratch + DenseWorkspace.aligned(scoreBytes) else weightsHalf(scoreBytes / 2)
    convert(kernels.toHalf, q, queries, elems)
    /** The address `elems` numbers into what the products read. */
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
        val (at, of) = (rowsAt + h.toLong * headDim, h.toLong * rows * positions)
        Seq(read(keys, kvAt), read(queries, at), scratch.floats(of), read(weights, of), read(values, kvAt), out.floats(at))
      }
      driver.upload(ptrs, perHead.transpose.flatten.map(_.address).toArray)
      gemm.batched(precision, true, total, rows, headDim, scoreScale, column(0), width, column(1), heads * headDim, column(2), positions, heads)
      kernels.softmaxHalf.launch(rows, heads, 256)(scratch, weights, rows, pos0 + first, positions, span.lookback(window), maskEnd, sinks)
      gemm.batched(precision, false, headDim, rows, total, 1f, column(4), width, column(3), positions, column(5), heads * headDim, heads)

  /** The kernel that reads keys and values in whole rows, on slices of the cached positions
    * small enough that the device is occupied even by a short context.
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

  /** One paged decode row prefers the kernel that reads each key once when its
    * visible reach selects rows. Other cells and multi-sequence batches prefer the
    * batch kernel. Either can read the pages when the preferred kernel is unavailable.
    * Forced products need a contiguous view, and forced rows require the once kernel.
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

  /** Reserve all partial sums before a decode batch writes its new KV rows, and have the
    * kernel made where this is its first use.
    */
  def preparePagedRows(n: Int, reach: Int, shape: Heads): Unit =
    import shape.{headDim, heads, kvHeads}
    require(n >= 1 && n <= 65535 && reach > 0)
    pagedKernel(shape, n, reach) match
      case Some(PagedKernel.Batch) => rowBlocks(kernels.attendBatchPaged(headDim), n, reach, heads, kvHeads, headDim): Unit
      case Some(PagedKernel.Once)  =>
        for once <- kernels.onceShape(heads, kvHeads, headDim) do
          val _ = kernels.attentionOncePaged(once)
          rowPartials(n, heads, headDim, rowSlices(reach, n, heads / once.group)): Unit
      case None                    => throw IllegalArgumentException("unsupported paged FP16 attention")

  /** One causal query per slot. The input and output start at the first participating row.
    * Each slot supplies its device page table and inclusive absolute position. Both byte
    * offsets are relative to the base of each page, and `reach` is the largest visible count.
    */
  def pagedRows(q: DevPtr, out: DevPtr, slots: DevPtr, kOffset: Long, vOffset: Long, n: Int, reach: Int, shape: Heads, scoreScale: Float, sinks: DevPtr = DevPtr.Null): Unit =
    import shape.{headDim, heads, kvHeads, window}
    require(n >= 1 && n <= 65535 && reach > 0 && reach <= window)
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

  /** The blocks the kernel for batches has for `n` rows that each belong to another
    * sequence: how many query heads of a key head a block takes, into how many slices the
    * positions are cut, and the room for the slices' sums. (Room for the most slices there
    * can be, as in `attendFused`.)
    */
  private def rowBlocks(fused: Kernels.Fused[kernels.Kernel], n: Int, reach: Int, heads: Int, kvHeads: Int, headDim: Int): (Int, Int, DevPtr) =
    val share  = fusedBlock(fused.wide, heads / kvHeads, fused.rows.maxBlockThreads / Warp, 1, heads, driver.multiprocessors, reach).share
    val slices = fusedSlices(fused.wide, n * (heads / share), reach, driver.multiprocessors)
    val most   = fusedSlices(fused.wide, n * (heads / share), Int.MaxValue, driver.multiprocessors)
    (share, slices, if slices > 1 then partials(n.toLong * heads * most * (headDim + 2) * 4L) else DevPtr.Null)

  /** Attention for `n` rows that each belong to another sequence, in one launch: `places`
    * says where each row's cache is and how far it reaches (`RowPlace` in common.cu), `layer`
    * where the layer starts in every cache, and `reach` is the most positions any row looks
    * back on. By the kernel for batches where there is one for these heads, a row to a group
    * of blocks, else by the kernel that reads each key once.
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

  /** Cuts `reach` positions into slices, has `launch` start the kernel on them (given the
    * width of its grid, the threads of a block, the scratch for the slices' results and their
    * number), and merges the slices if there are several.
    */
  private def sliced(group: Int, n: Int, reach: Int, heads: Int, headDim: Int, out: DevPtr, sinks: DevPtr)(
      launch: (Int, Int, DevPtr, Int) => Unit,
  ): Unit =
    val blocks = heads / group // per row and slice
    val slices = rowSlices(reach, n, blocks)
    val width  = group * headDim // components a block puts out
    val part   = rowPartials(n, heads, headDim, slices)
    launch(blocks * slices, Kernels.OnceWarps * Warp, part, slices)
    if slices > 1 then
      // Narrow outputs leave threads to take the slices in stripes.
      val stripes = if width > MergeStripedWidth then 1 else Math.clamp(slices / 4, 1, MaxBlockThreads / width)
      val threads = if stripes > 1 then width * stripes else Math.min(MaxBlockThreads, width)
      kernels.attentionMerge.launch(blocks, n, threads)(part, out, heads, blocks, headDim, slices, stripes, sinks)

  private def rowSlices(reach: Int, n: Int, blocks: Int): Int =
    val slices = Attention.onceSlices(reach, Math.multiplyExact(n, blocks), driver.multiprocessors)
    require(slices <= Int.MaxValue / blocks, "attention slice grid exceeds CUDA grid width")
    slices

  // A single slice writes straight to the output. With several, the scratch retains each
  // outgrown allocation, so reserve geometrically as the longest sequence advances.
  private def rowPartials(n: Int, heads: Int, headDim: Int, slices: Int): DevPtr =
    if slices == 1 then DevPtr.Null
    else partials(CacheStorage.bucket(n.toLong * heads * slices * (headDim + 2) * 4L))

  /** One block per query head, its threads in stripes over the positions. */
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

  /** What an attention kernel works on: queries and outputs of the span's rows, and the cached
    * keys and values of the layer, `width` values per position.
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
  ):
    def pos0: Int = span.pos0 - origin
    // The device ABI uses zero for causal, a positive fixed right edge for a prefix,
    // and a negative text end for a right edge that advances with the centered window.
    def maskEnd: Int =
      if span.causal then 0
      else
        val end = span.untilKey(span.n - 1, window) - origin
        if span.textEnd.isDefined && window != Int.MaxValue then -end else end

  /** The kernels that read rows of paged sequences through their tables. */
  private enum PagedKernel:
    case Batch, Once

  /** A paged cache as the kernel for batches reads it: the table of the sequence's pages on
    * the device, and where the layer's keys and values begin in every page. A call with
    * pages has no `keys` and `values`, and its positions are the sequence's own.
    */
  final case class Pages(table: DevPtr, keys: Long, values: Long)

  /** Into how many slices the single-pass row kernel cuts `reach` positions: enough to give
    * every multiprocessor `OnceBlocksPerMultiprocessor` blocks without making slices shorter
    * than `OnceShortestSlice` or creating more than `OnceMaxSlices` merge terms. On the way
    * there the count doubles so growing decode contexts keep their launch shape (`Foresight`).
    *
    * @param blocksPerSlice blocks one slice consists of: key heads, shares and rows together
    */
  def onceSlices(reach: Int, blocksPerSlice: Int, multiprocessors: Int): Int =
    val most = Math.clamp(OnceBlocksPerMultiprocessor.toLong * multiprocessors / blocksPerSlice, 1, OnceMaxSlices)
    val fit  = reach / OnceShortestSlice
    if fit >= most then most else Math.max(1, Integer.highestOneBit(fit))

  /** A block of the one-kernel attention: a warp for each of `share` query heads of one key
    * head and each of `tiles` tiles of positions. Keys and values are read once for the block.
    */
  final case class FusedBlock(share: Int, tiles: Int):
    def warps: Int = share * tiles

  /** The block the one-kernel attention takes, for `group` query heads to a key head and
    * `rowTiles` tiles of rows, where the kernel's registers allow a block `most` warps.
    *
    * More warps mean less reading for the same arithmetic. The kernel for heads up to 128
    * runs best with about `FusedWarps` to a block, all query heads of a key head among them
    * if a block can have so many. The one for wide heads fills a multiprocessor with two
    * blocks where each still has `WideLeastWarps` warps, else with one, and gives a block at
    * least `WideLeastTiles` tiles on prompts; on single-tile decode over a long context
    * (`reach` long enough for at least three chunks per slice at full `most` sharing), every
    * warp serves a query head instead so wide-GQA layers halve their DRAM reads.
    *
    * Fewer tiles where the blocks would otherwise not be twice as many as the
    * multiprocessors, but no fewer than `FusedLeastWarps` warps, with which a block mostly
    * waits for what it reads.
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
    // And no more than the rows fill: a warp without rows only multiplies.
    FusedBlock(share, Math.min(tiles, rowTiles))

  /** Into how many slices the kernel for batches cuts the positions its rows look back on,
    * each with blocks of its own. Without slices a few rows have a few blocks, each of which
    * walks all the positions while most of the device stands still: one row on 3,350
    * positions (40 heads on 8 of 128, an RTX A4000) took 0.32 ms so, and takes 0.060 ms in
    * 12 slices, where the kernel for a few rows takes 0.137.
    *
    * As many slices as give every multiprocessor two blocks, or one of the kernel for wide
    * heads (16 rows of 16 heads of 512 on 4,000 positions: 0.138 ms with a block to a
    * multiprocessor, 0.205 with two), none shorter than a chunk of positions. On the way
    * there the number doubles: a context that grows token by token then changes the shape
    * of its launch a few times and not at every chunk, and a launch that keeps its shape
    * is one the device can be given ahead (`Foresight`).
    *
    * @param blocks the blocks there are without slices
    */
  def fusedSlices(wide: Boolean, blocks: Int, reach: Int, multiprocessors: Int): Int =
    val most = Math.clamp((if wide then 1 else 2) * multiprocessors / blocks, 1, Math.max(1, SliceCounters / blocks))
    val fit  = reach / FusedChunk
    if fit >= most then most else Math.max(1, Integer.highestOneBit(fit))

  /** Positions the kernel for batches takes in one step: CHUNK in attention.cu. */
  private val FusedChunk    = 32
  private val SliceCounters = 4096

  private val FusedWarps      = 8
  private val FusedLeastWarps = 4
  private val WideLeastWarps  = 6
  private val WideLeastTiles  = 2

  private val OnceBlocksPerMultiprocessor = 4
  val OnceShortestSlice           = 32
  val OnceMaxSlices               = 64

  // Shapes of blocks, set by how the kernels are written, not by the device.
  private val MergeStripedWidth = 512

  /** Upper bound for the score matrices of one batched attention call. */
  val ScoreBudgetBytes = 256L << 20
