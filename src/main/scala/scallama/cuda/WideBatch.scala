package scallama.cuda

import scallama.backend.{Heads, KvCacheType, Span}
import scallama.cuda.CudaBackend.DevKv

/** The kernels for the prompt batches of wide heads (`D = 256`, compute capability 8.0 and
  * later), their slices, and the choice among them at load time.
  *
  * Beside the kernel of 8 rows a warp (`Wide8`), there are two kernels of 16 rows a warp:
  * `Batch16`, on float16 keys and values, and `Q8K`, which reads the keys as a Q8 cache holds
  * them and so saves gathering them. All three add up the values over the context in float32.
  * Which one is fastest depends on the card: at 39,024 positions, `Q8K` was fastest on an RTX
  * 4080 SUPER and an RTX 5070 Ti, and `Batch16` on an RTX PRO 4000 Blackwell. So `trial` times
  * them on each card and keeps `Wide8` wherever none is clearly ahead.
  */
private[cuda] object WideBatch:
  inline val HeadDim = 256 // The width compiled for both 16-row kernels.
  inline val TileRows = 16 // Rows per warp for attend_batch_wide and attend_q8k.
  val MinRows                  = 32
  /** The warps in a block. Both kernels use about 250 registers a thread, which leaves room for
    * a block of 256 threads.
    */
  val Warps                    = 8
  val MaxWaveSlices            = 5
  val MinWavePositionsPerSlice = 1024
  val WrittenPrefix            = "wide:"
  private val MinWaveGain      = 0.08
  private val WaveTolerance    = 0.05

  enum Route(val name: String, val described: String, val chunk: Int, val directQ8K: Boolean):
    case Wide8   extends Route("wide8", "8-row wide kernel", 32, false)
    case Batch16 extends Route("batch16", "16-row float16 kernel", 32, false)
    case Q8K     extends Route("q8k", "16-row Q8-K kernel", 32, true)

  final case class Choice(route: Route, sliced: Boolean):
    def written: String   = s"$WrittenPrefix${route.name}:${if sliced then 1 else 0}"
    def described: String = s"${route.described}${if sliced then ", wave-sliced" else ""}"

  object Choice:
    def read(text: String): Option[Choice] = text.stripPrefix(WrittenPrefix).split(':') match
      case Array(name, flag) if flag == "0" || flag == "1" =>
        Route.values.find(_.name == name).map(Choice(_, flag == "1"))
      case _ => None

  /** What `Q8K` reads for one prompt batch: the keys in Q8, either in the cache or in the
    * scratch of its pages, and the values gathered into float16 in the order of the positions.
    */
  final case class DirectQ8K(keys: DevPtr, values: DevPtr, firstSlot: Int, capacity: Int)

  /** The kernels of 16 rows a warp, each compiled when it is first asked for. */
  final class Entries[K](val batch16: Option[K], batch16PagedFn: () => Option[K], q8kFn: () => Option[K]):
    lazy val batch16Paged: Option[K] = batch16PagedFn()
    lazy val q8k: Option[K]          = q8kFn()

  def entries(kernels: Kernels): Entries[kernels.Kernel] =
    def fits(kernel: kernels.Kernel) = kernel.maxBlockThreads >= Warps * Kernels.Warp
    val batch16 = kernels.attendBatchModule.map(_.kernel("attend_batch_wide_d" + HeadDim)).filter(fits)
    def paged   = Option.when(batch16.isDefined)(kernels.load("attention.cu", DenseEntries.PagedRows).kernel("attend_batch_wide_paged_d" + HeadDim)).filter(fits)
    def q8k     = Option.when(!kernels.exact && kernels.driver.hasAsyncCopies)(kernels.load("attention_q8.cu").kernel("attend_q8k_d" + HeadDim)).filter(fits)
    Entries(batch16, () => paged, () => q8k)

  /** The block shape for 16-row/warp `D = 256` kernels. It shares keys across as many query
    * heads of a KV head as fit, then stacks query row tiles to fill the block's warps (for
    * example 4h x 2t = 8w for GQA-4 at 1,024 rows). This halves K/V global reads relative to
    * 4-warp blocks.
    */
  def block(group: Int, most: Int, rowTiles: Int): Attention.FusedBlock =
    val share = (Math.min(group, most) to 1 by -1).find(group % _ == 0).getOrElse(1)
    val tiles = Math.min(rowTiles, Math.max(1, most / share))
    Attention.FusedBlock(share, tiles)

  /** Maximum slice count that stays within `Attention.ScoreBudgetBytes` for partial sums. */
  def maxSlicesByBudget(n: Int, heads: Int, headDim: Int): Int =
    val perSlice = n.toLong * heads * (headDim + 2) * 4L
    if perSlice <= 0L then 1 else Math.max(1, (Attention.ScoreBudgetBytes / perSlice).toInt)

  /** Into how many slices a wide batch is cut so that its blocks fill whole waves of the card's
    * multiprocessors. It is 1 unless some count up to `MaxWaveSlices` raises the filled share of
    * the waves by at least 8 points (`MinWaveGain`). Then it is the smallest count that comes
    * within `WaveTolerance` of the best. `slices` asks for it only when `sliced` is enabled and
    * `fusedSlices` does not slice the batch already.
    */
  def waveSlices(blocks: Int, resident: Int, reach: Int, multiprocessors: Int, chunk: Int, maxByBudget: Int = MaxWaveSlices): Int =
    val wave       = Math.max(1, multiprocessors * Math.max(1, resident))
    val byCounters = Math.max(1, Attention.SliceCounters / Math.max(1, blocks))
    val byReach    = Math.max(1, reach / Math.max(MinWavePositionsPerSlice, chunk * 8))
    val cap        = Math.min(MaxWaveSlices, Math.min(maxByBudget, Math.min(byCounters, byReach)))
    if cap <= 1 then 1
    else
      def eff(s: Int): Double = (s.toLong * blocks).toDouble / (Math.ceilDiv(s.toLong * blocks, wave.toLong) * wave.toLong)
      val base = eff(1)
      val best = (1 to cap).map(eff).max
      if best - base < MinWaveGain then 1
      else (2 to cap).find(s => eff(s) >= best - WaveTolerance).getOrElse(1)

  def slices(blocks: Int, resident: Int, reach: Int, multiprocessors: Int, chunk: Int, sliced: Boolean, maxByBudget: Int): Int =
    val base = Attention.fusedSlices(wide = true, blocks, reach, multiprocessors)
    if !sliced || base > 1 then base
    else waveSlices(blocks, resident, reach, multiprocessors, chunk, maxByBudget)

  def mostSlices(blocks: Int, multiprocessors: Int, sliced: Boolean, maxByBudget: Int): Int =
    val base = Attention.fusedSlices(wide = true, blocks, Int.MaxValue, multiprocessors)
    if !sliced then base
    else Math.max(base, Math.min(MaxWaveSlices, Math.min(maxByBudget, Math.max(1, Attention.SliceCounters / Math.max(1, blocks)))))

  /** Runs direct-Q8-K attention for `CacheStorage.attendWhole`. It leaves keys in Q8, either in
    * the layer's cache plane with `CacheView` or in contiguous page scratch, gathers only the
    * values into FP16, and dispatches through `attention`.
    */
  def attendDirectQ8K(
      driver: Driver, kernels: Kernels, cache: DevKv, layer: Int, span: Span, first: Int, rows: Int,
      shape: Heads, scale: Float, sinks: DevPtr, query: DevPtr, result: DevPtr,
      paged: Option[(DevPtr, DevPtr)], viewStart: Int, workspace: Long => (DevPtr, DevPtr), attention: Attention,
  ): Unit =
    val direct    = prepareQ8K(driver, kernels, cache, layer, first, rows, paged, viewStart, workspace)
    val l         = cache.layout.layers(layer)
    val positions = Math.min(l.capacity.toLong, Math.max(scallama.backend.KvPages.BlockSize.toLong, CacheStorage.bucket(rows))).toInt
    val view      = span.copy(pos0 = span.pos0 - first, textEnd = span.textEnd.map(_ - first))
    attention(shape, Attention.Call(query, result, DevPtr.Null, direct.values, l.width, positions, view, shape.heads, shape.kvHeads, shape.headDim,
      scale, shape.window, 0, sinks = sinks, directQ8K = Some(direct)))

  /** The bytes kept for the results of the slices of `n` rows. The size allows for as many
    * slices as their blocks can ever have, so a context that grows into one more slice does not
    * ask for memory in the middle of a pass. `DenseBudget` plans `mostPartialBytes` of it.
    */
  def partialBytes(n: Int, heads: Int, kvHeads: Int, headDim: Int, multiprocessors: Int, sliced: Boolean): Long =
    val blk    = block(heads / kvHeads, Warps, Math.ceilDiv(n, TileRows))
    val blocks = Math.ceilDiv(n, TileRows * blk.tiles) * (heads / blk.share)
    val most   = mostSlices(blocks, multiprocessors, sliced, maxSlicesByBudget(n, heads, headDim))
    if most == 1 then 0L else n.toLong * heads * most * (headDim + 2) * 4L

  /** The most memory that a batch of up to `rows` rows asks for, whichever kernel is chosen,
    * sliced or not.
    */
  def mostPartialBytes(rows: Int, heads: Int, kvHeads: Int, multiprocessors: Int): Long =
    (MinRows to rows).iterator.map(partialBytes(_, heads, kvHeads, HeadDim, multiprocessors, sliced = true)).maxOption.getOrElse(0L)

  /** Gathers both Q8 keys and values into FP16 workspace planes for `CacheStorage.attendWhole`. */
  def gatherQ8Pair(
      driver: Driver, kernels: Kernels, cache: DevKv, layer: Int, first: Int, rows: Int,
      paged: Option[(DevPtr, DevPtr)], workspace: Long => (DevPtr, DevPtr),
  ): (DevPtr, DevPtr) =
    driver.aside(gathering = true)
    val l       = cache.layout.layers(layer)
    val base    = cache.offsets(layer)
    val stride  = KvCacheType.q8RowBytes(l.width)
    val halfRow = l.width * 2L
    val (k, v)  = workspace(rows * halfRow)
    paged match
      case Some((keys, values)) =>
        kernels.gatherQ8(keys, k, l.width, rows)
        kernels.gatherQ8(values, v, l.width, rows)
      case None =>
        l.pieces(first, rows) { (skip, slot, count) =>
          val src = base + slot * stride
          kernels.gatherQ8(cache.k + src, k + skip * halfRow, l.width, count)
          kernels.gatherQ8(cache.v + src, v + skip * halfRow, l.width, count)
        }
    (k, v)

  /** What `Q8K` reads for `CacheStorage.attendWhole`. The keys stay in Q8, either in the layer's
    * cache plane behind a `CacheView` or in the scratch of its pages. Only the values are
    * gathered into float16. The workspace's plane for gathered keys is left unused.
    */
  def prepareQ8K(
      driver: Driver, kernels: Kernels, cache: DevKv, layer: Int, first: Int, rows: Int,
      paged: Option[(DevPtr, DevPtr)], viewStart: Int, workspace: Long => (DevPtr, DevPtr),
  ): DirectQ8K =
    driver.aside(gathering = true)
    val l       = cache.layout.layers(layer)
    val base    = cache.offsets(layer)
    val stride  = KvCacheType.q8RowBytes(l.width)
    val halfRow = l.width * 2L
    val (_, v)  = workspace(rows * halfRow)
    paged match
      case Some((keys, values)) =>
        kernels.gatherQ8(values, v, l.width, rows)
        DirectQ8K(keys, v, firstSlot = 0, capacity = rows)
      case None =>
        l.pieces(first, rows)((skip, slot, count) => kernels.gatherQ8(cache.v + base + slot * stride, v + skip * halfRow, l.width, count))
        DirectQ8K(cache.k + base, v, firstSlot = viewStart, capacity = l.capacity)

  def launchBatch16(
      multiprocessors: Int, kernel: Driver#Kernel, c: Attention.Call, sliced: Boolean,
      partials: Long => DevPtr, counters: DevPtr,
  ): Unit =
    import c.*
    val blk     = block(heads / kvHeads, Warps, Math.ceilDiv(span.n, TileRows))
    val groups  = Math.ceilDiv(span.n, TileRows * blk.tiles)
    val blocks  = groups * (heads / blk.share)
    val threads = blk.warps * Kernels.Warp
    val reach   = Math.min(span.untilKey(span.n - 1, window), window.toLong + TileRows * blk.tiles).toInt
    val budget  = maxSlicesByBudget(span.n, heads, headDim)
    val sl      = slices(blocks, kernel.residentBlocks(threads), reach, multiprocessors, Route.Batch16.chunk, sliced, budget)
    val part    = if sl > 1 then partials(partialBytes(span.n, heads, kvHeads, headDim, multiprocessors, sliced)) else DevPtr.Null
    pages match
      case None       =>
        kernel.launch(groups * sl, heads / blk.share, threads)(
          q, keys, values, out, span.n, pos0, heads, kvHeads, width, scoreScale, span.lookback(window), maskEnd, blk.share, sl, part, counters, sinks, firstSlot, positions)
      case Some(from) =>
        kernel.launch(groups * sl, heads / blk.share, threads)(
          q, from.table, from.keys, from.values, out, span.n, pos0, heads, kvHeads, width, scoreScale, span.lookback(window), maskEnd, blk.share, sl, part, counters, sinks)

  def launchQ8K(
      multiprocessors: Int, kernel: Driver#Kernel, c: Attention.Call, direct: DirectQ8K, sliced: Boolean,
      partials: Long => DevPtr, counters: DevPtr,
  ): Unit =
    import c.*
    val blk     = block(heads / kvHeads, Warps, Math.ceilDiv(span.n, TileRows))
    val groups  = Math.ceilDiv(span.n, TileRows * blk.tiles)
    val blocks  = groups * (heads / blk.share)
    val threads = blk.warps * Kernels.Warp
    val reach   = Math.min(span.untilKey(span.n - 1, window), window.toLong + TileRows * blk.tiles).toInt
    val budget  = maxSlicesByBudget(span.n, heads, headDim)
    val sl      = slices(blocks, kernel.residentBlocks(threads), reach, multiprocessors, Route.Q8K.chunk, sliced, budget)
    val part    = if sl > 1 then partials(partialBytes(span.n, heads, kvHeads, headDim, multiprocessors, sliced)) else DevPtr.Null
    kernel.launch(groups * sl, heads / blk.share, threads)(
      q, direct.keys, direct.values, out, span.n, pos0, heads, kvHeads, scoreScale, span.lookback(window), maskEnd, blk.share, sl, part, counters, sinks, direct.firstSlot, direct.capacity)

  /** Measures the candidate `D = 256` routes on the current card at `reach = min(positions, 8192)`.
    * It returns the winning choice if it is clearly ahead of `Wide8`, and `None` otherwise. On
    * a Q8 cache the times include the gathering each route needs (`gather_kv_q8` of keys and
    * values, and for `Q8K` of the values only), so what `Q8K` saves by gathering less is weighed.
    */
  def trial(
      plan: AttentionPlan.Plan, shape: Heads, positions: Int, mostRows: Int, q8: Boolean,
      driver: Driver, kernels: Kernels, timer: Trials.Timer,
      q: DevPtr, out: DevPtr, keys: DevPtr, values: DevPtr, alloc: Long => DevPtr,
      partials: Long => DevPtr, counters: DevPtr, runWide8: Attention.Call => Unit,
  ): AttentionPlan.Plan =
    import shape.{headDim, heads, kvHeads, window}
    val reach = Math.min(positions, AttentionPlan.BlockTrialReach)
    if headDim != HeadDim || mostRows < MinRows || reach < mostRows || !plan.way(mostRows, reach).contains(AttentionPlan.Way.Kernel) then plan
    else
      val width     = kvHeads * headDim
      val scale     = (1.0 / Math.sqrt(headDim)).toFloat
      val baseCall  = Attention.Call(q, out, keys, values, width, positions, Span(0, mostRows, reach - mostRows), heads, kvHeads, headDim, scale, window)
      val entries   = kernels.wideBatch
      val q8Data    = Option.when(q8) {
        val plane = reach.toLong * KvCacheType.q8RowBytes(width)
        val kQ8   = alloc(plane); driver.zero(kQ8, plane)
        val vQ8   = alloc(plane); driver.zero(vQ8, plane)
        (kQ8, vQ8)
      }
      def hasWaveGain(kernel: Driver#Kernel, route: Route): Boolean =
        val blk     = block(heads / kvHeads, Warps, Math.ceilDiv(mostRows, TileRows))
        val blocks  = Math.ceilDiv(mostRows, TileRows * blk.tiles) * (heads / blk.share)
        val budget  = maxSlicesByBudget(mostRows, heads, headDim)
        val resident = kernel.residentBlocks(blk.warps * Kernels.Warp)
        slices(blocks, resident, reach, driver.multiprocessors, route.chunk, sliced = true, budget) >
          slices(blocks, resident, reach, driver.multiprocessors, route.chunk, sliced = false, budget)
      def modes(route: Route, kernel: Option[Driver#Kernel]): Seq[Choice] =
        kernel.toSeq.flatMap(k => Choice(route, sliced = false) +: Option.when(hasWaveGain(k, route))(Choice(route, sliced = true)).toSeq)
      val candidates =
        modes(Route.Batch16, entries.batch16) ++
        (if q8 then modes(Route.Q8K, entries.q8k) else Nil)
      def run(choice: Choice): Option[() => Unit] = choice.route match
        case Route.Wide8 => Some(() =>
          q8Data.foreach { (kQ8, vQ8) => kernels.gatherQ8(kQ8, keys, width, reach); kernels.gatherQ8(vQ8, values, width, reach) }
          runWide8(baseCall))
        case Route.Batch16 => entries.batch16.map(k => () => {
          q8Data.foreach { (kQ8, vQ8) => kernels.gatherQ8(kQ8, keys, width, reach); kernels.gatherQ8(vQ8, values, width, reach) }
          launchBatch16(driver.multiprocessors, k, baseCall, choice.sliced, partials, counters)
        })
        case Route.Q8K =>
          for k <- entries.q8k; (kQ8, vQ8) <- q8Data yield () => {
            kernels.gatherQ8(vQ8, values, width, reach)
            launchQ8K(driver.multiprocessors, k, baseCall, DirectQ8K(kQ8, values, firstSlot = 0, capacity = reach), choice.sliced, partials, counters)
          }
      val chosen = AttentionPlan.wideRoute(plan, mostRows, positions, candidates)((c, _) => run(c).map(fn => timer.seconds(fn(), runs = AttentionPlan.BlockRuns)))
      plan.copy(wide = chosen)
