package scallama.cuda

import java.util.concurrent.atomic.LongAdder
import scallama.backend.{Heads, KvPages, PagedAttentionUse, Span}
import scallama.cuda.CudaBackend.{DevBuf, DevKv}

/** One decode row per sequence. Each slot owns its page table. The outer descriptor holds
  * only a pointer to that table and the last logically visible position.
  *
  * By default, eligible float16 decode rows read through the table wherever a paged kernel
  * exists for their heads. This holds even when a contiguous row would use batched products.
  * Forcing products gathers a multi-page row for cuBLAS. The direct kernels take the same
  * time as their contiguous counterparts in the measurements (`docs/performance.md`,
  * "Shared pages that cost a decode nothing").
  * The kernel for 8-bit pages also reads directly for the heads in `Kernels.q8KeyHeads`
  * (widths 64, 80, 96, 128, 256 and 512). Its paged entry is the kernel for a cache in one
  * piece, with a row's address taken from the table. The other way copies the pages first
  * and then runs that kernel. That is the same work and one copy more
  * (`docs/performance.md`, "8-bit shared pages that cost a decode nothing"). The kernel with
  * one block per query head (heads of 32, `SCALLAMA_Q8_ATTENTION=positions`) reads a row
  * again for every query head, each time through the table. It takes the route measured for
  * several slots on this device (`PagedQ8`), and gathers for one.
  *
  * @param caches counts the rows read through their tables, including the rows of prompts,
  *               and the rows whose pages were copied into scratch first
  */
private final class PagedAttention(driver: Driver, arena: DeviceMemory, kernels: Kernels, attention: Attention, caches: CacheStorage,
    mode: Option[String], rowAttention: Boolean, q8: Boolean, kept: Option[Kept], device: String, preparation: Option[PagedAttention.Preparation]):
  type Row = (DevKv, Span)
  private val descriptors = DeviceRows[(Long, Long)](driver, kernels.operand(DenseWorkspace.Operand.PagedRows), 2)
  private val batches = new LongAdder
  def usage: PagedAttentionUse = PagedAttentionUse(caches.directRows.sum(), caches.gatheredRows.sum(), batches.sum())

  lazy val plan = for store <- kept if q8 && rowAttention && mode.isEmpty; id <- driver.tuningDevice yield
    PagedQ8(store, Kept.key(device, kernels.pagedQ8Sources), id, kernels.q8KeyHeads)

  def supports(shape: Heads, count: Int): Boolean =
    if q8 then
      rowAttention && Kernels.Q8HeadDims(shape.headDim) &&
        mode.fold(kernels.q8KeyHeads(shape.headDim) || (count > 1 && plan.exists(_.hasDirect(count))))(_ == "direct")
    else mode.forall(_ == "direct") && attention.hasPagedRows(shape)

  /** Called before a pass of one token for each of `sequences`, each at its position, that
    * the device may be given early (`Foresight`). The result tells this pass's
    * pages from those of the pass before. The result is empty where no cache is paged. It is
    * None where the host makes the launches one by one (pages that are always gathered, and
    * paged and plain caches together). 8-bit pages are given early in the same way as
    * float16's. The kernel reads a sequence's position from its descriptor and counts its
    * slices from that. So the launch has the same shape as the one before until the longest
    * sequence takes more slices.
    *
    * A pass given early consists of launches alone. So everything attention reads for
    * several sequences is uploaded here, before the pass begins. For a paged sequence this
    * includes its table and the slots' descriptors. A graph that uses only these descriptors
    * can cross a page boundary. When any argument points into a page, `CudaKvPages` records
    * that dependency. Then a change in the page or its mapping ends the replay before launch.
    * A gather into growing scratch excludes the entire pass.
    */
  def ahead(sequences: Seq[(DevKv, Int)]): Option[Foresight.Pages] =
    if sequences.forall((cache, _) => cache.paging.isEmpty) then
      caches.placesAhead(sequences)
      Some(Seq.empty)
    else pagedAhead(sequences)

  private def pagedAhead(sequences: Seq[(DevKv, Int)]): Option[Foresight.Pages] =
    val pages = sequences.flatMap((cache, _) => cache.paging)
    if mode.contains("gather") || pages.sizeIs < sequences.size || pages.distinct.sizeIs < pages.size then None
    else if !pages.lazyZip(sequences).forall((p, slot) => p.table.writable(slot(1))) then None
    else
      val tables = pages.map(_.published)
      descriptors(tables.lazyZip(sequences).map((table, at) => (table.at.address, at(1).toLong)))((table, pos) => Iterator(table, pos)): Unit
      Some(tables.lazyZip(sequences).map((table, at) => (table, at(1) / KvPages.BlockSize)))

  def eligible(rows: Seq[Row], layer: Int, shape: Heads): Boolean =
    val (first, start) = rows.head
    val multi = rows.sizeIs > 1
    val lower = PagedQ8.lowerBound((start.pos0 + 1).min(shape.window))
    val measured = q8 && mode.isEmpty && !kernels.q8KeyHeads(shape.headDim)
    // Repeated slots need sequential writes and reads to preserve their history.
    (!measured || plan.exists(_.direct(rows.size, lower))) && rows.sizeIs <= Kernels.MaxGridY &&
      (!multi || rows.distinctBy(_._1.paging).size == rows.size) && rows.zipWithIndex.forall { case ((cache, span), i) =>
      cache.paging.exists { pages =>
        val from = (span.pos0.toLong + 1 - shape.window).max(0).toInt
        span.causal && span.n == 1 && span.row0.toLong == start.row0.toLong + i &&
          cache.offsets(layer) == first.offsets(layer) && cache.offsets.last == first.offsets.last &&
          (!measured || PagedQ8.lowerBound(span.pos0 - from + 1) == lower) && (multi || pages.crosses(from, span.pos0 - from + 1))
      }
    }

  final case class Read(slots: DevPtr, k: Long, v: Long, row0: Int, n: Int, reach: Int)

  private def decodeWords(rows: Seq[Row]) = rows.map((cache, span) => (cache.paging.get.deviceTable.address, span.pos0.toLong))
  private def upload(words: Seq[(Long, Long)]): DevPtr = descriptors(words)((table, pos) => Iterator(table, pos))

  private def prepareRead(rows: Seq[Row], layer: Int, shape: Heads, words: => Seq[(Long, Long)]): Read =
    val n = rows.size
    val reach = rows.iterator.map((_, s) => (s.pos0 + 1).min(shape.window)).max
    if q8 then kernels.preparePagedAttentionQ8(n, shape.heads, shape.kvHeads, shape.headDim, reach)
    else attention.preparePagedRows(n, reach, shape)
    val (first, start) = rows.head
    val k = first.offsets(layer)
    Read(upload(words), k, first.offsets.last + k, start.row0, n, reach)

  def prepare(rows: Seq[Row], layer: Int, shape: Heads): Read = prepareRead(rows, layer, shape, decodeWords(rows))

  /** Rows and page mappings are fixed for this group after the append reservation.
    * `DeviceRows` still checks which group's words occupy the shared scratch before each use.
    */
  final class Batch(spans: => Seq[Row], slots: Int, exact: Boolean, plain: => Boolean):
    lazy val rows = spans
    private val batched = !exact && plain && PagedAttention.batches(preparation, slots, rows.map(_._2))
    private lazy val independent = PagedAttention.independent(rows)(_.paging, _.offsets)
    private lazy val decode = decodeWords(rows)
    private lazy val expanded = PagedAttention.positions(rows)(_.paging.get.deviceTable.address)

    def prepare(layer: Int, shape: Heads): Read = prepareRead(rows, layer, shape, decode)

    def writes(layer: Int, shape: Heads, read: Option[Read]): Boolean =
      batched && PagedAttention.canWrite(exact, q8, shape.headDim) && (read.isDefined || independent(layer))

    def write(layer: Int, read: Option[Read], q: DevBuf, k: DevBuf, v: DevBuf, shape: Heads, gainQ: DevPtr, gainK: DevPtr, gainV: DevPtr,
        turn: DevPtr, lead: Int, eps: Float, threads: Int): Unit =
      val ptr = read.fold(upload(expanded))(_.slots)
      val n = read.fold(expanded.size)(_.n)
      val (first, start) = rows.head
      val offset = first.offsets(layer)
      import shape.{heads, kvHeads, headDim}
      val qAt = start.row0.toLong * heads * headDim
      val kvAt = start.row0.toLong * kvHeads * headDim
      kernels.prepareQueriesPagedRows.launch(n * heads, 1, threads)(q.ptr.floats(qAt), gainQ, turn, heads, headDim, ptr, lead, eps, if q8 then 1 else 0)
      val store = if q8 then kernels.storeKvPagedQ8 else kernels.storeKvPagedRows
      store.launch(n * kvHeads, 2, threads)(k.ptr.floats(kvAt), v.ptr.floats(kvAt), ptr, offset, first.offsets.last + offset, gainK, gainV, turn, kvHeads, headDim, lead, eps)

  def run(read: Read, q: DevBuf, out: DevBuf, shape: Heads, scale: Float, sinks: DevPtr = DevPtr.Null): Unit =
    import shape.{heads, kvHeads, headDim, window}
    import read.{slots, k, v, n, row0, reach}
    val at = row0.toLong * heads * headDim
    val query = q.ptr.floats(at)
    val result = out.ptr.floats(at)
    if q8 then kernels.attentionPagedQ8(query, result, slots, n, heads, kvHeads, headDim, window, reach, k, v, scale, sinks)
    else attention.pagedRows(query, result, slots, k, v, n, reach, shape, scale, sinks)
    caches.directRows.add(n)
    if n > 1 then batches.increment()

private[cuda] object PagedAttention:
  enum Preparation(val name: String):
    case PerSlot extends Preparation("per-slot")
    case Batched extends Preparation("batched")

  /** A fused write prepares Q, K and V once per page fragment for either cache format. The
    * batch always takes two launches and may need an extra upload. The page count is needed
    * only when the number of slots leaves a choice.
    */
  def batches(overrideWay: Option[Preparation], slots: Int, spans: => Seq[Span]): Boolean =
    overrideWay.fold(slots > 2 || spans.iterator.map { span =>
      val first = span.pos0 % KvPages.BlockSize
      Math.ceilDiv(first.toLong + span.n, KvPages.BlockSize)
    }.sum > 2)(_ == Preparation.Batched)

  // A Q8 block may not straddle the heads handled by two independent CUDA blocks.
  def canWrite(exact: Boolean, q8: Boolean, headDim: Int): Boolean =
    !exact && (!q8 || Kernels.q8FusedHead(headDim))

  /** Each slot has one span, with no gaps in the projection buffers. Separate visits to the
    * same slot must stay ordered, so a later write cannot change what an earlier visit reads.
    */
  def independent[A, P](rows: Seq[(A, Span)])(pages: A => Option[P], offsets: A => IndexedSeq[Long]): Int => Boolean =
    val ordered = rows.forall((cache, _) => pages(cache).nonEmpty) && rows.distinctBy((cache, _) => pages(cache)).size == rows.size &&
      rows.iterator.zip(rows.iterator.drop(1)).forall { (left, right) => left._2.row0.toLong + left._2.n == right._2.row0 }
    val first = offsets(rows.head._1)
    layer => ordered && rows.forall { (cache, _) =>
      val at = offsets(cache)
      at(layer) == first(layer) && at.last == first.last
    }

  def positions[A](spans: Seq[(A, Span)])(address: A => Long): Seq[(Long, Long)] =
    val words = Vector.newBuilder[(Long, Long)]
    for (cache, span) <- spans do
      val table = address(cache)
      scallama.loop(span.n)(i => words += table -> (span.pos0.toLong + i))
    words.result()
