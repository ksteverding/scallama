package scallama.backend

import scala.annotation.tailrec
import scala.collection.mutable

/** A store that reserves host memory in blocks. Callers give layers in the order in which
  * they page out, once for each page that still needs a host copy.
  */
private[scallama] trait HostPageBlocks:
  def reservedAfter(layers: Iterator[Int]): Long

/** The out pages of the CPU backend: a host copy of every page that has left a cache, and
  * the fingerprints within the horizon. A host copy is made as its page leaves the cache
  * and is never changed after that. `layout` is the sequence's layout at its whole context;
  * the cache a page leaves gives the width of its rows and which rows exist. The cache's
  * pool records what comes back (`KvPool.place`).
  */
final class CpuKvOut(layout: KvLayout) extends KvOut[CpuBackend.Kv, Array[Float]]:

  /** The page `page` of the sequence in layer `layer`. */
  private final case class PageKey(layer: Int, page: Int)

  /** A page that has left the cache. It holds the keys and values as stored, as floats or
    * packed bytes, and the number of bytes they take.
    */
  private final case class Hosted(keys: AnyRef, values: AnyRef, bytes: Long)

  // A host copy is made once and kept until the page is let go or the pool closes.
  private val left = mutable.Map.empty[PageKey, Hosted]

  // Fingerprints of marked pages within the horizon.
  private val marks = mutable.Map.empty[PageKey, Array[Float]]
  // For each layer, the first gap in its marked prefix and the page numbers marked beyond it.
  // This records the absolute page numbers even after letGo releases the fingerprints.
  private val markEnd = new Array[Int](layout.layers.length)
  private val beyond = Array.fill(layout.layers.length)(mutable.Set.empty[Int])
  // Per-layer score sums, indexed by absolute page number, since the last read.
  private val sums = mutable.Map.empty[Int, Array[Float]]

  // The first page not yet let go. It only grows (`letGo`).
  private var first = 0

  def close(): Unit =
    left.clear()
    marks.clear()
    java.util.Arrays.fill(markEnd, 0)
    beyond.foreach(_.clear())
    sums.clear()
    first = 0

  def letGo(page: Int): Unit =
    if page > first then
      left.filterInPlace((key, _) => key.page >= page)
      marks.filterInPlace((key, _) => key.page >= page)
      first = page

  def kept: Int = first

  def pageOut(cache: CpuBackend.Kv, layer: Int, slot: Int): Unit =
    val pool = poolOf(cache, layer, slot)
    val page = pool.page(layer, slot)
    if page >= kept && !left.contains(PageKey(layer, page)) then
      val row = pool.from + slot * KvPool.Rows
      markAt(cache, layer, row, page)
      left(PageKey(layer, page)) = rowsAt(cache, layer, row)

  def mark(cache: CpuBackend.Kv, layer: Int, slot: Int): Unit =
    val pool = poolOf(cache, layer, slot)
    markAt(cache, layer, pool.from + slot * KvPool.Rows, pool.page(layer, slot))

  def marked(layer: Int): Int = markEnd(layer)

  def score(q: Array[Float], layer: Int, row0: Int, rows: Int, heads: Int, kvHeads: Int, headDim: Int, scale: Float, cap: Option[Float]): Unit =
    val pages = marked(layer)
    val from  = math.min(first, pages)
    if layout.pooled(layer) && pages > from then
      require(beyond(layer).isEmpty, s"the marked pages of layer $layer are not the first ones")
      val queries = java.util.Arrays.copyOfRange(q, row0 * heads * headDim, (row0 + rows) * heads * headDim)
      val shares = KvOut.shares(queries, rows, heads, kvHeads, headDim, scale, (from until pages).map(page => marks(PageKey(layer, page))), cap)
      val previous = sums.getOrElse(layer, Array.emptyFloatArray)
      val sum = if previous.length < pages then java.util.Arrays.copyOf(previous, pages) else previous
      scallama.loop(pages - from)(at => sum(from + at) += shares(at))
      sums(layer) = sum

  def scored(): Option[IArray[Array[Float]]] =
    Option.when(sums.nonEmpty) {
      val read = IArray.tabulate(layout.layers.length)(l => sums.get(l).fold(Array.emptyFloatArray)(upToMarked(l, _)))
      sums.clear()
      read
    }

  def scored(layer: Int): Option[Array[Float]] = sums.remove(layer).map(upToMarked(layer, _))

  /** A layer's score sums, with zero entries for the pages marked after it was scored,
    * as the device returns them.
    */
  private def upToMarked(layer: Int, sum: Array[Float]): Array[Float] =
    if sum.length < marked(layer) then java.util.Arrays.copyOf(sum, marked(layer)) else sum

  private[scallama] def pageIn(cache: CpuBackend.Kv, layer: Int, page: Int, slot: Int, discardBefore: Int): Unit =
    val pool = poolOf(cache, layer, slot)
    require(left.contains(PageKey(layer, page)), s"page $page of layer $layer is not out")
    if pool.page(layer, slot) >= discardBefore then outInSlot(layer, pool, slot)
    pool.placeable(layer, slot, page)
    writeSlot(cache, layer, pool, slot, left(PageKey(layer, page)))
    pool.place(layer, slot, page)

  def pageDown(cache: CpuBackend.Kv, layer: Int, row: Int, slot: Int, page: Int): Unit =
    val pool = poolOf(cache, layer, slot)
    val held = cache.layout.layers(layer)
    require(row >= pool.until, s"rows $row are not behind the pool, from row ${pool.until}")
    require(row.toLong + KvPool.Rows <= held.capacity, s"rows $row until ${row.toLong + KvPool.Rows} are past the layer's ${held.capacity}")
    outInSlot(layer, pool, slot)
    pool.placeable(layer, slot, page)
    markAt(cache, layer, row, page)
    val stride = cache.rowUnits(held.width)
    val dest = (pool.from + slot * KvPool.Rows) * stride
    for plane <- cache.stored(layer) do
      System.arraycopy(plane, row * stride, plane, dest, KvPool.Rows * stride)
    pool.place(layer, slot, page)

  def markRows(cache: CpuBackend.Kv, layer: Int, row: Int, page: Int): Unit =
    val pool = poolOf(cache, layer, 0)
    val held = cache.layout.layers(layer)
    require(row >= pool.until && row.toLong + KvPool.Rows <= held.capacity, s"rows $row are behind the pool and within the layer")
    markAt(cache, layer, row, page)

  private def markAt(cache: CpuBackend.Kv, layer: Int, row: Int, page: Int): Unit =
    val pending = beyond(layer)
    if page >= markEnd(layer) && !pending(page) then
      if page >= kept then
        marks(PageKey(layer, page)) = KvOut.fingerprint(keysAt(cache, layer, row), cache.layout.layers(layer).width)
      if page == markEnd(layer) then markEnd(layer) = pastMarked(page + 1, pending)
      else pending += page

  /** The first page from `page` on that is not in `pending`. The pages before it are taken out of `pending`. */
  @tailrec private def pastMarked(page: Int, pending: mutable.Set[Int]): Int =
    if pending.remove(page) then pastMarked(page + 1, pending) else page

  def out(layer: Int, page: Int): Boolean = left.contains(PageKey(layer, page))

  def fingerprint(layer: Int, page: Int): Array[Float] =
    marks.getOrElse(PageKey(layer, page), throw IllegalArgumentException(s"page $page of layer $layer has no fingerprint"))

  /** Bytes of host memory the out pages take: their keys and values as stored. */
  def hostBytes: Long = left.values.iterator.map(_.bytes).sum

  /** The pool of `cache` that pools `layer`; requires `slot` to be one of its slots. */
  private def poolOf(cache: CpuBackend.Kv, layer: Int, slot: Int): KvPool =
    require(cache.paging.isEmpty, "pages leave a plain cache only")
    val pool = cache.pool.getOrElse(throw IllegalArgumentException("the cache holds no pool"))
    require(pool.pooled(layer), s"layer $layer holds no pool of pages")
    require(0 <= slot && slot < pool.pages, s"slot $slot of layer $layer is not one of the pool's ${pool.pages}")
    pool

  /** Requires slot `slot` of layer `layer` to hold a page that is out. Otherwise, writing
    * over it would lose its rows.
    */
  private def outInSlot(layer: Int, pool: KvPool, slot: Int): Unit =
    require(left.contains(PageKey(layer, pool.page(layer, slot))),
      s"slot $slot of layer $layer holds page ${pool.page(layer, slot)}, which is not out")

  /** The `KvPool.Rows` rows of layer `layer` of `cache`, starting at row `row`, with keys and
    * values as they are stored.
    */
  private def rowsAt(cache: CpuBackend.Kv, layer: Int, row: Int): Hosted =
    val units = KvPool.Rows * cache.rowUnits(cache.layout.layers(layer).width)
    val planes = cache.stored(layer).map { plane =>
      val rows = cache.scratch(units)
      System.arraycopy(plane, row * (units / KvPool.Rows), rows, 0, units)
      rows
    }
    Hosted(planes(0), planes(1), 2L * units * (if cache.packed.isEmpty then 4L else 1L))

  /** The keys of those rows as attention reads them: the floats, or the scale times the code. */
  private def keysAt(cache: CpuBackend.Kv, layer: Int, row: Int): Array[Float] =
    val width = cache.layout.layers(layer).width
    cache.packed.fold(java.util.Arrays.copyOfRange(cache.k(layer), row * width, (row + KvPool.Rows) * width))(
      packed => CpuQ8Kv.floats(packed.k(layer), row, KvPool.Rows, width))

  /** Writes one page's keys and values, as stored, into slot `slot` of layer `layer` of `cache`. */
  private def writeSlot(cache: CpuBackend.Kv, layer: Int, pool: KvPool, slot: Int, page: Hosted): Unit =
    val units = KvPool.Rows * cache.rowUnits(cache.layout.layers(layer).width)
    for (rows, plane) <- Seq(page.keys, page.values).zip(cache.stored(layer)) do
      System.arraycopy(rows, 0, plane, (pool.from + slot * KvPool.Rows) * (units / KvPool.Rows), units)
