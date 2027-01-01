package scallama.cuda

import scallama.Sizes
import scallama.backend.{Closing, CpuQ8Kv, HostPageBlocks, KvCacheType, KvLayout, KvLost, KvOut, KvPool}
import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import java.util.concurrent.atomic.AtomicReference
import scala.collection.mutable
import scala.util.control.NonFatal
import java.util.Arrays
import scala.annotation.nowarn
import scala.util.Using

/** The out pages of the CUDA backend: a host copy of every page that has left a cache, in
  * pinned memory taken in blocks, and the fingerprint of every page of the pool. A
  * fingerprint is made from its keys on the host, kept on the device in half floats
  * (floats where `exact`), and never changes after. The pages are scored there
  * (`kernels/kv_pool.cu`). Rows leave and come back as stored; for the 8-bit cache (`q8`),
  * as its blocks. `layout` is the sequence's at full context. The cache a page leaves
  * gives its row width and which rows exist. The cache's pool records what comes back
  * (`KvPool.place`).
  */
private[cuda] final class CudaKvOut(driver: Driver, arena: DeviceMemory, kernels: Kernels, layout: KvLayout, exact: Boolean, q8: Boolean, caches: CacheStorage, maxPinnedBytes: Long)
    extends KvOut[CudaBackend.DevKv, CudaBackend.DevBuf] with HostPageBlocks:

  /** A page that has left: the pinned block holding its keys and values — keys at `at`,
    * values right after them — and the bytes they take.
    */
  private final case class Hosted(block: MemorySegment, at: Long, bytes: Long)

  /** Pinned host memory is taken in blocks of this many bytes, or a page's bytes if
    * larger, because allocating pinned memory is slow.
    */
  private val Block = 32L << 20

  private def checkBlock(bytes: Long, reserved: Long): Unit =
    if bytes > maxPinnedBytes - reserved then
      throw CudaError(s"paging needs a $bytes-byte pinned block with $reserved of $maxPinnedBytes bytes reserved", outOfMemory = true)

  // Refusing the first block during setup lets the sequence continue by forgetting.
  // A budget below one block (`SCALLAMA_PAGE_HOST_MB` under 32, docs/tuning.md) pages nothing out.
  checkBlock(Block, 0L)

  // The fingerprints are half floats, or floats where `exact` (which has no 8-bit cache).
  private val elem = if exact then 4L else 2L

  // A page's host copy stays in its pinned block until letGo or close.
  private val left = mutable.Map.empty[(Int, Int), Hosted]

  private final case class Pinned(segment: MemorySegment, at: Long, until: Long):
    def free: Long = until - at
  private val blocks = mutable.ArrayBuffer.empty[Pinned]

  private final case class LayerMarks(block: DevPtr = DevPtr.Null, capacity: Long = 0L,
      pages: Set[Int] = Set.empty, firstMissing: Int = 0):
    def including(page: Int): LayerMarks =
      val present = pages + page
      copy(pages = present, firstMissing = Iterator.from(firstMissing).dropWhile(present).next())

  private val marks = Array.fill(layout.layers.length)(LayerMarks())

  // The device blocks for scoring, each with its size in bytes: the estimates and the
  // normalizers of one launch (scratch), and each layer's sums since last read, `sumPages`
  // floats per layer. The blocks grow as more is scored. The layers scored since the sums
  // were last read change with every pass.
  private val scoring = new Array[DevPtr](3)
  private val scoringBytes = new Array[Long](3)
  private val (estimates, normalizers, sums) = (0, 1, 2)
  private val scoredLayers = mutable.SortedSet.empty[Int]
  private final case class LostSlot(cache: CudaBackend.DevKv, layer: Int, cause: Throwable):
    def failure: KvLost = KvLost(s"cannot trust the KV rows in layer $layer after a page transfer failed", cause)

    // Attention also reads the cache directly. Each read consumes its arrival callback.
    def refuse(): Nothing =
      caches.arriving(cache, layer, () => if state.get().open then refuse())
      throw failure

  private final case class State(kept: Int = 0, hostBytes: Long = 0L, sumPages: Int = 0,
      open: Boolean = true, lost: Option[LostSlot] = None)
  private val state = AtomicReference(State())
  private val beside = driver.copyStream(layout.layers.length)
  private def sumPages: Int = state.get().sumPages

  private def checkUsable(): Unit = state.get().lost.foreach(slot => throw slot.failure)

  private def lose(cache: CudaBackend.DevKv, layer: Int, cause: Throwable): Nothing =
    checkUsable()
    val slot = LostSlot(cache, layer, cause)
    state.set(state.get().copy(lost = Some(slot)))
    slot.refuse()

  private def freePinned(block: Pinned): Unit =
    driver.freePinned(block.segment)
    blocks -= block

  def close(): Unit =
    val pinned = blocks.toVector.map(block => () => freePinned(block))
    val device = (marks.iterator.map(_.block) ++ scoring.iterator).filter(_ != DevPtr.Null).toVector
    val before = state.getAndUpdate(s => State(open = false, lost = s.lost))
    left.clear()
    marks.indices.foreach(l => marks(l) = LayerMarks())
    scoring.indices.foreach(i => scoring(i) = DevPtr.Null)
    Arrays.fill(scoringBytes, 0L)
    scoredLayers.clear()
    Closing.inOrder(
      () => if before.open then beside.close(),
      () => if before.open then before.lost.foreach(slot => caches.arrived(slot.cache, slot.layer)),
      () => Closing.inOrder(pinned*),
      () => Closing.inOrder(device.map(ptr => () => arena.release(ptr))*))

  /** Lets the pages below `page` go: their host copies are dropped, and every pinned block
    * that holds none of the pages still out is given back. Their fingerprints stay on the
    * device, unscored, as pages are numbered from the first.
    */
  def letGo(page: Int): Unit =
    checkUsable()
    require(page >= 0, s"negative page number $page")
    if page > kept then
      left.filterInPlace((key, _) => key(1) >= page)
      state.set(state.get().copy(kept = page, hostBytes = left.valuesIterator.map(_.bytes).sum))
      val used = left.valuesIterator.map(_.block.address).toSet
      val idle = blocks.filterNot(b => used(b.segment.address))
      if idle.nonEmpty then
        if state.get().open then beside.finish()
        Closing.inOrder(idle.toVector.map(block => () => freePinned(block))*)
      // At the block limit, letting go an eighth of the pages can leave room in the middle of
      // the last block. Uploads from that space have to finish before it is written again.
      blocks.lastOption.filter(_ => maxPinnedBytes - reservedBytes < Block).foreach { last =>
        val live = left.valuesIterator.filter(_.block == last.segment).toVector.sortBy(_.at)
        val gaps = (0L +: live.map(p => p.at + p.bytes)).zip(live.map(_.at) :+ last.segment.byteSize())
        val (at, until) = gaps.maxBy((a, b) => b - a)
        if until - at > last.free then
          beside.finish()
          blocks(blocks.length - 1) = Pinned(last.segment, at, until)
      }

  def kept: Int = state.get().kept

  def pageOut(cache: CudaBackend.DevKv, layer: Int, slot: Int): Unit =
    val pool = poolOf(cache, layer, slot)
    caches.arrived(cache, layer)
    val (width, stride) = (cache.layout.layers(layer).width, rowBytes(cache, layer))
    val page = pool.page(layer, slot)
    if page >= kept && !left.contains((layer, page)) then
      val plane = KvPool.Rows * stride // one page of keys, then one of values, at `at`
      val at = cache.offsets(layer) + (pool.from + slot * KvPool.Rows) * stride
      val (segment, host) = room(2 * plane)
      driver.download(cache.k + at, segment.asSlice(host, plane))
      driver.download(cache.v + at, segment.asSlice(host + plane, plane))
      // A page is out only once its fingerprint is kept: read before, it would be
      // read from a block not yet made for it.
      if !marks(layer).pages(page) then keepFingerprint(pool, layer, page, width, segment.asSlice(host, plane))
      left((layer, page)) = Hosted(segment, host, 2 * plane)
      blocks(blocks.length - 1) = blocks.last.copy(at = host + 2 * plane)
      state.set(state.get().copy(hostBytes = hostBytes + 2 * plane))

  def mark(cache: CudaBackend.DevKv, layer: Int, slot: Int): Unit =
    val pool = poolOf(cache, layer, slot)
    caches.arrived(cache, layer)
    markAt(cache, pool, layer, pool.from + slot * KvPool.Rows, pool.page(layer, slot))

  def markRows(cache: CudaBackend.DevKv, layer: Int, row: Int, page: Int): Unit =
    require(page >= 0, s"negative page number $page")
    val pool = poolOf(cache, layer, 0)
    checkSourceRows(cache, pool, layer, row)
    markAt(cache, pool, layer, row, page)

  def marked(layer: Int): Int = marks(layer).firstMissing

  def score(q: CudaBackend.DevBuf, layer: Int, row0: Int, rows: Int, heads: Int, kvHeads: Int, headDim: Int, scale: Float, cap: Option[Float]): Unit =
    checkUsable()
    val end = row0.toLong + rows
    require(row0 >= 0 && rows >= 0 && end <= Int.MaxValue, s"invalid query rows $row0 until $end")
    require(cap == kernels.scoreCap, "pages scored with another soft cap than the kernels were compiled with")
    val pages = marks(layer).firstMissing
    val from  = math.min(kept, pages) // the pages let go are not scored
    if layout.pooled(layer) && pages > from && rows > 0 then
      require(marks(layer).pages.size == pages, s"the marked pages of layer $layer are not the first ones")
      require(heads > 0 && headDim > 0 && end * Math.multiplyExact(heads, headDim) <= Int.MaxValue, "query rows exceed the buffer index range")
      require(kvHeads.toLong * headDim == layout.layers(layer).width, s"queries of layer $layer in its keys' width")
      if pages > sumPages then growSums(Math.multiplyExact(2, pages))
      val est = grown(estimates, 4L * rows * heads * (pages - from))
      val z = grown(normalizers, 8L * rows * heads)
      kernels.scorePages(q.ptr.floats(row0.toLong * heads * headDim), marks(layer).block + from.toLong * KvOut.Eighths * kvHeads * headDim * elem,
        !exact, est, z, scoring(sums).floats(layer.toLong * sumPages + from), rows, heads, kvHeads, headDim, pages - from, scale)
      scoredLayers += layer

  def scored(): Option[IArray[Array[Float]]] =
    checkUsable()
    Option.when(scoredLayers.nonEmpty) {
      val all = new Array[Float](Sizes.elements(layout.layers.length, sumPages))
      driver.download(scoring(sums), all)
      driver.zero(scoring(sums), scoringBytes(sums))
      val read = IArray.tabulate(layout.layers.length) { l =>
        if scoredLayers(l) then
          val layer = new Array[Float](marks(l).firstMissing)
          Array.copy(all, l * sumPages, layer, 0, layer.length.min(sumPages))
          layer
        else Array.emptyFloatArray
      }
      scoredLayers.clear()
      read
    }

  def scored(layer: Int): Option[Array[Float]] =
    checkUsable()
    Option.when(scoredLayers(layer)) {
      val at = scoring(sums).floats(layer.toLong * sumPages)
      val read = new Array[Float](marks(layer).firstMissing.min(sumPages))
      driver.download(at, read)
      driver.zero(at, 4L * sumPages)
      scoredLayers -= layer
      if read.length == marks(layer).firstMissing then read else Arrays.copyOf(read, marks(layer).firstMissing)
    }

  private[scallama] def pageIn(cache: CudaBackend.DevKv, layer: Int, page: Int, slot: Int, discardBefore: Int): Unit =
    val pool = poolOf(cache, layer, slot)
    require(left.contains((layer, page)), s"page $page of layer $layer is not out")
    if pool.page(layer, slot) >= discardBefore then outInSlot(layer, pool, slot)
    pool.placeable(layer, slot, page)
    val hosted = left((layer, page))
    // The copy runs beside the device's work: after all work given so far, which may read the
    // slot, and before whatever reads this layer of the cache next (`CacheStorage.arrived`). So
    // the copies of later layers go on while earlier layers compute.
    replaceSlot(cache, pool, layer, slot, page) { (at, plane) =>
      beside.follow()
      beside.upload(cache.k + at, hosted.block.asSlice(hosted.at, plane))
      beside.upload(cache.v + at, hosted.block.asSlice(hosted.at + plane, plane))
      beside.mark(layer)
      caches.arriving(cache, layer, () => if state.get().open then
        try beside.await(layer)
        catch case NonFatal(error) => lose(cache, layer, error))
    }

  def pageDown(cache: CudaBackend.DevKv, layer: Int, row: Int, slot: Int, page: Int): Unit =
    pageDown(cache, layer, row, slot, page, kept)

  private def pageDown(cache: CudaBackend.DevKv, layer: Int, row: Int, slot: Int, page: Int, discardBefore: Int, savedByCaller: Boolean = false): Unit =
    val pool = poolOf(cache, layer, slot)
    checkSourceRows(cache, pool, layer, row)
    if pool.page(layer, slot) >= discardBefore then outInSlot(layer, pool, slot)
    pool.placeable(layer, slot, page)
    caches.arrived(cache, layer)
    markAt(cache, pool, layer, row, page)
    val at = cache.offsets(layer) + row * rowBytes(cache, layer)
    replaceSlot(cache, pool, layer, slot, page, savedByCaller) { (to, plane) =>
      driver.copy(cache.k + to, cache.k + at, plane)
      driver.copy(cache.v + to, cache.v + at, plane)
    }

  override private[scallama] def discardSlots(cache: CudaBackend.DevKv, pool: KvPool, slots: Seq[(Int, Seq[Int])], firstPage: Int, horizon: Int): Unit =
    // These slots may have no copy on the host. Their original planes are kept on the device
    // until every page has moved down. Only then may the caller forget pages or rotate the prefix.
    val offsets = slots.scanLeft(0L) { case (at, (layer, chosen)) => at + 2L * KvPool.Rows * rowBytes(cache, layer) * chosen.size }
    Using.resource(arena.state(offsets.last)) { saved =>
      try Closing.constructing { undo =>
        for ((layer, chosen), start) <- slots.zip(offsets) do
          caches.arrived(cache, layer)
          val stride = rowBytes(cache, layer)
          val plane = KvPool.Rows * stride
          for (slot, i) <- chosen.zipWithIndex do
            poolOf(cache, layer, slot): Unit
            val at = cache.offsets(layer) + (pool.from + slot * KvPool.Rows) * stride
            val copy = saved + (start + 2L * i * plane)
            driver.copy(copy, cache.k + at, plane)
            driver.copy(copy + plane, cache.v + at, plane)
            undo(pool.page(layer, slot)) { original =>
              try
                driver.copy(cache.k + at, copy, plane)
                driver.copy(cache.v + at, copy + plane, plane)
                driver.synchronize()
                pool.place(layer, slot, original)
              catch case NonFatal(error) => lose(cache, layer, error)
            }: Unit
            pageDown(cache, layer, pool.until + i * KvPool.Rows, slot, firstPage + i, horizon, savedByCaller = true)
        driver.synchronize()
      }
      catch case NonFatal(error) if state.get().lost.nonEmpty =>
        throw KvLost("cannot trust the cache after rolling back discarded slots", error)
    }(using arena.release(_))

  private def replaceSlot(cache: CudaBackend.DevKv, pool: KvPool, layer: Int, slot: Int, page: Int, savedByCaller: Boolean = false)(write: (Long, Long) => Unit): Unit =
    val stride = rowBytes(cache, layer)
    val plane = KvPool.Rows * stride
    val at = cache.offsets(layer) + (pool.from + slot * KvPool.Rows) * stride
    def move(wait: Boolean): Unit =
      write(at, plane)
      if wait then driver.synchronize()
      pool.place(layer, slot, page)
    def restoring(wait: Boolean)(restore: => Unit): Unit =
      try move(wait)
      catch case NonFatal(error) =>
        try
          beside.finish() // Drain any queued upload before restoring the old rows.
          restore
        catch case NonFatal(failed) =>
          if failed ne error then error.addSuppressed(failed)
          lose(cache, layer, error)
        throw error

    if savedByCaller then move(wait = false)
    else left.get((layer, pool.page(layer, slot))) match
      case Some(old) => restoring(wait = false) {
        driver.upload(cache.k + at, old.block.asSlice(old.at, plane))
        driver.upload(cache.v + at, old.block.asSlice(old.at + plane, plane))
      }
      case None => // A slot below the horizon can have no host copy.
        caches.arrived(cache, layer)
        Using.resource(arena.state(2 * plane)) { saved =>
          driver.copy(saved, cache.k + at, plane)
          driver.copy(saved + plane, cache.v + at, plane)
          restoring(wait = true) {
            driver.copy(cache.k + at, saved, plane)
            driver.copy(cache.v + at, saved + plane, plane)
            driver.synchronize()
          }
        }(using arena.release(_))

  def out(layer: Int, page: Int): Boolean =
    require(page >= 0, s"negative page number $page")
    left.contains((layer, page))

  def fingerprint(layer: Int, page: Int): Array[Float] =
    checkUsable()
    require(marks.indices.contains(layer) && marks(layer).pages(page), s"page $page of layer $layer has no fingerprint")
    val width = layout.layers(layer).width
    val at = marks(layer).block + page.toLong * KvOut.Eighths * width * elem
    val got = new Array[Float](Sizes.elements(KvOut.Eighths, width))
    if exact then driver.download(at, got)
    else Using.resource(Arena.ofConfined()) { scope =>
      // The driver copies half floats only into native memory; a heap array is for floats.
      val halves = scope.allocate(got.length * 2L, 2L)
      driver.download(at, halves)
      halves.toArray(ValueLayout.JAVA_SHORT).map(java.lang.Float.float16ToFloat).copyToArray(got)
    }
    got

  /** Bytes of pinned host memory the out pages take: their keys and values, not whole blocks. */
  def hostBytes: Long = state.get().hostBytes

  private def reservedBytes: Long = blocks.iterator.map(_.segment.byteSize()).sum
  private def freeBytes: Long = blocks.lastOption.fold(0L)(_.free)
  private def newBlock(bytes: Long, free: Long): Long = if bytes <= free then 0L else Math.max(Block, bytes)

  /** Pinned bytes reserved in all once a page of each of `layers` has been written, in this order. */
  def reservedAfter(layers: Iterator[Int]): Long =
    layers.foldLeft((reservedBytes, freeBytes)) { case ((reserved, free), layer) =>
      val bytes = 2L * KvPool.Rows * rowBytes(layout.layers(layer).width)
      val added = newBlock(bytes, free)
      (reserved + added, (if added == 0 then free else added) - bytes)
    }._1

  /** The pool of `cache` that pools `layer`; `slot` must be one of its slots. */
  private def poolOf(cache: CudaBackend.DevKv, layer: Int, slot: Int): KvPool =
    checkUsable()
    require(cache.paging.isEmpty, "pages leave a plain cache only")
    val pool = cache.pool.getOrElse(throw IllegalArgumentException("the cache holds no pool"))
    require(pool.pooled(layer), s"layer $layer holds no pool of pages")
    require(0 <= slot && slot < pool.pages, s"slot $slot of layer $layer is not one of the pool's ${pool.pages}")
    require(pool.from + (slot.toLong + 1) * KvPool.Rows <= cache.layout.layers(layer).capacity, s"slot $slot extends past layer $layer")
    pool

  private def checkSourceRows(cache: CudaBackend.DevKv, pool: KvPool, layer: Int, row: Int): Unit =
    val end = row.toLong + KvPool.Rows
    require(row >= pool.until && end <= cache.layout.layers(layer).capacity, s"rows $row until $end must be behind the pool and within layer $layer")

  /** Requires slot `slot` of layer `layer` to hold a page that is out: otherwise writing
    * over it would lose its rows.
    */
  private def outInSlot(layer: Int, pool: KvPool, slot: Int): Unit =
    require(left.contains((layer, pool.page(layer, slot))),
      s"slot $slot of layer $layer holds page ${pool.page(layer, slot)}, which is not out")

  /** The bytes of one row of `layer` of `cache`, as it stores them (`CacheStorage.rowBytes`). */
  private def rowBytes(cache: CudaBackend.DevKv, layer: Int): Long =
    rowBytes(cache.layout.layers(layer).width)

  private def rowBytes(width: Int): Long =
    if q8 then KvCacheType.q8RowBytes(width) else width * elem

  /** Room for a page in the last block's free range, or in a new block. */
  private def room(bytes: Long): (MemorySegment, Long) =
    val size = newBlock(bytes, freeBytes)
    val block = if size == 0 then blocks.last else
      checkBlock(size, reservedBytes)
      val fresh = Pinned(driver.allocPinned(size), 0L, size)
      blocks += fresh
      fresh
    (block.segment, block.at)

  /** Computes page `page`'s fingerprint on the host from its `keys` as stored, and keeps
    * it on the device in the cache's element format. Each pooled layer has one block with
    * `KvOut.Eighths * width` elements for each page, indexed by page number. A page number
    * beyond the block replaces it by one for twice the pages, and the old block is given back.
    */
  @nowarn("msg=Catching Throwable") // The new block is freed on failure, before the error goes on.
  private def keepFingerprint(pool: KvPool, layer: Int, page: Int, width: Int, keys: MemorySegment): Unit =
    val mark = KvOut.fingerprint(CudaKvOut.floats(keys, width, exact, q8), width)
    val per = KvOut.Eighths * width.toLong * elem
    val previous = marks(layer)
    if page >= previous.capacity then
      val pages = 2L * Math.max(pool.pages.toLong, page.toLong + 1L)
      val fresh = arena.state(pages * per)
      if previous.block != DevPtr.Null then
        // A copy that fails gives the new block back: the old one is still the layer's.
        try driver.copy(fresh, previous.block, previous.capacity * per)
        catch
          case failed: Throwable =>
            arena.release(fresh)
            throw failed
      marks(layer) = previous.copy(block = fresh, capacity = pages)
      if previous.block != DevPtr.Null then arena.release(previous.block)
    val to = marks(layer).block + page.toLong * per
    if exact then driver.upload(to, mark, mark.length)
    else Using.resource(Arena.ofConfined()) { scope =>
      val halves = scope.allocate(mark.length * 2L, 2L)
      scallama.loop(mark.length) { i =>
        val mean = Math.clamp(mark(i), -65504f, 65504f)
        halves.setAtIndex(ValueLayout.JAVA_SHORT, i.toLong, java.lang.Float.floatToFloat16(mean))
      }
      driver.upload(to, halves)
    }
    marks(layer) = marks(layer).including(page)

  /** Makes the fingerprint of page `page` where it has none, from the keys of `layer` in
    * the page of rows from `row` on. The keys are read into host memory for it.
    */
  private def markAt(cache: CudaBackend.DevKv, pool: KvPool, layer: Int, row: Int, page: Int): Unit =
    caches.arrived(cache, layer)
    if !marks(layer).pages(page) then
      val plane = KvPool.Rows * rowBytes(cache, layer)
      Using.resource(Arena.ofConfined()) { scope =>
        val keys = scope.allocate(plane, 8L)
        driver.download(cache.k + cache.offsets(layer) + row * rowBytes(cache, layer), keys)
        keepFingerprint(pool, layer, page, cache.layout.layers(layer).width, keys)
      }

  /** Scratch block `which` of scoring, at least `bytes`: a larger one where it was
    * smaller, its content not kept.
    */
  private def grown(which: Int, bytes: Long): DevPtr =
    if bytes > scoringBytes(which) then
      val fresh = arena.state(2L * bytes)
      if scoring(which) != DevPtr.Null then arena.release(scoring(which))
      scoring(which) = fresh
      scoringBytes(which) = 2L * bytes
    scoring(which)

  /** Makes room in the sums for `pages` pages per layer, keeping what the sums hold. */
  private def growSums(pages: Int): Unit =
    val bytes = 4L * layout.layers.length * pages
    val fresh = arena.state(bytes)
    try
      driver.zero(fresh, bytes)
      if scoring(sums) != DevPtr.Null then
        for l <- layout.layers.indices do driver.copy(fresh.floats(l.toLong * pages), scoring(sums).floats(l.toLong * sumPages), 4L * sumPages)
    catch
      case NonFatal(failed) =>
        arena.release(fresh)
        throw failed
    if scoring(sums) != DevPtr.Null then arena.release(scoring(sums))
    scoring(sums) = fresh
    scoringBytes(sums) = bytes
    state.set(state.get().copy(sumPages = pages))

private[cuda] object CudaKvOut:
  val PoolQueries = 8192

  def scoreRowsPerBlock(heads: Int, kvHeads: Int, headDim: Int): Int =
    if heads > 0 && kvHeads > 0 && heads % kvHeads == 0 && headDim > 0 && heads.toLong * headDim <= Int.MaxValue then
      (PoolQueries / headDim / (heads / kvHeads)).max(1)
    else 0

  /** The keys of `stored`, rows of `width`, as attention reads them: floats as stored where
    * `exact`, scale times code where `q8`, else half floats widened one by one (a map over
    * the array would box every element).
    */
  def floats(stored: MemorySegment, width: Int, exact: Boolean, q8: Boolean): Array[Float] =
    if q8 then CpuQ8Kv.floats(stored.toArray(ValueLayout.JAVA_BYTE), 0, (stored.byteSize() / KvCacheType.q8RowBytes(width)).toInt, width)
    else if exact then stored.toArray(ValueLayout.JAVA_FLOAT)
    else
      val got = new Array[Float]((stored.byteSize() / 2).toInt)
      scallama.loop(got.length)(i => got(i) = java.lang.Float.float16ToFloat(stored.getAtIndex(ValueLayout.JAVA_SHORT, i.toLong)))
      got
