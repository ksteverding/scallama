package scallama.cuda

import scallama.backend.{Closing, CpuQ8Kv, GrownKv, Heads, HostMemory, KvCacheType, KvLayout, KvLost, KvPages, KvPool, ApplyRotation, Rotation, Span}
import scallama.cuda.CudaBackend.{DevBuf, DevKv}
import scallama.cuda.DenseWorkspace.aligned
import java.lang.foreign.{Arena, MemorySegment}
import scala.util.{Try, Using}
import scala.util.control.NonFatal

/** Stores one plane of keys and one plane of values. RoPE uses absolute positions before
  * storing. Attention sees the visible rows in logical order, including across the point
  * where a ring wraps around.
  *
  * `whileParked` runs at the point where `grow` has released the old cache and its rows
  * wait in host memory. It exists for tests that take device memory the way another
  * program could.
  *
  * @param gatherPages whether pages are always copied into scratch before they are read
  *                    (`SCALLAMA_PAGED_ATTENTION=gather`), for comparisons
  */
private final class CacheStorage(driver: Driver, arena: DeviceMemory, kernels: Kernels, exact: Boolean, q8: Boolean, direct: Boolean,
    gatherPages: Boolean = false, whileParked: () => Unit = () => (), hostRoom: Long => Boolean = HostMemory.has):
  private val sequencePlaces = DeviceRows[(DevKv, Int)](driver, kernels.operand(DenseWorkspace.Operand.DenseRows), 3) // cache and position of each row, for rows of different sequences
  /** The device address of the table for the rows of the sequences last attended together.
    * It holds each row's cache and position, in the form the kernels read. The layers of
    * one pass share the table.
    */
  def rowPlaces(rows: Seq[(DevKv, Int)]): DevPtr =
    sequencePlaces(rows)((cache, position) => Iterator(cache.k.address, cache.v.address, position.toLong))

  /** Uploads the cache and position of each row of several sequences before a pass that
    * may be launched early. Inside the pass an upload would be something other than a
    * launch, and no pass with an upload is launched early.
    */
  def uploadPlaces(rows: Seq[(DevKv, Int)]): Unit = if rows.sizeIs > 1 && !exact then rowPlaces(rows): Unit

  private val elem = if exact then 4L else 2L

  // How to wait for pages that are coming back into a cache's layers and that the device's
  // work has not waited for yet. Keyed by the cache's key address and the layer (`CudaKvOut.pageIn`).
  private val coming = scala.collection.mutable.Map.empty[(Long, Int), () => Unit]

  /** Pages are being copied into layer `layer` of `cache` at the same time as the device's
    * work. The work that reads that layer of the cache waits for them first (`await`).
    */
  def arriving(cache: DevKv, layer: Int, await: () => Unit): Unit = coming((cache.k.address, layer)) = await

  /** The work given to the device from now on sees the pages coming into layer `layer` of `cache`. */
  def arrived(cache: DevKv, layer: Int): Unit = coming.remove((cache.k.address, layer)).foreach(_())

  /** The work given to the device from now on sees every page coming into `cache`. */
  def settled(cache: DevKv): Unit = cache.layout.layers.indices.foreach(arrived(cache, _))
  private val joined = kernels.operand(DenseWorkspace.Operand.Joined)
  // The rows of another backend's cache that `joined` holds a copy of (`HostAttention`): which
  // cache, where the copy is, and how many rows. Any other write into the block takes them away.
  private var lodged = Option.empty[(AnyRef, DevPtr, Int)]

  /** The block that attention gathers rows into, as two planes of `planeBytes` for a copy of
    * rows that another backend's cache holds. Also how many rows of `of` an earlier call
    * left in it.
    */
  def rowCopy(of: AnyRef, planeBytes: Long): CacheStorage.RowCopy =
    val before = lodged
    val (keys, values) = workspace(planeBytes)
    CacheStorage.RowCopy(keys, values, before.collect { case (`of`, `keys`, rows) => rows }.getOrElse(0))

  /** The block at `at` holds the first `rows` rows of `of` from now on. */
  def lodge(of: AnyRef, at: DevPtr, rows: Int): Unit = lodged = Some((of, at, rows))

  /** Space for `bytes` of rows on their way into `rowCopy`, in the block that pages are
    * gathered from. Nothing there is kept from one call to the next.
    */
  def rowStaging(bytes: Long): DevPtr = rawPages(bytes)
  private val rawPages = kernels.operand(DenseWorkspace.Operand.RawPages)
  val gatheredRows = new java.util.concurrent.atomic.LongAdder
  val directRows   = new java.util.concurrent.atomic.LongAdder
  import CacheStorage.bucket

  private def rowBytes(width: Int): Long = if q8 then KvCacheType.q8RowBytes(width) else width * elem

  private def starts(layout: KvLayout): IndexedSeq[Long] =
    layout.layers.scanLeft(0L) { (at, layer) =>
      require(layer.width >= 0 && layer.capacity >= 0, "negative KV cache dimensions")
      val end = Math.addExact(at, Math.multiplyExact(rowBytes(layer.width), layer.capacity.toLong))
      // FP16 attention uses 16-byte vector loads even when a preceding layer has an odd width.
      if !q8 && (!exact || layout.compact) then aligned(end) else end
    }

  private def total(plane: Long): Long = Math.multiplyExact(2L, plane)
  def bytes(layout: KvLayout): Long = total(starts(layout).last)

  // The set holds the caches that exist: one for each sequence, one for a draft model too,
  // and those of a vision or audio tower. A cache that is the only one may take all of the
  // idle operands of the passes when it finds no memory (`DeviceMemory.lendingIdle`), for
  // its planes or for its pages. A new cache may do the same when there is no cache yet. No
  // other sequence computes with those operands. Next to another cache it is lent only what
  // the idle operands hold above what recent passes asked for. Beyond that it is refused,
  // while the other cache continues. A copy of a cache would not be found in this set. It
  // would not be lent anything whole, and the other caches would not see it. No copy is made.
  private val live = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap[DevKv, java.lang.Boolean])

  /** A cache whose state fails to build is released with that state
    * (`DeviceMemory.allocatingState`). From then on it is not one of these caches.
    */
  private def known(cache: DevKv): DevKv =
    live.add(cache): Unit
    arena.onRollback(() => live.remove(cache): Unit)
    cache

  /** Whether there is another cache besides `cache`, which may already have been released. */
  private def beside(cache: Option[DevKv]): Boolean = live.size > cache.count(live.contains)

  def allocate(layout: KvLayout): DevKv = arena.lendingIdle(!beside(None)) {
    Option.when(arena.lentWhole)(CudaError.unlessShort(arena.keepingLent(fresh(layout, trial = true)))).flatten.getOrElse(fresh(layout))
  }

  private def fresh(layout: KvLayout, trial: => Boolean = false): DevKv =
    known(arena.allocatingState(planes(layout, bytes => arena.state(bytes, trial))))

  /** A session owns its planes. An image only borrows them for its pass. */
  def planes(layout: KvLayout, take: Long => DevPtr): DevKv =
    val offsets = starts(layout)
    total(offsets.last): Unit
    def plane = if offsets.last == 0 then DevPtr.Null else take(offsets.last)
    DevKv(plane, plane, layout, offsets)

  /** Returns `cache` made larger (`Backend.grownKv`). Where the device has memory for both
    * caches, a larger cache is made next to it and the rows are copied on the device. Where
    * it does not have enough memory, the rows wait in host memory while the old cache is
    * released and the larger one is made in its place. That way a sequence can have nearly
    * all the memory there is, not only half of it. This takes a second for a few gigabytes
    * and happens only at that boundary. Rows are copied as they are stored, whatever their
    * format. If no cache can be made after the old one is released, `KvLost` is thrown, and
    * what was made is released too.
    *
    * What gives its memory up for good (`DeviceMemory.sparing`) is asked for only the
    * smallest of `wanted`, and only once no size could be made without it in either way.
    */
  def grow(cache: DevKv, wanted: Seq[KvLayout], rows: Int): GrownKv[DevKv] =
    arena.lendingIdle(!beside(Some(cache)))(grown(cache, wanted, rows))

  private def grown(cache: DevKv, wanted: Seq[KvLayout], rows: Int): GrownKv[DevKv] =
    require(cache.paging.isEmpty, "a paged cache takes its pages as it grows")
    settled(cache)
    def made(layout: KvLayout, trial: => Boolean = false): Option[DevKv] =
      CudaError.unlessShort(fresh(layout, trial))
    /** The bytes of each layer's rows that `to` takes over, for its keys and its values each. */
    def kept(to: KvLayout): IndexedSeq[Long] =
      to.layers.indices.map(l => KvLayout.kept(cache.layout.layers(l), to.layers(l), rows) * rowBytes(to.layers(l).width))
    /** The error for a lost sequence cache: another program took its memory while its rows
      * waited in host memory, and no cache could be made after that.
      */
    def lost(error: Throwable): KvLost =
      KvLost("another program took the memory of the sequence's cache while its rows waited in host memory; the sequence cannot go on", error)
    def retire(): Unit =
      try release(cache)
      catch case NonFatal(error) => throw KvLost("failed to retire the sequence's old cache during growth", error)
    // Every layout takes over all that a ring has and the written rows of other layers.
    // Host memory room is checked only when device memory is short. If the old planes can
    // be parked in host memory, try that before asking the driver for space outside an
    // expert reservation.
    lazy val bytes = kept(wanted.head)
    lazy val canPark = hostRoom(2 * bytes.sum)
    def spared(trial: => Boolean) = arena.sparing(wanted.iterator.flatMap(l => made(l, trial).map(l -> _)).nextOption())
    def unlent = Option.when(arena.lentWhole)(arena.keepingLent(spared(trial = true))).flatten
    def least = Seq(wanted.minBy(_.positions)).flatMap(l => made(l).map(l -> _)).headOption
    def besideOld = unlent.orElse(spared(trial = canPark)).orElse(if canPark then None else least)
    (if CacheStorage.GrowThroughHost then None else besideOld) match
      case Some((layout, allocated)) =>
        Closing.constructing { take =>
          val grown = take(allocated)(release)
          for (bytes, l) <- kept(layout).zipWithIndex if bytes > 0 do
            driver.copy(grown.k + grown.offsets(l), cache.k + cache.offsets(l), bytes)
            driver.copy(grown.v + grown.offsets(l), cache.v + cache.offsets(l), bytes)
          retire()
          GrownKv(grown, Some(layout))
        }
      case None =>
        if !canPark then GrownKv(cache, None)
        else Using.resource(HostRows(driver, places(cache, bytes))) { parked =>
          retire()
          // Another program can take the memory of the old cache while its rows wait in host
          // memory. On failure, anything made after that is released and the loss is thrown,
          // rather than a cache that was already released.
          Try(Closing.constructing { take =>
            whileParked()
            // At least the old size is available again: it was there a moment ago.
            val (layout, allocated) = unlent.orElse(spared(trial = false)).orElse(least).fold(None -> fresh(cache.layout))((layout, larger) => Some(layout) -> larger)
            val to = take(allocated)(release)
            parked.upload(places(to, bytes))
            GrownKv(to, layout)
          }).recover { case NonFatal(error) => throw lost(error) }.get
        }

  /** Where the first `bytes` of every layer lie: that many bytes of its keys, and as many of its values. */
  private def places(cache: DevKv, bytes: Seq[Long]): Seq[(DevPtr, Long)] =
    bytes.zipWithIndex.flatMap((size, l) => Seq(cache.k, cache.v).map(plane => (plane + cache.offsets(l)) -> size))

  /** The same for `rows` rows of a plain cache, or for all rows of a layer that has fewer. */
  def places(cache: DevKv, rows: Int): Seq[(DevPtr, Long)] =
    require(cache.paging.isEmpty && cache.pool.isEmpty, "only the rows of a plain cache lie in one stretch")
    settled(cache)
    places(cache, cache.layout.layers.map(layer => Math.min(rows, layer.capacity) * rowBytes(layer.width)))

  /** Where the rows before `end` lie that a row at `end` still reads, for each layer of a
    * plain cache that has a window. For the keys of such a layer and for its values, it
    * gives the memory ranges in the order of the positions: two where a ring wraps around.
    */
  def windowed(cache: DevKv, end: Int): Seq[Seq[(DevPtr, Long)]] =
    require(cache.paging.isEmpty && cache.pool.isEmpty && end <= cache.layout.positions, s"the rows before $end of a plain cache lie in stretches")
    settled(cache)
    for (layer, l) <- cache.layout.layers.zipWithIndex if layer.width > 0 && layer.window != Int.MaxValue; plane <- Seq(cache.k, cache.v) yield
      val (stride, rows) = (rowBytes(layer.width), Math.min(layer.window - 1, end))
      val stretches = Vector.newBuilder[(DevPtr, Long)]
      layer.pieces(end - rows, rows)((_, slot, count) => stretches += (plane + cache.offsets(l) + slot * stride) -> count * stride)
      stretches.result()

  /** Replaces the target's mappings with a whole-page prefix of the source. */
  def share(source: DevKv, target: DevKv, tokens: Int): Unit =
    target.paging.getOrElse(throw IllegalArgumentException("target requires paged KV")).shareFrom(
      source.paging.getOrElse(throw IllegalArgumentException("source requires paged KV")), tokens)

  /** Gives `cache` the pool `pool`, or removes its pool when `pool` is None
    * (`Backend.poolKv`). No row moves: the pool says which page each slot of a pooled layer
    * holds.
    */
  def pool(cache: DevKv, pool: Option[KvPool]): Unit =
    require(cache.paging.isEmpty, "only a plain cache is given a pool")
    require(pool.forall(_.fits(cache.layout)), "a pool fits the layers and positions of the cache")
    settled(cache)
    cache.pool = pool

  /** The pages a sequence has out of its caches (`Backend.outKv`), made with the driver,
    * the device memory and the element format of the caches.
    */
  def out(layout: KvLayout, maxPinnedBytes: Long = Long.MaxValue): CudaKvOut = CudaKvOut(driver, arena, kernels, layout, exact, q8, this, maxPinnedBytes)

  /** Removes rows from every layer (`Backend.cutKv`). The rows after them move down in
    * pieces no longer than the gap, so no piece is copied onto itself. This needs no
    * scratch memory, which matters because memory is short when a cache is cut. A ring
    * that has wrapped around is rotated through host memory: it is small and is cut
    * seldom.
    */
  def cut(cache: DevKv, keep: Int, drop: Int, used: Int): Unit =
    require(cache.paging.isEmpty && drop > 0 && keep + drop <= used && cache.pool.forall(keep >= _.until),
      "only a plain cache is cut, and behind its pool only")
    settled(cache)
    for (layer, l) <- cache.layout.layers.zipWithIndex if layer.width > 0 do
      val stride = rowBytes(layer.width)
      if used > layer.capacity then ring(cache, l, layer.capacity, drop % layer.capacity, stride)
      else
        val (gap, moved) = (drop * stride, (used - keep - drop) * stride)
        for plane <- Seq(cache.k, cache.v); done <- 0L until moved by gap do
          val to = plane + cache.offsets(l) + keep * stride + done
          driver.copy(to, to + gap, Math.min(gap, moved - done))

  /** Moves the contents of slot `s + by` of a ring into slot `s`, in both planes of layer `l`. */
  private def ring(cache: DevKv, l: Int, slots: Int, by: Int, stride: Long): Unit =
    if by > 0 then Using.resource(Arena.ofConfined()) { scope =>
      val (bytes, ahead) = (slots * stride, by * stride)
      val host = scope.allocate(bytes, 64L)
      for plane <- Seq(cache.k, cache.v) do
        val at = plane + cache.offsets(l)
        driver.download(at, host)
        driver.upload(at, host.asSlice(ahead, bytes - ahead))
        driver.upload(at + (bytes - ahead), host.asSlice(0, ahead))
    }

  /** Rotates keys on the host (`Backend.rotateKv`): the rows are few, at the start of a
    * sequence. The 8-bit cache's keys are read as scale times code, rotated and packed
    * again the way the CPU packs them (`CpuQ8Kv`), which rounds them once more.
    */
  def rotateKeys(cache: DevKv, layer: Int, row0: Int, rows: Int, kvHeads: Int, headDim: Int, rotation: Rotation, by: Int): Unit =
    import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
    val width = kvHeads * headDim
    require(cache.paging.isEmpty && width == cache.layout.layers(layer).width, "keys of a plain cache in the layer's width are turned")
    arrived(cache, layer)
    val at = cache.k + cache.offsets(layer) + row0 * rowBytes(width)
    Using.resource(Arena.ofConfined()) { scope =>
      val host = scope.allocate(rows * rowBytes(width), 8L)
      driver.download(at, host)
      val keys =
        if q8 then CpuQ8Kv.floats(host.toArray(ValueLayout.JAVA_BYTE), 0, rows, width)
        else if exact then host.toArray(ValueLayout.JAVA_FLOAT)
        else host.toArray(ValueLayout.JAVA_SHORT).map(java.lang.Float.float16ToFloat)
      ApplyRotation(keys, rows, kvHeads, headDim, rotation.frequencies, rotation.pairing, by, packed = q8)
      host.copyFrom(
        if q8 then MemorySegment.ofArray(CpuQ8Kv.packed(keys, rows, width))
        else if exact then MemorySegment.ofArray(keys)
        else MemorySegment.ofArray(keys.map(java.lang.Float.floatToFloat16)))
      driver.upload(at, host)
    }

  /** Releases both planes or the page table and its outstanding references. */
  def release(cache: DevKv): Unit =
    live.remove(cache): Unit
    Closing.inOrder(() => settled(cache), () => cache.paging match
      case Some(pages) => pages.release()
      case None => Closing.inOrder(Seq(cache.k, cache.v).filter(_ != DevPtr.Null).map(p => () => arena.release(p))*))

  def paged(layout: KvLayout): DevKv =
    require(!layout.compact && layout.positions > 0, "paged CUDA KV requires a dense layout")
    val offsets = starts(KvLayout.dense(KvPages.BlockSize, layout.layers.map(_.width)))
    known(arena.lendingIdle(!beside(None))(DevKv(DevPtr.Null, DevPtr.Null, layout, offsets, Some(new CudaKvPages(driver, arena, layout, offsets.last)))))

  /** Makes a paged `cache` take the pages that rows `from` to `until` are written to
    * (`Backend.prepareKvAppend`). For `optional` rows, those of a draft, even the only
    * cache is not lent the idle operands whole. The pass that checks the draft would fail
    * without them, and the plain pass after it would have to make them again from what the
    * pages left.
    */
  def prepareAppend(cache: DevKv, from: Int, until: Int, optional: Boolean = false): Unit =
    for pages <- cache.paging do arena.lendingIdle(!optional && !beside(Some(cache)))(pages.table.prepare(from, until))

  private def pageStarts(widths: Seq[Int]): IndexedSeq[Long] = starts(KvLayout.dense(KvPages.BlockSize, widths))

  /** The bytes of a parked page whose layers are `widths` wide (`backend.KvParking`). It is
    * laid out like a page of shared keys and values: the keys of every layer, then the values.
    */
  def parkedBytes(widths: Seq[Int]): Long = total(pageStarts(widths).last)

  /** Calls `use(at, bytes, of)` for the parts of page `page` of `cache` and where each lies
    * in a parked page. `bytes` at device address `at` belong at offset `of` bytes into the
    * parked page. A page of shared keys and values is one part. A plain cache has separate
    * keys and values for every layer; only the first `rows` positions of the page can be
    * asked for.
    */
  def parkedParts(cache: DevKv, page: Int, rows: Int = KvPages.BlockSize)(use: (DevPtr, Long, Long) => Unit): Unit =
    require(!cache.layout.compact && page >= 0 && page.toLong * KvPages.BlockSize + rows <= cache.layout.positions, s"page $page of a cache that holds every position in order")
    settled(cache)
    cache.paging match
      case Some(pages) => use(pages.table(page).base, total(cache.offsets.last), 0L)
      case None =>
        val at = pageStarts(cache.layout.layers.map(_.width))
        for (layer, l) <- cache.layout.layers.zipWithIndex if layer.width > 0 do
          val stride = rowBytes(layer.width)
          val from = cache.offsets(l) + page.toLong * KvPages.BlockSize * stride
          use(cache.k + from, rows * stride, at(l))
          use(cache.v + from, rows * stride, at.last + at(l))

  /** Copies page `page` of `cache` into host memory of size `parkedBytes` (`KvParking.out`). */
  def park(cache: DevKv, page: Int, to: MemorySegment): Unit =
    parkedParts(cache, page)((at, bytes, of) => driver.download(at, to.asSlice(of, bytes)))

  /** Copies a parked page into `cache` as its page `page` (`KvParking.in`). */
  def unpark(cache: DevKv, page: Int, from: MemorySegment): Unit =
    parkedParts(cache, page) { (at, bytes, of) =>
      cache.paging.foreach(_.table.requireWritable(page * KvPages.BlockSize, (page + 1) * KvPages.BlockSize))
      driver.upload(at, from.asSlice(of, bytes))
    }

  def physical(caches: Seq[DevKv]): Long =
    val (paged, dense) = caches.distinct.partition(_.paging.nonEmpty)
    val pages = KvPages.unique(paged.flatMap(_.paging.map(_.table)))
    (dense.iterator.map(c => total(c.offsets.last)) ++ pages.iterator.map(_.bytes)).foldLeft(0L)(Math.addExact)

  // One allocation covers both planes, shared across stores, reads, layers and slots.
  // Scratch keeps blocks it has outgrown, so the size is a power of two and grows seldom
  // as the visible range grows.
  private def workspace(planeBytes: Long, scratch: DeviceMemory#Scratch = joined): (DevPtr, DevPtr) =
    if scratch eq joined then lodged = None
    val k = scratch(CacheStorage.workspaceBytes(planeBytes))
    (k, k + aligned(planeBytes))

  /** Wide heads use separate normalization and rotation operations. Give them separate
    * float inputs even when a caller supplies the same projection for K and V.
    */
  def withFloatInputs(span: Span, width: Int, k: DevBuf, v: DevBuf)(use: (Span, DevBuf, DevBuf) => Unit): Unit =
    val elems = span.n.toLong * width
    val (keys, values) = workspace(elems * 4L)
    for (src, dst) <- Seq(k.ptr -> keys, v.ptr -> values) do
      kernels.copyFloats.launch(Kernels.blocks(elems, 256), 1, 256)(src.floats(span.row0.toLong * width), dst, elems)
    use(span.copy(row0 = 0), DevBuf(keys, Some(elems)), DevBuf(values, Some(elems)))

  /** Supplies destinations for the fused normalization and rotation kernels. Q8 quantizes
    * their float output after both heads are prepared, with blocks starting anew at every
    * row.
    */
  private def pieces(cache: DevKv, layer: Int, span: Span)(use: (Int, DevPtr, DevPtr, Int) => Unit): Unit =
    val l = cache.layout.layers(layer)
    val stride = rowBytes(l.width)
    cache.paging match
      case Some(pages) => pages.pieces(span.pos0, span.n, cache.offsets(layer), stride)(use)
      case None =>
        cache.layout.checkRange(span.pos0, span.n)
        l.pieces(span.pos0, span.n) { (skip, slot, count) =>
          val at = cache.offsets(layer) + slot * stride
          use(skip, cache.k + at, cache.v + at, count)
        }

  def writes(cache: DevKv, layer: Int, span: Span, axesAt: DevPtr, directQ8: Boolean = false)(use: (Span, DevPtr, DevPtr, DevPtr) => Unit): Unit =
    val l = cache.layout.layers(layer)
    pieces(cache, layer, span) { (skip, keys, values, count) =>
      val piece = if count == span.n then span else Span(span.row0 + skip, count, span.pos0 + skip, span.causal)
      val at = if axesAt == DevPtr.Null then axesAt else axesAt + skip * 12L
      if q8 && !directQ8 then
        val (k, v) = workspace(span.n.toLong * l.width * 4L)
        use(piece, k, v, at)
        cache.writing(l, piece.pos0 + count)
        kernels.storeQ8(k, keys, l.width, count)
        kernels.storeQ8(v, values, l.width, count)
      else
        cache.writing(l, piece.pos0 + count)
        use(piece, keys, values, at)
    }

  def prepareRows(q: DevBuf, k: DevBuf, v: DevBuf, n: Int, row0: Int, start: Long, places: DevPtr, shape: Heads, gainQ: DevPtr,
      gainK: DevPtr, gainV: DevPtr, turning: DevPtr, lead: Int, eps: Float, threads: Int): DevPtr =
    import shape.{heads, kvHeads, headDim}
    val width    = kvHeads.toLong * headDim
    val queries  = q.ptr.floats(row0.toLong * heads * headDim)
    kernels.prepareQueriesRows.launch(n * heads, 1, threads)(queries, gainQ, turning, heads, headDim, places, lead, eps)
    kernels.storeKvRows.launch(n * kvHeads, 2, threads)(
      k.ptr.floats(row0 * width), v.ptr.floats(row0 * width), places, start, gainK, gainV, turning, kvHeads, headDim, lead, eps,
    )
    queries

  def prepareSequence(cache: DevKv, layer: Int, span: Span, q: DevBuf, k: DevBuf, v: DevBuf, shape: Heads, gainQ: DevPtr,
      gainK: DevPtr, gainV: DevPtr, rotation: CudaRotation#DeviceRotation, eps: Float, threads: Int): Unit =
    import shape.{heads, kvHeads, headDim}
    val fusedQ8 = q8 && Kernels.q8FusedHead(headDim)
    writes(cache, layer, span, rotation.at, directQ8 = fusedQ8) { (piece, keys, values, at) =>
      val from = piece.row0.toLong * kvHeads * headDim
      val prepare = if fusedQ8 then kernels.q8PrepareQkv else if q8 then kernels.prepareQkvFloat else kernels.prepareQkv
      prepare.launch(Math.toIntExact(piece.n * (heads + 2L * kvHeads)), 1, threads)(
        q.ptr.floats(piece.row0.toLong * heads * headDim), k.ptr.floats(from), v.ptr.floats(from), keys, values,
        gainQ, gainK, gainV, rotation.frequencies, heads, kvHeads, headDim, piece.pos0, rotation.lead, at, rotation.axes, eps,
      )
    }

  def storeHeads(cache: DevKv, layer: Int, span: Span, k: DevBuf, v: DevBuf, kvHeads: Int, headDim: Int,
      gainK: DevPtr, gainV: DevPtr, rotation: CudaRotation#DeviceRotation, eps: Float, threads: Int): Unit =
    val fusedQ8 = q8 && Kernels.q8FusedHead(headDim)
    writes(cache, layer, span, rotation.at, directQ8 = fusedQ8) { (piece, keys, values, at) =>
      val from = piece.row0.toLong * kvHeads * headDim
      val store = if fusedQ8 then kernels.q8StoreHeads else if q8 then kernels.storeKvFloat else kernels.storeKv
      store.launch(piece.n * kvHeads, 2, threads)(
        k.ptr.floats(from), v.ptr.floats(from), keys, values, gainK, gainV,
        rotation.frequencies, kvHeads, headDim, piece.pos0, rotation.lead, at, rotation.axes, eps,
      )
    }

  def store(cache: DevKv, layer: Int, span: Span, k: DevBuf, v: DevBuf): Unit =
    arrived(cache, layer)
    val l = cache.layout.layers(layer)
    if q8 || cache.paging.nonEmpty then checkRows(span, l.width)
    pieces(cache, layer, span) { (skip, keys, values, count) =>
      cache.writing(l, span.pos0 + skip + count)
      val from  = (span.row0 + skip).toLong * l.width
      val elems = count.toLong * l.width
      for (rows, cached) <- Seq(k.ptr -> keys, v.ptr -> values) do
        if q8 then kernels.storeQ8(rows.floats(from), cached, l.width, count)
        else if exact then kernels.copyFloats.launch(Kernels.blocks(elems, 256), 1, 256)(rows.floats(from), cached, elems)
        else kernels.convert(kernels.toHalf, rows.floats(from), cached, elems)
    }

  /** Before a batch is stored, its ring must hold every new row and the history of its
    * first query. Then a bidirectional query can see the complete span across a physical
    * seam.
    */
  private def visible(span: Span, window: Int): Long = span.untilKey(span.n - 1, window).toLong - span.firstKey(0, window)

  // Backend buffers are indexed in float elements and allocated with an Int element count.
  private def checkRows(span: Span, width: Int): Unit =
    require(span.n > 0 && span.pos0 >= 0 && span.pos0.toLong + span.n <= Int.MaxValue, "invalid logical KV span")
    require(span.row0 >= 0 && (span.row0.toLong + span.n) * width <= Int.MaxValue, "KV span exceeds buffer index range")

  def checkKeys(cache: DevKv, layer: Int, span: Span, kvHeads: Int, headDim: Int): Unit =
    val l = cache.layout.layers(layer)
    require(kvHeads > 0 && headDim > 0 && kvHeads.toLong * headDim == l.width, "KV head shape differs from cache row width")
    checkRows(span, l.width)
    require(span.n <= l.capacity, "KV write exceeds layer capacity")

  private def checkShape(cache: DevKv, layer: Int, span: Span, heads: Int, kvHeads: Int, headDim: Int, window: Int): Unit =
    checkKeys(cache, layer, span, kvHeads, headDim)
    require(heads > 0 && heads % kvHeads == 0 && window > 0, "attention requires whole KV head groups and a positive window")
    checkRows(span, Math.multiplyExact(heads, headDim))

  private def checkSpan(cache: DevKv, layer: Int, needed: Long): Unit =
    val capacity = cache.layout.layers(layer).capacity
    require(needed <= capacity, s"attention span needs $needed cached rows, layer $layer holds $capacity")

  /** Whether 8-bit rows are read as they are stored: for one row, and for each row of a
    * check, since each row of a check has the numbers of a step.
    */
  private def directRows(span: Span, headDim: Int, attention: Attention): Boolean =
    direct && (span.n == 1 || attention.checksSeparately(span)) && span.causal && Kernels.Q8HeadDims(headDim)

  /** Acquire the shared Q8 workspace before any sequence in the pass overwrites its ring. */
  def prepare(cache: DevKv, layer: Int, span: Span, heads: Int, kvHeads: Int, headDim: Int, window: Int, attention: Attention, pagedRead: Boolean): Unit =
    if q8 || cache.paging.nonEmpty then checkShape(cache, layer, span, heads, kvHeads, headDim, window)
    val rows = visible(span, window)
    checkSpan(cache, layer, rows)
    for pages <- cache.paging do
      val first = span.firstKey(0, window)
      pages.checkRange(first, rows.toInt)
      if !pagedRead && pages.crosses(first, rows.toInt) then
        workspace(Math.multiplyExact(rows, rowBytes(cache.layout.layers(layer).width)), rawPages): Unit
        pages.deviceTable: Unit
    if q8 then
      val width = cache.layout.layers(layer).width
      val read = if pagedRead then 0L else if directRows(span, headDim, attention) then
        kernels.prepareAttentionQ8(heads, kvHeads, headDim, rows.toInt)
        0L
      else rows * width * 2L
      val write = if Kernels.q8FusedHead(headDim) then 0L else span.n.toLong * width * 4L
      val needed = read.max(write)
      if needed > 0L then workspace(needed): Unit

  def attendSingle(q: DevBuf, out: DevBuf, cache: DevKv, layer: Int, span: Span, shape: Heads, scale: Float, attention: Attention, pageReads: PagedAttention, sinks: DevPtr = DevPtr.Null): Unit =
    arrived(cache, layer)
    lazy val rows = Seq(cache -> span)
    if cache.paging.nonEmpty && pageReads.supports(shape) && pageReads.eligible(rows, layer, shape) then
      prepare(cache, layer, span, shape.heads, shape.kvHeads, shape.headDim, shape.window, attention, pagedRead = true)
      pageReads.run(pageReads.prepare(rows, layer, shape), q, out, shape, scale, sinks)
    else attend(q, out, cache, layer, span, shape, scale, attention, sinks)

  /** Whether the rows of `span` are read through the table of the cache's pages with no
    * copy. This is for a float16 cache whose rows lie in more than one page, when attention
    * takes the kernel for batches for such a span (mostly a prompt; a decode row is
    * `PagedAttention`'s). That kernel reads from the first page on, so a block whose context
    * begins later gets a view.
    */
  def readsPages(cache: DevKv, span: Span, shape: Heads, attention: Attention): Boolean =
    val first = span.firstKey(0, shape.window)
    !q8 && !gatherPages && span.keyStart == 0 && cache.paging.exists(_.crosses(first, span.untilKey(span.n - 1, shape.window) - first)) && attention.takesPages(shape, span)

  def attend(q: DevBuf, out: DevBuf, cache: DevKv, layer: Int, span: Span, shape: Heads, scale: Float, attention: Attention, sinks: DevPtr): Unit =
    val at = span.row0.toLong * shape.heads * shape.headDim
    cache.paging.filter(_ => readsPages(cache, span, shape, attention)) match
      case Some(pages) =>
        val (l, base) = (cache.layout.layers(layer), cache.offsets(layer))
        val first     = span.firstKey(0, shape.window)
        checkShape(cache, layer, span, shape.heads, shape.kvHeads, shape.headDim, shape.window)
        pages.checkRange(first, span.untilKey(span.n - 1, shape.window) - first)
        directRows.add(span.n)
        attention(shape, Attention.Call(q.ptr.floats(at), out.ptr.floats(at), DevPtr.Null, DevPtr.Null, l.width, l.capacity, span, shape.heads, shape.kvHeads,
          shape.headDim, scale, shape.window, sinks = sinks, pages = Some(Attention.Pages(pages.deviceTable, base, cache.offsets.last + base))))
      case None if q8 && span.n > 1 && directRows(span, shape.headDim, attention) =>
        for i <- 0 until span.n do
          attendWhole(q, out, cache, layer, span.copy(row0 = span.row0 + i, n = 1, pos0 = span.pos0 + i), shape, scale, attention, sinks)
      case None        => attendWhole(q, out, cache, layer, span, shape, scale, attention, sinks)

  /** Reads directly where the kernel understands the cache layout, and gathers only when
    * the requested rows need conversion or a contiguous view.
    */
  private def attendWhole(q: DevBuf, out: DevBuf, cache: DevKv, layer: Int, span: Span, shape: Heads, scale: Float, attention: Attention, sinks: DevPtr): Unit =
    val l = cache.layout.layers(layer)
    if q8 || cache.paging.nonEmpty then checkShape(cache, layer, span, shape.heads, shape.kvHeads, shape.headDim, shape.window)
    val end = span.untilKey(span.n - 1, shape.window)
    // A block can exclude a prefix even before a short block reaches the end of the ring.
    val first = if !q8 && cache.paging.isEmpty && end <= l.capacity then span.keyStart else span.firstKey(0, shape.window)
    val rows = end - first
    val base = cache.offsets(layer)
    val at = span.row0.toLong * shape.heads * shape.headDim
    val query = q.ptr.floats(at)
    val result = out.ptr.floats(at)
    if q8 || end > l.capacity then checkSpan(cache, layer, rows)
    val stride = rowBytes(l.width)
    val paged = cache.paging.map { pages =>
      val view = pages.view(first, rows, base, stride, kernels)(workspace(_, rawPages))
      if pages.crosses(first, rows) then gatheredRows.add(span.n)
      view
    }
    // Put the last row in the second lap around the ring. Then the view advances linearly
    // until the write wraps, even when its first row passes slot zero. Its end is at most the
    // logical end, and every index fits in two laps. The reader subtracts the capacity at
    // most once.
    def viewStart = if end <= l.capacity then first else l.slot(end - 1) + l.capacity + 1 - rows
    if q8 && directRows(span, shape.headDim, attention) then
      val (k, v, begin, capacity) = paged match
        case Some((keys, values)) => (keys, values, 0, rows)
        case None => (cache.k + base, cache.v + base, viewStart, l.capacity)
      kernels.attentionQ8(query, k, v, result, shape.heads, shape.kvHeads, shape.headDim, begin, rows, capacity, scale, sinks)
    else if q8 && attention.usesDirectQ8K(shape, span, first) then
      WideBatch.attendDirectQ8K(driver, kernels, cache, layer, span, first, rows, shape, scale, sinks, query, result, paged, viewStart, workspace(_), attention)
    else
      val ring = !q8 && end > l.capacity && attention.takesRing(shape, span, first)
      val (keys, values) =
        if q8 then WideBatch.gatherQ8Pair(driver, kernels, cache, layer, first, rows, paged, workspace(_))
        else if paged.nonEmpty then paged.get
        else if ring then (cache.k + base, cache.v + base)
        else if rows <= l.capacity - l.slot(first) then
          val src = base + l.slot(first) * stride
          (cache.k + src, cache.v + src)
        else
          val bytes = CacheStorage.ringBytes(l.capacity, stride)
          lodged = None
          val k = joined(bytes)
          val v = k + bytes / 2
          l.pieces(first, rows) { (skip, slot, count) =>
            val src = base + slot * stride
            val dst = skip * stride
            driver.copy(k + dst, cache.k + src, count * stride)
            driver.copy(v + dst, cache.v + src, count * stride)
          }
          (k, v)
      // The score stride is independent of the cache row stride. Temporary scores are bounded
      // by the visible range, and a new scratch allocation is avoided at every context length.
      // No stride is smaller than a page. A pass that may be launched early can read rows in
      // place when they lie in one page, using the stride of the passes before it. If that
      // stride held just the rows so far, the next row's score was written past the end of the
      // scores.
      val (positions, view, origin) = if q8 || paged.nonEmpty then (Math.min(l.capacity.toLong, Math.max(KvPages.BlockSize.toLong, bucket(rows))).toInt, span.relativeTo(first), 0)
                                      else (l.capacity, span, first)
      attention(shape, Attention.Call(query, result, keys, values, l.width, positions, view, shape.heads, shape.kvHeads, shape.headDim,
        scale, shape.window, origin, sinks = sinks, firstSlot = if ring then viewStart else 0))

private object CacheStorage:
  /** `SCALLAMA_KV_GROWTH=host`: a cache is always enlarged through host memory, for tests of that path. */
  val GrowThroughHost: Boolean = sys.env.get("SCALLAMA_KV_GROWTH").contains("host")

  /** The block that attention asks for, to read rows next to a cache: two planes of
    * `planeBytes`, in a size that is a power of two so that a context that grows asks
    * seldom.
    */
  def workspaceBytes(planeBytes: Long): Long = bucket(Math.multiplyExact(2L, aligned(planeBytes)))

  /** The planes of a copy of rows held elsewhere (`rowCopy`), and how many rows it holds. */
  final case class RowCopy(keys: DevPtr, values: DevPtr, rows: Int)

  /** The block that a ring that has wrapped around is copied into, with both planes of everything it holds. */
  def ringBytes(capacity: Int, rowBytes: Long): Long =
    val plane = aligned(Math.multiplyExact(capacity.toLong, rowBytes))
    Math.multiplyExact(2L, plane)

  def bucket(n: Long): Long = if n <= 1 then n else Math.multiplyExact(java.lang.Long.highestOneBit(n - 1L), 2L)
