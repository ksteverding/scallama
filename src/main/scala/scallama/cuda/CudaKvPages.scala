package scallama.cuda

import scallama.backend.{Closing, KvLayout, KvPages}

/** Each page holds 64 positions of every layer, first the keys and then the values.
  * So a prefix shares, copies or releases its K and V for all layers together.
  */
final class CudaKvPages private[cuda] (
    driver: Driver, private val arena: DeviceMemory, val layout: KvLayout, planeBytes: Long,
):
  import CudaKvPages.{Page, Published}
  import KvPages.BlockSize

  private val bytes = Math.multiplyExact(planeBytes, 2L)
  private[cuda] val pool = arena.pagePool
  private[cuda] val table = KvPages[Page](layout.positions,
    () => new Page(pool.acquire(bytes), bytes),
    page => pool.give(page.base),
    (src, dst) => if bytes > 0 then driver.copy(dst.base, src.base, bytes),
    pool.tableAllocations,
  )
  pool.track(table)
  private val addresses = arena.scratch(replace = true)
  arena.onRollback(() => addresses.discard())
  if pool.hasReserve(bytes) then addresses(CacheStorage.bucket(Math.ceilDiv(layout.positions, BlockSize)) * 8L): Unit
  private var uploaded = Option.empty[Published]

  private[cuda] def shareFrom(source: CudaKvPages, tokens: Int): Unit =
    require((arena eq source.arena) && layout.layers.map(_.width) == source.layout.layers.map(_.width), "incompatible CUDA KV pages")
    table.shareFrom(source.table, tokens)

  /** Drop the table's references. Pages that another cache still maps stay. */
  private[cuda] def release(): Unit =
    uploaded = None
    Closing.inOrder(() => table.truncate(0), () => addresses.discard())

  /** The snapshot is immutable, and it changes identity only when the page mapping changes.
    * Publish it after the upload succeeds, so a failed growth or transfer can be retried.
    */
  private[cuda] def published: Published =
    val pages = table.pages
    val block = addresses.allocation(CacheStorage.bucket(pages.size.toLong) * 8L)
    uploaded.filter(u => (u.pages eq pages) && (u.block eq block)).getOrElse {
      uploaded = None
      driver.upload(block.ptr, pages.iterator.map(_.base.address).toArray)
      val now = Published(pages, block)
      uploaded = Some(now)
      now
    }

  private[cuda] def deviceTable: DevPtr = published.at

  private[cuda] def checkRange(first: Int, rows: Int): Unit =
    val end = Math.addExact(first, rows)
    require(first >= 0 && rows > 0 && end <= layout.positions && Math.ceilDiv(end, BlockSize) <= table.pages.size, "KV rows outside prepared pages")

  private[cuda] def checkWrite(first: Int, rows: Int): Unit =
    require(rows > 0, "a KV write needs at least one row")
    table.requireWritable(first, Math.addExact(first, rows))

  private[cuda] def pieces(first: Int, rows: Int, layerOffset: Long, stride: Long)(use: (Int, DevPtr, DevPtr, Int) => Unit): Unit =
    checkWrite(first, rows)
    driver.directPage()
    val end = first + rows
    for page <- first / BlockSize until Math.ceilDiv(end, BlockSize) do
      val start = first.max(page * BlockSize)
      val slot = start % BlockSize
      val k = table(page).base + layerOffset + slot * stride
      use(start - first, k, k + planeBytes, (end - start).min(BlockSize - slot))

  private[cuda] def crosses(first: Int, rows: Int): Boolean = rows > BlockSize - first % BlockSize

  /** Both returned planes start at the first requested row. A view within one page
    * points straight into the allocation. Any other view gathers only the requested range.
    */
  private[cuda] def view(first: Int, rows: Int, offset: Long, stride: Long, kernels: Kernels)(
      scratch: Long => (DevPtr, DevPtr),
  ): (DevPtr, DevPtr) =
    checkRange(first, rows)
    if crosses(first, rows) then
      // The copy grows with the context, and so does the scratch it goes into. A pass with
      // such a copy is not one that the device may be given before the host has walked through it.
      driver.outsideGraph(gathering = true)
      val (k, v) = scratch(Math.multiplyExact(rows.toLong, stride))
      val map = deviceTable
      kernels.gatherPages(map, k, BlockSize, first, rows, stride, offset)
      kernels.gatherPages(map, v, BlockSize, first, rows, stride, planeBytes + offset)
      (k, v)
    else
      driver.directPage()
      val k = table(first / BlockSize).base + offset + (first % BlockSize) * stride
      (k, k + planeBytes)

private[cuda] object CudaKvPages:
  final class Page(val base: DevPtr, val bytes: Long)

  /** A table as the device has it. It is equal to another only if it is that same object:
    * a mapping that changed is published anew, even to the same address.
    */
  final class Published(val pages: IndexedSeq[Page], val block: DeviceMemory.Allocation):
    def at: DevPtr = block.ptr
