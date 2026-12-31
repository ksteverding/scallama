package scallama.cuda

import scallama.backend.{KvPages, StateParking}
import scallama.backend.StateParking.{Blocks, Rows, Shape}
import scallama.cuda.CudaBackend.DevKv
import java.lang.foreign.MemorySegment

/** Rows and states of sequences with recurrent state, parked in pinned host memory. A page
  * holds what `CacheStorage` puts into one. After that, layer after layer, it holds the keys
  * of the blocks of its positions. A state takes a page for the positions after the last
  * whole one, if there are any, and then as many pages as the planes of the state need. Its
  * history includes the raw keys of the block that was open at the marked position.
  */
private final class CudaStateParking(protected val driver: Driver, caches: CacheStorage, shape: Shape, protected val room: PinnedPages.Room)
    extends StateParking[DevKv, Recurrent.State], PinnedPages:
  import KvPages.BlockSize
  import shape.blocks

  def budget: Long     = room.budget
  private val pinned   = PinnedPrefetch(() => block((CudaStateParking.Ahead / pageBytes).max(1L).toInt), free)
  override def reservePages(pages: Int, share: Double): StateParking.ReservedPages[MemorySegment] = pinned(pages, share)
  override def close(): Unit = pinned.close()
  private val rowBytes = caches.parkedBytes(shape.widths)
  val pageBytes: Long  = CudaStateParking.pageBytes(caches, shape)
  private val stateBytes = shape.state.devicePlanes(shape.remembering).sum

  def pages(position: Int): Int = Math.toIntExact((if position % BlockSize > 0 then 1 else 0) + Math.ceilDiv(stateBytes, pageBytes))

  /** Calls `use` with where the keys of the blocks in the first `rows` positions of page
    * `page` lie on the device, how many bytes they are, and where they go in the page.
    */
  private def blockParts(index: Option[Recurrent.State], page: Int, rows: Int)(use: (DevPtr, Long, Long) => Unit): Unit =
    for b <- blocks; state <- index if rows >= b.rows; layer <- 0 until b.layers do
      val (all, some) = (BlockSize / b.rows * b.dim * 4L, rows / b.rows * b.dim * 4L)
      use(state.inputs + layer * state.inputBytes + page * all, some, rowBytes + layer * all)

  private def parts(of: Rows[DevKv, Recurrent.State], page: Int, rows: Int)(use: (DevPtr, Long, Long) => Unit): Unit =
    caches.parkedParts(of.cache, page, rows)(use)
    blockParts(of.index, page, rows)(use)

  private def planes(state: Recurrent.State): Seq[(DevPtr, Long)] =
    Seq(state.maps -> state.layers * state.mapBytes, state.inputs -> state.layers * state.inputBytes, state.history -> state.historyBytes).filter(_(1) > 0)

  /** Calls `use` for each part of the planes that lies in one page, with the planes laid one
    * after another over `pages`.
    */
  private def spread(planes: Seq[(DevPtr, Long)], pages: IndexedSeq[MemorySegment])(use: (DevPtr, MemorySegment) => Unit): Unit =
    val starts = planes.scanLeft(0L)((at, plane) => at + plane(1))
    for ((from, bytes), start) <- planes.zip(starts); page <- (start / pageBytes).toInt to ((start + bytes - 1) / pageBytes).toInt do
      val (first, last) = (Math.max(start, page * pageBytes), Math.min(start + bytes, (page + 1) * pageBytes))
      use(from + (first - start), pages(page).asSlice(first - page * pageBytes, last - first))

  def out(rows: Rows[DevKv, Recurrent.State], page: Int, to: MemorySegment): Unit =
    parts(rows, page, BlockSize)((at, bytes, of) => driver.downloadLater(at, to.asSlice(of, bytes)))
  def in(rows: Rows[DevKv, Recurrent.State], page: Int, from: MemorySegment): Unit =
    parts(rows, page, BlockSize)((at, bytes, of) => driver.uploadLater(at, from.asSlice(of, bytes)))

  def out(rows: Rows[DevKv, Recurrent.State], state: Recurrent.State, position: Int, to: IndexedSeq[MemorySegment]): Unit =
    behind(position, to)((page, part) => parts(rows, position / BlockSize, part)((at, bytes, of) => driver.downloadLater(at, page.asSlice(of, bytes)))) { rest =>
      spread(planes(state), rest)((at, slice) => driver.downloadLater(at, slice))
    }
  def in(rows: Rows[DevKv, Recurrent.State], state: Recurrent.State, position: Int, from: IndexedSeq[MemorySegment]): Unit =
    behind(position, from)((page, part) => parts(rows, position / BlockSize, part)((at, bytes, of) => driver.uploadLater(at, page.asSlice(of, bytes)))) { rest =>
      spread(planes(state), rest)((at, slice) => driver.uploadLater(at, slice))
    }

  /** The page for the positions after the last whole page, when there are any, and the pages for the state. */
  private def behind(position: Int, pages: IndexedSeq[MemorySegment])(part: (MemorySegment, Int) => Unit)(state: IndexedSeq[MemorySegment] => Unit): Unit =
    val rows = position % BlockSize
    if rows > 0 then part(pages.head, rows)
    state(if rows > 0 then pages.tail else pages)

  def finish(): Unit = driver.synchronize()

private object CudaStateParking:
  /** The bytes in a block of pages that is taken in advance. On an RTX 4080 host, 1 GiB took 1.03 to
    * 1.12 s page by page, and 0.65 s in blocks of 16 MiB. For each of those blocks the driver was
    * held for 10 ms; a pass can wait about half of that.
    */
  private val Ahead = 8L << 20
  private def pageBytes(caches: CacheStorage, shape: Shape): Long =
    caches.parkedBytes(shape.widths) + shape.blocks.fold(0L) { case Blocks(layers, rows, dim) => layers * (KvPages.BlockSize / rows) * dim * 4L }

  def apply(driver: Driver, caches: CacheStorage, shape: Shape, reading: Long, budget: Option[Long]): Either[String, CudaStateParking] =
    PinnedPages.room(driver, pageBytes(caches, shape), budget, reading).map(room => new CudaStateParking(driver, caches, shape, room))
