package scallama.cuda

import scallama.backend.{KvPages, StateParking}
import scallama.backend.StateParking.{Blocks, Rows, Shape}
import scallama.cuda.CudaBackend.DevKv
import java.lang.foreign.MemorySegment

/** Rows and states of sequences with recurrent state, parked in pinned host memory. A page holds what `CacheStorage` puts
  * into one and behind it, layer after layer, the keys of the blocks of its positions. A state takes a page for the positions behind
  * the last whole one, if there are any, and then as many as the planes of the state need, with the raw keys of the block
  * that is still open behind them: those are read once more when the block is complete.
  */
private final class CudaStateParking(protected val driver: Driver, caches: CacheStorage, shape: Shape, protected val room: PinnedPages.Room)
    extends StateParking[DevKv, Recurrent.State], PinnedPages:
  import KvPages.BlockSize
  import shape.blocks

  def budget: Long     = room.budget
  private val pinned   = PinnedAhead(() => block((CudaStateParking.Ahead / pageBytes).max(1L).toInt), free)
  override def ahead(pages: Int, share: Double): StateParking.Ahead[MemorySegment] = pinned(pages, share)
  override def close(): Unit = pinned.close()
  private val rowBytes = caches.parkedBytes(shape.widths)
  val pageBytes: Long  = CudaStateParking.pageBytes(caches, shape)
  private val stateBytes = shape.state.devicePlanes(shape.remembering).sum + blocks.fold(0L)(b => b.layers * (b.rows - 1) * b.dim * 4L)

  def pages(position: Int): Int = Math.toIntExact((if position % BlockSize > 0 then 1 else 0) + Math.ceilDiv(stateBytes, pageBytes))

  /** Where the keys of the blocks within `rows` positions from page `page` on lie, and where in the page. */
  private def blockParts(index: Option[Recurrent.State], page: Int, rows: Int)(use: (DevPtr, Long, Long) => Unit): Unit =
    for b <- blocks; state <- index if rows >= b.rows; layer <- 0 until b.layers do
      val (all, some) = (BlockSize / b.rows * b.dim * 4L, rows / b.rows * b.dim * 4L)
      use(state.inputs + layer * state.inputBytes + page * all, some, rowBytes + layer * all)

  private def parts(of: Rows[DevKv, Recurrent.State], page: Int, rows: Int)(use: (DevPtr, Long, Long) => Unit): Unit =
    caches.parkedParts(of.cache, page, rows)(use)
    blockParts(of.index, page, rows)(use)

  /** What a state is on the device: its planes, and the raw keys of the block that is open at `position`. */
  private def planes(of: Rows[DevKv, Recurrent.State], state: Recurrent.State, position: Int): Seq[(DevPtr, Long)] =
    val open = for b <- blocks.toSeq; index <- of.index.toSeq; layer <- 0 until b.layers yield
      (index.maps + layer * index.mapBytes + position / b.rows * b.rows * b.dim * 4L) -> position % b.rows * b.dim * 4L
    (Seq(state.maps -> state.layers * state.mapBytes, state.inputs -> state.layers * state.inputBytes, state.history -> state.historyBytes) ++ open).filter(_(1) > 0)

  /** The planes one after the other over `pages`, each part of a plane that lies in one page. */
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
      spread(planes(rows, state, position), rest)((at, slice) => driver.downloadLater(at, slice))
    }
  def in(rows: Rows[DevKv, Recurrent.State], state: Recurrent.State, position: Int, from: IndexedSeq[MemorySegment]): Unit =
    behind(position, from)((page, part) => parts(rows, position / BlockSize, part)((at, bytes, of) => driver.uploadLater(at, page.asSlice(of, bytes)))) { rest =>
      spread(planes(rows, state, position), rest)((at, slice) => driver.uploadLater(at, slice))
    }

  /** The page for the positions behind the last whole page, where there are any, and the pages for the state. */
  private def behind(position: Int, pages: IndexedSeq[MemorySegment])(part: (MemorySegment, Int) => Unit)(state: IndexedSeq[MemorySegment] => Unit): Unit =
    val rows = position % BlockSize
    if rows > 0 then part(pages.head, rows)
    state(if rows > 0 then pages.tail else pages)

  def finish(): Unit = driver.synchronize()

private object CudaStateParking:
  /** Bytes of a block that is taken ahead. On an RTX 4080 host 1 GiB took 1.03 to 1.12 s page by page and 0.65 s in blocks of 16 MiB, for
    * each of which the driver was held 10 ms: about half of that is what a pass can wait.
    */
  private val Ahead = 8L << 20
  private def pageBytes(caches: CacheStorage, shape: Shape): Long =
    caches.parkedBytes(shape.widths) + shape.blocks.fold(0L) { case Blocks(layers, rows, dim) => layers * (KvPages.BlockSize / rows) * dim * 4L }

  def apply(driver: Driver, caches: CacheStorage, shape: Shape, reading: Long, budget: Option[Long]): Either[String, CudaStateParking] =
    PinnedPages.room(driver, pageBytes(caches, shape), budget, reading).map(room => new CudaStateParking(driver, caches, shape, room))
