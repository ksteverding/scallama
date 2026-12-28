package scallama.cuda

import scallama.backend.KvParking
import scallama.cuda.CudaBackend.DevKv
import java.lang.foreign.MemorySegment

/** Pages of caches on the device parked in pinned host memory (docs/design.md, "Parked conversations"). */
private final class CudaKvParking(protected val driver: Driver, caches: CacheStorage, widths: IndexedSeq[Int], protected val room: PinnedPages.Room)
    extends KvParking[DevKv], PinnedPages:
  def budget: Long    = room.budget
  val pageBytes: Long = caches.parkedBytes(widths)

  def out(cache: DevKv, page: Int, to: MemorySegment): Unit = caches.park(cache, page, to)

  def in(cache: DevKv, page: Int, from: MemorySegment): Unit = caches.unpark(cache, page, from)

private object CudaKvParking:
  /** Parking for caches of layers whose widths are `widths`, within `budget`, or within the
    * engine's choice when no budget is given. If there is no parking, the reason why (`PinnedPages.room`).
    */
  def apply(driver: Driver, caches: CacheStorage, widths: IndexedSeq[Int], budget: Option[Long]): Either[String, CudaKvParking] =
    PinnedPages.room(driver, caches.parkedBytes(widths), budget).map(room => new CudaKvParking(driver, caches, widths, room))
