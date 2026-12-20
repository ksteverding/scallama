package scallama.cuda

import scallama.backend.HostMemory
import scallama.backend.KvParking
import scallama.cuda.CudaBackend.DevKv
import java.lang.foreign.MemorySegment

/** Pages of caches on the device parked in pinned host memory, from which they come back at
  * the speed of the bus (docs/design.md, "Parked conversations"). Pinned memory cannot be
  * swapped, so a page is only taken while the host keeps `reserve` bytes available beyond
  * it, and what the host comes short of that is what the store gives back (`short`).
  */
private final class CudaKvParking(driver: Driver, caches: CacheStorage, widths: IndexedSeq[Int], val budget: Long, reserve: Long)
    extends KvParking[DevKv]:
  type Page = MemorySegment

  val pageBytes: Long = caches.parkedBytes(widths)

  def allocate(): Option[MemorySegment] =
    HostMemory.available.filter(_ - pageBytes >= reserve).flatMap(_ => CudaError.unlessShort(driver.allocPinned(pageBytes)))

  def free(page: MemorySegment): Unit = driver.freePinned(page)

  def short: Long = HostMemory.available.fold(0L)(free => Math.max(0L, reserve - free))

  def out(cache: DevKv, page: Int, to: MemorySegment): Unit = caches.park(cache, page, to)

  def in(cache: DevKv, page: Int, from: MemorySegment): Unit = caches.unpark(cache, page, from)

private object CudaKvParking:
  /** The part of the host's memory that stays available whatever the store would hold: an
    * eighth, a stated default. The store takes no page that would leave less, and gives back
    * what is missing of it.
    */
  val ReserveShare = 8

  /** The engine's choice of a budget: half of what the host has available beyond its reserve
    * when the model is loaded, so that the other half is there for whatever else the host
    * runs. A stated default, derived from the host at hand.
    */
  def chosen(available: Long, total: Long): Long = Math.max(0L, available - total / ReserveShare) / 2

  /** The parking of caches of layers `widths` wide within `budget`, or within the engine's
    * choice where none is given; or why there is none: a device that is part of the host
    * shares its memory, so a parked page would take what a slot's cache takes and nothing
    * would be gained by the engine's own choice; a host that does not say what memory it
    * has is not taken memory from; and less than a page is no store.
    */
  def apply(driver: Driver, caches: CacheStorage, widths: IndexedSeq[Int], budget: Option[Long]): Either[String, CudaKvParking] =
    val page = caches.parkedBytes(widths)
    (HostMemory.available, HostMemory.total) match
      case _ if page <= 0                         => Left("a model without keys and values")
      case _ if driver.integrated && budget.isEmpty => Left("a device that shares the host's memory")
      case (Some(available), Some(total)) =>
        val bytes = budget.getOrElse(chosen(available, total))
        if bytes < page then Left(f"a host with ${available / 1048576.0}%.0f MiB of memory available") else Right(new CudaKvParking(driver, caches, widths, bytes, total / ReserveShare))
      case _ => Left("a host that does not say how much memory it has")
