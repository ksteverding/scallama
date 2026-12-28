package scallama.cuda

import scallama.backend.HostMemory
import java.lang.foreign.MemorySegment
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.{AtomicInteger, AtomicLong}

/** Pages of `pageBytes` bytes in pinned host memory. Copies between these pages and the
  * device run at the speed of the bus. Pinned memory cannot be swapped, so a page is taken
  * only while the host keeps the reserve of `room` available beyond it. When the host falls
  * short of that reserve, a store of pages gives back what is missing (`short`). In addition
  * to experts in pinned memory, which may have come after the budget was chosen, pages must
  * also leave what the model reads from its files (`PinnedExperts.leaves`). That check
  * applies only beyond the least amount a store may have in any case.
  */
private trait PinnedPages:
  protected def driver: Driver
  protected def room: PinnedPages.Room
  def pageBytes: Long
  type Page = MemorySegment
  private val held   = AtomicLong()
  private val blocks = ConcurrentHashMap[Long, PinnedPages.Block]() // by the address of each page

  def allocate(): Option[MemorySegment] = block(1).headOption

  /** Allocates `pages` pages of memory in one piece, which takes less time than one page at a
    * time. Returns none where the host cannot spare all of it now.
    */
  protected def block(pages: Int): Seq[MemorySegment] =
    val bytes = pages * pageBytes
    val roomy = room.admits(held.get(), bytes, room.available, PinnedExperts.leaves(bytes))
    (if roomy then CudaError.unlessShort(driver.allocPinned(bytes)) else None).toSeq.flatMap { memory =>
      held.addAndGet(bytes): Unit
      val block = PinnedPages.Block(memory, AtomicInteger(pages))
      (0 until pages).map { i =>
        val page = memory.asSlice(i * pageBytes, pageBytes)
        blocks.put(page.address(), block)
        page
      }
    }

  /** The memory is returned to the host with the last page of its piece. */
  def free(page: MemorySegment): Unit = for block <- Option(blocks.remove(page.address())) if block.pages.decrementAndGet() == 0 do
    held.addAndGet(-block.memory.byteSize()): Unit
    driver.freePinned(block.memory)

  def short: Long = room.available.fold(0L)(free => Math.max(0L, room.reserve - free))

private object PinnedPages:
  /** Memory taken in one piece, and how many of its pages are in use. */
  private final class Block(val memory: MemorySegment, val pages: AtomicInteger)

  /** The part of the host's memory that stays available whatever a store holds: an eighth, a
    * stated default. A store takes no page that would leave the host less than this, and it
    * gives back what is missing of this reserve.
    */
  val ReserveShare = 8

  /** The engine's choice of a budget: half of what the host has available beyond its reserve
    * when the model is loaded, so that the other half stays for whatever else the host runs.
    * This is a stated default, worked out from the host's available and total memory. The
    * host counts the pages of the model's file as available, so `reading` is taken off
    * first: these are the bytes of weights the processor reads there while it serves. Where
    * the `reading` bytes are nearly all the memory available, the budget falls back to an
    * eighth of the spare memory. A store of an eighth is still worth having, even though the
    * model then reads those weights from the disk now and then.
    */
  def chosen(available: Long, total: Long, reading: Long = 0L): Long =
    Math.max((spare(available, total) - reading) / 2, if reading > 0 then least(available, total) else 0L)

  /** What counts as available to pages. Where the model `goesOn` reading its files, the
    * caller states how much of the page cache must stay (`chosen`, `PinnedExperts.leaves`),
    * so all of the page cache counts. In a container the plain figure counts none of the pages
    * read more than once, and model files are read more than once. A store that used the plain
    * figure would never get a page there.
    */
  def available(goesOn: Boolean, plain: => Option[Long] = HostMemory.available, besidesCache: => Option[Long] = HostMemory.besidesCache): Option[Long] =
    if goesOn then besidesCache else plain
  private def spare(available: Long, total: Long): Long = Math.max(0L, available - total / ReserveShare)
  private def least(available: Long, total: Long): Long = spare(available, total) / 8

  /** What a store of pages of `page` bytes may take: `budget` where that is given, and what
    * the host keeps, or the reason why there is no store. A device that is part of the host
    * shares its memory, so a parked page would take what a slot's cache takes, and the
    * engine's own choice would gain nothing. The engine takes no memory from a host that
    * does not say how much memory it has. Less than a page is no store.
    */
  def room(driver: Driver, page: Long, budget: Option[Long], reading: Long = 0L): Either[String, Room] =
    (available(goesOn = reading > 0), HostMemory.total) match
      case _ if page <= 0                         => Left("a model without keys and values")
      case _ if driver.integrated && budget.isEmpty => Left("a device that shares the host's memory")
      case (Some(available), Some(total)) =>
        val bytes = budget.getOrElse(chosen(available, total, reading))
        if bytes < page then Left(f"a host with ${available / 1048576.0}%.0f MiB of memory available")
        else Right(Room(bytes, total / ReserveShare, budget.getOrElse(least(available, total)), reads = reading > 0))
      case _ => Left("a host that does not say how much memory it has")

  /** @param least what a store may hold even though the model's files then lose pages that
    *              are read from the disk again
    * @param reads whether the model continues reading its files. A model with experts in
    *              pinned memory does too (`HostMemory.read`)
    */
  final case class Room(budget: Long, reserve: Long, least: Long, reads: Boolean):
    def available: Option[Long] = PinnedPages.available(goesOn = reads || HostMemory.read.isDefined)
    /** Whether a store that holds `held` bytes may take `page` more. `leaves` says whether the
      * model's files keep their pages in the cache then.
      */
    def admits(held: Long, page: Long, available: Option[Long], leaves: => Boolean): Boolean =
      available.exists(_ - page >= reserve) && (held + page <= least || leaves)
