package scallama.cuda

import java.lang.foreign.MemorySegment
import java.util.concurrent.atomic.{AtomicBoolean, AtomicLong, AtomicReference}
import java.util.concurrent.locks.LockSupport
import scallama.backend.StateParking.ReservedPages
import scala.annotation.tailrec

/** Pinned host memory, reserved in advance by a thread of its own. Pinning one page on the
  * host takes 0.7 to 1.4 ms, and a conversation has hundreds of pages, so the request that
  * gets its slot would wait for all of them. The driver does nothing else while it pins, so
  * the thread rests after each block for as long as it was told to, and the passes go on in
  * between.
  *
  * @param take a block of pages, or none where the host has not the memory to spare now
  */
private final class PinnedPrefetch(take: () => Seq[MemorySegment], release: MemorySegment => Unit) extends AutoCloseable:
  import PinnedPrefetch.Pages
  // Both change in one step: a request that came in between would be lost until the next pass.
  private val pages   = AtomicReference(Pages(Vector.empty, wanted = 0))
  // How long the thread rests after a block, in thousandths of the time that block took.
  private val rest    = AtomicLong()
  private val stopped = AtomicBoolean(false)

  @tailrec private def work(): Unit = if !stopped.get() then
    val before = pages.get()
    if before.wanted <= 0 then LockSupport.park(this)
    else
      val start = System.nanoTime()
      take() match
        // The next pass asks again, unless one has asked in the meantime.
        case Seq() => pages.compareAndSet(before, before.copy(wanted = 0)): Unit
        case block =>
          val end = System.nanoTime()
          pages.updateAndGet(now => Pages(now.taken :+ ReservedPages(block, end - start), now.wanted - block.length)): Unit
          pause(end + rest.get() * (end - start) / 1000)
    work()

  /** Every pass asks for pages again, which ends the wait for work but not the rest. */
  @tailrec private def pause(until: Long): Unit =
    val left = until - System.nanoTime()
    if left > 0 && !stopped.get() then
      LockSupport.parkNanos(this, left)
      pause(until)

  private val thread = Thread.ofPlatform().daemon().name("pinned-ahead").start(() => work())

  /** Returns what was taken since the last call, and in what time. From now on the caller
    * wants `pages` pages, including these ones. The driver may be held for `share` of the
    * time.
    */
  def apply(pages: Int, share: Double): ReservedPages[MemorySegment] =
    rest.set((1000 * (1 / share - 1)).toLong)
    val here = this.pages.getAndUpdate(now => Pages(Vector.empty, pages - now.all.pages.length)).all
    if pages > here.pages.length then LockSupport.unpark(thread)
    here

  def close(): Unit =
    stopped.set(true)
    LockSupport.unpark(thread)
    thread.join()
    pages.getAndSet(Pages(Vector.empty, wanted = 0)).all.pages.foreach(release)

private object PinnedPrefetch:
  /** The blocks that nobody has collected yet, and how many pages are wanted beyond them. */
  private final case class Pages(taken: Vector[ReservedPages[MemorySegment]], wanted: Int):
    def all: ReservedPages[MemorySegment] = ReservedPages(taken.flatMap(_.pages), taken.map(_.nanos).sum)
