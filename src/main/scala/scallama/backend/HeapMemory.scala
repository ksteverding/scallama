package scallama.backend

import java.util.concurrent.TimeUnit

/** Serving and dense placement share one collection deadline for the JVM. */
private[scallama] final class HeapMemory(freeBytes: () => Long, collect: () => Unit, clock: () => Long = System.nanoTime):
  private var lastCollection = Option.empty[Long]

  private def collectIfDue(): Boolean = synchronized {
    val due = lastCollection.forall(t => clock() - t >= HeapMemory.Interval)
    if due then
      collect()
      lastCollection = Some(clock())
    due
  }

  /** Serving budgets can claim half the free heap. Recheck a short claim under the lock. */
  def headroom: Long = freeBytes() / 2
  def available(fits: Long => Boolean): Long =
    val room = headroom
    if fits(room) then room
    else synchronized {
      val current = headroom
      if fits(current) || !collectIfDue() then current else headroom
    }

  def fits(check: Long => Boolean): Boolean = check(available(check))

  def afterCollection: Long = synchronized {
    collectIfDue()
    headroom
  }

  def snapshot(limit: Long): HeapMemory.Heap = HeapMemory.Heap(limit, freeBytes(), collectIfDue)

private[scallama] object HeapMemory:
  private val Interval = TimeUnit.SECONDS.toNanos(1)
  private val jvm = Runtime.getRuntime
  val live = HeapMemory(() => jvm.maxMemory() - (jvm.totalMemory() - jvm.freeMemory()), () => jvm.gc())
  def snapshot: Heap = live.snapshot(jvm.maxMemory())

  /** All candidates in a placement search share one reading and at most one collection. */
  final class Heap(val limit: Long, freeBytes: => Long, collect: () => Boolean):
    private var free = freeBytes
    private lazy val afterCollection = if collect() then freeBytes else free

    def freeFor(fits: Long => Boolean): Long =
      if !fits(free) then free = afterCollection
      free
