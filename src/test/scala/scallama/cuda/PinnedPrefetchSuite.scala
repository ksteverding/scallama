package scallama.cuda

import scallama.assertWaited
import java.lang.foreign.{Arena, MemorySegment}
import java.util.concurrent.{Semaphore, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger
import scala.util.Using

/** Host memory for parked conversations that is taken before it is asked for. */
class PinnedPrefetchSuite extends munit.FunSuite:
  /** A host with `room` pages, which says when one was asked for. */
  private final class Pages(room: Int):
    val asked     = Semaphore(0)
    val (held, taken) = (AtomicInteger(), AtomicInteger())
    def take(): Seq[MemorySegment] =
      val page = Option.when(held.get() < room) { held.incrementAndGet(); taken.incrementAndGet(); Arena.ofAuto().allocate(8) }
      asked.release()
      page.toSeq
    def release(page: MemorySegment): Unit = held.decrementAndGet(): Unit
    def wait(times: Int): Unit = assertWaited(asked.tryAcquire(times, 10, TimeUnit.SECONDS), "the thread asked for no memory")

  /** What `ahead` has by and by, `pages` in all. */
  private def collected(ahead: PinnedPrefetch, pages: Int, share: Double = 0.5): Int =
    Iterator.iterate(0)(got => got + ahead(pages - got, share).pages.length).dropWhile { got => if got < pages then Thread.onSpinWait(); got < pages }.next()

  test("as many pages are taken as are wanted, and what is left goes back at the end") {
    val host = Pages(room = 100)
    Using.resource(PinnedPrefetch(() => host.take(), host.release)) { ahead =>
      assertEquals(ahead(3, share = 0.5).pages.length, 0)
      host.wait(3)
      assertEquals(collected(ahead, 3), 3)
      assertEquals(host.taken.get(), 3)
      ahead(2, share = 0.5): Unit
      host.wait(2)
    }
    // The three belong to whoever asked for them.
    assertEquals(host.held.get(), 3)
  }

  test("closed twice, it gives its pages back once") {
    val host  = Pages(room = 100)
    val ahead = PinnedPrefetch(() => host.take(), host.release)
    ahead(2, share = 0.5): Unit
    host.wait(2)
    ahead.close()
    ahead.close()
    assertEquals(host.held.get(), 0)
  }

  test("a host without memory is asked again when pages are wanted again") {
    val host = Pages(room = 1)
    Using.resource(PinnedPrefetch(() => host.take(), host.release)) { ahead =>
      ahead(2, share = 0.5): Unit
      host.wait(2)
      assertEquals(collected(ahead, 1), 1)
      host.held.set(0)
      ahead(1, share = 0.5): Unit
      host.wait(1)
      assertEquals(collected(ahead, 1), 1)
    }
  }

  test("pages that are wanted while the host is asked and has none are not forgotten") {
    val (host, answer) = (Pages(room = 0), Semaphore(0))
    def slowly() =
      val none = host.take()
      answer.acquire()
      none
    Using.resource(PinnedPrefetch(() => slowly(), host.release)) { ahead =>
      ahead(1, share = 0.5): Unit
      host.wait(1)
      ahead(1, share = 0.5): Unit
      answer.release(2)
      host.wait(1)
    }
  }

  test("the driver is held for no more than its share of the time, however often pages are asked for") {
    val host = Pages(room = 100)
    val took = java.time.Duration.ofMillis(5)
    def slowly() =
      Thread.sleep(took)
      host.take()
    Using.resource(PinnedPrefetch(() => slowly(), host.release)) { ahead =>
      val start = System.nanoTime()
      assertEquals(collected(ahead, 4, share = 0.1), 4)
      // Four pages, and after each of the first three a rest of nine times what it took.
      assert(System.nanoTime() - start >= took.multipliedBy(4 + 3 * 9).toNanos)
    }
  }
