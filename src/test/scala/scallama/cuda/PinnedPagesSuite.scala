package scallama.cuda

import scallama.CardSuite
import scallama.backend.HostMemory

/** How much host memory parked conversations take beside a model that goes on reading its files. */
class PinnedPagesSuite extends CardSuite:
  import PinnedPages.{Room, chosen}
  private val gib = 1L << 30

  test("the budget is half of what the host can spare besides the weights read from the file, and an eighth where those take nearly all") {
    // A host of 96 GiB and one of 32, of which a server leaves 84 and 26 available. An eighth of each stays free.
    assertEquals(chosen(84 * gib, 96 * gib), 36 * gib)
    assertEquals(chosen(84 * gib, 96 * gib, reading = 24 * gib), 24 * gib)
    assertEquals(chosen(28 * gib, 32 * gib, reading = 24 * gib), 3 * gib)
    assertEquals(chosen(3 * gib, 32 * gib, reading = 24 * gib), 0L)
  }

  test("beside pinned experts a store takes pages while the model's files keep their place, and its least share in any case") {
    val room = Room(budget = 20 * gib, reserve = 8 * gib, least = 4 * gib, reads = true)
    def admits(held: Long, available: Long, leaves: Boolean) = room.admits(held, gib, Some(available), leaves)
    assert(admits(held = 12 * gib, available = 20 * gib, leaves = true))
    assert(!admits(held = 4 * gib, available = 20 * gib, leaves = false))
    assert(admits(held = 3 * gib, available = 20 * gib, leaves = false))
    // The reserve stays whatever the store has.
    assert(admits(held = 0L, available = 9 * gib, leaves = true) && !admits(held = 0L, available = 9 * gib - 1, leaves = true))
    assert(!room.admits(0L, gib, None, leaves = true))
  }

  test("beside a model that goes on reading its files all of the page cache counts, of which a container's plain figure has nothing") {
    // Such a host of 60 GiB: the files were read more than once, and half of them are locked for the experts.
    def available(goesOn: Boolean) = PinnedPages.available(goesOn, plain = Some(0L), besidesCache = Some(37 * gib))
    val room = Room(budget = 12 * gib, reserve = 8 * gib, least = 5 * gib, reads = true)
    assertEquals((available(goesOn = true), available(goesOn = false)), (Some(37 * gib), Some(0L)))
    assert(room.admits(held = 0L, gib, available(room.reads), leaves = true))
  }

  test("a store that was told its size goes by that and the reserve alone") {
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    scala.util.Using.resource(Driver()) { driver =>
      val told = PinnedPages.room(driver, page = 1L << 20, budget = Some(2 * gib), reading = 24 * gib).fold(fail(_), identity)
      assertEquals((told.budget, told.least), (2 * gib, 2 * gib))
      assertEquals(told.reserve, HostMemory.total.get / PinnedPages.ReserveShare)
    }
  }

  test("pages of one block are apart from each other, and its memory goes back to the host with the last of them") {
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    scala.util.Using.resource(Driver()) { device =>
      final class Pages extends PinnedPages:
        protected val driver = device
        protected val room   = Room(budget = gib, reserve = 0L, least = 3 << 20, reads = false)
        val pageBytes        = 1L << 20
        def several(n: Int)  = block(n)
      val pages = Pages()
      val three = pages.several(3)
      assertEquals(three.map(_.byteSize()), Seq.fill(3)(pages.pageBytes))
      assertEquals(three.map(_.address() - three.head.address()), Seq(0L, 1L, 2L).map(_ * pages.pageBytes))
      three.zipWithIndex.foreach((page, i) => page.fill((i + 1).toByte))
      assertEquals(three.map(_.get(java.lang.foreign.ValueLayout.JAVA_BYTE, pages.pageBytes - 1).toInt), Seq(1, 2, 3))
      three.foreach(pages.free)
      // What is given back twice is not the host's any more.
      pages.free(three.head)
      assertEquals(pages.several(3).length, 3)
    }
  }
