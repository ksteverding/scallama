package scallama.backend

import scallama.{CardSuite, Fixtures}
import scallama.cuda.CudaBackend
import scala.collection.mutable
import scala.util.Using

class KvPagesSuite extends CardSuite:
  private val block = KvPages.BlockSize

  // MUnit intercept only catches non-fatal exceptions.
  private def outOfMemory(f: => Unit): OutOfMemoryError =
    try
      f
      fail("expected the injected allocation failure")
    catch case e: OutOfMemoryError => e

  private class Pool:
    val live = mutable.Set.empty[Array[Int]]
    var allocations = 0
    var copies = 0
    var failAt = Option.empty[Int]
    var failCopy = false
    def allocate(): Array[Int] =
      if failAt.contains(allocations) then throw OutOfMemoryError("allocate")
      val data = Array.fill(block)(allocations)
      allocations += 1
      live += data
      data
    def release(page: Array[Int]): Unit = assert(live.remove(page), "released an unowned page")
    def copy(from: Array[Int], to: Array[Int]): Unit =
      copies += 1
      Array.copy(from, 0, to, 0, block)
      if failCopy then throw IllegalStateException("copy")
    def table(capacity: Int = 256): KvPages[Array[Int]] = KvPages(capacity, allocate, release, copy)

  test("preflight, repeated and chunked appends reuse the same private page mappings") {
    val pool = Pool()
    val t = pool.table(130)
    assertEquals(block, 64)
    assert(t.pages.isEmpty)
    t.prepare(0, 0)
    t.prepare(0, 130)
    val snapshot = t.pages
    for (from, until) <- Seq(0 -> 130, 0 -> 64, 64 -> 128, 128 -> 130, 130 -> 130) do
      t.prepare(from, until)
      assert(t.pages eq snapshot)
    assertEquals(pool.allocations, 3)
    assertEquals(pool.copies, 0)
    t.truncate(129)
    assert(t.pages eq snapshot)
    t.truncate(128)
    assertEquals(pool.live.toSet, Set(t(0), t(1)))
    assertEquals(snapshot.size, 3)
    t.truncate(0)
    t.truncate(0)
    assert(pool.live.isEmpty)
  }

  test("a partial shared page stays alive until both appends commit or roll back"):
    val pool = Pool()
    val a = pool.table()
    val b = pool.table()
    a.prepare(0, 2 * block)
    b.shareFrom(a, 2 * block)
    val end = 2 * block - 1
    val original = a(1)
    List(a, b).foreach(_.truncate(end))
    def rewrite(fail: Boolean): Unit =
      a.preservingTail(end) {
        b.preservingTail(end) {
          a.prepare(end, end + 2)
          b.prepare(end, end + 1)
          if fail then throw OutOfMemoryError("after both copies")
        }
      }
    assertEquals(outOfMemory(rewrite(true)).getMessage, "after both copies")
    assert(a(1) eq original)
    assert(b(1) eq original)
    assertEquals(pool.live.size, 2)
    rewrite(false)
    assert(a(1) ne b(1))
    assert(!pool.live.contains(original))
    assertEquals(pool.live.size, 4)
    List(a, b).foreach(_.truncate(0))
    assert(pool.live.isEmpty)

  test("an aligned prefix can fan out and replace an overlapping target without losing its owner") {
    val a = Pool()
    val b = Pool()
    val source = a.table()
    val target = b.table()
    val other = b.table()
    source.prepare(0, 150)
    val first = source(0)
    val second = source(1)
    second(11) = 75
    target.prepare(0, 1)
    target.shareFrom(source, 128)
    assert(b.live.isEmpty)
    other.shareFrom(target, 128)
    target.shareFrom(other, 128)
    assertEquals(KvPages.unique(Seq(source, target, other, target)).size, 3)
    other.shareFrom(other, 64)
    target.truncate(75)
    assert(target(1) eq second)
    target.prepare(75, 140)
    assert(target(0) eq first)
    assert(target(1) ne second)
    assertEquals(target(1).toSeq, second.toSeq)
    target(1)(11) = -123
    assertEquals(source(1)(11), 75)
    assertEquals(b.copies, 1)
    assertEquals(KvPages.unique(Seq(source, target, other)).size, 5)
    source.truncate(0)
    assertEquals(a.live.toSet, Set(first))
    target.shareFrom(other, 0)
    assert(b.live.isEmpty)
    assertEquals(a.live.toSet, Set(first))
    other.truncate(0)
    assert(a.live.isEmpty)
  }

  test("failed allocation and failed copy leave the prior mapping and sibling contents available for retry") {
    val pool = Pool()
    val source = pool.table()
    val fork = pool.table()
    source.prepare(0, 128)
    source(1)(0) = 317
    fork.shareFrom(source, 128)
    fork.truncate(70)
    val before = fork.pages
    val owned = pool.live.toSet
    // Allocate and copy the shared tail, grow by one page, then fail on the second new page.
    pool.failAt = Some(pool.allocations + 2)
    assertEquals(outOfMemory(fork.prepare(70, 230)).getMessage, "allocate")
    assert(fork.pages eq before)
    assertEquals(pool.live.toSet, owned)
    intercept[IllegalArgumentException](fork.prepare(71, 72))
    pool.failAt = None
    pool.failCopy = true
    intercept[IllegalStateException](fork.prepare(70, 230))
    assert(fork.pages eq before)
    assertEquals(pool.live.toSet, owned)
    assertEquals(source(1)(0), 317)
    pool.failCopy = false
    fork.prepare(70, 230)
    assertEquals(fork(1)(0), 317)
    fork(1)(0) = -1
    assertEquals(source(1)(0), 317)
    fork.truncate(0)
    assertEquals(pool.live.toSet, owned)
    source.truncate(0)
    assert(pool.live.isEmpty)
  }

  test("a reclaim callback can drop the donor while an overlapping tail is being copied") {
    val pool = Pool()
    val source = pool.table()
    source.prepare(0, 64)
    source(0)(1) = 77
    val fork = KvPages(128, () => { source.truncate(0); pool.allocate() }, pool.release, pool.copy)
    fork.shareFrom(source, 64)
    fork.truncate(3)
    fork.prepare(3, 65)
    assertEquals(fork(0)(1), 77)
    assertEquals(pool.live.toSet, fork.pages.toSet)
    fork.truncate(0)
    assert(pool.live.isEmpty)
  }

  test("prefix validation checks prepared tokens, destination capacity and alignment before replacing anything") {
    val pool = Pool()
    val a = pool.table()
    val b = pool.table(128)
    a.prepare(0, 191)
    b.prepare(0, 1)
    val before = b.pages
    for bad <- Seq(-64, 63, 129, 192) do intercept[IllegalArgumentException](b.shareFrom(a, bad))
    intercept[IllegalArgumentException](pool.table(192).shareFrom(a, 192))
    intercept[IllegalArgumentException](a.shareFrom(a, 192)) // The third page is only partly prepared.
    intercept[IllegalArgumentException](b.prepare(1, 129))
    intercept[IllegalArgumentException](b.prepare(2, 2))
    intercept[IllegalArgumentException](b.truncate(2))
    assert(b.pages eq before)
    assertEquals(pool.live.size, 4)
    a.truncate(0)
    b.truncate(0)
  }

  test("physical accounting counts distinct allocations even when their payloads compare equal") {
    def table() = KvPages[String](256, () => "equal", _ => (), (_, _) => ())
    val a = table()
    val b = table()
    a.prepare(0, 128)
    b.shareFrom(a, 128)
    b.prepare(128, 129)
    assertEquals(KvPages.unique(Seq(a, b, b)).size, 3)
    a.truncate(0)
    b.truncate(0)
  }

  test("a cleanup error preserves the allocation failure and other pending releases are attempted") {
    val released = mutable.ArrayBuffer.empty[Int]
    var next = 0
    val table = KvPages[Int](256, () => {
      next += 1
      if next == 4 then throw OutOfMemoryError("grow")
      next
    }, n => {
      released += n
      if n == 2 then throw IllegalStateException("free")
    }, (_, _) => ())
    val e = outOfMemory(table.prepare(0, 256))
    assertEquals(e.getSuppressed.map(_.getMessage).toSeq, Seq("free"))
    assertEquals(released.toSeq, Seq(3, 2, 1))
    assert(table.pages.isEmpty)
  }

  test("a live cache can release its pages after an enclosing allocation scope fails") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend()) { backend =>
      val live = backend.pagedKvCache(KvLayout.dense(2 * block, Seq(32)))
      backend.prepareKvAppend(live, 0, block)
      val prefixBytes = backend.physicalKvBytes(Seq(live))
      val failure = IllegalStateException("injected failure after preparing the second page")
      assert(intercept[IllegalStateException] {
        backend.allocatingState {
          backend.prepareKvAppend(live, block, 2 * block)
          throw failure
        }
      } eq failure)

      backend.truncateKv(live, block)
      assertEquals(backend.physicalKvBytes(Seq(live)), prefixBytes)
      backend.truncateKv(live, 0)
    }
  }
