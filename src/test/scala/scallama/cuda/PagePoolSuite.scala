package scallama.cuda

import java.lang.foreign.Arena
import scala.util.Using
import scallama.Fixtures
import scallama.backend.{KvLayout, KvPages}

class PagePoolSuite extends munit.FunSuite:

  private def arenaOf(b: CudaBackend): DeviceMemory = b.arena

  test("pages are reused from the pool") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(exact = true, attentionBy = Some("rows"))) { b =>
      val layout = KvLayout.dense(256, Seq(32, 0, 48))
      val cache = b.pagedKvCache(layout)
      val paging = cache.paging.get
      val table = paging.table
      table.prepare(0, 3 * KvPages.BlockSize)
      val first = table.pages.map(_.base.address)
      val pageBytes = table.pages.head.bytes
      assertEquals(first.size, 3)
      table.truncate(0)
      assertEquals(paging.pool.pooledBytes, b.pageAllocation(pageBytes).bytes(3))
      table.prepare(0, 3 * KvPages.BlockSize)
      val second = table.pages.map(_.base.address)
      assertEquals(second.toSet, first.toSet)
      assertEquals(paging.pool.pooledBytes, 0L)
    }
  }

  test("drain releases pooled pages and allocation shortage drains the pool") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CudaBackend(exact = true, attentionBy = Some("rows")), Arena.ofConfined()) { (b, arena) =>
      val layout = KvLayout.dense(256, Seq(32, 0, 48))
      val cache = b.pagedKvCache(layout)
      val paging = cache.paging.get
      val table = paging.table
      val allocations = PageAllocations(arena)

      table.prepare(0, 3 * KvPages.BlockSize)
      val pages = table.pages.map(_.base)
      val pageBytes = table.pages.head.bytes
      table.truncate(0)
      assertEquals(paging.pool.pooledBytes, b.pageAllocation(pageBytes).bytes(3))
      assert(pages.forall(allocations.live), "pooled pages must remain allocated until drained")

      assertEquals(paging.pool.drain(), true)
      assertEquals(paging.pool.pooledBytes, 0L)
      assert(pages.forall(p => !allocations.live(p)), "drained pages must be released to the driver")

      table.prepare(0, 3 * KvPages.BlockSize)
      val pagesAgain = table.pages.map(_.base)
      table.truncate(0)
      assertEquals(paging.pool.pooledBytes, b.pageAllocation(pageBytes).bytes(3))
      val deviceArena = arenaOf(b)
      val impossible = deviceArena.free + paging.pool.pooledBytes + (1L << 40)
      val error = intercept[CudaError](deviceArena.alloc(impossible))
      assert(error.outOfMemory || error.getMessage.toLowerCase.contains("memory"), error.getMessage)
      assertEquals(paging.pool.pooledBytes, 0L)
      assert(pagesAgain.forall(p => !allocations.live(p)), "a failed allocation must leave pooled pages drained")
    }
  }

  test("shortage drains pages released into the pool by a lender") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CudaBackend(exact = true, attentionBy = Some("rows")), Arena.ofConfined()) { (b, arena) =>
      val layout = KvLayout.dense(256, Seq(32, 0, 48))
      val cache = b.pagedKvCache(layout)
      val paging = cache.paging.get
      val table = paging.table
      val allocations = PageAllocations(arena)
      table.prepare(0, 3 * KvPages.BlockSize)
      val pages = table.pages.map(_.base)
      val calls = java.util.concurrent.atomic.AtomicInteger(0)
      val deviceArena = arenaOf(b)
      deviceArena.onShortage { () =>
        val n = calls.incrementAndGet()
        if n == 1 then table.truncate(0)
        n == 1
      }
      assertEquals(paging.pool.pooledBytes, 0L)
      val impossible = deviceArena.free + (1L << 40)
      intercept[CudaError](deviceArena.alloc(impossible))
      assertEquals(calls.get(), 1)
      assertEquals(paging.pool.pooledBytes, 0L)
      assert(pages.forall(p => !allocations.live(p)), "pages released to the pool by a lender must be drained on shortage")
    }
  }

  test("shortage drains before and after a lender even when it reports no memory reclaimed") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CudaBackend(exact = true, attentionBy = Some("rows")), Arena.ofConfined()) { (b, arena) =>
      val paging = b.pagedKvCache(KvLayout.dense(256, Seq(32, 0, 48))).paging.get
      val deviceArena = arenaOf(b)
      val allocations = PageAllocations(arena)
      paging.table.prepare(0, 2 * KvPages.BlockSize)
      val pages = paging.table.pages.map(_.base)
      // A different page size makes an independently drainable slab.
      val spare = paging.pool.acquire(2L << 20)
      paging.pool.give(spare)
      assert(paging.pool.pooledBytes > 0)
      deviceArena.onShortage { () =>
        assertEquals(paging.pool.pooledBytes, 0L, "drain before asking the lender")
        assert(!allocations.live(spare))
        paging.table.truncate(0)
        false // Returning a page to the pool has not yet freed driver memory.
      }
      intercept[CudaError](deviceArena.alloc(deviceArena.free + (1L << 40)))
      assertEquals(paging.pool.pooledBytes, 0L)
      assert(pages.forall(p => !allocations.live(p)), "the second drain must not depend on the lender's answer")
    }
  }

  test("the arena's release-everything clears the pool and later pool operations hand out nothing") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CudaBackend(exact = true, attentionBy = Some("rows")), Arena.ofConfined()) { (b, arena) =>
      val paging = b.pagedKvCache(KvLayout.dense(256, Seq(32, 0, 48))).paging.get
      val pool = paging.pool
      val deviceArena = arenaOf(b)
      val allocations = PageAllocations(arena)
      paging.table.prepare(0, 2 * KvPages.BlockSize)
      val pages = paging.table.pages.map(_.base)
      val pageBytes = paging.table.pages.head.bytes
      paging.table.truncate(0)
      assert(pool.pooledBytes > 0, "pages must be pooled before the arena releases everything")
      assert(pages.forall(allocations.live))

      deviceArena.release()
      assertEquals(pool.pooledBytes, 0L, "pooled blocks were freed by the arena, not by the pool")
      assert(pages.forall(p => !allocations.live(p)), "the arena must have released the pooled pages")
      assertEquals(pool.take(pageBytes), None)
      pool.give(pages.head)
      intercept[IllegalArgumentException](pool.acquire(pageBytes))
      assertEquals(pool.drain(), false)
      deviceArena.release(pages.head) // a late release after shutdown frees nothing again
      assertEquals(pool.pooledBytes, 0L)
      intercept[IllegalArgumentException](deviceArena.alloc(pageBytes)) // nothing would free it
    }
  }

  for reused <- Seq(false, true); returned <- Seq(false, true) do
    test(s"failed state restores previously idle slabs and releases new slabs: reused=$reused returned=$returned") {
      assume(Fixtures.hasCuda, "needs CUDA")
      Using.resources(CudaBackend(exact = true, attentionBy = Some("rows")), Arena.ofConfined()) { (b, arena) =>
        val layout = KvLayout.dense(256, Seq(32, 0, 48))
        val deviceArena = arenaOf(b)
        val pool = deviceArena.pagePool
        val allocations = PageAllocations(arena)
        val previous = Option.when(reused) {
          val paging = b.pagedKvCache(layout).paging.get
          paging.table.prepare(0, KvPages.BlockSize)
          val page = paging.table.pages.head.base
          paging.table.truncate(0)
          page
        }
        var made = Option.empty[CudaKvPages.Page]
        val failure = IllegalStateException("state construction failed")
        val caught = intercept[IllegalStateException] {
          deviceArena.allocatingState {
            val paging = b.pagedKvCache(layout).paging.get
            paging.table.prepare(0, KvPages.BlockSize)
            made = Some(paging.table.pages.head)
            previous.foreach(page => assertEquals(made.get.base, page))
            if returned then paging.table.truncate(0)
            throw failure
          }
        }
        assert(caught eq failure)
        val page = made.getOrElse(fail("state failed before making its page"))
        assertEquals(allocations.live(page.base), reused)
        assertEquals(pool.pooledBytes, if reused then b.pageAllocation(page.bytes).bytes(1) else 0L)
        assertEquals(pool.take(page.bytes), previous)
      }
    }

  test("a slab whose driver free succeeded after a failed synchronize is never handed out again") {
    // No card: the real arena and pool over the fake driver of the property suite, whose
    // next synchronize fails once. The arena frees the block all the same, then throws.
    val blocks = scallama.cuda.properties.PagePoolTarget.Blocks(1L << 30)
    val failNext = java.util.concurrent.atomic.AtomicBoolean(false)
    val driver = new DeviceBlocks {
      def memory = blocks.memory
      def alloc(bytes: Long): DevPtr = blocks.alloc(bytes)
      def free(ptr: DevPtr): Unit = blocks.free(ptr)
      def upload(dst: DevPtr, src: Array[Long] | Array[Int] | Array[Double]): Unit = blocks.upload(dst, src)
      def synchronize(): Unit = if failNext.getAndSet(false) then throw CudaError("injected synchronize failure")
    }
    val pool = DeviceMemory(driver).pagePool
    val size = 1L << 20
    pool.give(pool.acquire(size))
    assert(pool.pooledBytes > 0, "the emptied slab is pooled")
    failNext.set(true)
    scala.util.Try(pool.drain()): Unit
    assert(blocks.live.isEmpty, "the driver freed the slab")
    pool.take(size).foreach(page => fail(s"page ${page.address} handed out from a slab the driver has freed"))
    assertEquals(pool.pooledBytes, 0L)
  }

  test("a failed state that shared its page into an older cache leaves that cache's pages allocated and unleased") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CudaBackend(exact = true, attentionBy = Some("rows")), Arena.ofConfined()) { (b, arena) =>
      val layout = KvLayout.dense(256, Seq(32, 0, 48))
      val pool = arenaOf(b).pagePool
      val allocations = PageAllocations(arena)
      val older = b.pagedKvCache(layout)
      val failure = IllegalStateException("state construction failed")
      val caught = intercept[IllegalStateException] {
        b.allocatingState {
          val source = b.pagedKvCache(layout)
          b.prepareKvAppend(source, 0, KvPages.BlockSize)
          b.shareKvPrefix(source, older, KvPages.BlockSize)
          throw failure
        }
      }
      assert(caught eq failure)
      val mapped = older.paging.get.table.pages
      assert(mapped.forall(page => allocations.live(page.base)), "the older cache maps a page whose slab the rollback freed")
      mapped.headOption.foreach { page =>
        val taken = pool.take(page.bytes)
        assert(!taken.exists(t => mapped.exists(_.base == t)), s"page ${taken.map(_.address)} is leased again while the older cache maps it")
      }
    }
  }
