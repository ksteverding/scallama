package scallama.cuda

import scallama.{CardSuite, Fixtures}
import scallama.backend.{KvCacheType, KvLayout, KvPages}
import java.lang.foreign.Arena
import scala.util.Using

class KvSlabMemorySuite extends CardSuite:
  test("allocating shared Q8 pages stays within the rounded slab budget, including the last slab") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CudaBackend(kvCacheType = KvCacheType.Q8), Arena.ofConfined()) { (gpu, scope) =>
      val widths = Seq.fill(48)(512)
      val bytes = gpu.kvCacheBytes(KvPages.BlockSize, widths)
      val plan = gpu.pageAllocation(bytes)
      val count = (2 * plan.pagesPerSlab + 1).toInt
      val cache = gpu.pagedKvCache(KvLayout.dense(count * KvPages.BlockSize, widths))
      val before = gpu.arena.free
      gpu.prepareKvAppend(cache, 0, count * KvPages.BlockSize)
      val taken = before - gpu.arena.free
      assert(taken <= plan.bytes(count), clues(taken, plan, count))
      val pages = cache.paging.get.table.pages
      assertEquals(pages.size, count)
      assertEquals(pages.map(_.base).distinct.size, count)
      val allocations = PageAllocations(scope)
      val blocks = pages.flatMap(p => allocations.slab(p.base))
      assertEquals(blocks.size, count)
      assertEquals(blocks.distinct.size.toLong, Math.ceilDiv(count.toLong, plan.pagesPerSlab))
      pages.take(plan.pagesPerSlab.toInt).zipWithIndex.foreach { (p, i) =>
        assertEquals(p.base, pages.head.base + bytes * i)
      }
    }
  }
