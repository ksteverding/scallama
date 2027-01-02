package scallama.cuda

import scallama.{CardSuite, Fixtures}
import scallama.backend.KvCacheType
import scallama.model.{DenseRequest, ModelConfig, SlidingWindowFixture}
import scala.util.Using

class PagedDescriptorsSuite extends CardSuite:
  test("a split with shared pages is admitted with room for a descriptor of every row of a pass, not only of every slot") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val (batch, context, slots) = (64, 128, 2)
    SlidingWindowFixture.modelFile(31, everywhere = true, family = "llama") { file =>
      val request = DenseRequest(file, ModelConfig.fromGguf(file), batch, context, slots, sharing = true,
        overrides = DenseRequest.Overrides(forced = Some(1)))
      Using.resource(Driver()) { driver =>
        val arena = DeviceMemory(driver)
        try
          val kernels = Kernels(driver, exact = false, kept = FileStore.byDefault, arena = arena, workspace = Some(DenseWorkspace(arena, blas = false)))
          try
            val size = DenseSize(request, kernels, arena, false, KvCacheType.Native, KvCacheType.Native, DenseBudget.hostSnapshot)
            size.acquire(size.choose(1L << 30, None).toOption.get, context, shared = false)
            val descriptors = DeviceRows[(Long, Long)](driver, kernels.operand(DenseWorkspace.Operand.PagedRows), 2)
            arena.ready(true)
            // A block that has to grow here would throw.
            descriptors(Vector.tabulate(batch)(i => (0L, i.toLong)))((table, position) => Iterator(table, position)): Unit
            arena.checkReady()
          finally kernels.unload()
        finally arena.release()
      }
    }
  }
