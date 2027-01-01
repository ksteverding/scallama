package scallama.cuda

import java.lang.foreign.Arena
import scala.util.Using

/** Which failures of a driver call count as "not there" and which are a cause to see. */
class CudaErrorSuite extends munit.FunSuite:
  private val lost = CudaError.driver("cuMemGetInfo", "CUDA_ERROR_CONTEXT_IS_DESTROYED", 709)
  private val short = CudaError.driver("cuMemAllocHost", "CUDA_ERROR_OUT_OF_MEMORY", 2)
  private val other = CudaError.driver("cuMemAllocHost", "CUDA_ERROR_INVALID_VALUE", 1)

  test("a driver that sees no card names the processor and keeps the driver diagnostic") {
    val error = CudaError.driver("cuInit", "CUDA_ERROR_NO_DEVICE", 100)
    assert(error.getMessage.contains("cuInit failed: CUDA_ERROR_NO_DEVICE (100)"), error.getMessage)
    assert(error.getMessage.contains("--backend cpu"), error.getMessage)
    assert(!error.outOfMemory && !error.terminal)
    assert(!CudaError.driver("cuInit", "CUDA_ERROR_UNKNOWN", 999).getMessage.contains("--backend cpu"))
  }

  test("a missing driver gives the same processor option, a different missing library does not") {
    Using.resource(Arena.ofConfined()) { arena =>
      def missing(name: String) = intercept[CudaError](Libraries.load(arena, name)).getMessage
      val driver = missing("libcuda.so.not-installed")
      assert(driver.contains("libcuda.so.not-installed") && driver.contains("--backend cpu"), driver)
      assert(!missing("libnvidia-ml.so.not-installed").contains("--backend cpu"))
    }
  }

  test("an optional capability is none where the driver refuses it, and a lost card still ends the operation") {
    assertEquals(CudaError.optional(7), Some(7))
    assertEquals(CudaError.optional[Int](throw other), None)
    assertEquals(intercept[CudaError](CudaError.optional[Int](throw lost)), lost)
  }

  test("an allocation is none only where there is no memory for it") {
    assertEquals(CudaError.unlessShort(7), Some(7))
    assertEquals(CudaError.unlessShort[Int](throw short), None)
    assertEquals(intercept[CudaError](CudaError.unlessShort[Int](throw other)), other)
    assertEquals(intercept[CudaError](CudaError.unlessShort[Int](throw lost)), lost)
  }

  test("a failed cleanup under a diagnostic cause prevents recovery") {
    val diagnostic = CudaError("free memory unavailable")
    val error = CudaError("allocation", outOfMemory = true)
    error.initCause(diagnostic)
    assert(scallama.DenseLoading.shortage(error))
    assert(scallama.backend.MemoryFault.allocationFailed(error))
    diagnostic.addSuppressed(IllegalStateException("release"))
    assert(!scallama.DenseLoading.shortage(error))
    assert(!scallama.backend.MemoryFault.allocationFailed(error))
  }

  test("a backend failure takes precedence over its cause and a JVM error stays separate") {
    val fault = CudaError("invalid argument")
    fault.initCause(short)
    assert(!scallama.DenseLoading.shortage(fault))
    assert(!scallama.backend.MemoryFault.allocationFailed(OutOfMemoryError("heap")))
    assert(!scallama.DenseLoading.shortage(IllegalStateException("worker", OutOfMemoryError("heap"))))
  }

  test("a lost cache cannot be retried as an allocation even if the replacement ran out of memory") {
    val lostCache = scallama.backend.KvLost("cache lost", short)
    assert(!scallama.backend.MemoryFault.allocationFailed(lostCache))
  }

  test("an optional allocation keeps a failed rollback or a lost context visible") {
    val rollback = CudaError("allocation", outOfMemory = true)
    rollback.addSuppressed(IllegalStateException("release"))
    val nested = CudaError("allocation", outOfMemory = true)
    nested.initCause(lost)
    for error <- Seq(rollback, nested) do
      assert(intercept[CudaError](CudaError.unlessShort[Int](throw error)) eq error)
  }

  test("a module cannot fall back after a terminal allocation failure") {
    val failure = CudaError("allocation", outOfMemory = true)
    failure.addSuppressed(lost)
    val wrapper = IllegalStateException("module", failure)
    for split <- Seq(true, false) do
      assert(intercept[IllegalStateException](KernelCode.fallback[Int](split)(throw wrapper)) eq wrapper)
    assertEquals(KernelCode.fallback[Int](split = false)(throw short), None)
  }
