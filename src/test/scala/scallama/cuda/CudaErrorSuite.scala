package scallama.cuda

/** Which failures of a driver call count as "not there" and which are a cause to see. */
class CudaErrorSuite extends munit.FunSuite:
  private val lost = CudaError.driver("cuMemGetInfo", "CUDA_ERROR_CONTEXT_IS_DESTROYED", 709)
  private val short = CudaError.driver("cuMemAllocHost", "CUDA_ERROR_OUT_OF_MEMORY", 2)
  private val other = CudaError.driver("cuMemAllocHost", "CUDA_ERROR_INVALID_VALUE", 1)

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
