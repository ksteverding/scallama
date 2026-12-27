package scallama.cuda

import scala.collection.mutable.ArrayBuffer

class LibraryRecoverySuite extends munit.FunSuite with DeviceBlocksFixture:
  test("only a refused product takes the other kernel, once and after synchronization") {
    val calls = ArrayBuffer.empty[String]
    val driver = new Blocks:
      override def synchronize(): Unit = calls += "sync"
    for name <- Seq("cublasGemmEx", "cublasGemmBatchedEx"); status <- Seq(0, 3, 13, 15) do
      calls.clear()
      Cublas.product(name, driver)({ calls += name; status }) { code =>
        assertEquals(code, status)
        calls += "kernel"
      }
      assertEquals(calls.toSeq, if status == 0 then Seq(name) else Seq(name, "sync", "kernel"))
  }

  test("an invalid argument, internal error or unknown status remains a cuBLAS failure") {
    val driver = new Blocks:
      override def synchronize(): Unit = fail("unexpected sync")
    for status <- Seq(1, 7, 8, 11, 14, 16, 999) do
      val error = intercept[CudaError](Cublas.product("gemm", driver)(status)(_ => fail("unexpected retry")))
      assertEquals(error.getMessage, s"gemm failed with cuBLAS status $status")
      assert(!error.outOfMemory)
  }

  test("a previous asynchronous fault or a failed fallback reaches the caller") {
    val fault = CudaError("lost context", terminal = true)
    val lost = new Blocks:
      override def synchronize(): Unit = throw fault
    val error = intercept[CudaError](Cublas.product("gemm", lost)(13)(_ => fail("unexpected retry")))
    assert(error eq fault)
    val calls = ArrayBuffer.empty[Int]
    val failed = intercept[CudaError](Cublas.product("gemm", Blocks())(3) { code =>
      calls += code
      throw fault
    })
    assert(failed eq fault)
    assertEquals(calls.toSeq, Seq(3))
    assert(intercept[CudaError](Cublas.product("gemm", Blocks())(throw fault)(_ => fail("unexpected retry"))) eq fault)
  }
