package scallama

import scala.collection.mutable
import scallama.backend.{Backend, CpuBackend}
import scallama.cuda.CudaError

class DenseLoadingSuite extends munit.FunSuite:
  private def backend(more: Option[Int], closed: () => Unit): Backend =
    new CpuBackend():
      override private[scallama] def moreDenseLayers: Option[Int] = more
      override def close(): Unit = closed()

  test("each failed startup closes its allocations before another layer moves to the processor") {
    val events = mutable.ArrayBuffer.empty[String]
    def open(n: Int): Backend =
      events += s"open $n"
      backend(Some(n + 1), () => events += s"closed $n": Unit)
    DenseLoading(open(3), open, loading = true) { _ =>
      if events.last != "open 6" then throw IllegalArgumentException("draft", CudaError("allocation", outOfMemory = true))
    }
    assertEquals(events.toList, List("open 3", "closed 3", "open 4", "closed 4", "open 6", "closed 6"))
  }

  test("an explicit split, a running service and an unrelated load error preserve the failure") {
    for (loading, more, oom) <- Seq((true, None, true), (false, Some(2), true), (true, Some(2), false)) do
      val error = CudaError("test failure", outOfMemory = oom)
      val closed = java.util.concurrent.atomic.AtomicBoolean()
      val result = intercept[CudaError] {
        DenseLoading(backend(more, () => closed.set(true)), _ => fail("unexpected retry"), loading)(_ => throw error)
      }
      assert(closed.get() && (result eq error))
  }

  test("an OOM before placement opens the backend once, even when resuming a split") {
    for resumed <- Seq(None, Some(DenseLoading.Boundary(2, 32, true))); free <- Seq(None, Some(123000000L)) do
      val opens = mutable.ArrayBuffer.empty[Int]
      val fault = CudaError("opening cuBLAS", outOfMemory = true)
      val thrown = intercept[RuntimeException] {
        DenseLoading.place(64, true, 4, resume = resumed)((n, _) => {
          opens += n
          assertEquals(opens.size, 1, "backend construction was retried")
          DenseLoading.opening(free)(throw fault)
        })((_, _, _) => fail("a failed backend cannot serve"))
      }
      assert(thrown.getCause eq fault)
      Seq(free.fold("free memory unavailable")(_ => "123 MB free"), "Another program", "opening cuBLAS").foreach(s => assert(thrown.getMessage.contains(s), thrown.getMessage))
  }

  test("explicit refusal searches the budget through the last fitting position before upload") {
    val uploads = mutable.ArrayBuffer.empty[Int]
    val error = intercept[IllegalArgumentException] {
      val selected = DenseLoading.explicit(100, 2) { n =>
        if n > 73 then throw DenseLoading.Capacity(IllegalArgumentException("KV"))
        n
      }
      uploads += selected
    }
    assertEquals(uploads.toList, Nil)
    assert(error.getMessage.contains("--context 73"), error.getMessage)
  }

  test("an open failure at a forced boundary cannot sweep the other boundaries") {
    val opens = mutable.ArrayBuffer.empty[(Int, Option[Int])]
    DenseLoading.place(256, true, layers = 0)((n, limit) => {
      opens += n -> limit
      DenseLoading.selected(4, limit.getOrElse(51))
      if opens.size == 1 then throw CudaError("setup", outOfMemory = true)
      backend(None, () => ())
    })((_, _, _) => ())
    assertEquals(opens.toList, List(0 -> None, 4 -> Some(25)))
  }

  test("a layer retry preserves the served ceiling and context reductions stay at the final boundary") {
    val opens = mutable.ArrayBuffer.empty[(Int, Option[Int])]
    DenseLoading.place(131072, true, layers = 80)((n, limit) => {
      opens += n -> limit
      new CpuBackend():
        override private[scallama] def splitting = true
        override private[scallama] def moreDenseLayers = Option.when(n < 80)(n.max(38) + 1)
    }) { (_, _, limit) =>
      val n = opens.last._1.max(38)
      DenseLoading.selected(n, limit.getOrElse(8192))
      if limit.forall(_ > 4096) then throw CudaError("workspace", outOfMemory = true)
    }
    assertEquals(opens.toList, List(0 -> None, 39 -> Some(8192), 41 -> Some(8192), 45 -> Some(8192), 53 -> Some(8192), 69 -> Some(8192), 80 -> Some(8192), 80 -> Some(4096)))
  }

  test("a closing shortage is not retried as a failed allocation") {
    val closed = mutable.ArrayBuffer.empty[Int]
    val fault = CudaError("cleanup", outOfMemory = true)
    val thrown = intercept[CudaError] {
      DenseLoading.place(64, true, layers = 4)((n, _) => backend(Some(n + 1), () => { closed += n; throw fault }))((_, _, _) => ())
    }
    assert(thrown eq fault)
    assertEquals(closed.toList, List(0))
  }

  test("a budget refusal beyond the host limit preserves the skipped viable boundary") {
    val uploads = mutable.ArrayBuffer.empty[Int]
    DenseLoading.place(64, true, layers = 10, automatic = false)((n, _) => {
      DenseLoading.explicit(64, 1)(_ => if n > 2 then throw DenseLoading.Capacity(IllegalArgumentException("heap")))
      uploads += n
      backend(Some(n + 1), () => ())
    }) { (_, _, _) =>
      if uploads.last < 2 then throw CudaError("workspace", outOfMemory = true)
    }
    assertEquals(uploads.toList, List(0, 1, 2))
  }

  test("a shortage while constructing an admitted resident backend preserves ordinary failure") {
    val opens = mutable.ArrayBuffer.empty[Int]
    val error = CudaError("resident setup", outOfMemory = true)
    val thrown = intercept[CudaError] {
      DenseLoading.place(64, true, layers = 8)((n, _) => {
        opens += n
        DenseLoading.selected(0, 64, movable = false)
        if opens.size == 1 then throw error
        backend(None, () => ())
      })((_, _, _) => ())
    }
    assert(thrown eq error)
    assertEquals(opens.toList, List(0))
  }

  test("a proposer comparison reopened by an allocation failure inherits the failed context") {
    val opens = mutable.ArrayBuffer.empty[(Int, Option[Int])]
    DenseLoading.place(131072, true, layers = 80)((n, limit) => {
      opens += n -> limit
      backend(None, () => ())
    }) { (_, _, _) =>
      DenseLoading.selected(38, 8192)
      if opens.size == 1 then LoadParts.partner(false, () => throw scallama.cuda.DenseBoundary.Reopen()) {
        throw CudaError("draft", outOfMemory = true)
      }
    }
    assertEquals(opens.toList, List(0 -> None, 38 -> Some(8192)))
  }

  test("repeated comparisons at the same boundary close every backend and stop after twelve reopens") {
    val closed = mutable.ArrayBuffer.empty[Int]
    intercept[scallama.cuda.DenseBoundary.Reopen] {
      DenseLoading.place(64, true, layers = 4)((n, _) => backend(None, () => closed += n: Unit)) { (_, _, _) =>
        assert(closed.size <= 12, "comparison reopens kept uploading the same target")
        throw scallama.cuda.DenseBoundary.Reopen()
      }
    }
    assertEquals(closed.toList, List.fill(13)(0))
  }

  test("a host that holds 38 layers retries 38 at the shorter context when 39 cannot fit") {
    val opens = mutable.ArrayBuffer.empty[(Int, Int)]
    DenseLoading.place(8192, true, layers = 80)((n, limit) => {
      val positions = limit.getOrElse(8192)
      opens += n -> positions
      DenseLoading.selected(n, positions)
      if n > 38 then throw DenseLoading.Capacity(IllegalArgumentException("host"))
      DenseLoading.selected(38, positions)
      backend(Some(39), () => ())
    }) { (_, _, limit) =>
      if limit.forall(_ > 4096) then throw CudaError("device", outOfMemory = true)
    }
    assertEquals(opens.toList, List(0 -> 8192, 39 -> 8192, 38 -> 4096))
  }

  test("a shared pool shortage refers to available host memory") {
    val fault = CudaError("placing the cache", outOfMemory = true)
    val error = intercept[CudaError](DenseLoading.opening(Some(12000000L), integrated = true)(throw fault))
    assert(error.getCause eq fault)
    assert(error.getMessage.contains("12 MB free") && error.getMessage.contains("host"), error.getMessage)
    assert(!error.getMessage.contains("nvidia-smi"))
  }

  test("a component with a failed rollback keeps its original error") {
    val error = CudaError("draft", outOfMemory = true)
    error.addSuppressed(IllegalStateException("release"))
    val failure = intercept[CudaError] {
      LoadParts.partner(automatic = true)(LoadParts.component("draft model")(throw error))
    }
    assert(failure eq error)
  }

  test("a lost context while reading free memory takes precedence over the opening shortage") {
    val short = CudaError("setup", outOfMemory = true)
    val lost = CudaError.driver("cuMemGetInfo", "CUDA_ERROR_CONTEXT_IS_DESTROYED", 709)
    val error = intercept[CudaError](DenseLoading.opening(throw lost)(throw short))
    assert(error eq lost)
    assert(error.getSuppressed.exists(_ eq short))
  }

  test("an automatic partner cannot hide a cleanup failure under a wrapper") {
    val short = CudaError("draft", outOfMemory = true)
    short.addSuppressed(IllegalStateException("release"))
    val wrapper = IllegalArgumentException("draft model", short)
    assert(intercept[IllegalArgumentException](LoadParts.partner(automatic = true)(throw wrapper)) eq wrapper)
  }
