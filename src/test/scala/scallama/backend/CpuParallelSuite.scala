package scallama.backend

import java.util.concurrent.atomic.AtomicInteger

class CpuParallelSuite extends munit.FunSuite:
  test("a failed index is thrown only after every other index has run") {
    val done = new AtomicInteger
    val failure = intercept[IllegalStateException] {
      CpuBackend.parallel(64) { i =>
        if i == 0 then throw IllegalStateException("first")
        Thread.sleep(20)
        done.incrementAndGet(): Unit
      }
    }
    assertEquals(failure.getMessage, "first")
    assertEquals(done.get(), 63, "the caller went on while other indices still ran")
  }
