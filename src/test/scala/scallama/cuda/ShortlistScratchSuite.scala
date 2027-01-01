package scallama.cuda

import scallama.{CardSuite, Fixtures}

class ShortlistScratchSuite extends CardSuite:
  test("a pass that will ask for the largest scores keeps the memory for them from what it allocates before") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val (width, k) = (4096, 8)
    val budget = DeviceBudget()
    budget.withBackend { gpu =>
      val scores = Fixtures.upload(gpu, Array.tabulate(width)(i => (i * 37 % width).toFloat))
      def largest() = gpu.top(scores, 1, width, k).map(_.indices.toList)
      val first = gpu.expertPass(false)(largest())
      budget.leave(0)
      gpu.expertPass(false) {
        gpu.claimTop(width, k)
        assert(intercept[CudaError](gpu.alloc(1)).outOfMemory)
        assertEquals(largest(), first)
      }
      // Without the word of the pass, what nobody uses is there for others.
      gpu.expertPass(false)(gpu.alloc(1)): Unit
    }
  }
