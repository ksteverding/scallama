package scallama.cuda

import java.lang.foreign.{Arena, ValueLayout}
import scallama.{CardSuite, Fixtures}
import scala.util.Using

class SoftmaxReductionSuite extends CardSuite:
  // The first warp could write its sum where the other warps had still to read the block's
  // maximum. On a card the read comes first in practice, so that this test also passed before
  // the two had a place each: it is under `compute-sanitizer --tool racecheck` that it tells
  // them apart (40 hazards and a wrong weight before, none after).
  test("all warps normalize with the same maximum in a partial final tile") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(Driver(), Arena.ofConfined()) { (driver, host) =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = true, FileStore.byDefault, memory)
      try
        val (rows, positions) = (5, 513)
        val cells = rows * positions
        val scores = memory.alloc(cells * 4L)
        val probs = memory.alloc(cells * 2L)
        val result = host.allocate(cells * 2L, 2)
        // Equal scores share the weight, also where all of them lie below the range of a float.
        for score <- Seq(20f, Float.NegativeInfinity) do
          driver.upload(scores, Array.fill(cells)(score), cells)
          kernels.softmaxHalf.launch(rows, 1, 256)(scores, probs, rows, positions - rows, positions, positions, 0, DevPtr.Null)
          driver.download(probs, result)
          for row <- 0 until rows; j <- 0 until positions do
            val visible = positions - rows + row + 1
            val expected = if j < visible then 1f / visible else 0f
            val got = result.getAtIndex(ValueLayout.JAVA_SHORT, row * positions + j)
            assertEquals(got, java.lang.Float.floatToFloat16(expected), clues(score, row, j))
      finally
        kernels.unload()
        memory.release()
    }
  }
