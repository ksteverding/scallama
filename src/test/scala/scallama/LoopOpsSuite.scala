package scallama

import scallama.backend.CpuBackend
import scallama.gguf.GgufFile
import scala.util.Using

/** The processor's operations for a looped model against the reference pass on the tiny
  * model. The card's suite (`cuda.LoopCudaSuite`) asks the same of its kernels.
  */
class LoopOpsSuite extends munit.FunSuite:
  /** Both add up in double precision; the products between differ by how a float sum is ordered. */
  private val Tolerance = 1e-5

  private def checked(name: String)(check: LoopChecks[?] => Double): Unit = test(name) {
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val error = check(LoopChecks[cpu.type](cpu, file))
        println(f"$name: relative error $error%.3g")
        assert(error < Tolerance, f"relative error $error%.3g")
      }
    }
  }

  LoopChecks.common(checked)
  for physical <- Seq(0, 2) do
    checked(s"layer $physical attends like the reference, pass after pass, two sequences side by side")(_.attend(physical))
  // Many rows of a batch take other products on a card than a few.
  checked("the gate between passes is the reference's for many rows")(_.control(1, 48))
  checked("the experts of many rows are chosen, gated and weighed like the reference's")(_.experts(5, 48))
  checked("a layer attends like the reference in a pass of many rows")(_.attend(2, Seq(24)))
