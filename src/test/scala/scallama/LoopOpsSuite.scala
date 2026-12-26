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

  for count <- Seq(0, 1, 3) do
    checked(s"attention over depth reads $count blocks like the reference, for one query, three and four") { checks =>
      Seq(checks.w.layers(1).ffnResQuery, checks.w.layers(2).attnResQuery.get, checks.w.loop(0).msgQuery).map(checks.mix(count, _)).max
    }
  checked("a state is saved among a row's others and taken up again")(_.move())
  for input <- 0 until 4 do
    checked(s"the gate between passes is the reference's, input $input")(_.control(input))
  for shared <- Seq(true, false); n <- Seq(1, 4, 8) do
    checked(s"three gates together are the reference's, shared: $shared, rows: $n")(_.controls(shared, n))
  for scaled <- Seq(true, false) do
    checked(s"heads are shortened to the threshold like the reference, with the layer's factors: $scaled")(_.clip(scaled))
  for own <- Seq(true, false) do
    checked(s"the convolution carries its rows from pass to pass like the reference, with a row's own taps: $own")(_.convolve(own))
  for physical <- Seq(0, 5) do
    checked(s"the experts of layer $physical are chosen, gated and weighed like the reference's")(_.experts(physical))
  for physical <- Seq(0, 2) do
    checked(s"layer $physical attends like the reference, pass after pass, two sequences side by side")(_.attend(physical))
  // Many rows of a batch take other products on a card than a few.
  checked("the gate between passes is the reference's for many rows")(_.control(1, 48))
  checked("the experts of many rows are chosen, gated and weighed like the reference's")(_.experts(5, 48))
  checked("a layer attends like the reference in a pass of many rows")(_.attend(2, Seq(24)))
