package scallama.cuda

import scallama.{CardSuite, Fixtures, Inkling2Fixtures, LoopChecks}
import scallama.gguf.GgufFile
import scallama.model.inkling2.Inkling2Config
import scala.concurrent.duration.*
import scala.util.Using

/** The card's operations for a looped model (`loop.cu`, the bias experts are chosen by and
  * the model's gate in `kernels.cu`) against the reference pass on the tiny model: the checks
  * of `LoopOpsSuite`. Skipped where there is no card.
  */
class LoopCudaSuite extends CardSuite:
  // The first run on a card compiles its kernels.
  override val cardLimit = 5.minutes

  /** Float32 throughout in exact mode; without it products and caches are in half precision. */
  private val modes = Seq(true -> 1e-3, false -> 2e-2)

  private def checked(name: String)(check: LoopChecks[?] => Double): Unit =
    for (exact, tolerance) <- modes do test(s"$name, exact: $exact") {
      assume(Fixtures.hasCuda, "needs CUDA")
      Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
        val bounds = Inkling2Config.fromGguf(file).map(_.activation).toOption
        Using.resource(CudaBackend(exact = exact, situ = bounds)) { gpu =>
          val error = check(LoopChecks[gpu.type](gpu, file))
          println(f"$name, exact: $exact: relative error $error%.3g")
          assert(error < tolerance, f"relative error $error%.3g")
        }
      }
    }

  LoopChecks.common(checked)
  for physical <- Seq(0, 2) do
    checked(s"layer $physical attends like the reference, pass after pass, two sequences side by side")(_.attend(physical))
    checked(s"layer $physical fused QKV prep matches the reference across four staggered sequences")(_.prepareQkv(physical, 4, Seq(3, 1, 5, 0), Seq(1, 1, 1, 2), 32))
  for save <- Seq(false, true) do
    checked(s"fused post-conv residual matches the reference, save block: $save")(_.convolveResidual(save, 4, Seq(1, 1, 3, 1)))
  for n <- Seq(1, 4) do
    checked(s"fused sigmoid gate matmul matches separate gateBy and matmul, rows: $n")(c => c.gateMatmul(n, expectFused = !c.backend.widthIndependent))
  for (physical, listening) <- Seq((1, false), (2, false), (3, true), (2, true)); n <- Seq(1, 4) do
    checked(s"fused enterProject matches separate steps, layer $physical, listening: $listening, rows: $n")(c => c.enterProject(physical, listening, n, expectFused = !c.backend.widthIndependent))
  for listening <- Seq(false, true); n <- Seq(1, 4) do
    checked(s"fused feedForward matches separate steps, listening: $listening, rows: $n")(c => c.feedForward(5, listening, n, expectFused = !c.backend.widthIndependent))
  // Many rows of a batch take other products on a card than a few.
  checked("the gate between passes is the reference's for many rows")(_.control(1, 48))
  checked("the experts of many rows are chosen, gated and weighed like the reference's")(_.experts(5, 48))
  checked("a layer attends like the reference in a pass of many rows")(_.attend(2, Seq(24)))
