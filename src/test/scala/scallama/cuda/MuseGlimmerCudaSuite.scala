package scallama.cuda

import scallama.{CardSuite, Fixtures}
import scallama.model.{Input, MuseGlimmerFixture, Transformer}
import scala.concurrent.duration.*
import scala.util.Using

/** The card suite for Muse Glimmer: named here and skipped where there is no card. */
class MuseGlimmerCudaSuite extends CardSuite:
  import MuseGlimmerFixture.*
  // The first run on a card compiles its kernels.
  override val cardLimit = 5.minutes

  // Without exact mode weights and products are in half precision.
  for (exact, tolerance) <- Seq(true -> 1e-3, false -> 2e-2) do test(s"the card computes the made-up Muse Glimmer model like the reference, exact: $exact") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val fixture = ModelFixture()
    val tokens = Seq(1, 3, 0, 5, 2, 7, 4, 6, 1)
    fixture.withModel { file =>
      val expected = fixture.referenceLogits(tokens)
      Using.resource(CudaBackend(exact = exact)) { gpu =>
        val model = Transformer(gpu, file, maxBatch = 16)
        Using.resource(model.newSession(context)) { session =>
          val actual = session.evalEach(tokens.toArray)
          for (got, want) <- actual.zip(expected) do
            val error = Fixtures.relativeError(got, want.map(_.toFloat))
            assert(error < tolerance, f"relative error $error")
        }
      }
    }
  }

  for (exact, tolerance) <- Seq(true -> 1e-3, false -> 2e-2) do test(s"the card reads a prompt in one long pass like the reference, exact: $exact") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val fixture = ModelFixture(context = LongPrompt.context)
    fixture.withModel { file =>
      Using.resource(CudaBackend(exact = exact)) { gpu =>
        val model = Transformer(gpu, file, maxBatch = LongPrompt.context)
        Using.resource(model.newSession(LongPrompt.context)) { session =>
          val error = Fixtures.relativeError(session.eval(Input.tokens(LongPrompt.tokens.toArray)), fixture.referenceLogits(LongPrompt.tokens).last.map(_.toFloat))
          assert(error < tolerance, f"relative error $error")
        }
      }
    }
  }
