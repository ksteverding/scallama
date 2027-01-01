package scallama.simulation

import scallama.*
import scallama.cuda.CudaBackend
import scallama.sampling.SamplingParams
import java.nio.file.Path
import scala.annotation.tailrec
import scala.concurrent.{Await, Future}
import scala.concurrent.ExecutionContext.Implicits.global
import scala.concurrent.duration.Duration
import scala.util.{Failure, Success, Try, Using}

/** What an engine reckons at its start has to hold while it serves: on the smallest card that takes a model, all slots
  * fill their contexts at the same time, and nothing runs out of memory. A buffer that nobody counted is found here.
  */
class SmallestCardSuite extends CardSuite:
  override val cardLimit = Duration(5, "min")
  // A card that has not what the plan keeps for scratch lives on the margin beside it. A user is warned of that and answered.
  override def munitTestTransforms: List[TestTransform] = super.munitTestTransforms :+ TestTransform("as for a user", test => test.withBody { () =>
    val strict = CudaBackend.strictAdmission.getAndSet(false)
    try test.body() finally CudaBackend.strictAdmission.set(strict)
  })
  private val Slots   = 3
  private val Plenty  = 128
  /** A short prompt, one of half the context and one that nearly fills it. */
  private def prompts(family: Family) = Seq(1, 3, 6).map(_ * family.context / 7).map(length => ("abcdefghij" * length).take(length))

  private def load(path: Path, family: Family, slots: Int = Slots, helped: Boolean = false, fits: Boolean = false): Try[Engine] =
    Try(Engine.load(path.toString, EngineOptions(device = Device.Cuda, contextSize = family.context, parallel = slots, adapting = false,
      assistantAsComes = helped, contextAsFits = fits)))

  private def on[A](mib: Int)(run: => A): A = SoftCard.of(mib.toLong << 20)(run)

  /** The smallest card, in MiB, on which the engine starts. */
  @tailrec private def smallest(no: Int, yes: Int)(starts: Int => Boolean): Int =
    if yes - no <= 1 then yes
    else
      val at = (no + yes) / 2
      if starts(at) then smallest(no, at)(starts) else smallest(at, yes)(starts)

  for family <- Family.ofThisPart do
    test(s"what fits at the start fits while serving: ${family.name}") {
      assume(SoftCard.present, "only the software card can be made smaller")
      family.open { path =>
        val least = smallest(0, Plenty)(mib => on(mib)(load(path, family)).map(_.close()).isSuccess)
        // Sizes are rounded in pages of 2 MiB: one card and the next differ in what is left over.
        for mib <- least to least + 1 do on(mib) {
          Using.resource(load(path, family).fold(e => throw AssertionError(s"does not start on $mib MiB", e), identity)) { engine =>
            val answers = Future.traverse(prompts(family).zipWithIndex) { (prompt, i) =>
              Future(Try(engine.complete(CompletionRequest(Prompt.Raw(prompt), SamplingParams.Greedy, maxTokens = family.context, pastEnd = true, cacheSalt = s"$i"))()))
            }
            val wrong = Await.result(answers, munitTimeout).collect {
              case Success(Left(refused)) => refused.toString
              case Failure(error)         => error.toString
            }
            assertEquals(wrong, Nil, s"on $mib MiB, the smallest being $least")
          }
        }
      }
    }

  // It takes what the model leaves, and rests where the model leaves nothing.
  for family <- Family.ofThisPart if family.assisted; fits <- Seq(false, true) do
    test(s"a drafter that comes with the model asks for no larger card${if fits then " and no shorter context" else ""}: ${family.name}") {
      assume(SoftCard.present, "only the software card can be made smaller")
      family.open { path =>
        def least(helped: Boolean) = smallest(0, Plenty)(mib => on(mib)(load(path, family, slots = 1, helped, fits)).map(_.close()).isSuccess)
        val alone = least(helped = false)
        assertEquals(least(helped = true), alone, "MiB with the drafter and without")
        for mib <- alone to alone + 4 do
          def context(helped: Boolean) = on(mib)(Using.resource(load(path, family, slots = 1, helped, fits).get)(engine => (engine.contextSize, engine.assistantMode)))
          val (plain, _)     = context(helped = false)
          val (beside, mode) = context(helped = true)
          assert(beside == plain || mode != EngineLoader.DraftMode.Off.label, s"on $mib MiB the drafter rests and the context is still $beside and not $plain")
      }
    }
