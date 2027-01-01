package scallama.simulation

import java.nio.file.Path
import scala.concurrent.duration.Duration
import scala.util.{Failure, Success, Try, Using}
import scallama.*
import scallama.cuda.CudaError
import scallama.gguf.GgufFile
import scallama.model.*

/** What an engine chooses by itself, for models trained for a long context, on cards from too small to plenty. Most users never
  * ask for anything else, and a choice that turned by accident still gives answers, only worse ones or later. A larger card never
  * chooses less (`SlotFit`), and with plenty of memory nothing is given up.
  */
class UnaskedChoicesSuite extends CardSuite:
  import UnaskedChoicesSuite.*
  override val cardLimit = Duration(5, "min")

  for (name, open) <- Models do
    test(s"a larger card never chooses less: $name") {
      assume(SoftCard.present, "only the software card can be made smaller")
      open { path =>
        for asked <- Asked do
          val chosen = for mib <- Cards; choice <- choose(path, asked, mib) yield mib -> choice
          def shown = chosen.map((mib, choice) => s"  $mib MiB: $choice").mkString(s"${asked.mkString(" ")}\n", "\n", "")
          assert(chosen.sizeIs >= Cards.size / 2, s"starts on few of $Cards: $shown")
          assertEquals(chosen.map(_._1), Cards.takeRight(chosen.size), s"a larger card does not start: $shown")
          for ((_, less), (mib, more)) <- chosen.zip(chosen.drop(1)) do assert(more.noLess(less), s"with $mib MiB there is less than before: $shown")
          // With plenty there is no reason to give up anything.
          val (_, most) = chosen.last
          assert(most.native && most.slot >= (if asked.contains("--context") then Named else Trained), s"less than everything on the largest card: $shown")
      }
    }

private object UnaskedChoicesSuite:
  private val Trained = 1 << 17
  private val Named   = 1 << 12
  // A slab for weights has 128 MiB (`WeightSlabs`). On a card that just has room for it, it takes more than the card has over one
  // without, so the sizes from 130 to 300 MiB are left out.
  private val Cards   = Vector(16, 24, 32, 48, 64, 96, 400, 800, 3000)
  private val Asked   = Vector(Nil, List("--parallel", "4"), List("--context", s"$Named", "--parallel", "3"), List("--kv-cache", "native", "--parallel", "2"))

  private final case class Choice(native: Boolean, slot: Int, drafting: Boolean):
    /** A cache in the native format comes before a longer one in eight bits. */
    def noLess(than: Choice): Boolean = (native, than.native) match
      case (true, false) => true
      case (false, true) => false
      case _             => slot >= than.slot && (drafting || !than.drafting)

  private def long(make: (GgufFile => Unit) => Unit) = Family.spoken(make, longest = Trained)
  private def layers(seed: Long, family: String, everywhere: Boolean) =
    long(SlidingWindowFixture.modelFile(seed, everywhere = everywhere, independent = family != "gemma4", trained = 256, family = family, vocabulary = 26))

  private val Models: Seq[(String, (Path => Unit) => Unit)] = Seq(
    "gemma4"    -> layers(33, "gemma4", everywhere = false),
    "qwen3"     -> layers(35, "qwen3", everywhere = true),
    "lfm2"      -> long(ShortConvFixture.file),
    "qwen35 with a prediction layer" -> long(run => PredictionFixture.file(4)(run)),
  )

  /** None where the model does not fit. */
  private def choose(path: Path, asked: List[String], mib: Int): Option[Choice] =
    val options = EngineArgs(Args.parse(List("--backend", "cuda") ++ asked), defaultParallel = 1, speculating = true).copy(adapting = false)
    Try(SoftCard.of(mib.toLong << 20)(Engine.load(path.toString, options))) match
      case Success(loaded)       => Some(Using.resource(loaded)(engine => Choice(engine.kvCacheFormat != "q8", engine.slotContext, engine.draftsAsComes)))
      case Failure(_: CudaError) => None
      case Failure(refused: IllegalArgumentException) if refused.getMessage.contains("does not fit this GPU") => None
      case Failure(error)        => throw error
