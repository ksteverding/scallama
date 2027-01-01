package scallama.cuda

import scallama.{CardSuite, Device, Engine, EngineOptions, MadeUpGguf, SoftCard}
import scallama.MadeUpGguf.Meta
import scallama.model.SlidingWindowFixture
import scallama.simulation.Family
import scala.util.Using

/** What a whole engine makes of a context that nobody asked for. */
class UnaskedContextSuite extends CardSuite:
  private val Trained = 1 << 17

  test("a card that holds the floor of positions in the native format keeps it, and takes 8 bits only for a context that was asked for") {
    assume(SoftCard.present, "only the software card has a size that a test can choose")
    // One head as wide as the 8-bit cache is read fast for: 168 MB in float16 for the whole context, and 10 MB for the floor.
    val small = SlidingWindowFixture.modelFile[Unit](5, everywhere = true, independent = true, trained = Trained, family = "qwen3", vocabulary = 26, attentionShape = Some((1, 64)))
    Family.spoken(small, longest = Trained) { path =>
      def loaded(unasked: Boolean) = SoftCard.of(128L << 20) {
        val options = EngineOptions(device = Device.Cuda, contextSize = Trained, parallel = 1, contextAsFits = unasked, prefixSharing = Some(false))
        Using.resource(Engine.load(path.toString, options))(_.kvCacheFormat)
      }
      assertEquals(loaded(unasked = false), "q8")
      assertEquals(loaded(unasked = true), "fp16")
    }
  }

  for family <- Family.everyFamily if !family.nativeOnly do
    test(s"a card with room gives all the positions that the model was trained for: ${family.name}") {
      assume(SoftCard.present, "the small models fit any card, and a real one is asked often enough")
      family.open { path =>
        val (metadata, tensors) = MadeUpGguf.parts(path)
        val longer = metadata.map((key, value) => key -> (if key.endsWith(".context_length") then Meta.Num(Trained) else value))
        MadeUpGguf.withFile(longer, tensors) { file =>
          val options = EngineOptions(device = Device.Cuda, parallel = 1, contextAsFits = true, adapting = false)
          assertEquals(Using.resource(Engine.load(file.path.toString, options))(_.slotContext), Trained)
        }
      }
    }
