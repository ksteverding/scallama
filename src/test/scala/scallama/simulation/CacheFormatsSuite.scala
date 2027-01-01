package scallama.simulation

import scala.concurrent.duration.Duration
import scala.util.{Failure, Success, Try, Using}
import scallama.*
import scallama.backend.KvCacheType
import scallama.sampling.SamplingParams

/** Each form of the cache with each family, on each device that can be named. The engine takes it and then answers a prompt that fills the
  * context, or refuses it by name at its start, and `Auto` does what the device it stands for does. What is refused only by the
  * first long prompt is found here, and so is a condition that leaves one of the two names of a card out.
  */
class CacheFormatsSuite extends CardSuite:
  override val cardLimit = Duration(5, "min")

  for family <- Family.ofThisPart; device <- Device.values.toSeq if device != Device.Cpu || !family.cardOnly do
    test(s"a cache that is taken at the start is taken to its end: ${family.name} on $device") {
      assume(device == Device.Cpu || Fixtures.hasCuda, "no CUDA device")
      def drafted(run: Option[String] => Unit): Unit = family.draft.fold(run(None))(_(small => run(Some(small.toString))))
      val prompt = ("abcdefghij" * family.context).take(family.context - 2)
      family.open { path => drafted { small =>
        def load(on: Device, kept: KvCacheType) =
          Try(Engine.load(path.toString, EngineOptions(device = on, contextSize = family.context, parallel = 1, adapting = false, kvCacheType = kept, draftModel = small)))
        // Some models keep their cache in the native format wherever they run.
        lazy val nowhere = !family.cardOnly && load(Device.Cpu, KvCacheType.Q8).fold(_ => true, engine => { engine.close(); false })
        for kept <- KvCacheType.values do
          load(device, kept) match
            case Success(loaded) =>
              assert(kept != KvCacheType.Q8 || !(family.nativeOnly && device != Device.Cpu || nowhere), s"$kept is taken")
              Using.resource(loaded) { engine =>
                // Under its other name the same card has read such a prompt already.
                val length = if device == Device.Auto then 1 else prompt.length
                val answer = Try(engine.complete(CompletionRequest(Prompt.Raw(prompt.take(length)), SamplingParams.Greedy, maxTokens = 2, pastEnd = true))())
                assert(answer.toOption.exists(_.isRight), s"$kept: $answer")
              }
            case Failure(refused) =>
              assert(kept == KvCacheType.Q8 && (family.nativeOnly && device != Device.Cpu || nowhere), s"$kept is refused: $refused")
              assert(refused.getMessage.contains("--kv-cache"), s"$kept is refused without its name: $refused")
      } }
    }
