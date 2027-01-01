package scallama.simulation

import java.util.concurrent.atomic.AtomicLong
import scala.concurrent.duration.Duration
import scala.util.{Failure, Success, Try, Using}
import scallama.*
import scallama.backend.{KvCacheType, StartProgress}
import scallama.sampling.SamplingParams

/** A kernel that is built when the first request needs it makes that request wait for seconds, and no answer shows it. */
class StartsSuite extends CardSuite:
  override val cardLimit = Duration(10, "min")

  private final class Kernels extends StartProgress:
    val built = AtomicLong()
    def started(step: StartProgress.Step, total: Option[Long]): Unit = ()
    def finished(step: StartProgress.Step): Unit = ()
    def advanced(step: StartProgress.Step, by: Long): Unit = if step == StartProgress.Step.Kernels then built.addAndGet(by): Unit

  for family <- Family.ofThisPart; kept <- Seq(KvCacheType.Native, KvCacheType.Q8) do
    test(s"the first request finds every kernel built: ${family.name}, $kept") {
      assume(Fixtures.hasCuda, "no CUDA device")
      def drafted(run: Option[String] => Unit): Unit = family.draft.fold(run(None))(_(small => run(Some(small.toString))))
      family.open { path => drafted { small =>
        val kernels = Kernels()
        val options = EngineOptions(device = Device.Cuda, contextSize = family.context, parallel = 2, adapting = false, kvCacheType = kept, prefixSharing = Some(true),
          draftModel = small, preparing = kernels)
        Try(Engine.load(path.toString, options)) match
          // `CacheFormatsSuite` looks after which are refused.
          case Failure(refused) if kept == KvCacheType.Q8 && refused.getMessage.contains("--kv-cache") => ()
          case Failure(other) => throw other
          case Success(loaded) => Using.resource(loaded) { engine =>
            val ready  = kernels.built.get
            val prompt = ("abcdefghij" * family.context).take(family.context / 2)
            val answer = engine.complete(CompletionRequest(Prompt.Raw(prompt), SamplingParams.Greedy, maxTokens = 4, pastEnd = true))()
            assert(answer.isRight, answer)
            assertEquals(kernels.built.get - ready, 0L)
          }
      } }
    }
