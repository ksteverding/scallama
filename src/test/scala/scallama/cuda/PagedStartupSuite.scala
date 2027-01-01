package scallama.cuda

import scallama.{CardSuite, CompletionRequest, Device, Engine, EngineOptions, Fixtures, Prompt}
import scallama.Fixtures.ok
import scallama.backend.{KvCacheType, StartProgress}
import scallama.model.ModelStore
import scallama.sampling.SamplingParams
import java.util.concurrent.atomic.AtomicLong
import scala.concurrent.duration.*
import scala.util.Using

class PagedStartupSuite extends CardSuite:
  override val cardLimit = 5.minutes

  for format <- Seq(KvCacheType.Native, KvCacheType.Q8) do
    test(s"a shared $format cache needs no kernel module on its first request") {
      val model = "qwen3:0.6b"
      assume(Fixtures.hasCuda && ModelStore.resolve(model).isRight, "needs CUDA and qwen3:0.6b")
      val modules = AtomicLong()
      val progress = new StartProgress:
        def started(step: StartProgress.Step, total: Option[Long]): Unit = ()
        def finished(step: StartProgress.Step): Unit = ()
        def advanced(step: StartProgress.Step, by: Long): Unit =
          if step == StartProgress.Step.Kernels then modules.addAndGet(by): Unit
      val options = EngineOptions(device = Device.Cuda, parallel = 2, contextSize = 512, kvCacheType = format,
        prefixSharing = Some(true), preparing = progress)
      Using.resource(Engine.load(model, options)) { engine =>
        assert(engine.prefixSharing)
        val loaded = modules.get()
        assert(loaded > 0)
        val prefix = "The sky was blue. " * 30
        val request = CompletionRequest(Prompt.Raw(prefix + "Why?"), SamplingParams.Greedy, maxTokens = 8, pastEnd = true)
        assertEquals(engine.complete(request)().ok.completionTokens, 8)
        assertEquals(modules.get() - loaded, 0L)
      }
    }
