package scallama.cuda

import scallama.backend.Footprint
import scala.concurrent.duration.*
import scala.util.Using
import scallama.{Bench, CardSuite, Fixtures, PredictionDifference, Prompt}
import scallama.gguf.GgufFile

class Qwen4LogitsSuite extends CardSuite:
  override val cardLimit = 15.minutes

  test("Qwen4 with resident experts stays within the expert bound on short and release prompts") {
    val path = Fixtures.qwen4Model
    val digest = "sha256-daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5"
    assume(Fixtures.hasCuda && path.exists(_.getFileName.toString == digest), "requires CUDA and the recorded Qwen4 Q4_K_M")
    // The n-gram embedding stays on the host.
    val weights = Using.resource(GgufFile.open(path.get))(f => f.byteSize - f.tensor("per_layer_token_embd.weight").data.byteSize())
    assume(Using.resource(Driver())(_.memory.free) > weights + Footprint.ScratchReserve, "requires room for resident experts")

    // Eight-bit inputs gave KL above 0.5 on the first of these prompts.
    val short = Seq(16, 24, 32).map(n => s"$n words" -> Bench.request(n, 6, 1).prompt)
    val release = PredictionDifference.prompts.toVector.sortBy(_._1).map((name, text) => name -> Prompt.Raw(text))
    val prompts = short ++ release
    val diffs = PredictionDifference.cuda(Fixtures.Qwen4, prompts.map(_._2))
    val report = PredictionDifference.report("Qwen4", diffs)
    println(report)
    assert(diffs.forall(_.acceptedWithExperts), clues(report, prompts.map(_._1).zip(diffs)))
  }

  test("the recorded Qwen4 keeps the same context and answers with automatic prediction") {
    import scallama.{CompletionRequest, Device, Engine, EngineOptions}
    import scallama.Fixtures.ok
    import scallama.sampling.SamplingParams
    val path = Fixtures.qwen4Model
    val digest = "sha256-daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5"
    assume(Fixtures.hasCuda && path.exists(_.getFileName.toString == digest), "requires CUDA and the recorded Qwen4 Q4_K_M")
    val weights = Using.resource(GgufFile.open(path.get))(f => f.byteSize - f.tensor("per_layer_token_embd.weight").data.byteSize())
    assume(Using.resource(Driver())(_.memory.free) > weights + Footprint.ScratchReserve, "requires room for resident experts")

    val prompt = Prompt.Raw("Write a numbered list from 1 to 500.")
    val samples = Seq(SamplingParams.Greedy, SamplingParams(temperature = 0.85f, topK = 20, topP = 0.91f, seed = Some(17L)))
    def run(chosen: Boolean) =
      val options = EngineOptions(device = Device.Cuda, contextSize = 8192, parallel = 1, kvCacheType = scallama.backend.KvCacheType.Native,
        promptLookup = false, assistantAsComes = chosen)
      Using.resource(Engine.load(Fixtures.Qwen4, options)) { engine =>
        assertEquals(engine.slotContext, 8192)
        val active = engine.assistantMode == "qwen4-nextn"
        if !chosen then assert(!active)
        val results = samples.map { sampling =>
          engine.complete(CompletionRequest(prompt, sampling, maxTokens = 64, pastEnd = true))().ok
        }
        println(s"Qwen4 automatic selection $chosen, mode ${engine.assistantMode}, drafts ${results.map(_.draftedTokens)}")
        assertEquals(results.exists(_.draftedTokens > 0), active)
        if active then assertEquals(engine.assistantMode, "qwen4-nextn")
        results.map(r => (r.sampled, r.finish, r.completionTokens))
      }
    assertEquals(run(true), run(false))
  }
