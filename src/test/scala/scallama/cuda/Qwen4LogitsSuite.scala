package scallama.cuda

import scallama.backend.Footprint
import scala.concurrent.duration.*
import scala.util.Using
import scallama.{Bench, Fixtures, PredictionDifference, Prompt}
import scallama.gguf.GgufFile

class Qwen4LogitsSuite extends munit.FunSuite:
  override val munitTimeout = 15.minutes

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
