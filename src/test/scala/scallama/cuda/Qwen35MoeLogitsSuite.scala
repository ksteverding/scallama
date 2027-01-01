package scallama.cuda

import scala.concurrent.duration.*
import scallama.{Bench, CardSuite, Fixtures, PredictionDifference, Prompt}
import scallama.model.ModelStore

class Qwen35MoeLogitsSuite extends CardSuite:
  override val cardLimit = 25.minutes

  test("fast Qwen3.6 35B stays within the expert bound of exact CUDA on short and release prompts") {
    val name = "qwen3.6:35b"
    assume(Fixtures.hasCuda && ModelStore.resolve(name).isRight, s"requires CUDA and $name")
    val short = Seq(16, 64, 256).map(n => s"$n words" -> Bench.request(n, 1, 1).prompt)
    val release = PredictionDifference.prompts.toVector.sortBy(_._1).map((prompt, text) => prompt -> Prompt.Raw(text))
    val prompts = short ++ release
    val diffs = PredictionDifference.cuda(name, prompts.map(_._2))
    val report = PredictionDifference.report(name, diffs)
    println(report)
    assert(diffs.forall(_.acceptedWithExperts), clues(report, prompts.map(_._1).zip(diffs)))
  }
