package scallama.cuda

import scala.concurrent.duration.*
import scallama.{CardSuite, Fixtures, PredictionDifference, Prompt}
import scallama.model.ModelStore

class Gemma4LogitsSuite extends CardSuite:
  override val cardLimit = 15.minutes

  // Each prompt is one user turn in the chat template: as raw text this model swings between
  // routes on every card (docs/model-validation.md).
  test("gemma4:12b fast predictions meet the dense model bound on all release prompts") {
    val model = "gemma4:12b"
    assume(Fixtures.hasCuda && ModelStore.resolve(model).isRight, s"requires CUDA and $model")
    val texts = PredictionDifference.promptsFor(model)
    val diffs = PredictionDifference.cuda(model, texts.map(_._2))
    val report = PredictionDifference.report(model, diffs)
    println(report)
    assert(diffs.forall(_.accepted), clues(report, texts.map(_._1).zip(diffs)))
  }

  // On the short prompt, different reference devices can disagree near a tie.
  // Compare fast and exact CUDA on the same card. With 8-bit expert inputs the
  // short prompt exceeded the KL bound on the RTX A4000.
  test("gemma4:26b, with experts beside a dense block, keeps its fast predictions within the experts' bound") {
    val model = "gemma4:26b"
    assume(Fixtures.hasCuda && ModelStore.resolve(model).isRight, s"requires CUDA and $model")
    val texts = PredictionDifference.prompts.toVector.sortBy(_._1)
    val diffs = PredictionDifference.cuda(model, texts.map((_, text) => Prompt.Raw(text)))
    val report = PredictionDifference.report(model, diffs)
    println(report)
    assert(diffs.forall(_.acceptedWithExperts), clues(report, texts.map(_._1).zip(diffs)))
  }
