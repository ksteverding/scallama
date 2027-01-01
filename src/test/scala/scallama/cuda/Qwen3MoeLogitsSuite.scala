package scallama.cuda

import scala.concurrent.duration.*
import scala.util.Using
import scallama.{CardSuite, Fixtures, PredictionDifference}
import scallama.gguf.GgufFile
import scallama.model.{ModelStore, MoePrecision}
import scallama.sampling.Sampler

/** The fast mode's bound for a mixture of experts (`PredictionDifference`): the winner rule at
  * every position and the experts' KL ceiling, on any card. `SCALLAMA_TEST_STRICT_KL=1` holds it
  * to the dense ceiling instead, to see where a router's near tie moves the prediction.
  */
class Qwen3MoeLogitsSuite extends CardSuite:
  override val cardLimit = 90.minutes

  // The July Thinking checkpoint has a rotary base of 10,000,000.
  // See docs/model-validation.md for the FP64 computation and token IDs.
  for (backend, cuda) <- Seq("CPU" -> false, "exact CUDA" -> true) do test(s"Qwen3 Thinking 2507 agrees with FP64 on $backend") {
    assume(!cuda || Fixtures.hasCuda, "requires CUDA")
    val name = sys.env.getOrElse("SCALLAMA_TEST_MOE", "qwen3:30b")
    val path = ModelStore.resolve(name).toOption
    val digest = "sha256-58574f2e94b99fb9e4391408b57e5aeaaaec10f6384e9a699fc2cb43a5c8eabf"
    assume(path.exists(_.getFileName.toString == digest), "requires the recorded Thinking 2507 GGUF")
    val ids = Array(18175, 89931, 44278, 6538, 9270, 40334, 5999, 12095, 13, 75402, 21894, 15767, 106114, 15322, 102356,
      46553, 37541, 1773, 8747, 60410, 1574, 409, 326, 6, 76954, 23870, 11, 272, 17321)
    val expected = Seq(24081 -> -0.0048393, 4716 -> -6.0305378, 9483 -> -7.1328071)
    Using.resource(GgufFile.open(path.get)) { file =>
      val actual = Sampler.topLogProbs(MoePrecision.firstLogits(file, ids, cuda), expected.size)
      assertEquals(actual.map(_._1), expected.map(_._1), clues(actual))
      for ((_, p), (_, q)) <- actual.zip(expected) do assertEqualsDouble(p, q, 0.0002, clues(actual))
    }
  }

  test("four processor histories meet the fast prediction bound of a mixture of experts") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val card = Using.resource(Driver())(_.deviceName.shown)
    val name = sys.env.getOrElse("SCALLAMA_TEST_MOE", "qwen3:30b")
    assume(ModelStore.resolve(name).isRight, s"$name is unavailable")
    val strict = sys.env.get("SCALLAMA_TEST_STRICT_KL").contains("1")
    val failures = for
      (probe, steps) <- Seq("capital" -> 4, "code" -> 4, "arithmetic" -> 16, "tool" -> 29)
      (diff, i) <- MoePrecision.compare(name, probe, steps, Seq("card")).zipWithIndex
      if !(if strict then diff.accepted else diff.acceptedWithExperts)
    yield s"$card $name $probe token ${i + 1}: $diff"
    assert(failures.isEmpty, failures.mkString("Fast prediction bounds exceeded\n", "\n", ""))
  }

  test("the experts' bound allows more KL than the dense one, and the same winner rule") {
    val same = PredictionDifference(12095, 12095, 1.21594, 0, 0.11756)
    assert(same.acceptedWithExperts && !same.accepted)
    assert(PredictionDifference.expertsCeiling > PredictionDifference.ceiling)
    assert(same.copy(kl = PredictionDifference.expertsCeiling).acceptedWithExperts)
    assert(!same.copy(kl = Math.nextUp(PredictionDifference.expertsCeiling)).acceptedWithExperts)
    assert(same.copy(candidate = 2, candidateGap = PredictionDifference.tieGap).acceptedWithExperts)
    assert(!same.copy(candidate = 2, candidateGap = 1.0, kl = 0.0).acceptedWithExperts)
  }
