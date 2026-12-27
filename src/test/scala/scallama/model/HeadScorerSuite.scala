package scallama.model

import scallama.backend.Activation

class HeadScorerSuite extends munit.FunSuite:
  test("a state is normalized, projected, passed through GELU and projected to one value") {
    val tensors = Map(
      "cls.norm.weight" -> Array(2f, 1f), "cls.norm.bias" -> Array(0f, 0.5f),
      "cls.weight" -> Array(1f, 0f, 1f, 2f), "cls.bias" -> Array(0f, 1f),
      "cls.output.weight" -> Array(3f, -1f), "cls.output.bias" -> Array(0.25f))
    // The state (5, 1) has mean 3 and variance 4, so without an epsilon it is normalized to (1, -1).
    // The norm's gain and bias make (2, -0.5) of that, the projection (2, 2).
    val expected = 3 * Activation.geluErf(2.0) - Activation.geluErf(2.0) + 0.25
    val scorer   = HeadScorer(tensors, 2, 0f)
    assertEqualsDouble(scorer.score(Array(9f, 9f, 5f, 1f), 2), expected, 1e-12)
  }
