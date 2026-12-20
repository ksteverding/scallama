package scallama

class PredictionDifferenceSuite extends munit.FunSuite:
  test("full-vocabulary KL ignores immaterial tails and detects mass moved below the top ten") {
    val tail = Array(0f, -24f, -25f)
    assert(PredictionDifference(tail, Array(0f, -25f, -24f)).accepted)
    val ref = Array.fill(1000)(-7f)
    ref(0) = 0f
    val got = ref.take(10) ++ Array.fill(990)(-12f)
    assert(!PredictionDifference(ref, got).accepted)
    // Two equal leaders over a tail that weighs nothing: KL((1/2, 1/2) || (1/4, 3/4)).
    val known = PredictionDifference(Array(0f, 0f, -60f), Array(0f, math.log(3).toFloat, -60f))
    assertEqualsDouble(known.kl, math.log(4.0 / 3) / 2, 1e-7)
  }

  test("a side whose logits are all equal is refused, not compared") {
    // What the layer replay gave from 2 to 5 December 2026: zeros on both sides, KL 0, winner 0.
    val empty = new Array[Float](1000)
    val real = Array.tabulate(1000)(i => -0.01f * i)
    val both = intercept[IllegalArgumentException](PredictionDifference(empty, empty))
    assert(both.getMessage.contains("reference") && both.getMessage.contains("all equal"), both.getMessage)
    val reference = intercept[IllegalArgumentException](PredictionDifference(Array.fill(1000)(-3.5f), real))
    assert(reference.getMessage.contains("reference"), reference.getMessage)
    val candidate = intercept[IllegalArgumentException](PredictionDifference(real, empty))
    assert(candidate.getMessage.contains("candidate") && candidate.getMessage.contains("all equal"), candidate.getMessage)
    // Two leaders that tie over a real tail are a prediction; the smallest spread is one too.
    assert(PredictionDifference(Array(0f, 0f, -1f), Array(0f, 0f, -1f)).accepted)
    assert(PredictionDifference(Array(0f, -Float.MinPositiveValue), Array(0f, -Float.MinPositiveValue)).accepted)
  }

  test("a side with a logit that is not finite is refused and named") {
    val real = Array(0f, -1f, -2f)
    for bad <- Seq(Float.NaN, Float.PositiveInfinity, Float.NegativeInfinity) do
      val reference = intercept[IllegalArgumentException](PredictionDifference(Array(0f, bad, -2f), real))
      assert(reference.getMessage.contains("reference") && reference.getMessage.contains("not finite"), reference.getMessage)
      val candidate = intercept[IllegalArgumentException](PredictionDifference(real, Array(0f, bad, -2f)))
      assert(candidate.getMessage.contains("candidate") && candidate.getMessage.contains("not finite"), candidate.getMessage)
  }

  test("a changed winner has to be within the reference gap itself") {
    assert(PredictionDifference(Array(0f, -0.067f, -1f), Array(-0.03f, 0f, -1f)).nearTie)
    assert(!PredictionDifference(Array(0f, -0.02f, -1f), Array(-1f, -1f, 0f)).nearTie)
    assert(!PredictionDifference(Array(0f, -0.70f), Array(-0.01f, 0f)).accepted)
    intercept[IllegalArgumentException](PredictionDifference(Array(0f, Float.NaN), Array(0f, 1f)))
  }
