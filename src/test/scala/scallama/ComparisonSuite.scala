package scallama

class ComparisonSuite extends munit.FunSuite:
  import Comparison.{scatter, threshold}

  test("the scatter is the largest difference of two neighbouring stretches, as a ratio of the smaller") {
    assertEqualsDouble(scatter(Seq(1000.0, 1050, 1040, 1000)), 0.05, 1e-9)
    assertEqualsDouble(scatter(Seq(1050.0, 1000)), 0.05, 1e-9)
    assertEqualsDouble(scatter(Seq(1000.0)), 0.0, 0.0)
    assertEqualsDouble(scatter(Seq.empty), 0.0, 0.0)
  }

  test("what stands that differs by less than a percent asks a percent, and one that scatters asks its scatter") {
    assertEqualsDouble(threshold(Seq.empty), 0.01, 0.0)
    assertEqualsDouble(threshold(Seq(Seq(1150.0, 1152, 1148))), 0.01, 0.0)
    // qwen3:0.6b with two requests on an RTX A4000: its stretches lie near 665 or near 740.
    assertEqualsDouble(threshold(Seq(Seq(740.0, 742, 738), Seq(741.0, 666, 739))), 741.0 / 666 - 1, 1e-9)
  }

  test("two runs of what stands are not held against each other: a way taken between them changes it") {
    assertEqualsDouble(threshold(Seq(Seq(1000.0, 1004), Seq(1100.0, 1103))), 0.01, 0.0)
  }
