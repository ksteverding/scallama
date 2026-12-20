package scallama

import scallama.model.inkling2.Inkling2Ops

/** What the inkling2 pointwise operations compute, checked against values worked out by hand:
  * a root mean square with and without eps and with a channel weight, a clip that only
  * shortens, a scale that waits for its floor, a gate that closes, and a matrix read the way
  * ggml stores it.
  */
class Inkling2OpsSuite extends munit.FunSuite:
  private val close = 1e-6

  test("rmsNorm divides by the root of the mean square, eps inside the root"):
    val plain    = Inkling2Ops.rmsNorm(Array(3f, 4f), None, 0f)
    val softened = Inkling2Ops.rmsNorm(Array(3f, 4f), None, 1f)
    assertEqualsDouble(plain(0).toDouble, 3.0 / Math.sqrt(12.5), close)
    assertEqualsDouble(plain(1).toDouble, 4.0 / Math.sqrt(12.5), close)
    assertEqualsDouble(softened(0).toDouble, 3.0 / Math.sqrt(13.5), close)
    assertEqualsDouble(softened(1).toDouble, 4.0 / Math.sqrt(13.5), close)
    assert(softened(0) < plain(0), "eps inside the root must soften the norm")
    val weighted = Inkling2Ops.rmsNorm(Array(3f, 4f), Some(Array(2f, 0.5f)), 0f)
    assertEqualsDouble(weighted(0).toDouble, 2.0 * 3.0 / Math.sqrt(12.5), close)
    assertEqualsDouble(weighted(1).toDouble, 0.5 * 4.0 / Math.sqrt(12.5), close)

  test("l2Clip passes a vector inside the threshold and shrinks a longer one onto it"):
    val short = Inkling2Ops.l2Clip(Array(0.3f, 0.4f), None, 1f)
    assertEqualsDouble(short(0).toDouble, 0.3, close)
    assertEqualsDouble(short(1).toDouble, 0.4, close)
    val long = Inkling2Ops.l2Clip(Array(3f, 4f), None, 1f)
    assertEqualsDouble(long(0).toDouble, 0.6, close)
    assertEqualsDouble(long(1).toDouble, 0.8, close)

  test("l2Clip scales the channels before it measures the norm"):
    val scaled = Inkling2Ops.l2Clip(Array(0.3f, 0.4f), Some(Array(2f, 2f)), 1f)
    assertEqualsDouble(scaled(0).toDouble, 0.6, close)
    assertEqualsDouble(scaled(1).toDouble, 0.8, close)
    val scaledLong = Inkling2Ops.l2Clip(Array(3f, 4f), Some(Array(2f, 2f)), 1f)
    assertEqualsDouble(scaledLong(0).toDouble, 0.6, close)
    assertEqualsDouble(scaledLong(1).toDouble, 0.8, close)

  test("tau is one inside the floor and grows logarithmically past it"):
    assertEquals(Inkling2Ops.tau(0, 4, 0.6f), 1f)
    assertEquals(Inkling2Ops.tau(3, 4, 0.6f), 1f)
    assertEqualsDouble(Inkling2Ops.tau(7, 4, 0.6f).toDouble, 1.0 + 0.6 * Math.log(2.0), close)

  test("sigmoid is a half at zero and follows its formula"):
    assertEquals(Inkling2Ops.sigmoid(0f), 0.5f)
    assertEqualsDouble(Inkling2Ops.sigmoid(1f).toDouble, 1.0 / (1.0 + Math.exp(-1.0)), close)

  test("softcap is zero at zero and squeezes a huge value onto the cap"):
    assertEquals(Inkling2Ops.softcap(0f, 4f), 0f)
    assertEqualsDouble(Inkling2Ops.softcap(1000f, 4f).toDouble, 4.0, close)

  test("situ closes at a zero gate and follows its formula otherwise"):
    assertEquals(Inkling2Ops.situ(0f, 3f, 1.5f, 2.5f), 0f)
    val expected = (1.5 * Math.tanh(1.0 / 1.5) * (1.0 / (1.0 + Math.exp(-1.0)))) *
      (2.5 * Math.tanh(2.0 / 2.5))
    assertEqualsDouble(Inkling2Ops.situ(1f, 2f, 1.5f, 2.5f).toDouble, expected, close)

  test("matvec reads a ggml matrix with nIn fastest and honours the offset"):
    val w = Array(9f, 9f, 9f, 1f, 2f, 3f, 4f, 5f, 6f)
    val shifted = Inkling2Ops.matvec(w, 3, 2, Array(1f, 2f, 3f), 1)
    assertEquals(shifted.length, 2)
    assertEqualsDouble(shifted(0).toDouble, 30.0, close)
    assertEqualsDouble(shifted(1).toDouble, 20.0, close)
    val plain = Inkling2Ops.matvec(w, 3, 1, Array(1f, 1f, 1f))
    assertEqualsDouble(plain(0).toDouble, 27.0, close)
