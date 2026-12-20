package scallama

import scallama.model.inkling2.{Inkling2Mix, Inkling2Ops}

/** What the inkling2 state-mixing operations compute, checked against values worked out by
  * hand: a mix over a single state that falls back to the normalized state, a mix over two
  * states with tied scores that splits the weight evenly, the newest-first ordering of the
  * states, and a controller whose zero and hand-computed outputs are exact.
  */
class Inkling2MixSuite extends munit.FunSuite:
  private val close = 1e-5

  test("mix with no blocks returns the normalized cur for every query"):
    val cur   = Array(3f, 4f)
    val query = Array(1f, 1f, 2f, 2f)
    val out   = Inkling2Mix.mix(Seq.empty, cur, query, 2)
    assertEquals(out.length, 2)
    val normCur = Inkling2Ops.rmsNorm(cur, None, 1e-6f)
    loop(2) { j =>
      assertEquals(out(j).length, 2)
      loop(2) { i => assertEqualsDouble(out(j)(i).toDouble, normCur(i).toDouble, close) }
    }

  test("mix with one block and tied scores splits the weight evenly"):
    val b0    = Array(1f, 0f)
    val cur   = Array(0f, 2f)
    val query = Array(1f, 1f)
    val out   = Inkling2Mix.mix(Seq(b0), cur, query, 1)
    assertEquals(out.length, 1)
    assertEqualsDouble(out(0)(0).toDouble, Math.sqrt(2.0) / 2.0, close)
    assertEqualsDouble(out(0)(1).toDouble, Math.sqrt(2.0) / 2.0, close)

  test("mix weights the newest block first in its direction"):
    val b0    = Array(1f, 0f, 0f, 0f)
    val b1    = Array(0f, 1f, 0f, 0f)
    val cur   = Array(0f, 0f, 1f, 0f)
    val query = Array(0f, 3f, 0f, 0f)
    val out   = Inkling2Mix.mix(Seq(b0, b1), cur, query, 1)
    assertEquals(out.length, 1)
    assertEquals(out(0).length, 4)
    val normB1 = Inkling2Ops.rmsNorm(b1, None, 1e-6f)
    val pNewest = Math.exp(3.0) / (Math.exp(0.0) + Math.exp(3.0) + Math.exp(0.0))
    assertEqualsDouble(out(0)(1).toDouble, normB1(1).toDouble * pNewest, close)
    assert(out(0)(1) > out(0)(0), "the newest block must weigh more than the oldest")
    assert(out(0)(1) > out(0)(2), "the newest block must weigh more than cur")

  test("control with a zero down passes cur through"):
    val cur     = Array(1f, 2f)
    val message = Array(3f, 4f)
    val down    = Array(0f, 0f, 0f, 0f)
    val gain    = Array(0f, 0f)
    val forget  = Array(0f, 0f)
    val out     = Inkling2Mix.control(cur, message, down, gain, forget, 1)
    assertEquals(out.length, 2)
    assertEqualsDouble(out(0).toDouble, 1.0, close)
    assertEqualsDouble(out(1).toDouble, 2.0, close)

  test("control follows its formula on a rank-one step"):
    val cur     = Array(2f)
    val message = Array(4f)
    val down    = Array(1f, 1f)
    val gain    = Array(0.5f)
    val forget  = Array(-0.5f)
    val out     = Inkling2Mix.control(cur, message, down, gain, forget, 1)
    assertEquals(out.length, 1)
    val t = Math.tanh(1.0)
    assertEqualsDouble(out(0).toDouble, (1.0 + t) * 2.0 + t * 4.0, close)
