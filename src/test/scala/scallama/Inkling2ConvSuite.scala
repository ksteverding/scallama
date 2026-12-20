package scallama

import scallama.model.inkling2.Inkling2Conv

/** What the depthwise short convolution computes, checked against values worked out by
  * hand: the residual and the static taps around a slot's past, the dynamic taps read
  * backwards, the scale's square roots, and that a state carried between two calls is the
  * state one call over all tokens builds.
  */
class Inkling2ConvSuite extends munit.FunSuite:
  private val close = 1e-6

  test("the static taps fold the slot's past into each token, residual and all"):
    val (out, next) = Inkling2Conv.convolve(Vector(Array(3f), Array(5f)), Array(0.5f, 2f), None, 1, Array(1f), 0, 2)
    assertEquals(out.length, 2)
    assertEqualsDouble(out(0)(0).toDouble, (3.0 + 0.5 * 1.0 + 2.0 * 3.0) / Math.sqrt(3.0), close)
    assertEqualsDouble(out(1)(0).toDouble, (5.0 + 0.5 * 3.0 + 2.0 * 5.0) / Math.sqrt(3.0), close)
    assertEquals(next.length, 1)
    assertEqualsDouble(next(0).toDouble, 5.0, close)

  test("the dynamic taps of the kv head read the window backwards"):
    val (out, next) = Inkling2Conv.convolve(Vector(Array(3f)), Array(0f, 0f), Some(Vector(Array(0.25f, 0.5f))), 1, Array(1f), 0, 2)
    assertEqualsDouble(out(0)(0).toDouble, (3.0 + 0.25 * 3.0 + 0.5 * 1.0) / Math.sqrt(5.0), close)
    assertEqualsDouble(next(0).toDouble, 3.0, close)

  test("a state carried between calls holds what one call over all tokens holds"):
    // Six tokens of three channels, deterministic "random-ish" values.
    val tokens = Vector.tabulate(6) { t =>
      Array.tabulate(3) { c => ((t * 7 + c * 11) % 13 - 6).toFloat * 0.3f + 0.1f }
    }
    val nConv    = 4
    val headDim  = 1
    val past     = nConv - 1
    val nCh      = 3
    val nSconv   = 7
    val offset   = 2
    val weight   = Array.tabulate(nCh * nConv)(i => ((i % 5) - 2).toFloat * 0.25f + 0.05f)
    val dynamic  = Vector.tabulate(tokens.length) { t =>
      Array.tabulate(nCh * nConv)(i => ((t + i) % 4).toFloat * 0.125f - 0.1f)
    }
    val history  = Array.tabulate(nSconv * past) { i => ((i * 3) % 17 - 8).toFloat * 0.05f }

    val (whole, wholeHistory) = Inkling2Conv.convolve(tokens, weight, Some(dynamic), headDim, history, offset, nConv)
    val (first, carried)      = Inkling2Conv.convolve(tokens.slice(0, 2), weight, Some(dynamic.slice(0, 2)), headDim, history, offset, nConv)
    val (rest, finalHistory)  = Inkling2Conv.convolve(tokens.slice(2, 6), weight, Some(dynamic.slice(2, 6)), headDim, carried, offset, nConv)

    assertEquals(whole.length, 6)
    loop(tokens.length) { t =>
      assertEquals(whole(t).length, nCh)
      loop(nCh) { c =>
        assertEqualsDouble(whole(t)(c).toDouble, (if t < 2 then first(t)(c) else rest(t - 2)(c)).toDouble, close)
      }
    }
    assertEquals(finalHistory.length, wholeHistory.length)
    loop(wholeHistory.length) { i => assertEqualsDouble(finalHistory(i).toDouble, wholeHistory(i).toDouble, close) }
    // Channels outside the offset window pass through unchanged.
    loop(offset * past) { i => assertEqualsDouble(wholeHistory(i).toDouble, history(i).toDouble, 0.0) }
    loop((nSconv - offset - nCh) * past) { j =>
      assertEqualsDouble(wholeHistory((offset + nCh) * past + j).toDouble, history((offset + nCh) * past + j).toDouble, 0.0)
    }

  test("the fixture reader reads the dumps the engine saw"):
    assertEquals(Inkling2Fixtures.tensor("p1", "embd").length, 64 * 5)
    assertEquals(Inkling2Fixtures.logits("p2").length, 8)
    assertEquals(Inkling2Fixtures.logits("p2")(0).length, 300)
    assertEquals(Inkling2Fixtures.greedy("p3").length, 20)
    assert(Inkling2Fixtures.prompt("p1").sameElements(Array(10, 20, 30, 40, 50)))
    assert(Inkling2Fixtures.prompt("p2").sameElements(Array(7, 200, 31, 299, 5, 150, 64, 9)))
    assert(Inkling2Fixtures.prompt("p3").sameElements(Array(100)))
    assertEquals(Inkling2Fixtures.greedy("p3")(0), (83, 1.44463801f))
