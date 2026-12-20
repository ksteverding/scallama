package scallama

import scallama.gguf.GgufFile
import scallama.model.inkling2.{Inkling2Config, Inkling2Loop, Inkling2Weights, LoopResult, LoopState}
import scala.util.Using

/** What the assembled forward pass of the inkling2 loop family computes against the
  * reference dumps: for each prompt, the per-token output of the visit that ran in every
  * cache slot and the logits of every position match what llama.cpp dumped, greedy decoding
  * picks the same tokens with the same top logits, and a forward split over two batches
  * with the state carried between them lands on the logits of the one-batch forward.
  */
class Inkling2LoopSuite extends munit.FunSuite:

  /** How many tokens greedy decoding takes from every prompt. */
  private val GreedySteps = 20

  for p <- Seq("p1", "p2", "p3") do
    test(s"the forward pass of the tiny file matches the llama.cpp dumps of $p"):
      withTiny { (c, w) =>
        val prompt = Inkling2Fixtures.prompt(p)
        val res    = Inkling2Loop.forward(w, prompt.toIndexedSeq, (0 until prompt.length).toVector, LoopState.empty(c))

        assertEquals(res.layerOut.size, c.slotCount, s"$p did not fill every slot")
        loopSlots(c, p, res)
        loopLogits(p, res)
        loopGreedy(w, p, prompt)
      }

  test("the state carried between two batches keeps the logits of the one-batch forward"):
    withTiny { (c, w) =>
      val prompt = Inkling2Fixtures.prompt("p2")
      val whole  = Inkling2Loop.forward(w, prompt.toIndexedSeq, (0 until prompt.length).toVector, LoopState.empty(c))
      val first  = Inkling2Loop.forward(w, prompt.slice(0, 3).toVector, (0 until 3).toVector, LoopState.empty(c))
      val rest   = Inkling2Loop.forward(w, prompt.slice(3, 8).toVector, (3 until 8).toVector, first.state)
      val split  = first.logits ++ rest.logits
      // The two halves run on this pass itself, so their agreement is checked against the
      // reference's own rounding of the one-batch logits, a smaller tolerance than against
      // llama.cpp's float16 keys and values.
      assertCloseToReference("p2 carried logits", split, whole.logits, 1e-4)
    }

  /** Every slot's per-token output against its dump, with the worst distance printed per
    * slot, so a divergence says where it starts.
    */
  private def loopSlots(c: Inkling2Config, p: String, res: LoopResult): Unit =
    loop(res.layerOut.size) { slot =>
      assertClose(s"$p l_out-$slot", res.layerOut(slot),
        Inkling2Fixtures.split(Inkling2Fixtures.tensor(p, s"l_out-$slot"), c.nEmbd), 1e-3)
    }

  /** The logits of every position against the reference, with the worst distance printed. */
  private def loopLogits(p: String, res: LoopResult): Unit =
    val expected = Inkling2Fixtures.logits(p).toIndexedSeq
    assertCloseToReference(s"$p logits", res.logits, expected, 1e-3)

  /** Greedy decoding against the reference: twenty steps for every prompt, the same token
    * ids, and the same top logits.
    */
  private def loopGreedy(w: Inkling2Weights, p: String, prompt: Array[Int]): Unit =
    val steps   = Inkling2Fixtures.greedy(p)
    assertEquals(steps.length, GreedySteps, s"$p the reference took a different number of steps")
    val decoded = Inkling2Loop.greedy(w, prompt.toIndexedSeq, GreedySteps)
    assertEquals(decoded.length, GreedySteps, s"$p decoded a different number of steps")
    val worst = decoded.zip(steps).map { (mine, ref) =>
      assertEquals(mine.token, ref._1, s"$p picked token ${mine.token} where the reference picked ${ref._1}")
      Math.abs(mine.logit.toDouble - ref._2)
    }.max
    println(s"$p greedy top logits: max abs diff $worst")
    assert(worst <= 1e-3, s"$p greedy top logits differ from the reference by $worst")

  /** That `actual` and `expected` hold the same vectors, within the absolute `tol`
    * everywhere; the worst distance of the comparison is printed so a mismatch says where
    * to look.
    */
  private def assertClose(stage: String, actual: Seq[Array[Float]], expected: Seq[Array[Float]],
      tol: Double): Unit =
    val worst = worstDistance(stage, actual, expected)
    println(s"$stage: max abs diff $worst")
    assert(worst <= tol, s"$stage differs from the dump by $worst (over ${expected.length} tokens)")

  /** That `actual` and `expected` hold the same vectors, within `tol` of the largest value
    * the reference produced: llama.cpp keeps its keys and values in float16, so its logits,
    * several units large, round where this reference does not.
    */
  private def assertCloseToReference(stage: String, actual: Seq[Array[Float]],
      expected: Seq[Array[Float]], tol: Double): Unit =
    val worst = worstDistance(stage, actual, expected)
    val scale = Math.max(1.0, expected.map(_.map(v => Math.abs(v.toDouble)).max).max)
    println(s"$stage: max abs diff $worst, largest value $scale, relative ${worst / scale}")
    assert(worst / scale <= tol, s"$stage differs from the dump by $worst (relative ${worst / scale})")

  /** The largest distance between the vectors of `actual` and `expected`, checked to be of
    * the same shape first.
    */
  private def worstDistance(stage: String, actual: Seq[Array[Float]], expected: Seq[Array[Float]]): Double =
    assertEquals(actual.length, expected.length, s"$stage: a different number of tokens")
    actual.zip(expected).map { (a, b) =>
      assertEquals(a.length, b.length, s"$stage: a different number of floats")
      a.zip(b).map((u, v) => Math.abs(u.toDouble - v)).max
    }.max

  /** The config and the weights of the tiny fixture, read once for one test. */
  private def withTiny[A](body: (Inkling2Config, Inkling2Weights) => A): A =
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
      val config  = Inkling2Config.fromGguf(file).fold(msg => fail(msg), identity)
      val weights = Inkling2Weights.load(file, config).fold(msg => fail(msg), identity)
      body(config, weights)
    }
