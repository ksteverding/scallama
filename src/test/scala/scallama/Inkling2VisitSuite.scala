package scallama

import scallama.gguf.GgufFile
import scallama.model.inkling2.{Inkling2Config, Inkling2Ops, Inkling2Visit, Inkling2Weights, SlotState}
import scala.util.Using

/** What one visit of one inkling2 layer computes against the reference dumps: layers 0, 1
  * and 2 of the tiny file, each visited over the whole batch of a prompt, land on what
  * llama.cpp dumped, and the block bookkeeping of the visits keeps the states the residual
  * mixes read — one block after layer 0's push, still one after layer 1 (not a block
  * start under the file's block size), two after layer 2.
  */
class Inkling2VisitSuite extends munit.FunSuite:

  for p <- Seq("p1", "p2", "p3") do
    test(s"layers 0, 1 and 2 of the tiny file match the llama.cpp dumps of $p"):
      withTiny { (c, w) =>
        val tokens    = Inkling2Fixtures.prompt(p)
        val positions = (0 until tokens.length).toVector
        val inp       = embeddings(c, w, p)

        val zero =
          Inkling2Visit.visit(c, w, 0, 0, inp, Vector.empty, positions, SlotState.empty(c), None)
        assertEquals(zero.blocks.length, 1, s"$p layer 0 did not push one block")
        assertClose(s"$p block-0", zero.blocks(0), inp, 0.0)
        assertClose(s"$p l_out-0", zero.cur,
          Inkling2Fixtures.split(Inkling2Fixtures.tensor(p, "l_out-0"), c.nEmbd), 1e-4)

        val one =
          Inkling2Visit.visit(c, w, 1, 1, zero.cur, zero.blocks, positions, SlotState.empty(c), None)
        assertEquals(one.blocks.length, 1, s"$p layer 1 pushed a block at a non-block start")
        assertClose(s"$p l_out-1", one.cur,
          Inkling2Fixtures.split(Inkling2Fixtures.tensor(p, "l_out-1"), c.nEmbd), 1e-4)

        val two =
          Inkling2Visit.visit(c, w, 2, 2, one.cur, one.blocks, positions, SlotState.empty(c), None)
        assertEquals(two.blocks.length, 2, s"$p layer 2 did not push a second block")
        assertClose(s"$p l_out-2", two.cur,
          Inkling2Fixtures.split(Inkling2Fixtures.tensor(p, "l_out-2"), c.nEmbd), 1e-4)
      }

  /** The per-token input of layer 0 for a prompt: the embedding row of each token,
    * normalized and scaled by the embedding norm, channel by channel.
    */
  private def embeddings(c: Inkling2Config, w: Inkling2Weights, prompt: String): IndexedSeq[Array[Float]] =
    val tokens = Inkling2Fixtures.prompt(prompt)
    tokens.indices.map { t =>
      val id   = tokens(t)
      val row  = java.util.Arrays.copyOfRange(w.tokEmbd, id * c.nEmbd, id * c.nEmbd + c.nEmbd)
      val norm = Inkling2Ops.rmsNorm(row, None, c.rmsEps)
      Array.tabulate(c.nEmbd)(i => norm(i) * w.tokNorm(i))
    }

  /** That `actual` and `expected` hold the same vectors, within `tol` everywhere; the
    * worst distance of the comparison is printed so a mismatch says where to look.
    */
  private def assertClose(stage: String, actual: Seq[Array[Float]], expected: Seq[Array[Float]],
      tol: Double): Unit =
    assertEquals(actual.length, expected.length, s"$stage: a different number of tokens")
    val worst = actual.zip(expected).map { (a, b) =>
      assertEquals(a.length, b.length, s"$stage: a different number of floats")
      a.zip(b).map((u, v) => Math.abs(u.toDouble - v)).max
    }.max
    println(s"$stage: max abs diff $worst")
    assert(worst <= tol, s"$stage differs from the dump by $worst")

  /** The config and the weights of the tiny fixture, read once for one test. */
  private def withTiny[A](body: (Inkling2Config, Inkling2Weights) => A): A =
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
      val config  = Inkling2Config.fromGguf(file).fold(msg => fail(msg), identity)
      val weights = Inkling2Weights.load(file, config).fold(msg => fail(msg), identity)
      body(config, weights)
    }
