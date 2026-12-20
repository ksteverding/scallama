package scallama

import scallama.gguf.GgufFile
import scallama.model.inkling2.{Inkling2Attention, Inkling2Config, Inkling2Layer, Inkling2Ops, Inkling2Weights, SlotState}
import scala.util.Using

/** What the attention of one inkling2 layer computes against the reference dumps: layer 0,
  * a windowed layer, turning the embedding rows of each prompt into the queries, keys,
  * values, relative inputs and gated outputs the engine saw, and its cache slot carrying a
  * batch split in two to the same result as one batch.
  */
class Inkling2AttentionSuite extends munit.FunSuite:

  test("the attention of layer 0 matches the reference dump of each prompt"):
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
      val c       = Inkling2Config.fromGguf(file).fold(msg => fail(msg), identity)
      val weights = Inkling2Weights.load(file, c).fold(msg => fail(msg), identity)
      val layer   = weights.layers(0)
      val tol     = 1e-4
      List("p1", "p2", "p3").foreach { p =>
        val tokens    = Inkling2Fixtures.prompt(p)
        val positions = tokens.indices.toVector
        val x         = inputs(c, weights, layer, p)
        val state     = SlotState.empty(c)

        assertClose(s"$p Qcur-0", Inkling2Attention.queries(c, layer, true, x, positions),
          Inkling2Fixtures.tensor(p, "Qcur-0"), tol)
        val ks = Inkling2Attention.keys(c, layer, true, x, state.history)
        assertClose(s"$p Kcur-0", ks._1, Inkling2Fixtures.tensor(p, "Kcur-0"), tol)
        val vs = Inkling2Attention.values(c, layer, true, x, ks._2)
        assertClose(s"$p Vcur-0", vs._1, Inkling2Fixtures.tensor(p, "Vcur-0"), tol)
        assertClose(s"$p Rcur-0", Inkling2Attention.relatives(c, layer, true, x, positions),
          Inkling2Fixtures.tensor(p, "Rcur-0"), tol)
        val run = Inkling2Attention.run(c, layer, true, x, x, x, positions, state)
        assertClose(s"$p ffn_inp-0", run._1, Inkling2Fixtures.tensor(p, "ffn_inp-0"), tol)
      }
    }

  test("the cache slot of layer 0 carries a batch split in two to the same outputs"):
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
      val c       = Inkling2Config.fromGguf(file).fold(msg => fail(msg), identity)
      val weights = Inkling2Weights.load(file, c).fold(msg => fail(msg), identity)
      val layer   = weights.layers(0)
      val x       = inputs(c, weights, layer, "p2")
      val whole   = Inkling2Attention.run(c, layer, true, x, x, x, (0 until 8).toVector, SlotState.empty(c))
      val head    = Inkling2Attention.run(c, layer, true, x.slice(0, 3), x.slice(0, 3), x.slice(0, 3),
        (0 until 3).toVector, SlotState.empty(c))
      val tail    = Inkling2Attention.run(c, layer, true, x.slice(3, 8), x.slice(3, 8), x.slice(3, 8),
        (3 until 8).toVector, head._2)
      assertClose("p2 ffn_inp-0 in two batches", head._1 ++ tail._1, whole._1.flatten.toArray, 1e-5)
      assertEquals(tail._2.positions, (0 until 8).toVector)
    }

  /** The per-token input of layer 0 for a prompt: the embedding row of the token, normalized
    * and scaled by the embedding norm, then the layer's own attention norm.
    */
  private def inputs(
      c: Inkling2Config,
      weights: Inkling2Weights,
      layer: Inkling2Layer,
      prompt: String,
  ): IndexedSeq[Array[Float]] =
    val tokens = Inkling2Fixtures.prompt(prompt)
    tokens.indices.map { t =>
      val id   = tokens(t)
      val row  = java.util.Arrays.copyOfRange(weights.tokEmbd, id * c.nEmbd, id * c.nEmbd + c.nEmbd)
      val norm = Inkling2Ops.rmsNorm(row, None, c.rmsEps)
      val inp  = Array.tabulate(c.nEmbd)(i => norm(i) * weights.tokNorm(i))
      Inkling2Ops.rmsNorm(inp, layer.attnNorm, c.rmsEps)
    }

  /** That every per-token vector of `actual` is its run of the token-major `expected`, within
    * `tol` everywhere; the worst distance of the stage is printed so a mismatch says where to
    * look.
    */
  private def assertClose(stage: String, actual: Seq[Array[Float]], expected: Array[Float], tol: Double): Unit =
    assertEquals(actual.map(_.length).sum, expected.length, s"$stage: a different number of floats")
    val worst = actual.zipWithIndex.flatMap { (token, t) =>
      token.zipWithIndex.map { (value, i) =>
        val ref  = expected(t * token.length + i)
        val diff = Math.abs(value.toDouble - ref.toDouble)
        assert(diff <= tol, s"$stage: token $t index $i is $value, the dump says $ref (diff $diff > $tol)")
        diff
      }
    }.foldLeft(0.0)(Math.max)
    println(s"$stage: max abs diff $worst")
