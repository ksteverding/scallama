package scallama

import scallama.gguf.GgufFile
import scallama.model.inkling2.{Inkling2Config, Inkling2Ffn, Inkling2Mix, Inkling2Ops, Inkling2Weights}
import scala.util.Using

/** What the inkling2 routed feed-forward computes: that one token gets `nEmbd` finite
  * answers, the same every call; that the router picks and weighs its experts as an
  * independent re-derivation of the same formulas says; and that layer 0 of the tiny file,
  * run token by token over each fixture prompt, lands on what llama.cpp dumped.
  */
class Inkling2FfnSuite extends munit.FunSuite:

  test("experts answers one token with nEmbd finite floats, the same every call"):
    withTiny { (config, weights) =>
      val layer = weights.layers(0)
      val x     = Array.tabulate(config.nEmbd)(i => Math.sin(i * 0.37).toFloat)
      val out   = Inkling2Ffn.experts(config, layer, x)
      assertEquals(out.length, config.nEmbd)
      loop(out.length) { i => assert(out(i).isFinite, s"channel $i is not finite") }
      val again = Inkling2Ffn.experts(config, layer, x)
      loop(out.length) { i => assertEquals(out(i), again(i), s"channel $i moved between calls") }
    }

  test("the router picks and weighs two experts as an independent re-derivation says"):
    withTiny { (config, weights) =>
      val layer = weights.layers(0)
      // The tiny file asks for two of its eight experts on layer 0, the count the
      // re-derivation below assumes.
      assertEquals(layer.nExpertUsed, 2, "layer 0 of the tiny file does not use two experts")
      val x   = Array.tabulate(config.nEmbd)(i => Math.sin(i * 0.37).toFloat)
      val out = Inkling2Ffn.experts(config, layer, x)

      val logits = Inkling2Ops.matvec(layer.ffnGateInp, config.nEmbd, config.nExpert, x)
      val probs  = logits.map(l => (1.0 / (1.0 + Math.exp(-l.toDouble))).toFloat)
      val ranked = layer.expProbsB.fold(probs)(b => probs.zip(b).map(p => p._1 + p._2))
      val picked = ranked.indices.sortBy(i => (-ranked(i), i)).take(layer.nExpertUsed)
      val plain  = picked.map(e => probs(e).toDouble)
      val share  = plain.sum + 1e-20
      val scaled =
        if layer.expertWeightsScale != 0f && layer.expertWeightsScale != 1f then
          plain.map(_ * layer.expertWeightsScale / share)
        else plain.map(_ / share)
      val answers = picked.map { e =>
        val gu = Inkling2Ops.matvec(layer.ffnGateUpExps, config.nEmbd, 2 * layer.nFfExp, x,
          e * 2 * layer.nFfExp * config.nEmbd)
        val y  = Array.tabulate(layer.nFfExp) { i =>
          Inkling2Ops.situ(gu(i), gu(layer.nFfExp + i), config.situBeta, config.situLinearBeta)
        }
        Inkling2Ops.matvec(layer.ffnDownExps, layer.nFfExp, config.nEmbd, y, e * config.nEmbd * layer.nFfExp)
      }
      loop(config.nEmbd) { i =>
        val expected = (0 until layer.nExpertUsed).map(j => scaled(j) * answers(j)(i)).sum
        assertEqualsDouble(out(i).toDouble, expected, 1e-5)
      }
    }

  for p <- Seq("p1", "p2", "p3") do
    test(s"layer 0 of the tiny file matches the llama.cpp dump of $p token by token"):
      withTiny { (config, weights) =>
        val layer  = weights.layers(0)
        val tokens = Inkling2Fixtures.prompt(p)
        val ffnInp = Inkling2Fixtures.split(Inkling2Fixtures.tensor(p, "ffn_inp-0"), config.nEmbd)
        val moe    = tokens.indices.map { t =>
          val at     = tokens(t) * config.nEmbd
          val normed = Inkling2Ops.rmsNorm(weights.tokEmbd.slice(at, at + config.nEmbd), None, config.rmsEps)
          val inp    = Array.tabulate(config.nEmbd)(i => normed(i) * weights.tokNorm(i))
          val mixed  = Inkling2Mix.mix(Seq(inp), ffnInp(t), layer.ffnResQuery, 1)(0)
          Inkling2Ffn.experts(config, layer, Inkling2Ops.rmsNorm(mixed, Some(layer.ffnNorm), config.rmsEps))
        }
        val history = new Array[Float]((config.nConv - 1) * config.nSconvChannels)
        val (out, _) = Inkling2Ffn.postConv(config, layer, moe, history)
        val dump      = Inkling2Fixtures.split(Inkling2Fixtures.tensor(p, "ffn_out-0"), config.nEmbd)
        assertEquals(out.length, dump.length, s"inkling2 $p ffn_out-0 holds a different number of tokens")
        loop(out.length) { t =>
          assertEquals(out(t).length, dump(t).length, s"inkling2 $p ffn_out-0 token $t has a different width")
        }
        val worst = worstDiff(out, dump)
        if worst > 1e-4 then
          println(s"inkling2 $p ffn_out-0: experts before postConv differ by ${worstDiff(moe, dump)}, " +
            s"postConv output differs by $worst")
        assert(worst <= 1e-4, s"inkling2 $p ffn_out-0 differs from the dump by $worst")
      }

  /** The config and the weights of the tiny fixture, read once for one test. */
  private def withTiny[A](body: (Inkling2Config, Inkling2Weights) => A): A =
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
      val config  = Inkling2Config.fromGguf(file).fold(msg => fail(msg), identity)
      val weights = Inkling2Weights.load(file, config).fold(msg => fail(msg), identity)
      body(config, weights)
    }

  /** The largest absolute difference between two per-token activations, channel by channel. */
  private def worstDiff(a: Seq[Array[Float]], b: Seq[Array[Float]]): Double =
    a.zip(b).map((x, y) => x.zip(y).map((u, v) => Math.abs(u.toDouble - v)).max).max
