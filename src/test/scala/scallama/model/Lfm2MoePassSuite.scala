package scallama.model

import scallama.{Lfm2MoeFixture, MadeUpGguf, PromptLookup, sumOf}
import scallama.MadeUpGguf.Meta
import scallama.backend.{CpuBackend, ExpertGating, ExpertRouting, KvCacheType, StartProgress}
import scallama.gguf.{Dequant, GgmlType, GgufFile}
import scala.collection.mutable
import scala.util.Using

/** The processor's logits at every position against a scalar FP64 pass over the fixture's tensors. */
class Lfm2MoePassSuite extends munit.FunSuite:
  import Lfm2MoeFixture.*

  private val prompt = Array(1, 4, 2, 7, 3, 5, 0, 9, 6, 8)
  private val tolerance = 2e-3

  test("the two leading blocks are dense and the two routed blocks use normalized sigmoid shares"):
    Lfm2MoeFixture().withFile { file =>
      val config = ModelConfig.fromGguf(file)
      assertEquals(config.architecture.id, "lfm2moe")
      assert(config.architecture.runnable)
      assertEquals((config.layers, config.dim, config.ffnDim), (Layers, Dim, DenseWidth))
      assertEquals(config.leadingDense, DenseLayers)
      assertEquals(config.experts, Some(ExpertShape(Experts, Used, ExpertWidth)))
      assertEquals(config.expertRouting, ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = 1f))
      assertEquals(config.recurrent.toSeq, HeadCountKv.map(_ == 0))
      assertEquals(config.attention.map(_.kvHeads).toSeq, HeadCountKv)
      assertEquals(PromptLookup.chosen(config, setting = None), Some(PromptLookup.FewRequests))
      Using.resource(CpuBackend()) { cpu =>
        val weights = Weights[cpu.type](cpu, file, config)
        val kinds = weights.blocks.map(_.ffn match
          case _: weights.Dense  => "dense"
          case _: weights.Routed => "routed"
          case _                 => "other")
        assertEquals(kinds.toSeq, Seq("dense", "dense", "routed", "routed"))
      }
    }

  private def pass(model: Transformer): IndexedSeq[Array[Float]] =
    Using.resource(model.newSession(Context))(_.evalEach(prompt).map(_.clone()))

  private def error(found: IndexedSeq[Array[Float]], expected: IndexedSeq[Array[Double]]): Double =
    assertEquals(found.size, prompt.length)
    assertEquals(expected.size, found.size)
    found.indices.map { i =>
      assertEquals(found(i).length, Vocabulary)
      assertEquals(expected(i).length, Vocabulary)
      found(i).indices.map(j => Math.abs(found(i)(j) - expected(i)(j))).max
    }.max

  test("the bias changes the winners but only unbiased sigmoid probabilities enter their shares"):
    Lfm2MoeFixture().withFile { file =>
      Using.resource(CpuBackend()) { cpu =>
        val found = pass(Transformer(cpu, file, maxBatch = 16))
        val reference = Reference(file)
        for variant <- Variant.values do
          val worst = error(found, reference.logits(variant))
          assert(worst.isFinite, clues(variant, worst))
          if variant == Variant.Sigmoid then assert(worst <= tolerance, clues(worst))
          else assert(worst > tolerance, clues(variant, worst))
      }
    }

  test("the scale in the header multiplies the normalized shares"):
    val fixture = Lfm2MoeFixture()
    val scaled = fixture.metadata :+ ("lfm2moe.expert_weights_scale" -> Meta.Real(0.5f))
    MadeUpGguf.withFile(scaled, fixture.tensors) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 16)
        assertEquals(model.config.expertRouting.scale, 0.5f)
        val worst = error(pass(model), Reference(file).logits(Variant.Sigmoid, scale = 0.5))
        assert(worst <= tolerance, clues(worst))
      }
    }

  test("the processor keeps quantized dense matrices mapped and matches the FP64 pass"):
    Lfm2MoeFixture(packedDense = true).withFile { file =>
      val family = ModelConfig.fromGguf(file).architecture
      Using.resource(CpuBackend.forModel(family, file.tensors.values, KvCacheType.Native, StartProgress.Silent)) { cpu =>
        for (name, format) <- Seq("gate" -> GgmlType.Q4_K, "up" -> GgmlType.Q4_K, "down" -> GgmlType.Q8_0) do
          val weight = cpu.weight(file.tensor(s"blk.0.ffn_$name.weight"))
          assertEquals(weight.stored.map(_.tpe), Some(format))
        val worst = error(pass(Transformer(cpu, file, maxBatch = 16)), Reference(file).logits(Variant.Sigmoid))
        assert(worst <= tolerance, clues(worst))
      }
    }

  test("a prompt read one token at a time or in two passes ends in the logits of one pass"):
    Lfm2MoeFixture().withFile { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 16)
        def through(parts: Seq[Array[Int]]) = Using.resource(model.newSession(Context)) { session =>
          parts.map(tokens => session.eval(Input.tokens(tokens)).clone()).last
        }
        val whole = through(Seq(prompt))
        for parts <- Seq(prompt.grouped(1).toSeq, Seq(prompt.take(4), prompt.drop(4))) do
          val found = through(parts)
          for i <- whole.indices do assertEqualsDouble(found(i).toDouble, whole(i).toDouble, tolerance, clues(i, parts.size))
      }
    }

  private enum Variant:
    case Sigmoid, NoSelectionBias, BiasInWeights, Softmax, Unnormalized

  /** Only the file reader and block dequantization are shared with the processor backend. */
  private final class Reference(file: GgufFile):
    private val tensors = file.tensors.values.map(t => t.name -> Dequant.all(t)).toMap
    private val embedding = tensors("token_embd.weight")

    private def rms(x: Array[Double], gain: Array[Float]): Array[Double] =
      val scale = 1.0 / Math.sqrt(x.map(v => v * v).sum / x.length + Eps)
      Array.tabulate(x.length)(i => x(i) * scale * gain(i))

    private def times(weight: Array[Float], rows: Int, x: Array[Double], expert: Int = 0): Array[Double] =
      Array.tabulate(rows) { r =>
        val from = (expert * rows + r) * x.length
        sumOf(x.length)(c => weight(from + c).toDouble * x(c))
      }

    private def plus(a: Array[Double], b: Array[Double]) = Array.tabulate(a.length)(i => a(i) + b(i))

    private def softmax(x: Array[Double]): Array[Double] =
      val top = x.max
      val exp = x.map(v => Math.exp(v - top))
      val total = exp.sum
      exp.map(_ / total)

    private def rotate(x: Array[Double], gain: Array[Float], pos: Int): Array[Double] =
      val half = HeadDim / 2
      x.grouped(HeadDim).flatMap { head =>
        val normalized = rms(head, gain)
        val turned = new Array[Double](HeadDim)
        for i <- 0 until half do
          val angle = pos * Math.pow(10000.0, -2.0 * i / HeadDim)
          val (cos, sin) = (Math.cos(angle), Math.sin(angle))
          val (a, b) = (normalized(i), normalized(i + half))
          turned(i) = a * cos - b * sin
          turned(i + half) = a * sin + b * cos
        turned
      }.toArray

    private final class Layer(l: Int):
      private def weight(name: String) = tensors(s"blk.$l.$name.weight")
      private val history = Array.fill(Taps)(new Array[Double](Dim))
      private val keys = mutable.ArrayBuffer.empty[Array[Double]]
      private val values = mutable.ArrayBuffer.empty[Array[Double]]

      private def convolution(x: Array[Double]): Array[Double] =
        val bcx = times(weight("shortconv.in_proj"), 3 * Dim, x)
        for j <- 0 until Taps - 1 do history(j) = history(j + 1)
        history(Taps - 1) = Array.tabulate(Dim)(d => bcx(d) * bcx(2 * Dim + d))
        val taps = weight("shortconv.conv")
        val convolved = Array.tabulate(Dim) { d =>
          bcx(Dim + d) * sumOf(Taps)(j => history(j)(d) * taps(d * Taps + j))
        }
        times(weight("shortconv.out_proj"), Dim, convolved)

      private def attention(x: Array[Double], pos: Int): Array[Double] =
        val q = rotate(times(weight("attn_q"), Heads * HeadDim, x), weight("attn_q_norm"), pos)
        keys += rotate(times(weight("attn_k"), KvHeads * HeadDim, x), weight("attn_k_norm"), pos)
        values += times(weight("attn_v"), KvHeads * HeadDim, x)
        val attended = new Array[Double](Heads * HeadDim)
        for h <- 0 until Heads do
          val offset = h / (Heads / KvHeads) * HeadDim
          val scores = keys.indices.map { j =>
            sumOf(HeadDim)(d => q(h * HeadDim + d) * keys(j)(offset + d)) / Math.sqrt(HeadDim)
          }.toArray
          val shares = softmax(scores)
          for d <- 0 until HeadDim do
            attended(h * HeadDim + d) = sumOf(shares.length)(j => shares(j) * values(j)(offset + d))
        times(weight("attn_output"), Dim, attended)

      private def block(x: Array[Double], width: Int, suffix: String, expert: Int): Array[Double] =
        val gate = times(weight("ffn_gate" + suffix), width, x, expert)
        val up = times(weight("ffn_up" + suffix), width, x, expert)
        val inner = Array.tabulate(width)(j => gate(j) / (1.0 + Math.exp(-gate(j))) * up(j))
        times(weight("ffn_down" + suffix), Dim, inner, expert)

      private def routed(x: Array[Double], variant: Variant, scale: Double): Array[Double] =
        val scores = times(weight("ffn_gate_inp"), Experts, x)
        val probabilities = if variant == Variant.Softmax then softmax(scores) else scores.map(v => 1.0 / (1.0 + Math.exp(-v)))
        val bias = tensors(s"blk.$l.exp_probs_b.bias")
        val ranked = if variant == Variant.NoSelectionBias then probabilities else Array.tabulate(Experts)(i => probabilities(i) + bias(i))
        val chosen = ranked.indices.sortBy(i => (-ranked(i), i)).take(Used)
        val raw = if variant == Variant.BiasInWeights then ranked else probabilities
        val total = if variant == Variant.Unnormalized then 1.0 else chosen.map(raw(_)).sum
        val out = new Array[Double](Dim)
        for e <- chosen do
          val share = raw(e) / total * scale
          val y = block(x, ExpertWidth, "_exps", e)
          for d <- 0 until Dim do out(d) += share * y(d)
        out

      def apply(x: Array[Double], pos: Int, variant: Variant, scale: Double): Array[Double] =
        val normalized = rms(x, weight("attn_norm"))
        val mixed = if HeadCountKv(l) == 0 then convolution(normalized) else attention(normalized, pos)
        val residual = plus(x, mixed)
        val feed = rms(residual, weight("ffn_norm"))
        plus(residual, if l < DenseLayers then block(feed, DenseWidth, "", 0) else routed(feed, variant, scale))

    def logits(variant: Variant, scale: Double = 1.0): IndexedSeq[Array[Double]] =
      val layers = Seq.tabulate(Layers)(Layer(_))
      prompt.indices.map { pos =>
        val start = Array.tabulate(Dim)(d => embedding(prompt(pos) * Dim + d).toDouble)
        val last = layers.foldLeft(start)((x, layer) => layer(x, pos, variant, scale))
        times(embedding, Vocabulary, rms(last, tensors("token_embd_norm.weight")))
      }
