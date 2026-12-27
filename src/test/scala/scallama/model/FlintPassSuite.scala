package scallama.model

import scallama.MadeUpGguf
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.{CpuBackend, ExpertGating, ExpertRouting}
import scallama.backend.Routing
import scala.util.{Random, Using}

/** Flint 1.1 on the processor: a forward pass written here after `flint.cpp`'s graph, for a
  * sequence of tokens, with tiny synthetic weights. Each new behaviour of the family has a
  * variant that switches it off and must move the logits.
  */
class FlintPassSuite extends munit.FunSuite:
  import FlintPassSuite.*

  private val prompt = Array(1, 4, 2, 7, 3, 5)

  private def withModel[A](fixture: ModelFixture)(run: Transformer => A): A =
    MadeUpGguf.withFile(fixture.metadata, fixture.tensors) { file =>
      Using.resource(CpuBackend()) { cpu =>
        run(Transformer(cpu, file, maxBatch = 8))
      }
    }

  for scale <- Seq(1f, 1.75f) do
    test(s"the flint processor pass matches the reference graph at expert scale $scale"):
      val fixture = ModelFixture(Random(17), expertScale = scale)
      withModel(fixture) { model =>
        val got = Using.resource(model.newSession(16))(_.eval(Input.tokens(prompt)).clone())
        val want = fixture.reference(prompt, Variant.AsLlamaCpp)
        for v <- want.indices do assertEqualsDouble(got(v).toDouble, want(v), 2e-3, clues(v, got.toSeq, want.toSeq))
      }

  test("each new flint behaviour moves the logits when it is switched off"):
    val fixture = ModelFixture(Random(17))
    val right = fixture.reference(prompt, Variant.AsLlamaCpp)
    for variant <- Variant.values.filter(_ != Variant.AsLlamaCpp) do
      val wrong = fixture.reference(prompt, variant)
      val moved = right.indices.map(v => Math.abs(right(v) - wrong(v))).max
      assert(moved > 0.01, clues(variant, moved, right.toSeq, wrong.toSeq))

  test("a prompt read token by token or in two passes ends in the logits of one pass"):
    val fixture = ModelFixture(Random(17))
    withModel(fixture) { model =>
      val whole = Using.resource(model.newSession(16))(_.eval(Input.tokens(prompt)).clone())
      val each = Using.resource(model.newSession(16)) { session =>
        prompt.map(token => session.eval(Input.tokens(Array(token))).clone()).last
      }
      val halves = Using.resource(model.newSession(16)) { session =>
        session.eval(Input.tokens(prompt.take(3))): Unit
        session.eval(Input.tokens(prompt.drop(3))).clone()
      }
      for (found, expected, clue) <- Seq((each, whole, "token by token"), (halves, whole, "two passes")) do
        for i <- found.indices do assertEqualsDouble(found(i).toDouble, expected(i).toDouble, 2e-3, clues(clue, i))
    }

  test("a flint model without leading dense blocks runs its shared experts"):
    val fixture = ModelFixture(Random(17), leadingDense = 0)
    withModel(fixture) { model =>
      val got = Using.resource(model.newSession(16))(_.eval(Input.tokens(prompt)).clone())
      val want = fixture.reference(prompt, Variant.AsLlamaCpp)
      for v <- want.indices do assertEqualsDouble(got(v).toDouble, want(v), 2e-3, clues(v, got.toSeq, want.toSeq))
    }

  test("sigmoid routing normalizes and scales the selected shares as the header asks"):
    val scores = Array(2f, -1f, 0.5f, 0.1f)
    val sigmoid = scores.map(s => 1.0 / (1.0 + Math.exp(-s.toDouble)))
    val chosen = Seq(0, 2)
    val total = chosen.map(sigmoid(_)).sum + 1e-20
    val scaled = Routing.select(scores, 1, 4, 2, ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = 2f))
    assertEquals(scaled.experts.toSeq, chosen)
    for (e, i) <- chosen.zipWithIndex do assertEqualsDouble(scaled.weights(i).toDouble, sigmoid(e) / total * 2, 1e-6)
    val raw = Routing.select(scores, 1, 4, 2, ExpertRouting(ExpertGating.Sigmoid, normalize = false, scale = 0.5f))
    assertEquals(raw.experts.toSeq, chosen)
    for (e, i) <- chosen.zipWithIndex do assertEqualsDouble(raw.weights(i).toDouble, sigmoid(e) * 0.5, 1e-6)

  test("unnormalized softmax routing uses the softmax denominator over all experts"):
    val scores = Array(2f, -1f, 0.5f, 0.1f)
    val probs = scores.map(s => Math.exp(s.toDouble - scores.max))
    val total = probs.sum
    val chosen = Seq(0, 2)
    val routes = Routing.select(scores, 1, 4, 2, ExpertRouting(ExpertGating.Softmax, normalize = false, scale = 1f))
    assertEquals(routes.experts.toSeq, chosen)
    for (e, i) <- chosen.zipWithIndex do assertEqualsDouble(routes.weights(i).toDouble, probs(e) / total, 1e-6)

object FlintPassSuite:
  private val Layers       = 5
  private val Dim          = 64
  private val Ffn          = 48
  private val Heads        = 2
  private val KvHeads      = 1
  private val HeadDim      = 16
  private val Experts      = 4
  private val Used         = 2
  private val ExpertWidth  = 16
  private val SharedWidth  = 24
  private val SharedCount  = 2
  private val LeadingDense = 2
  private val Window       = 3
  private val Context      = 64
  private val Vocabulary   = 8
  private val Eps          = 1e-6
  private val WindowPattern = Seq(false, false, true, true, false)
  private val RopePattern   = Seq(false, true, true, false, true)

  enum Variant:
    case AsLlamaCpp, RopeAlways, NoRope, NoWindow, NoSinks, SoftmaxRouter, NoWeightNorm, NoSharedExpert, NoDenseLeading

  final class LayerWeights(random: Random, l: Int, leadingDense: Int):
    private def values(n: Int, scale: Double): Array[Float] = Array.fill(n)((random.nextGaussian() * scale).toFloat)
    private def gains(n: Int): Array[Float] = Array.fill(n)((0.5 + random.nextDouble()).toFloat)
    private def name(part: String) = s"blk.$l.$part.weight"
    val entries = scala.collection.mutable.LinkedHashMap.empty[String, (Seq[Int], Array[Float])]
    private def add(part: String, dims: Seq[Int], data: Array[Float]): Array[Float] =
      entries(name(part)) = (dims, data)
      data

    val attnNorm = add("attn_norm", Seq(Dim), gains(Dim))
    val q = add("attn_q", Seq(Heads * HeadDim, Dim), values(Heads * HeadDim * Dim, 0.15))
    val k = add("attn_k", Seq(KvHeads * HeadDim, Dim), values(KvHeads * HeadDim * Dim, 0.15))
    val v = add("attn_v", Seq(KvHeads * HeadDim, Dim), values(KvHeads * HeadDim * Dim, 0.15))
    val qNorm = add("attn_q_norm", Seq(HeadDim), gains(HeadDim))
    val kNorm = add("attn_k_norm", Seq(HeadDim), gains(HeadDim))
    val sinks = add("attn_sinks", Seq(Heads), Array.tabulate(Heads)(h => (0.5 + 0.3 * h).toFloat * (if h % 2 == 0 then 1f else -1f)))
    val o = add("attn_output", Seq(Dim, Heads * HeadDim), values(Dim * Heads * HeadDim, 0.15))
    val ffnNorm = add("ffn_norm", Seq(Dim), gains(Dim))
    val dense: Option[(Array[Float], Array[Float], Array[Float])] =
      Option.when(l < leadingDense)((
        add("ffn_gate", Seq(Ffn, Dim), values(Ffn * Dim, 0.15)),
        add("ffn_up", Seq(Ffn, Dim), values(Ffn * Dim, 0.15)),
        add("ffn_down", Seq(Dim, Ffn), values(Dim * Ffn, 0.15)),
      ))
    case class Routed(
        router: Array[Float], gateExps: Array[Float], upExps: Array[Float], downExps: Array[Float],
        sharedGate: Array[Float], sharedUp: Array[Float], sharedDown: Array[Float],
    )
    val routed: Option[Routed] = Option.when(l >= leadingDense)(Routed(
      add("ffn_gate_inp", Seq(Experts, Dim), values(Experts * Dim, 0.25)),
      add("ffn_gate_exps", Seq(Experts, ExpertWidth, Dim), values(Experts * ExpertWidth * Dim, 0.15)),
      add("ffn_up_exps", Seq(Experts, ExpertWidth, Dim), values(Experts * ExpertWidth * Dim, 0.15)),
      add("ffn_down_exps", Seq(Experts, Dim, ExpertWidth), values(Experts * Dim * ExpertWidth, 0.15)),
      add("ffn_gate_shexp", Seq(SharedWidth, Dim), values(SharedWidth * Dim, 0.15)),
      add("ffn_up_shexp", Seq(SharedWidth, Dim), values(SharedWidth * Dim, 0.15)),
      add("ffn_down_shexp", Seq(Dim, SharedWidth), values(Dim * SharedWidth, 0.15)),
    ))

  final class ModelFixture(random: Random, leadingDense: Int = LeadingDense, expertScale: Float = 1f):
    private def values(n: Int, scale: Double): Array[Float] = Array.fill(n)((random.nextGaussian() * scale).toFloat)
    private def gains(n: Int): Array[Float] = Array.fill(n)((0.5 + random.nextDouble()).toFloat)
    private val f32 = scala.collection.mutable.LinkedHashMap.empty[String, (Seq[Int], Array[Float])]
    private def add(name: String, dims: Seq[Int], data: Array[Float]): Array[Float] =
      f32(name) = (dims, data)
      data

    val embedding = add("token_embd.weight", Seq(Vocabulary, Dim), values(Vocabulary * Dim, 0.3))
    val outNorm   = add("output_norm.weight", Seq(Dim), gains(Dim))
    val output    = add("output.weight", Seq(Vocabulary, Dim), values(Vocabulary * Dim, 0.25))
    val layers    = (0 until Layers).map(l => LayerWeights(random, l, leadingDense))
    layers.foreach(_.entries.foreach((name, entry) => f32(name) = entry))

    def metadata: Seq[(String, Meta)] = Seq(
      "general.architecture" -> Meta.Str("flint"),
      "flint.block_count" -> Meta.Num(Layers),
      "flint.context_length" -> Meta.Num(Context),
      "flint.embedding_length" -> Meta.Num(Dim),
      "flint.feed_forward_length" -> Meta.Num(Ffn),
      "flint.attention.head_count" -> Meta.Num(Heads),
      "flint.attention.head_count_kv" -> Meta.Num(KvHeads),
      "flint.rope.freq_base" -> Meta.Real(10000f),
      "flint.attention.layer_norm_rms_epsilon" -> Meta.Real(Eps.toFloat),
      "flint.expert_count" -> Meta.Num(Experts),
      "flint.expert_used_count" -> Meta.Num(Used),
      "flint.expert_gating_func" -> Meta.Num(2),
      "flint.attention.key_length" -> Meta.Num(HeadDim),
      "flint.attention.value_length" -> Meta.Num(HeadDim),
      "flint.expert_feed_forward_length" -> Meta.Num(ExpertWidth),
      "flint.expert_shared_feed_forward_length" -> Meta.Num(SharedWidth),
      "flint.leading_dense_block_count" -> Meta.Num(leadingDense),
      "flint.expert_shared_count" -> Meta.Num(SharedCount),
      "flint.expert_weights_norm" -> Meta.Bool(true),
      "flint.expert_weights_scale" -> Meta.Real(expertScale),
      "flint.attention.sliding_window" -> Meta.Num(Window),
      "flint.attention.sliding_window_pattern" -> Meta.Bools(WindowPattern),
      "flint.attention.rope_pattern" -> Meta.Bools(RopePattern),
    )

    def tensors: Seq[Tensor] = f32.toSeq.map { (name, entry) =>
      val (dims, data) = entry
      Tensor(name, dims, f32 = data.toSeq)
    }

    private def rms(x: Array[Double], gain: Array[Float]): Array[Double] =
      val scale = 1.0 / Math.sqrt(x.map(v => v * v).sum / x.length + Eps)
      Array.tabulate(x.length)(i => x(i) * scale * gain(i).toDouble)
    private def times(w: Array[Float], from: Int, rows: Int, x: Array[Double]): Array[Double] =
      Array.tabulate(rows)(r => x.indices.map(c => w(from + r * x.length + c).toDouble * x(c)).sum)
    private def plus(a: Array[Double], b: Array[Double]): Array[Double] = Array.tabulate(a.length)(i => a(i) + b(i))
    private def silu(v: Double): Double = v / (1.0 + Math.exp(-v))

    private def normHeads(x: Array[Double], gain: Array[Float]): Array[Double] =
      val out = new Array[Double](x.length)
      for h <- 0 until x.length / HeadDim do
        val from = h * HeadDim
        val scale = 1.0 / Math.sqrt((0 until HeadDim).map(d => x(from + d) * x(from + d)).sum / HeadDim + Eps)
        for d <- 0 until HeadDim do out(from + d) = x(from + d) * scale * gain(d).toDouble
      out

    private def rope(x: Array[Double], pos: Int): Array[Double] =
      val out = x.clone()
      for h <- 0 until x.length / HeadDim; i <- 0 until HeadDim / 2 do
        val angle = pos * Math.pow(10000.0, -2.0 * i / HeadDim)
        val (cos, sin) = (Math.cos(angle), Math.sin(angle))
        val at = h * HeadDim
        val (a, b) = (out(at + i), out(at + i + HeadDim / 2))
        out(at + i) = a * cos - b * sin
        out(at + i + HeadDim / 2) = a * sin + b * cos
      out

    /** Logits after `tokens`, by flint.cpp's graph or with one behaviour switched off. */
    def reference(tokens: Array[Int], variant: Variant): Array[Double] =
      var states = tokens.map(t => Array.tabulate(Dim)(c => embedding(t * Dim + c).toDouble)).toIndexedSeq
      for l <- 0 until Layers do
        val layer = layers(l)
        val normalized = states.map(x => rms(x, layer.attnNorm))
        val rotate = variant match
          case Variant.RopeAlways => true
          case Variant.NoRope     => false
          case _                  => RopePattern(l)
        val qs = normalized.zipWithIndex.map { (n, t) =>
          val q = normHeads(times(layer.q, 0, Heads * HeadDim, n), layer.qNorm)
          if rotate then rope(q, t) else q
        }
        val ks = normalized.zipWithIndex.map { (n, t) =>
          val k = normHeads(times(layer.k, 0, KvHeads * HeadDim, n), layer.kNorm)
          if rotate then rope(k, t) else k
        }
        val vs = normalized.map(n => times(layer.v, 0, KvHeads * HeadDim, n))
        val attended = states.indices.map { t =>
          val out = new Array[Double](Heads * HeadDim)
          val windowed = variant != Variant.NoWindow && WindowPattern(l)
          for h <- 0 until Heads do
            val kv = h / (Heads / KvHeads)
            val start = if windowed then Math.max(0, t + 1 - Window) else 0
            val scores = (start to t).map { j =>
              (0 until HeadDim).map(d => qs(t)(h * HeadDim + d) * ks(j)(kv * HeadDim + d)).sum / Math.sqrt(HeadDim)
            }
            val sink = if variant == Variant.NoSinks then Double.NegativeInfinity else layer.sinks(h).toDouble
            val top = scores.foldLeft(sink)(Math.max)
            val weights = scores.map(s => Math.exp(s - top))
            val denom = weights.sum + (if sink == Double.NegativeInfinity then 0.0 else Math.exp(sink - top))
            for d <- 0 until HeadDim do
              out(h * HeadDim + d) = (scores.indices.map(jj => weights(jj) * vs(start + jj)(kv * HeadDim + d)).sum) / denom
          out
        }
        val withAttention = attended.indices.map(t => plus(states(t), times(layer.o, 0, Dim, attended(t)))).toIndexedSeq
        states = withAttention.indices.map { t =>
          val n = rms(withAttention(t), layer.ffnNorm)
          val cur =
            if l < leadingDense then
              if variant == Variant.NoDenseLeading then new Array[Double](Dim)
              else
                val (gate, up, down) = layer.dense.get
                val g = times(gate, 0, Ffn, n)
                val u = times(up, 0, Ffn, n)
                val inner = Array.tabulate(Ffn)(j => silu(g(j)) * u(j))
                times(down, 0, Dim, inner)
            else
              val r = layer.routed.get
              val logits = times(r.router, 0, Experts, n)
              val order = logits.indices.sortBy(e => (-logits(e), e)).take(Used)
              val weights: Seq[Double] =
                if variant == Variant.SoftmaxRouter then
                  val probs = logits.map(x => Math.exp(x - logits.max))
                  val chosen = order.map(probs)
                  val total = chosen.sum + 1e-20
                  chosen.map(_ / total)
                else
                  val sig = logits.map(x => 1.0 / (1.0 + Math.exp(-x)))
                  val chosen = order.map(sig)
                  if variant == Variant.NoWeightNorm then chosen
                  else
                    val total = chosen.sum + 1e-20
                    chosen.map(_ / total)
              val moe = Array.fill(Dim)(0.0)
              for (e, share) <- order.zip(weights) do
                val g = times(r.gateExps, e * ExpertWidth * Dim, ExpertWidth, n)
                val u = times(r.upExps, e * ExpertWidth * Dim, ExpertWidth, n)
                val inner = Array.tabulate(ExpertWidth)(j => silu(g(j)) * u(j))
                val y = times(r.downExps, e * Dim * ExpertWidth, Dim, inner)
                for d <- 0 until Dim do moe(d) += share * expertScale * y(d)
              val shared =
                if variant == Variant.NoSharedExpert then new Array[Double](Dim)
                else
                  val g = times(r.sharedGate, 0, SharedWidth, n)
                  val u = times(r.sharedUp, 0, SharedWidth, n)
                  val inner = Array.tabulate(SharedWidth)(j => silu(g(j)) * u(j))
                  times(r.sharedDown, 0, Dim, inner)
              Array.tabulate(Dim)(d => moe(d) + shared(d))
          plus(withAttention(t), cur)
        }
      val last = rms(states.last, outNorm)
      times(output, 0, Vocabulary, last)
