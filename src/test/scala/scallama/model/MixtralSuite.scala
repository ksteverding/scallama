package scallama.model

import scala.util.Random
import scallama.{Fixtures, MadeUpGguf, sumOf}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.{CpuBackend, Routing}

/** A Mixtral-shaped file as Ollama's `mixtral:8x7b` header describes it: architecture `llama`,
  * eight experts of which two are used, and experts whose width is given by the file's
  * `feed_forward_length` alone (no `llama.expert_feed_forward_length`). The tensors are F32
  * and small enough to compute a forward pass by plain array arithmetic in the test.
  */
private[scallama] object MixtralFixture:
  val dim     = 16
  val hidden  = 24
  val heads   = 4
  val kvHeads = 2
  val headDim = dim / heads
  val experts = 8
  val used    = 2
  val vocab   = 12
  val context = 32

  /** The tensors of one layer and of the model's head, with deterministic random values. */
  def build(seed: Long): (Seq[(String, Meta)], Seq[Tensor], Map[String, Array[Float]]) =
    val rng = Random(seed)
    def values(name: String, shape: Int*): Array[Float] =
      if name.endsWith("norm.weight") then Array.fill(shape.product)(1f)
      else Array.fill(shape.product)((rng.nextGaussian() * 0.2).toFloat)
    def tensor(name: String, data: Array[Float], shape: Int*): Tensor = Tensor(name, shape, f32 = data.toSeq)

    val embedding = values("token_embd.weight", vocab, dim)
    val output    = values("output.weight", vocab, dim)
    val outNorm   = values("output_norm.weight", dim)
    val attnNorm  = values("blk.0.attn_norm.weight", dim)
    val ffnNorm   = values("blk.0.ffn_norm.weight", dim)
    val q         = values("blk.0.attn_q.weight", heads * headDim, dim)
    val k         = values("blk.0.attn_k.weight", kvHeads * headDim, dim)
    val v         = values("blk.0.attn_v.weight", kvHeads * headDim, dim)
    val o         = values("blk.0.attn_output.weight", dim, heads * headDim)
    val router    = values("blk.0.ffn_gate_inp.weight", experts, dim)
    val gate      = values("blk.0.ffn_gate_exps.weight", experts, hidden, dim)
    val up        = values("blk.0.ffn_up_exps.weight", experts, hidden, dim)
    val down      = values("blk.0.ffn_down_exps.weight", experts, dim, hidden)

    val metadata = Seq(
      "general.architecture" -> Meta.Str("llama"),
      "llama.block_count" -> Meta.Num(1),
      "llama.context_length" -> Meta.Num(context),
      "llama.embedding_length" -> Meta.Num(dim),
      "llama.feed_forward_length" -> Meta.Num(hidden),
      "llama.attention.head_count" -> Meta.Num(heads),
      "llama.attention.head_count_kv" -> Meta.Num(kvHeads),
      "llama.attention.layer_norm_rms_epsilon" -> Meta.Real(1e-5f),
      "llama.rope.freq_base" -> Meta.Real(1000000f),
      "llama.rope.dimension_count" -> Meta.Num(headDim),
      "llama.expert_count" -> Meta.Num(experts),
      "llama.expert_used_count" -> Meta.Num(used),
    )
    val tensors = Seq(
      tensor("token_embd.weight", embedding, vocab, dim), tensor("output.weight", output, vocab, dim),
      tensor("output_norm.weight", outNorm, dim), tensor("blk.0.attn_norm.weight", attnNorm, dim),
      tensor("blk.0.ffn_norm.weight", ffnNorm, dim), tensor("blk.0.attn_q.weight", q, heads * headDim, dim),
      tensor("blk.0.attn_k.weight", k, kvHeads * headDim, dim), tensor("blk.0.attn_v.weight", v, kvHeads * headDim, dim),
      tensor("blk.0.attn_output.weight", o, dim, heads * headDim), tensor("blk.0.ffn_gate_inp.weight", router, experts, dim),
      tensor("blk.0.ffn_gate_exps.weight", gate, experts, hidden, dim), tensor("blk.0.ffn_up_exps.weight", up, experts, hidden, dim),
      tensor("blk.0.ffn_down_exps.weight", down, experts, dim, hidden),
    )
    (metadata, tensors, tensors.map(t => t.name -> t.f32.toArray).toMap)

/** Mixtral's rules, held without the 26 GB file: the header's configuration, the routing rule
  * (the two highest router logits softmaxed among themselves, the same shares as a softmax over
  * all eight taken at the top two and renormalized), and a whole forward pass against plain
  * array arithmetic over the same tensors.
  *
  * The rule is the one of llama.cpp's llama architecture with experts (`build_moe_ffn` with
  * `LLM_FFN_SILU`, `norm_w = true`, softmax gating) and of Mistral's own `MoeLayer`, whose
  * top-k logits are softmaxed (the same shares as a softmax over all eight, renormalized):
  * https://github.com/ggml-org/llama.cpp/blob/master/src/models/llama.cpp,
  * https://github.com/ggml-org/llama.cpp/blob/master/src/llama-graph.cpp,
  * https://github.com/mistralai/mistral-inference/blob/main/src/mistral_inference/moe.py,
  * https://mistral.ai/news/mixtral-of-experts.
  */
class MixtralSuite extends munit.FunSuite:
  import MixtralFixture.*

  test("a Mixtral file loads and its whole forward pass is the plain reference arithmetic"):
    val (metadata, tensors, values) = build(7)
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val config = ModelConfig.fromGguf(file)
      val model  = Transformer(CpuBackend(), file, maxBatch = 4)
      val tokens = Array(3, 5, 9)
      val got    = model.newSession(context).eval(Input.tokens(tokens)).toArray
      val pass   = reference(values, config, tokens)

      assertEquals(pass.chosen.distinct.length, used)
      assertEqualsDouble(pass.shares.sum.toDouble, 1.0, 1e-6)

      // The engine's own router, given the state that fed the reference's mixture, chooses the
      // same two experts and the same shares.
      val routes = Routing.select(pass.routerScores, 1, experts, used)
      assertEquals(routes.experts.toList, pass.chosen)
      routes.weights.indices.foreach(i => assertEqualsDouble(routes.weights(i), pass.shares(i), 1e-6))

      val error = Fixtures.relativeError(got, pass.logits)
      assert(error < 1e-4, s"relative error $error\n got ${got.take(4).mkString(", ")}\nwant ${pass.logits.take(4).mkString(", ")}")
    }

  private final case class Pass(logits: Array[Float], routerScores: Array[Float], chosen: List[Int], shares: Seq[Float])

  /** The forward pass of `tokens`, in float64 arithmetic over the file's own values: embedding,
    * one pre-norm layer of causal GQA attention turned by position, and a routed feed-forward
    * block whose two chosen experts are gated by SiLU and summed by their renormalized shares.
    */
  private def reference(values: Map[String, Array[Float]], config: ModelConfig, tokens: Array[Int]): Pass =
    val eps  = config.normEps
    val rows = tokens.length
    val x    = Array.ofDim[Float](rows, dim)
    tokens.indices.foreach(t => System.arraycopy(values("token_embd.weight"), tokens(t) * dim, x(t), 0, dim))

    val attnIn = x.map(row => rms(row, values("blk.0.attn_norm.weight"), eps))
    val base   = config.attention(0).ropeBase.toDouble
    val q = attnIn.indices.map(t => rope(matvec(values("blk.0.attn_q.weight"), heads * headDim, dim, attnIn(t)), t, heads, headDim, base))
    val k = attnIn.indices.map(t => rope(matvec(values("blk.0.attn_k.weight"), kvHeads * headDim, dim, attnIn(t)), t, kvHeads, headDim, base))
    val v = attnIn.map(row => matvec(values("blk.0.attn_v.weight"), kvHeads * headDim, dim, row))
    val attended = Array.ofDim[Float](heads * headDim)
    val group    = heads / kvHeads
    for h <- 0 until heads do
      val kvHead = h / group
      val scores = Array.tabulate(rows)(t => dot(q(rows - 1), h * headDim, k(t), kvHead * headDim, headDim) * config.attentionScale)
      val shares = softmax(scores)
      for d <- 0 until headDim do
        attended(h * headDim + d) = sumOf(rows)(t => shares(t) * v(t)(kvHead * headDim + d)).toFloat
    val projected = matvec(values("blk.0.attn_output.weight"), dim, heads * headDim, attended)
    for i <- 0 until dim do x(rows - 1)(i) += projected(i)

    val last   = x(rows - 1)
    val ffnIn  = rms(last, values("blk.0.ffn_norm.weight"), eps)
    val router = matvec(values("blk.0.ffn_gate_inp.weight"), experts, dim, ffnIn)
    val chosen = topTwo(router)
    val shares = sharesOf(router, chosen)
    val mixed  = new Array[Float](dim)
    for (expert, share) <- chosen.zip(shares) do
      val at = expert * hidden * dim
      val gated = Array.tabulate(hidden) { j =>
        val gate = dot(values("blk.0.ffn_gate_exps.weight"), at + j * dim, ffnIn, 0, dim).toFloat
        val up   = dot(values("blk.0.ffn_up_exps.weight"), at + j * dim, ffnIn, 0, dim).toFloat
        silu(gate) * up
      }
      val down = matvecAt(values("blk.0.ffn_down_exps.weight"), expert * dim * hidden, dim, hidden, gated)
      for i <- 0 until dim do mixed(i) += share * down(i)
    for i <- 0 until dim do last(i) += mixed(i)

    val finalState = rms(last, values("output_norm.weight"), eps)
    Pass(matvec(values("output.weight"), vocab, dim, finalState), router, chosen, shares)

  private def rms(x: Array[Float], gain: Array[Float], eps: Float): Array[Float] =
    val scale = (1.0 / Math.sqrt(sumOf(dim)(i => x(i).toDouble * x(i)) / dim + eps)).toFloat
    Array.tabulate(dim)(i => x(i) * scale * gain(i))

  private def matvec(w: Array[Float], rows: Int, cols: Int, x: Array[Float]): Array[Float] =
    Array.tabulate(rows)(r => sumOf(cols)(c => w(r * cols + c).toDouble * x(c)).toFloat)

  private def matvecAt(w: Array[Float], at: Int, rows: Int, cols: Int, x: Array[Float]): Array[Float] =
    Array.tabulate(rows)(r => sumOf(cols)(c => w(at + r * cols + c).toDouble * x(c)).toFloat)

  private def dot(a: Array[Float], a0: Int, b: Array[Float], b0: Int, n: Int): Double =
    sumOf(n)(i => a(a0 + i).toDouble * b(b0 + i))

  /** Adjacent pairs turned by their position: the Llama pairing of `docs/design.md`. */
  private def rope(x: Array[Float], position: Int, vectors: Int, width: Int, base: Double): Array[Float] =
    val out = x.clone()
    for v <- 0 until vectors; pair <- 0 until width / 2 do
      val frequency  = Math.pow(base, -2.0 * pair / width)
      val (cos, sin) = (Math.cos(position * frequency), Math.sin(position * frequency))
      val at         = v * width + 2 * pair
      val (first, second) = (out(at), out(at + 1))
      out(at) = (first * cos - second * sin).toFloat
      out(at + 1) = (first * sin + second * cos).toFloat
    out

  private def silu(v: Float): Float = (v / (1.0 + Math.exp(-v.toDouble))).toFloat

  private def softmax(scores: Array[Double]): Array[Double] =
    val top = scores.max
    val raw = scores.map(s => Math.exp(s.toDouble - top))
    val sum = raw.sum
    raw.map(_ / sum)

  private def topTwo(scores: Array[Float]): List[Int] =
    scores.indices.sortBy(i => (-scores(i), i)).take(used).toList

  private def sharesOf(scores: Array[Float], chosen: Seq[Int]): Seq[Float] =
    val top = chosen.map(scores).max
    val raw = chosen.map(e => Math.exp(scores(e).toDouble - top))
    val sum = raw.sum
    chosen.indices.map(i => (raw(i) / sum).toFloat)
