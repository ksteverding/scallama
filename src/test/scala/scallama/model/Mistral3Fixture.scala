package scallama.model

import scallama.Fixtures
import scallama.MadeUpGguf
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.Backend
import scallama.gguf.GgufFile
import scala.util.Using

/** A tiny mistral3 model with known weights and a slow reference in Double precision. */
private[scallama] object Mistral3Fixture:
  val dim = 8
  val heads = 2
  val kvHeads = 1
  val headDim = 4
  val ffn = 16
  val vocab = 8
  val layers = 1
  val originalContext = 4
  val temperatureScale = 0.1f
  val base = 10000f
  val factor = 2f
  val betaFast = 32f
  val betaSlow = 1f
  val eps = 1e-5f

  private def random(rows: Int, cols: Int, seed: Long): Array[Float] =
    Fixtures.randomVector(rows * cols, seed, scale = 0.4f)

  private def gain(length: Int, seed: Long): Array[Float] =
    Fixtures.randomVector(length, seed, scale = 0.3f).map(v => 0.8f + v.abs)

  private val embeddingValues = random(vocab, dim, 1L)
  private val outNormValues = gain(dim, 2L)
  private val attnNormValues = gain(dim, 3L)
  private val wqValues = random(heads * headDim, dim, 4L)
  private val wkValues = random(kvHeads * headDim, dim, 5L)
  private val wvValues = random(kvHeads * headDim, dim, 6L)
  private val woValues = random(dim, heads * headDim, 7L)
  private val ffnNormValues = gain(dim, 8L)
  private val gateValues = random(ffn, dim, 9L)
  private val upValues = random(ffn, dim, 10L)
  private val downValues = random(dim, ffn, 11L)

  private def doubles(values: Array[Float]): Array[Double] = values.map(_.toDouble)

  private val embedding = doubles(embeddingValues)
  private val outNorm = doubles(outNormValues)
  private val attnNorm = doubles(attnNormValues)
  private val wq = doubles(wqValues)
  private val wk = doubles(wkValues)
  private val wv = doubles(wvValues)
  private val wo = doubles(woValues)
  private val ffnNorm = doubles(ffnNormValues)
  private val gate = doubles(gateValues)
  private val up = doubles(upValues)
  private val down = doubles(downValues)

  private def matrix(name: String, rows: Int, cols: Int, values: Array[Float]): Tensor =
    Tensor(name, Seq(rows, cols), f32 = values.toSeq)

  private def norm(name: String, values: Array[Float]): Tensor =
    Tensor(name, Seq(values.length), f32 = values.toSeq)

  val metadata: Seq[(String, Meta)] =
    MadeUpGguf.decoderMetadata("mistral3", dim = dim, layers = layers,
      "mistral3.attention.head_count" -> Meta.Num(heads),
      "mistral3.attention.head_count_kv" -> Meta.Num(kvHeads),
      "mistral3.attention.key_length" -> Meta.Num(headDim),
      "mistral3.attention.value_length" -> Meta.Num(headDim),
      "mistral3.rope.dimension_count" -> Meta.Num(headDim),
      "mistral3.rope.freq_base" -> Meta.Real(base),
      "mistral3.rope.scaling.type" -> Meta.Str("yarn"),
      "mistral3.rope.scaling.factor" -> Meta.Real(factor),
      "mistral3.rope.scaling.original_context_length" -> Meta.Num(originalContext),
      "mistral3.rope.scaling.yarn_beta_fast" -> Meta.Real(betaFast),
      "mistral3.rope.scaling.yarn_beta_slow" -> Meta.Real(betaSlow),
      "mistral3.rope.scaling.yarn_log_multiplier" -> Meta.Real(1f),
      "mistral3.attention.temperature_scale" -> Meta.Real(temperatureScale),
      "mistral3.context_length" -> Meta.Num(16),
      "mistral3.attention.layer_norm_rms_epsilon" -> Meta.Real(eps),
    )

  val tensors: Seq[Tensor] = Seq(
    matrix("token_embd.weight", vocab, dim, embeddingValues),
    norm("output_norm.weight", outNormValues),
    norm("blk.0.attn_norm.weight", attnNormValues),
    matrix("blk.0.attn_q.weight", heads * headDim, dim, wqValues),
    matrix("blk.0.attn_k.weight", kvHeads * headDim, dim, wkValues),
    matrix("blk.0.attn_v.weight", kvHeads * headDim, dim, wvValues),
    matrix("blk.0.attn_output.weight", dim, heads * headDim, woValues),
    norm("blk.0.ffn_norm.weight", ffnNormValues),
    matrix("blk.0.ffn_gate.weight", ffn, dim, gateValues),
    matrix("blk.0.ffn_up.weight", ffn, dim, upValues),
    matrix("blk.0.ffn_down.weight", dim, ffn, downValues),
  )

  def withModel[A](run: GgufFile => A): A = MadeUpGguf.withFile(metadata, tensors)(run)

  private def frequencies: Array[Double] =
    Array.tabulate(headDim / 2) { pair =>
      val baseFreq = Math.pow(base.toDouble, -2.0 * pair / headDim)
      def boundary(turns: Float): Double =
        headDim * Math.log(originalContext / (2 * Math.PI * turns)) / (2 * Math.log(base.toDouble))
      val fast = Math.floor(boundary(betaFast)).max(0)
      val slow = Math.ceil(boundary(betaSlow)).min(headDim - 1)
      val mix = Math.min(1.0, Math.max(0.0, (pair - fast) / Math.max(slow - fast, 0.001)))
      baseFreq * (1 - mix + mix / factor)
    }

  private def rms(x: Array[Double], gain: Array[Double]): Array[Double] =
    val scale = 1.0 / math.sqrt(x.iterator.map(v => v * v).sum / x.length + eps)
    Array.tabulate(x.length)(i => x(i) * scale * gain(i))

  private def matvec(x: Array[Double], w: Array[Double], rows: Int, cols: Int): Array[Double] =
    Array.tabulate(rows)(r => (0 until cols).iterator.map(c => x(c) * w(r * cols + c)).sum)

  private def rope(x: Array[Double], position: Int, headCount: Int): Array[Double] =
    val out = x.clone()
    val freq = frequencies
    for h <- 0 until headCount; pair <- 0 until headDim / 2 do
      val angle = position * freq(pair)
      val (c, s) = (math.cos(angle), math.sin(angle))
      val a = h * headDim + 2 * pair
      val b = a + 1
      val (xa, xb) = (out(a), out(b))
      out(a) = xa * c - xb * s
      out(b) = xa * s + xb * c
    out

  private def scaleFactor(position: Int): Double =
    1.0 + temperatureScale * math.log1p((position / originalContext).toDouble)

  /** The largest error, against the slow reference, of a sequence that goes on past what is held
    * of it. The model has one layer, so what was cut away left nothing in the rows that stay.
    */
  def goingOnError(backend: Backend): Double =
    val tokens = Seq(1, 3, 0, 5, 2, 7, 4, 6, 1, 2, 5, 0, 3, 7)
    withModel { file =>
      Using.resource(Transformer(backend, file, maxBatch = 4).newSession(6, paged = false, first = 6, cuts = true, pages = false)) { going =>
        val errors = tokens.indices.map { t =>
          val got = going.eval(Input.tokens(Array(tokens(t))))
          Fixtures.relativeError(got, referenceLogits(tokens.take(t + 1), from = going.cutAway).last.map(_.toFloat))
        }
        assert(going.cutAway > originalContext, going.cutAway)
        errors.max
      }
    }

  /** Logits after each token of `tokens`, computed slowly in Double. Each sees the positions
    * from `from` on that are not behind its own.
    */
  def referenceLogits(tokens: Seq[Int], from: Int = 0): Seq[Array[Double]] =
    val n = tokens.length
    val states = Array.tabulate(n)(t => embedding.slice(tokens(t) * dim, (tokens(t) + 1) * dim))
    val queryKeyScale = 1.0 / math.sqrt(headDim)
    val normed = states.map(rms(_, attnNorm))
    val qs = normed.map(matvec(_, wq, heads * headDim, dim)).zipWithIndex.map((q, pos) => rope(q, pos, heads))
    val ks = normed.map(matvec(_, wk, kvHeads * headDim, dim)).zipWithIndex.map((k, pos) => rope(k, pos, kvHeads))
    val vs = normed.map(matvec(_, wv, kvHeads * headDim, dim))
    val scaledQs = qs.zipWithIndex.map((q, pos) => q.map(_ * scaleFactor(pos)))
    val group = heads / kvHeads
    val attn = Array.tabulate(n) { t =>
      val out = Array.fill(heads * headDim)(0.0)
      for h <- 0 until heads do
        val kv = h / group
        val seen = Math.min(from, t) to t
        val scores = seen.map { j =>
          val qOff = h * headDim
          val kOff = kv * headDim
          (0 until headDim).iterator.map(d => scaledQs(t)(qOff + d) * ks(j)(kOff + d)).sum * queryKeyScale
        }
        val top = scores.max
        val weights = scores.map(s => math.exp(s - top))
        val total = weights.sum
        for (j, w) <- seen.zip(weights.map(_ / total)) do
          val vOff = kv * headDim
          val outOff = h * headDim
          for d <- 0 until headDim do out(outOff + d) += w * vs(j)(vOff + d)
      out
    }
    val withAttn = Array.tabulate(n) { t =>
      val o = matvec(attn(t), wo, dim, heads * headDim)
      states(t).indices.map(i => states(t)(i) + o(i)).toArray
    }
    val ffns = withAttn.map { state =>
      val normed = rms(state, ffnNorm)
      val g = matvec(normed, gate, ffn, dim)
      val u = matvec(normed, up, ffn, dim)
      val hidden = Array.tabulate(ffn)(i => g(i) / (1.0 + math.exp(-g(i))) * u(i))
      val downOut = matvec(hidden, down, dim, ffn)
      state.indices.map(i => state(i) + downOut(i)).toArray
    }
    ffns.toSeq.map { state =>
      val finalState = rms(state, outNorm)
      matvec(finalState, embedding, vocab, dim)
    }
