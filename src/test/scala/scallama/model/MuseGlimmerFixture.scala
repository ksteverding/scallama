package scallama.model

import scallama.{Fixtures, MadeUpGguf}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.gguf.GgufFile

/** A tiny Muse Glimmer model with known weights and a slow reference in Double precision. */
private[scallama] object MuseGlimmerFixture:
  val dim = 8
  val heads = 2
  val kvHeads = 1
  val headDim = 4
  val ffn = 12
  val vocab = 8
  val layers = 4
  val context = 32
  val window = 3
  val windowPattern = Seq(1, 1, 1, 0)
  val base = 10000f
  val eps = 1e-5f
  val postEps = 1e-8f
  val logitScale = 0.1961161345243454f
  val logitSoftCap = 20f

  /** A prompt of more tokens than a pass gives logits for, which a pass therefore reads as a prompt and not as steps. */
  object LongPrompt:
    val context = 64
    val tokens: Seq[Int] = Seq.tabulate(40)(i => (i * 5 + i / 3) % vocab)

  private def random(rows: Int, cols: Int, seed: Long, scale: Float = 0.4f): Array[Float] =
    Fixtures.randomVector(rows * cols, seed, scale)

  private def gain(length: Int, seed: Long): Array[Float] =
    Fixtures.randomVector(length, seed, scale = 0.3f).map(v => 0.8f + v.abs)

  final class Layer(random: java.util.Random, l: Int):
    private def values(n: Int, scale: Float): Array[Float] = Array.fill(n)((random.nextGaussian() * scale).toFloat)
    private def gains(n: Int): Array[Float] = Array.fill(n)((0.5 + random.nextDouble()).toFloat)
    def name(part: String) = s"blk.$l.$part.weight"
    val entries = scala.collection.mutable.LinkedHashMap.empty[String, (Seq[Int], Array[Float])]
    private def add(part: String, dims: Seq[Int], data: Array[Float]): Array[Float] =
      entries(name(part)) = (dims, data)
      data

    val attnNorm = add("attn_norm", Seq(dim), gains(dim))
    val q = add("attn_q", Seq(heads * headDim, dim), values(heads * headDim * dim, 0.15f))
    val k = add("attn_k", Seq(kvHeads * headDim, dim), values(kvHeads * headDim * dim, 0.15f))
    val v = add("attn_v", Seq(kvHeads * headDim, dim), values(kvHeads * headDim * dim, 0.15f))
    val qNorm = add("attn_q_norm", Seq(headDim), gains(headDim))
    val kNorm = add("attn_k_norm", Seq(headDim), gains(headDim))
    val gate = add("attn_gate", Seq(heads * headDim, dim), values(heads * headDim * dim, 0.15f))
    val o = add("attn_output", Seq(dim, heads * headDim), values(dim * heads * headDim, 0.15f))
    val postAttn = add("post_attention_norm", Seq(dim), gains(dim))
    val ffnNorm = add("ffn_norm", Seq(dim), gains(dim))
    val ffnGate = add("ffn_gate", Seq(ffn, dim), values(ffn * dim, 0.15f))
    val ffnUp = add("ffn_up", Seq(ffn, dim), values(ffn * dim, 0.15f))
    val ffnDown = add("ffn_down", Seq(dim, ffn), values(dim * ffn, 0.15f))
    val postFfn = add("post_ffw_norm", Seq(dim), gains(dim))

  final class ModelFixture(seed: Long = 17L, context: Int = MuseGlimmerFixture.context):
    private val rng = new java.util.Random(seed)
    private val f32 = scala.collection.mutable.LinkedHashMap.empty[String, (Seq[Int], Array[Float])]
    private def add(name: String, dims: Seq[Int], data: Array[Float]): Array[Float] =
      f32(name) = (dims, data)
      data

    val embedding = add("token_embd.weight", Seq(vocab, dim), Array.fill(vocab * dim)((rng.nextGaussian() * 0.5).toFloat))
    val outNorm = add("output_norm.weight", Seq(dim), Array.fill(dim)((0.5 + rng.nextDouble()).toFloat))
    val output = add("output.weight", Seq(vocab, dim), Array.fill(vocab * dim)((rng.nextGaussian() * 20f).toFloat))
    val layerWeights = (0 until layers).map(l => Layer(rng, l))
    layerWeights.foreach(_.entries.foreach((name, entry) => f32(name) = entry))

    def metadata: Seq[(String, Meta)] = Seq(
      "general.architecture" -> Meta.Str("muse-glimmer"),
      "muse-glimmer.block_count" -> Meta.Num(layers),
      "muse-glimmer.context_length" -> Meta.Num(context),
      "muse-glimmer.embedding_length" -> Meta.Num(dim),
      "muse-glimmer.feed_forward_length" -> Meta.Num(ffn),
      "muse-glimmer.attention.head_count" -> Meta.Num(heads),
      "muse-glimmer.attention.head_count_kv" -> Meta.Num(kvHeads),
      "muse-glimmer.attention.key_length" -> Meta.Num(headDim),
      "muse-glimmer.attention.value_length" -> Meta.Num(headDim),
      "muse-glimmer.attention.layer_norm_rms_epsilon" -> Meta.Real(eps),
      "muse-glimmer.attention.sliding_window" -> Meta.Num(window),
      "muse-glimmer.attention.sliding_window_pattern" -> Meta.Ints(windowPattern),
      "muse-glimmer.rope.freq_base" -> Meta.Real(base),
      "muse-glimmer.final_logit_softcapping" -> Meta.Real(logitSoftCap),
      "muse-glimmer.logit_scale" -> Meta.Real(logitScale),
    )

    def tensors: Seq[Tensor] = f32.toSeq.map { (name, entry) =>
      val (dims, data) = entry
      Tensor(name, dims, f32 = data.toSeq)
    }

    def withModel[A](run: GgufFile => A): A = MadeUpGguf.withFile(metadata, tensors)(run)

    private def d(values: Array[Float]): Array[Double] = values.map(_.toDouble)

    private def rms(x: Array[Double], gain: Option[Array[Double]], epsilon: Double): Array[Double] =
      val scale = 1.0 / Math.sqrt(x.iterator.map(v => v * v).sum / x.length + epsilon)
      gain.fold(Array.tabulate(x.length)(i => x(i) * scale))(g => Array.tabulate(x.length)(i => x(i) * scale * g(i)))

    private def matvec(x: Array[Double], w: Array[Float], rows: Int, cols: Int): Array[Double] =
      Array.tabulate(rows)(r => (0 until cols).iterator.map(c => x(c) * w(r * cols + c)).sum)

    private def plus(a: Array[Double], b: Array[Double]): Array[Double] = Array.tabulate(a.length)(i => a(i) + b(i))

    private def silu(v: Double): Double = v / (1.0 + Math.exp(-v))

    private def normHeads(x: Array[Double], gain: Array[Double], heads: Int): Array[Double] =
      val out = new Array[Double](x.length)
      for h <- 0 until heads do
        val from = h * headDim
        val scale = 1.0 / Math.sqrt((0 until headDim).map(d => x(from + d) * x(from + d)).sum / headDim + eps)
        for d <- 0 until headDim do out(from + d) = x(from + d) * scale * gain(d)
      out

    private def rope(x: Array[Double], position: Int, heads: Int): Array[Double] =
      val out = x.clone()
      for h <- 0 until heads; i <- 0 until headDim / 2 do
        val angle = position * Math.pow(base.toDouble, -2.0 * i / headDim)
        val (cos, sin) = (Math.cos(angle), Math.sin(angle))
        val at = h * headDim + 2 * i
        val (a, b) = (out(at), out(at + 1))
        out(at) = a * cos - b * sin
        out(at + 1) = a * sin + b * cos
      out

    def referenceLogits(tokens: Seq[Int]): Seq[Array[Double]] =
      val embeddings = (0 until vocab).map(t => d(f32("token_embd.weight")._2.slice(t * dim, (t + 1) * dim)))
      val layersData = layerWeights
      var states = tokens.map { t => rms(embeddings(t), None, eps.toDouble) }.toIndexedSeq
      for l <- 0 until layers do
        val layer = layersData(l)
        val normalized = states.map(x => rms(x, Some(d(layer.attnNorm)), eps.toDouble))
        val qs = normalized.zipWithIndex.map { (n, t) =>
          val q = normHeads(matvec(n, layer.q, heads * headDim, dim), d(layer.qNorm), heads)
          if windowPattern(l) != 0 then rope(q, t, heads) else q
        }
        val ks = normalized.zipWithIndex.map { (n, t) =>
          val k = normHeads(matvec(n, layer.k, kvHeads * headDim, dim), d(layer.kNorm), kvHeads)
          if windowPattern(l) != 0 then rope(k, t, kvHeads) else k
        }
        val vs = normalized.map(n => matvec(n, layer.v, kvHeads * headDim, dim))
        val gates = normalized.map(n => matvec(n, layer.gate, heads * headDim, dim))
        val attended = states.indices.map { t =>
          val out = new Array[Double](heads * headDim)
          val start = if windowPattern(l) != 0 then Math.max(0, t + 1 - window) else 0
          for h <- 0 until heads do
            val kv = h / (heads / kvHeads)
            val scores = (start to t).map { j =>
              (0 until headDim).map(dd => qs(t)(h * headDim + dd) * ks(j)(kv * headDim + dd)).sum / Math.sqrt(headDim)
            }
            val top = scores.max
            val weights = scores.map(s => Math.exp(s - top))
            val total = weights.sum
            for dd <- 0 until headDim do
              out(h * headDim + dd) = (scores.indices.map(jj => weights(jj) * vs(start + jj)(kv * headDim + dd)).sum / total) *
                (1.0 / (1.0 + Math.exp(-gates(t)(h * headDim + dd))))
          out
        }
        val withAttention = states.indices.map { t =>
          val projected = matvec(attended(t), layer.o, dim, heads * headDim)
          plus(states(t), rms(projected, Some(d(layer.postAttn)), postEps.toDouble))
        }
        states = withAttention.indices.map { t =>
          val normalizedFfn = rms(withAttention(t), Some(d(layer.ffnNorm)), eps.toDouble)
          val gate = matvec(normalizedFfn, layer.ffnGate, ffn, dim)
          val up = matvec(normalizedFfn, layer.ffnUp, ffn, dim)
          val hidden = gate.indices.map(i => silu(gate(i)) * up(i)).toArray
          val down = matvec(hidden, layer.ffnDown, dim, ffn)
          plus(withAttention(t), rms(down, Some(d(layer.postFfn)), postEps.toDouble))
        }
      states.map { state =>
        val normed = rms(state, Some(d(outNorm)), eps.toDouble)
        val logits = matvec(normed, output, vocab, dim)
        logits.map(v => logitSoftCap * Math.tanh(v * logitScale / logitSoftCap))
      }
