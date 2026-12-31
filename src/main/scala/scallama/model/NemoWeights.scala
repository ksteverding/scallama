package scallama.model

import scallama.model.NemoConfig.StreamCount
import scallama.backend.{Backend, LatentExperts}
import java.lang.foreign.Arena
import scallama.gguf.{Dequant, GgmlType, GgufFile, Recode, TensorInfo}

/** The text decoder of NemoChonk. A layer has a mixer and possibly a feed-forward block. The
  * file gives each of them its own weights to read from and write to the residual streams.
  */
private[model] final class NemoWeights[B <: Backend & Singleton](val backend: B, file: GgufFile, config: ModelConfig, val shape: NemoConfig):
  import backend.Weight
  import config.dim

  private val ops = backend.nemoOps.get
  ops.check(config.attention.head.headDim, config.trainedContext)
  val delta = config.delta.get
  val index = config.indexer.get
  val experts = config.experts.get
  // A Transformer can also be built directly, without the engine's file checks.
  if backend.cudaOrdinal.isDefined then shape.checkCudaExperts(file)
  private def selectionBias(l: Int) = file.tensor(s"blk.$l.exp_probs_b.bias")
  for l <- shape.routed.indices if shape.routed(l) > 0 do
    val bias = selectionBias(l)
    require(Dequant.all(bias).forall(_.isFinite), s"$bias must be finite")
  val head: Weight = backend.weight(file.tensor("hc_head_read.weight"))

  final case class Read(weights: Weight, norm: Weight)
  final case class Streams(read: Read, mix: Weight, write: Weight)
  final case class Projections(q: Weight, k: Weight, v: Weight, out: Weight)
  sealed trait Mixer
  final case class Recurrent(slot: Int, project: Projections, gate: Weight, alpha: Weight, beta: Weight, rule: backend.DeltaWeights) extends Mixer
  final case class Norm(gain: Weight, bias: Weight)
  final case class Attention(slot: Int, project: Projections, queryNorm: Norm, keyNorm: Norm, query: Weight, key: Weight, scores: Weight) extends Mixer
  final case class Routed(read: Read, router: Weight, compress: Weight, expand: Weight, norm: Weight, products: LatentExperts[backend.Buf])
  final case class FeedForward(streams: Streams, hidden: Int, up: Weight, down: Weight, routed: Option[Routed])

  final class Layer(l: Int):
    private def tensor(name: String, dims: Int*): TensorInfo =
      val suffix = if name.endsWith(".bias") then name else s"$name.weight"
      val t = file.tensor(s"blk.$l.$suffix")
      require(t.shape.sameElements(dims), s"unexpected shape of $t, expected ${dims.mkString("×")}")
      t

    private def w(name: String, dims: Int*): Weight = backend.weight(tensor(name, dims*))
    /** A matrix that its operation reads as floats. */
    private def floats(name: String, dims: Int*): Weight =
      val stored = tensor(name, dims*)
      backend.weight(if NemoWeights.floats(stored) then Recode(stored, _ == GgmlType.F32, Arena.ofAuto()) else stored)
    private def streams(block: String) = Streams(Read(w(s"hc_${block}_read", StreamCount), w(s"${block}_norm", dim)),
      floats(s"hc_${block}_mix", StreamCount, StreamCount), w(s"hc_${block}_write", StreamCount))
    private def norm(name: String, width: Int) = Norm(w(name, width), w(s"$name.bias", width))
    private def project(q: Int, k: Int, v: Int, out: Int) =
      Projections(w("attn_q", q, dim), w("attn_k", k, dim), w("attn_v", v, dim), w("attn_output", dim, out))

    val input = streams("attn")
    private val before = config.recurrent.take(l).count(identity)
    val mixer: Mixer =
      if config.recurrent(l) then
        import delta.{keyDim, valueDim, valueHeads, updates}
        Recurrent(before, project(keyDim, keyDim * updates, valueDim * updates, valueDim), w("attn_gate", valueDim, dim),
          w("ssm_alpha", valueHeads, dim), w("ssm_beta", updates * valueHeads, dim),
          backend.DeltaWeights(floats("ssm_conv1d", delta.mixedDim, delta.kernel), w("ssm_dt.bias", valueHeads),
            w("ssm_a", valueHeads), w("ssm_norm", valueDim)))
      else
        val width = config.attention(l).headDim
        val q = width * config.heads
        Attention(l - before, project(q, width, width, q), norm("indexer.q_norm", dim), norm("indexer.k_norm", index.headDim),
          w("indexer.attn_q_b", index.heads * index.headDim, dim), w("indexer.attn_k", index.headDim, dim), floats("indexer.proj", index.heads, dim))

    private val hidden = shape.dense(l).max(shape.routed(l))
    val feed = Option.when(hidden > 0) {
      val routed = Option.when(shape.routed(l) > 0) {
        val latent = shape.latent
        val count = experts.count
        Routed(Read(w("hc_moe_read", StreamCount), w("ffn_pre_exp_norm", dim)), floats("ffn_gate_inp", count, dim),
          w("ffn_latent_down", latent, dim), w("ffn_latent_up", dim, latent), w("ffn_routed_norm", latent),
          ops.register(file.tensor(s"blk.$l.ffn_up_exps.weight"), file.tensor(s"blk.$l.ffn_down_exps.weight"),
            backend.weight(selectionBias(l)), experts.used, config.expertRouting))
      }
      val suffix = if routed.isDefined then "_shexp" else ""
      FeedForward(streams("ffn"), hidden, w(s"ffn_up$suffix", hidden, dim), w(s"ffn_down$suffix", dim, hidden), routed)
    }

    def batched: Seq[Weight] =
      val projections = mixer match
        case r: Recurrent => Seq(r.project.q, r.project.k, r.project.v, r.project.out, r.gate, r.alpha, r.beta)
        case a: Attention => Seq(a.project.q, a.project.k, a.project.v, a.project.out, a.query, a.key, a.scores)
      projections ++ feed.toSeq.flatMap(f => Seq(f.up, f.down) ++ f.routed.toSeq.flatMap(r => Seq(r.compress, r.expand)))

  val layers = IArray.tabulate(config.layers)(Layer(_))

private[model] object NemoWeights:
  /** Whether `t` is a matrix that is loaded as F32, whatever format the file stores it in: the
    * convolution of a recurrent layer and the router, and the small tables of the streams and
    * of the index, which may also stay BF16.
    */
  def floats(t: TensorInfo): Boolean =
    def named(ends: String*) = ends.exists(end => t.name.endsWith(s"$end.weight"))
    named(".ssm_conv1d", ".ffn_gate_inp") || (t.tpe != GgmlType.BF16 && named("_mix", ".indexer.proj"))
