package scallama.model

import scallama.backend.{Backend, MambaWeights, SquaredExperts}
import scallama.gguf.{Dequant, GgufFile}

/** LightningConfig checks the whole directory before placement. Each branch has the one norm
  * that comes before it.
  *
  * @param predictor the number of the prediction block in the file, or 0 for the target's blocks
  */
private[model] final class LightningWeights[B <: Backend & Singleton](val backend: B, file: GgufFile, config: ModelConfig, val shape: LightningConfig, predictor: Int = 0):
  import backend.{Buf, Weight}

  sealed trait Branch:
    def norm: Weight
    def batched: Seq[Weight]

  final case class Mamba(norm: Weight, slot: Int, input: Weight, rule: MambaWeights[Weight], output: Weight) extends Branch:
    def batched: Seq[Weight] = Seq(input, output)

  final case class Attention(norm: Weight, q: Weight, k: Weight, v: Weight, output: Weight) extends Branch:
    def batched: Seq[Weight] = Seq(q, k, v, output)

  final case class Latent(compress: Weight, expand: Weight)

  final case class Experts(norm: Weight, router: Weight, products: SquaredExperts[Buf, Weight],
      up: Weight, down: Weight, latent: Option[Latent] = None) extends Branch:
    def batched: Seq[Weight] = Seq(up, down) ++ latent.toSeq.flatMap(l => Seq(l.compress, l.expand))

  val layers = IArray.tabulate[Branch](config.layers) { l =>
    // The prediction block holds its attention and its experts under one number, each with a norm.
    def tensor(name: String) = file.tensor(s"blk.${if predictor > 0 then predictor else l}.$name")
    def w(name: String) = backend.weight(tensor(name))
    val norm = w(if predictor > 0 && shape.blocks(l) == LightningBlock.Experts then "post_attention_norm.weight" else "attn_norm.weight")
    shape.blocks(l) match
      case LightningBlock.Mamba(slot) =>
        val rule = MambaWeights(w("ssm_conv1d.weight"), w("ssm_conv1d.bias"), w("ssm_dt.bias"), w("ssm_a"), w("ssm_d"), w("ssm_norm.weight"))
        Mamba(norm, slot, w("ssm_in.weight"), rule, w("ssm_out.weight"))
      case LightningBlock.Attention =>
        Attention(norm, w("attn_q.weight"), w("attn_k.weight"), w("attn_v.weight"), w("attn_output.weight"))
      case LightningBlock.Experts =>
        val correction = tensor("exp_probs_b.bias")
        // LightningConfig has checked the target's. This block's are read only where it drafts.
        require(predictor == 0 || Dequant.all(correction).forall(_.isFinite), s"${correction.name} must be finite")
        val products = backend.squaredExperts(tensor("ffn_up_exps.weight"), tensor("ffn_down_exps.weight"),
          correction, config.experts.get.used, config.expertRouting)
        val projections = shape.latent.map(_ => Latent(w("ffn_latent_down.weight"), w("ffn_latent_up.weight")))
        Experts(norm, w("ffn_gate_inp.weight"), products, w("ffn_up_shexp.weight"),
          backend.uncapped(w("ffn_down_shexp.weight")), projections)
  }

  def batched: Seq[Seq[Weight]] = layers.toSeq.map(_.batched)
