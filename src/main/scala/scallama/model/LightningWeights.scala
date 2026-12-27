package scallama.model

import scallama.backend.{Backend, MambaWeights, SquaredExperts}
import scallama.gguf.GgufFile

/** LightningConfig checks the whole directory before placement. Each branch owns
  * its block's only pre-norm, including the expert branch.
  */
private[model] final class LightningWeights[B <: Backend & Singleton](val backend: B, file: GgufFile, config: ModelConfig, val shape: LightningConfig):
  import backend.{Buf, Weight}

  sealed trait Branch:
    def norm: Weight
    def batched: Seq[Weight]

  final case class Mamba(norm: Weight, slot: Int, input: Weight, rule: MambaWeights[Weight], output: Weight) extends Branch:
    def batched: Seq[Weight] = Seq(input, output)

  final case class Attention(norm: Weight, q: Weight, k: Weight, v: Weight, output: Weight) extends Branch:
    def batched: Seq[Weight] = Seq(q, k, v, output)

  final case class Experts(norm: Weight, router: Weight, products: SquaredExperts[Buf, Weight], up: Weight, down: Weight) extends Branch:
    def batched: Seq[Weight] = Seq(up, down)

  val layers = IArray.tabulate[Branch](config.layers) { l =>
    def tensor(name: String) = file.tensor(s"blk.$l.$name")
    def w(name: String) = backend.weight(tensor(name))
    val norm = w("attn_norm.weight")
    shape.blocks(l) match
      case LightningBlock.Mamba(slot) =>
        val rule = MambaWeights(w("ssm_conv1d.weight"), w("ssm_conv1d.bias"), w("ssm_dt.bias"), w("ssm_a"), w("ssm_d"), w("ssm_norm.weight"))
        Mamba(norm, slot, w("ssm_in.weight"), rule, w("ssm_out.weight"))
      case LightningBlock.Attention =>
        Attention(norm, w("attn_q.weight"), w("attn_k.weight"), w("attn_v.weight"), w("attn_output.weight"))
      case LightningBlock.Experts =>
        val products = backend.squaredExperts(tensor("ffn_up_exps.weight"), tensor("ffn_down_exps.weight"),
          tensor("exp_probs_b.bias"), config.experts.get.used, config.expertRouting)
        Experts(norm, w("ffn_gate_inp.weight"), products, w("ffn_up_shexp.weight"), w("ffn_down_shexp.weight"))
  }

  def batched: Seq[Seq[Weight]] = layers.toSeq.map(_.batched)
