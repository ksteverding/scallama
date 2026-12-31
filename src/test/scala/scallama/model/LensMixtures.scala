package scallama.model

import scala.util.Random
import scallama.MadeUpGguf
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.gguf.GgufFile

/** Two routed layers so the lens reads an intermediate state as well as the final one. */
private[model] object LensMixtures:
  import MixtralFixture.*

  private val (base, first, _) = build(23)
  private val (_, second, _) = build(29)
  private val tensors = first ++ second.collect {
    case t if t.name.startsWith("blk.0.") => t.copy(name = t.name.replace("blk.0.", "blk.1."))
  }

  private def metadata(arch: Architecture): Seq[(String, Meta)] =
    base.map {
      case ("general.architecture", _) => "general.architecture" -> Meta.Str(arch.id)
      case ("llama.block_count", _)    => s"${arch.id}.block_count" -> Meta.Num(2)
      case (key, value)               => key.replace("llama.", s"${arch.id}.") -> value
    } :+ (s"${arch.id}.expert_feed_forward_length" -> Meta.Num(hidden))

  def qwen3(run: GgufFile => Unit): Unit =
    val gains = for l <- 0 until 2; part <- Seq("q", "k") yield
      Tensor(s"blk.$l.attn_${part}_norm.weight", Seq(headDim), f32 = Seq.fill(headDim)(1f))
    MadeUpGguf.withFile(metadata(Architecture.Qwen3Moe), tensors ++ gains)(run)

  def gptOss(run: GgufFile => Unit): Unit =
    val header = metadata(Architecture.GptOss) :+ ("gpt-oss.attention.sliding_window" -> Meta.Num(4))
    val weights = tensors.map(t => t.copy(name = t.name.replace("ffn_norm", "post_attention_norm")))
    val random = Random(31)
    val offsets = (0 until 2).flatMap { l =>
      def tensor(name: String, dims: Int*): Tensor =
        Tensor(s"blk.$l.$name", dims, f32 = Seq.fill(dims.product)((random.nextGaussian() * 0.1).toFloat))
      Seq(
        tensor("attn_sinks.weight", heads),
        tensor("attn_q.bias", heads * headDim), tensor("attn_k.bias", kvHeads * headDim),
        tensor("attn_v.bias", kvHeads * headDim), tensor("attn_output.bias", dim),
        tensor("ffn_gate_inp.bias", experts), tensor("ffn_gate_exps.bias", experts, hidden),
        tensor("ffn_up_exps.bias", experts, hidden), tensor("ffn_down_exps.bias", experts, dim),
      )
    }
    MadeUpGguf.withFile(header, weights ++ offsets)(run)
