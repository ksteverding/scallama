package scallama

import java.lang.foreign.ValueLayout
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.gguf.{GgmlType, GgufFile}
import scala.util.Random

/** A made-up small model of the family `qwen35moe`: three layers of linear attention and one of
  * gated attention, each with eight routed experts and a shared one, and behind them, where a
  * file has it, a prediction layer that the engine leaves alone.
  *
  * @param down   the format of the routed experts' down matrices
  * @param merged whether the products of one input are stored as one tensor, as newer converters do
  */
private[scallama] final case class Qwen35MoeFixture(down: GgmlType = GgmlType.Q6_K, prediction: Boolean = true, merged: Boolean = false):
  import Qwen35MoeFixture.*

  val metadata: Seq[(String, Meta)] = Seq(
    "block_count" -> Meta.Num(Layers + (if prediction then 1 else 0)),
    "nextn_predict_layers" -> Meta.Num(if prediction then 1 else 0),
    "context_length" -> Meta.Num(1024),
    "embedding_length" -> Meta.Num(Dim),
    // Files of the family give no width of dense blocks, or 0.
    "feed_forward_length" -> Meta.Num(0),
    "attention.head_count" -> Meta.Num(Heads),
    "attention.head_count_kv" -> Meta.Num(1),
    "attention.key_length" -> Meta.Num(HeadDim),
    "attention.value_length" -> Meta.Num(HeadDim),
    "attention.layer_norm_rms_epsilon" -> Meta.Real(1e-6f),
    "rope.freq_base" -> Meta.Real(10000f),
    "rope.dimension_count" -> Meta.Num(HeadDim / 4),
    "rope.dimension_sections" -> Meta.Ints(Seq(6, 5, 5, 0)),
    "full_attention_interval" -> Meta.Num(4),
    "ssm.state_size" -> Meta.Num(StateDim),
    "ssm.group_count" -> Meta.Num(KeyHeads),
    "ssm.time_step_rank" -> Meta.Num(ValueHeads),
    "ssm.inner_size" -> Meta.Num(ValueDim),
    "ssm.conv_kernel" -> Meta.Num(Taps),
    "expert_count" -> Meta.Num(Experts),
    "expert_used_count" -> Meta.Num(Used),
    "expert_feed_forward_length" -> Meta.Num(Dim),
    "expert_shared_feed_forward_length" -> Meta.Num(SharedWidth),
  ).map((key, value) => s"qwen35moe.$key" -> value) :+ ("general.architecture" -> Meta.Str("qwen35moe"))

  val tensors: Seq[Tensor] =
    val random = Random(911)
    def values(n: Int, sd: Double) = Vector.fill(n)((sd * random.nextGaussian()).toFloat)
    def matrix(name: String, rows: Int, cols: Int, sd: Double = 0.06) = Tensor(name + ".weight", Seq(rows, cols), f32 = values(rows * cols, sd))
    def gain(name: String, width: Int) = Tensor(name + ".weight", Seq(width), f32 = values(width, 0.1).map(_ + 1f))
    def packed(name: String, tpe: GgmlType, dims: Int*) =
      val t = ExpertFixture.quantized(name + ".weight", IArray(dims*), tpe, random.nextLong())
      Tensor(t.name, dims, tpe, raw = t.data.toArray(ValueLayout.JAVA_BYTE).toIndexedSeq)
    def pair(first: Tensor, second: Tensor, as: String): Seq[Tensor] =
      if merged then Seq(Tensor(as, Seq(first.dims.head + second.dims.head, Dim), f32 = first.f32 ++ second.f32)) else Seq(first, second)
    def layer(l: Int): Seq[Tensor] =
      val p = s"blk.$l."
      val mixer =
        if l >= Layers || (l + 1) % 4 == 0 then Seq(
          matrix(p + "attn_q", 2 * Heads * HeadDim, Dim), matrix(p + "attn_k", HeadDim, Dim), matrix(p + "attn_v", HeadDim, Dim),
          matrix(p + "attn_output", Dim, Heads * HeadDim), gain(p + "attn_q_norm", HeadDim), gain(p + "attn_k_norm", HeadDim))
        else
          pair(matrix(p + "attn_qkv", 2 * KeyHeads * StateDim + ValueDim, Dim), matrix(p + "attn_gate", ValueDim, Dim), p + "attn_qkv_gate.weight") ++
            pair(matrix(p + "ssm_beta", ValueHeads, Dim), matrix(p + "ssm_alpha", ValueHeads, Dim), p + "ssm_beta_alpha.weight") ++ Seq(
              matrix(p + "ssm_conv1d", 2 * KeyHeads * StateDim + ValueDim, Taps, 0.5), Tensor(p + "ssm_dt.bias", Seq(ValueHeads), f32 = values(ValueHeads, 0.5)),
              Tensor(p + "ssm_a", Seq(ValueHeads), f32 = Vector.tabulate(ValueHeads)(h => -0.2f - 0.3f * h)), gain(p + "ssm_norm", StateDim),
              matrix(p + "ssm_out", Dim, ValueDim))
      // Published files store the experts of the prediction layer as Q4_0 beside Q4_K ones of the model.
      val (in, out) = if l < Layers then (GgmlType.Q4_K, down) else (GgmlType.Q4_0, GgmlType.Q4_0)
      val feed = Seq(matrix(p + "ffn_gate_inp", Experts, Dim, 0.2),
        packed(p + "ffn_gate_exps", in, Experts, Dim, Dim), packed(p + "ffn_up_exps", in, Experts, Dim, Dim),
        packed(p + "ffn_down_exps", out, Experts, Dim, Dim),
        packed(p + "ffn_gate_shexp", GgmlType.Q4_K, SharedWidth, Dim), packed(p + "ffn_up_shexp", GgmlType.Q4_K, SharedWidth, Dim),
        packed(p + "ffn_down_shexp", GgmlType.Q6_K, Dim, SharedWidth), packed(p + "ffn_gate_inp_shexp", GgmlType.F16, Dim))
      Seq(gain(p + "attn_norm", Dim), gain(p + "post_attention_norm", Dim)) ++ mixer ++ feed
    val head = Seq(matrix("token_embd", Vocabulary, Dim, 1), gain("output_norm", Dim), matrix("output", Vocabulary, Dim))
    // The prediction layer comes last, so that the model's own tensors are the same with and without it.
    val own = head ++ (0 until Layers).flatMap(layer)
    if !prediction then own
    else own ++ layer(Layers) ++ Seq(matrix(s"blk.$Layers.nextn.eh_proj", Dim, 2 * Dim), gain(s"blk.$Layers.nextn.enorm", Dim))

  def withFile[A](run: GgufFile => A): A = MadeUpGguf.withFile(metadata, tensors)(run)

private[scallama] object Qwen35MoeFixture:
  val Layers      = 4
  val Dim         = 256
  val Heads       = 2
  val HeadDim     = 128
  val StateDim    = 32
  val KeyHeads    = 2
  val ValueHeads  = 4
  val ValueDim    = ValueHeads * StateDim
  val Taps        = 4
  val Experts     = 8
  val Used        = 2
  val SharedWidth = 512
  val Vocabulary  = 32
