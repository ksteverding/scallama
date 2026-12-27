package scallama

import java.lang.foreign.Arena
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.gguf.{GgmlType, GgufFile}
import scala.util.{Random, Using}

/** A short convolution and an attention layer with dense blocks, then one of each with
  * sigmoid-routed experts. The word table also projects the output. A vocabulary of letters
  * lets the scheduler draft from the text of its requests.
  */
private[scallama] final case class Lfm2MoeFixture(gating: Option[Int] = Some(2), packedDense: Boolean = false):
  import Lfm2MoeFixture.*

  val metadata: Seq[(String, Meta)] = Seq(
    "general.architecture" -> Meta.Str("lfm2moe"),
    "lfm2moe.block_count" -> Meta.Num(Layers),
    "lfm2moe.context_length" -> Meta.Num(Context),
    "lfm2moe.embedding_length" -> Meta.Num(Dim),
    "lfm2moe.feed_forward_length" -> Meta.Num(DenseWidth),
    "lfm2moe.attention.head_count" -> Meta.Num(Heads),
    "lfm2moe.attention.head_count_kv" -> Meta.Ints(HeadCountKv),
    "lfm2moe.attention.layer_norm_rms_epsilon" -> Meta.Real(Eps),
    "lfm2moe.rope.freq_base" -> Meta.Real(10000f),
    "lfm2moe.shortconv.l_cache" -> Meta.Num(Taps),
    "lfm2moe.expert_count" -> Meta.Num(Experts),
    "lfm2moe.expert_used_count" -> Meta.Num(Used),
    "lfm2moe.expert_feed_forward_length" -> Meta.Num(ExpertWidth),
    "lfm2moe.leading_dense_block_count" -> Meta.Num(DenseLayers),
    "tokenizer.ggml.model" -> Meta.Str("gpt2"),
    "tokenizer.ggml.tokens" -> Meta.Strings(Letters.map(_.toString).toSeq),
    "tokenizer.ggml.token_type" -> Meta.Ints(Seq.fill(Vocabulary)(1)),
    "tokenizer.ggml.eos_token_id" -> Meta.Num(Vocabulary - 1),
  ) ++ gating.toSeq.map(code => "lfm2moe.expert_gating_func" -> Meta.Num(code))

  lazy val tensors: Seq[Tensor] = Using.resource(Arena.ofConfined()) { arena =>
    val random = Random(9041)
    def values(n: Int, sd: Double) = Vector.fill(n)((sd * random.nextGaussian()).toFloat)
    def matrix(name: String, rows: Int, cols: Int, sd: Double = 0.18) =
      Tensor(name + ".weight", Seq(rows, cols), f32 = values(rows * cols, sd))
    def packed(name: String, tpe: GgmlType, dims: Int*) =
      ExpertFixture.stored(ExpertFixture.quantized(name + ".weight", IArray(dims*), tpe, random.nextLong(), arena)).head
    def gain(name: String, width: Int) = Tensor(name + ".weight", Seq(width), f32 = values(width, 0.1).map(_ + 1f))

    def layer(l: Int): Seq[Tensor] =
      val p = s"blk.$l."
      val mixer =
        if HeadCountKv(l) == 0 then Seq(
          matrix(p + "shortconv.in_proj", 3 * Dim, Dim),
          matrix(p + "shortconv.conv", Dim, Taps, 0.4),
          matrix(p + "shortconv.out_proj", Dim, Dim))
        else Seq(
          matrix(p + "attn_q", Heads * HeadDim, Dim),
          matrix(p + "attn_k", KvHeads * HeadDim, Dim),
          matrix(p + "attn_v", KvHeads * HeadDim, Dim),
          matrix(p + "attn_output", Dim, Heads * HeadDim),
          gain(p + "attn_q_norm", HeadDim),
          gain(p + "attn_k_norm", HeadDim))
      val feed =
        if l >= DenseLayers then Seq(
          matrix(p + "ffn_gate_inp", Experts, Dim, 0.1),
          packed(p + "ffn_gate_exps", GgmlType.Q4_K, Experts, ExpertWidth, Dim),
          packed(p + "ffn_up_exps", GgmlType.Q4_K, Experts, ExpertWidth, Dim),
          packed(p + "ffn_down_exps", GgmlType.Q6_K, Experts, Dim, ExpertWidth),
          Tensor(p + "exp_probs_b.bias", Seq(Experts), f32 = SelectionBias))
        else if packedDense then Seq(
          packed(p + "ffn_gate", GgmlType.Q4_K, DenseWidth, Dim),
          packed(p + "ffn_up", GgmlType.Q4_K, DenseWidth, Dim),
          packed(p + "ffn_down", GgmlType.Q8_0, Dim, DenseWidth))
        else Seq(
          matrix(p + "ffn_gate", DenseWidth, Dim),
          matrix(p + "ffn_up", DenseWidth, Dim),
          matrix(p + "ffn_down", Dim, DenseWidth))
      Seq(gain(p + "attn_norm", Dim), gain(p + "ffn_norm", Dim)) ++ mixer ++ feed

    Seq(matrix("token_embd", Vocabulary, Dim, 0.35), gain("token_embd_norm", Dim)) ++ (0 until Layers).flatMap(layer)
  }

  def withFile[A](run: GgufFile => A): A = MadeUpGguf.withFile(metadata, tensors)(run)

private[scallama] object Lfm2MoeFixture:
  val Layers      = 4
  val DenseLayers = 2
  val Dim         = 256
  val Heads       = 4
  val HeadDim     = 64
  val KvHeads     = 2
  val HeadCountKv = Seq(0, KvHeads, 0, KvHeads)
  val Taps        = 3
  val DenseWidth  = 320
  val Experts     = 8
  val Used        = 2
  val ExpertWidth = 256
  val ExpertBytes = 2 * GgmlType.Q4_K.byteSize(Dim * ExpertWidth) + GgmlType.Q6_K.byteSize(Dim * ExpertWidth)
  private val Letters = "abcdefghijklmnopqrstuvwxyzĠ.,!?-"
  val Vocabulary  = Letters.length
  val Context     = 256
  val Eps         = 1e-6f
  val SelectionBias: Seq[Float] = Seq(0.3f, -0.2f, 0.1f, -0.4f, 0.25f, 0f, -0.1f, 0.2f)
