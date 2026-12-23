package scallama

import java.nio.file.{Files, StandardCopyOption}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.gguf.{GgmlType, GgufFile}
import scala.util.{Random, Using}

/** A dense Qwen3.5 of small layers with a prediction layer behind them, and a vocabulary of letters.
  *
  * What follows a token depends mostly on the token itself: the layers add little to its embedding. The
  * prediction layer passes the embedding of the next token on in the same way, so it is often right about
  * the token after it, and wrong where the layers of the target decide.
  */
private[scallama] object PredictionFixture:
  val Dim = 32
  /** The width of an attention head, for which the card has the kernels of real models. */
  private val Head = 64
  private val Vocabulary = 64

  /** The vocabulary of the small Qwen4 of the test resources. */
  private[scallama] def letters: Map[String, Meta] =
    val copy = Files.createTempFile("letters", ".gguf")
    try
      Using.resource(getClass.getResourceAsStream("/qwen4/tiny.gguf"))(Files.copy(_, copy, StandardCopyOption.REPLACE_EXISTING))
      Using.resource(GgufFile.open(copy))(_.metadata.collect { case (key, value) if key.startsWith("tokenizer.") => key -> MadeUpGguf.meta(value) }.toMap)
    finally { val _ = Files.deleteIfExists(copy) }

  /** @param layers the target's: with many, a pass of it is long beside one of the prediction layer, as in a real model
    * @param joins  how much of the target's state goes into the prediction layer, whose guesses it turns from the target's
    * @param trained positions the model says it was trained for
    * @param full    every so many-th layer of the target is one of full attention
    * @param down    how the prediction layer's down matrix is stored
    */
  def file[A](layers: Int, joins: Double = 0.01, trained: Int = 1024, full: Int = 4, down: GgmlType = GgmlType.F32)(run: GgufFile => A): A =
    def key(name: String) = s"qwen35.$name"
    val settings = Map(
      "general.architecture" -> Meta.Str("qwen35"), key("block_count") -> Meta.Num(layers + 1), key("nextn_predict_layers") -> Meta.Num(1),
      key("context_length") -> Meta.Num(trained), key("embedding_length") -> Meta.Num(Dim), key("feed_forward_length") -> Meta.Num(2 * Dim),
      key("attention.head_count") -> Meta.Num(2), key("attention.head_count_kv") -> Meta.Num(1), key("attention.key_length") -> Meta.Num(Head),
      key("attention.value_length") -> Meta.Num(Head), key("attention.layer_norm_rms_epsilon") -> Meta.Real(1e-6f), key("full_attention_interval") -> Meta.Num(full),
      key("rope.dimension_count") -> Meta.Num(16), key("rope.dimension_sections") -> Meta.Ints(Seq(4, 2, 2, 0)), key("rope.freq_base") -> Meta.Real(1e7f),
      key("ssm.conv_kernel") -> Meta.Num(4), key("ssm.state_size") -> Meta.Num(Dim), key("ssm.group_count") -> Meta.Num(1),
      key("ssm.time_step_rank") -> Meta.Num(2), key("ssm.inner_size") -> Meta.Num(2 * Dim),
      // The letter z ends a turn.
      "tokenizer.ggml.eos_token_id" -> Meta.Num(25))
    val stored = tensors(layers, joins, full).flatMap {
      case t if down != GgmlType.F32 && t.name == s"blk.$layers.ffn_down.weight" => ExpertFixture.stored(ExpertFixture.quantized(t.name, IArray.from(t.dims), down, 35))
      case t => Seq(t)
    }
    MadeUpGguf.withFile((letters ++ settings).toSeq, stored)(run)

  private def tensors(layers: Int, joins: Double, full: Int): Seq[Tensor] =
    val random = Random(35)
    // All layers together move the state as far, however many they are.
    val share = Math.sqrt(4.0 / layers)
    def values(name: String, scale: Double, dims: Int*) = Tensor(name, dims, f32 = Seq.fill(dims.product)((random.nextGaussian() * scale).toFloat))
    def ones(name: String, dims: Int*) = Tensor(name, dims, f32 = Seq.tabulate(dims.product)(i => 1f + (i % 7) / 40f))
    def last(name: String) = Tensor(name, Seq(Dim), f32 = Seq.tabulate(Dim)(i => 0.4f + i % 5 / 4f))
    def block(i: Int): Seq[Tensor] =
      def weight(name: String, scale: Double, dims: Int*) = values(s"blk.$i.$name", scale, dims*)
      val mixer =
        if (i + 1) % full == 0 || i == layers then Seq(
          weight("attn_q.weight", 0.2, 4 * Head, Dim), weight("attn_k.weight", 0.2, Head, Dim), weight("attn_v.weight", 0.2, Head, Dim),
          ones(s"blk.$i.attn_q_norm.weight", Head), ones(s"blk.$i.attn_k_norm.weight", Head), weight("attn_output.weight", 0.01 * share, Dim, 2 * Head))
        else Seq(
          weight("attn_qkv.weight", 0.2, 4 * Dim, Dim), weight("attn_gate.weight", 0.2, 2 * Dim, Dim), weight("ssm_beta.weight", 0.2, 2, Dim),
          weight("ssm_alpha.weight", 0.2, 2, Dim), weight("ssm_out.weight", 0.01 * share, Dim, 2 * Dim), weight("ssm_conv1d.weight", 0.5, 4 * Dim, 4),
          weight("ssm_dt.bias", 0.3, 2), Tensor(s"blk.$i.ssm_a", Seq(2), f32 = Seq(-0.05f, -0.4f)), ones(s"blk.$i.ssm_norm.weight", Dim))
      Seq(ones(s"blk.$i.attn_norm.weight", Dim), ones(s"blk.$i.post_attention_norm.weight", Dim)) ++ mixer ++
        Seq(weight("ffn_gate.weight", 0.2, 2 * Dim, Dim), weight("ffn_up.weight", 0.2, 2 * Dim, Dim), weight("ffn_down.weight", 0.0075 * share, Dim, 2 * Dim))
    val joined = Seq.tabulate(Dim, 2 * Dim)((row, column) => (if row == column then 1f else 0f) + (random.nextGaussian() * (if column < Dim then 0.01 else joins)).toFloat).flatten
    Seq(values("token_embd.weight", 1, Vocabulary, Dim), values("output.weight", 0.3, Vocabulary, Dim), last("output_norm.weight")) ++ (0 to layers).flatMap(block) ++
      Seq("enorm", "hnorm").map(name => ones(s"blk.$layers.nextn.$name.weight", Dim)) :+ last(s"blk.$layers.nextn.shared_head_norm.weight") :+ Tensor(s"blk.$layers.nextn.eh_proj.weight", Seq(Dim, 2 * Dim), f32 = joined)
