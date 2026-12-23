package scallama.model

import scallama.{MadeUpGguf, PredictionFixture}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.gguf.GgufFile
import scala.util.Random

/** An LFM of small layers, three of short convolution and one of attention, with a vocabulary of letters. What follows a
  * token depends mostly on the token itself, so its answers repeat, and now and then a layer decides.
  */
private[scallama] object ShortConvFixture:
  private val (dim, vocabulary, taps) = (32, 64, 3)

  def file[A](run: GgufFile => A): A =
    def key(name: String) = s"lfm2.$name"
    val settings = Map(
      "general.architecture" -> Meta.Str("lfm2"), key("block_count") -> Meta.Num(4), key("context_length") -> Meta.Num(1024),
      key("embedding_length") -> Meta.Num(dim), key("feed_forward_length") -> Meta.Num(2 * dim), key("attention.head_count") -> Meta.Num(1),
      key("attention.head_count_kv") -> Meta.Ints(Seq(0, 0, 1, 0)), key("shortconv.l_cache") -> Meta.Num(taps),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(25))
    MadeUpGguf.withFile((PredictionFixture.letters ++ settings).toSeq, tensors)(run)

  private def tensors: Seq[Tensor] =
    val random = Random(35)
    def values(name: String, scale: Double, dims: Int*) = Tensor(name, dims, f32 = Seq.fill(dims.product)((random.nextGaussian() * scale).toFloat))
    def ones(name: String) = Tensor(name, Seq(dim), f32 = Seq.fill(dim)(1f))
    def block(i: Int): Seq[Tensor] =
      def weight(name: String, scale: Double, dims: Int*) = values(s"blk.$i.$name.weight", scale, dims*)
      val mixer =
        if i == 2 then Seq("attn_q", "attn_k", "attn_v").map(weight(_, 0.2, dim, dim)) :+ weight("attn_output", 0.05, dim, dim)
        else Seq(weight("shortconv.in_proj", 0.2, 3 * dim, dim), weight("shortconv.conv", 0.5, dim, taps), weight("shortconv.out_proj", 0.05, dim, dim))
      Seq("attn_norm", "ffn_norm").map(name => ones(s"blk.$i.$name.weight")) ++ mixer ++
        Seq(weight("ffn_gate", 0.2, 2 * dim, dim), weight("ffn_up", 0.2, 2 * dim, dim), weight("ffn_down", 0.02, dim, 2 * dim))
    Seq(values("token_embd.weight", 1, vocabulary, dim), values("output.weight", 0.3, vocabulary, dim), ones("output_norm.weight")) ++ (0 until 4).flatMap(block)
