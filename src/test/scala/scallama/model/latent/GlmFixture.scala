package scallama.model.latent

import scallama.MadeUpGguf.{Meta, Tensor}
import scala.util.Using

/** The numbers come from tools/reference/tiny_glm.py. The GGUF stores exactly the same weights. */
private[latent] object GlmFixture:
  import Meta.*

  val metadata: Seq[(String, Meta)] =
    val fields = Seq(
      "block_count" -> Num(3), "context_length" -> Num(256), "embedding_length" -> Num(8), "vocab_size" -> Num(13),
      "attention.head_count" -> Num(2), "attention.head_count_kv" -> Num(1),
      "attention.q_lora_rank" -> Num(6), "attention.kv_lora_rank" -> Num(5),
      "attention.key_length" -> Num(9), "attention.value_length" -> Num(5),
      "attention.key_length_mla" -> Num(7), "attention.value_length_mla" -> Num(10),
      "attention.layer_norm_rms_epsilon" -> Real(1e-5f), "rope.dimension_count" -> Num(4), "rope.freq_base" -> Real(1000000f),
      "feed_forward_length" -> Num(12), "leading_dense_block_count" -> Num(1),
      "expert_feed_forward_length" -> Num(6), "expert_count" -> Num(4), "expert_used_count" -> Num(2),
      "expert_shared_count" -> Num(1), "expert_group_count" -> Num(1), "expert_group_used_count" -> Num(1),
      "expert_gating_func" -> Num(2), "expert_weights_norm" -> Bool(true), "expert_weights_scale" -> Real(1.8f),
    )
    ("general.architecture" -> Str("deepseek2")) +: fields.map((name, value) => s"deepseek2.$name" -> value)

  private lazy val data = ujson.read(Using.resource(getClass.getResourceAsStream("/latent/tiny-glm.json"))(_.readAllBytes()))
  private def ints(v: ujson.Value): Vector[Int] = v.arr.iterator.map(_.num.toInt).toVector

  lazy val tensors: Seq[Tensor] = data("tensors").obj.iterator.map { (name, t) =>
    Tensor(name, ints(t("shape")), f32 = t("data").arr.iterator.map(_.num.toFloat).toVector)
  }.toVector

  final class Trace(name: String):
    private val example = data("cases")(name)
    val tokens: Vector[Int] = ints(example("tokens"))
    val start: Int = example("start").num.toInt
    val prefix: Vector[Int] = tokens.take(start)
    val suffix: Vector[Int] = tokens.drop(start)
    def cut: Vector[Int] = ints(example("cut"))

    private def row(values: ujson.Value, pos: Int): Array[Double] =
      values(pos - start).arr.iterator.map(_.num).toArray
    def logits(pos: Int): Array[Double] = row(example("logits"), pos)
    def layer(i: Int, pos: Int): Array[Double] = row(example("layers")(i), pos)
    def stored(i: Int, pos: Int): Array[Double] = row(example("cache")(i), pos)
