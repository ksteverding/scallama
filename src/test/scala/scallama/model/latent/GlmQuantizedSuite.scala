package scallama.model.latent

import java.lang.foreign.{Arena, ValueLayout}
import java.nio.ByteOrder.LITTLE_ENDIAN
import scala.util.Using
import scallama.{ExpertFixture, Fixtures, MadeUpGguf}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.gguf.{Dequant, GgmlType, GgufFile, TensorInfo}
import scallama.gguf.GgmlType.{Q4_K, Q5_K, Q6_K, Q8_0}

class GlmQuantizedSuite extends munit.FunSuite:
  // The K formats need multiples of 256 columns. The workers must also fit a row of
  // attn_v_b, which has nine Q8_0 blocks and is wider than any 2D matrix in the file.
  private val Dim = 256
  private val Heads = 2
  private val Rank = 288
  private val Plain = 64
  private val Rotary = 16
  private val Value = 128
  private val Experts = 4
  private val Vocab = 13

  private val metadata =
    val sizes = Map(
      "block_count" -> 2, "embedding_length" -> Dim, "vocab_size" -> Vocab,
      "attention.head_count" -> Heads, "attention.q_lora_rank" -> Dim, "attention.kv_lora_rank" -> Rank,
      "attention.key_length" -> (Rank + Rotary), "attention.value_length" -> Rank,
      "attention.key_length_mla" -> (Plain + Rotary), "attention.value_length_mla" -> Value,
      "rope.dimension_count" -> Rotary, "feed_forward_length" -> Dim,
      "expert_count" -> Experts, "expert_feed_forward_length" -> Dim,
    )
    GlmFixture.metadata.map((key, original) => key -> sizes.get(key.stripPrefix("deepseek2.")).fold(original)(Meta.Num(_)))

  // Keep the products near unit scale. Centre the unsigned levels of Q4_K and Q5_K in expectation.
  private def scales(t: TensorInfo): Unit =
    val layout = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(LITTLE_ENDIAN)
    def half(at: Long, x: Float): Unit = t.data.set(layout, at, java.lang.Float.floatToFloat16(x))
    for block <- 0L until t.data.byteSize() / t.tpe.blockBytes do
      val at = block * t.tpe.blockBytes
      t.tpe match
        case Q4_K =>
          half(at, 1f / 8192)
          half(at + 2, 7.5f / 8192)
        case Q5_K =>
          half(at, 1f / 16384)
          half(at + 2, 15.5f / 16384)
        case Q6_K => half(at + 208, 1f / 32768)
        case Q8_0 => ()
        case other => fail(s"unexpected matrix format $other")

  private def mixed: Seq[Tensor] = Using.resource(Arena.ofConfined()) { arena =>
    def matrix(name: String, tpe: GgmlType, dims: Int*): Tensor =
      val t = ExpertFixture.quantized(name + ".weight", IArray(dims*), tpe, name.hashCode.toLong, arena)
      scales(t)
      ExpertFixture.stored(t).head
    def gain(name: String, width: Int) = Tensor(name + ".weight", Seq(width), f32 = Vector.fill(width)(1f))
    def attention(layer: Int): Seq[Tensor] =
      val p = s"blk.$layer."
      Seq(
        gain(p + "attn_norm", Dim), matrix(p + "attn_q_a", Q4_K, Dim, Dim), gain(p + "attn_q_a_norm", Dim),
        matrix(p + "attn_q_b", Q4_K, Heads * (Plain + Rotary), Dim),
        matrix(p + "attn_kv_a_mqa", Q8_0, Rank + Rotary, Dim), gain(p + "attn_kv_a_norm", Rank),
        matrix(p + "attn_k_b", Q8_0, Heads, Rank, Plain), matrix(p + "attn_v_b", Q8_0, Heads, Value, Rank),
        matrix(p + "attn_output", Q4_K, Dim, Heads * Value), gain(p + "ffn_norm", Dim),
      )
    def feed(layer: Int, suffix: String, tpe: GgmlType, dims: Int*): Seq[Tensor] =
      val p = s"blk.$layer.ffn_"
      Seq(matrix(p + "gate" + suffix, tpe, dims*), matrix(p + "up" + suffix, tpe, dims*),
        matrix(p + "down" + suffix, Q6_K, dims*))

    val router = Fixtures.randomVector(Experts * Dim, seed = 4701, scale = 0.04f)
    Seq(matrix("token_embd", Q4_K, Vocab, Dim), gain("output_norm", Dim), matrix("output", Q6_K, Vocab, Dim)) ++
      attention(0) ++ feed(0, "", Q4_K, Dim, Dim) ++ attention(1) ++ Seq(
        Tensor("blk.1.ffn_gate_inp.weight", Seq(Experts, Dim), f32 = router.toSeq),
        Tensor("blk.1.exp_probs_b.bias", Seq(Experts), f32 = Seq(0.1f, -0.2f, 0.15f, 0.05f)),
      ) ++ feed(1, "_exps", Q4_K, Experts, Dim, Dim) ++ feed(1, "_shexp", Q5_K, Dim, Dim)
  }

  test("mixed GLM weights give the same layer outputs and logits as their F32 expansion") {
    val tokens = IndexedSeq(1, 4, 7, 2, 4)
    def forward(file: GgufFile): GlmResult =
      Using.resource(GlmModel.load(file))(model => model.forward(model.newCache(), tokens))
    def check(label: String, width: Int, actual: Array[Float], expected: Array[Float]): Unit =
      assertEquals(actual.length, tokens.size * width, label)
      assertEquals(expected.length, actual.length, label)
      assert(expected.forall(_.isFinite) && expected.exists(_ != 0f), label)
      actual.indices.foreach(i => assertEqualsFloat(actual(i), expected(i), 1e-6f, s"$label at $i"))

    MadeUpGguf.withFile(metadata, mixed) { file =>
      val actual = forward(file)
      val expanded = file.tensors.valuesIterator.map(t => Tensor(t.name, t.shape.toSeq, f32 = Dequant.all(t).toIndexedSeq)).toVector
      val expected = MadeUpGguf.withFile(metadata, expanded)(forward)
      assertEquals(actual.layers.size, 2)
      assertEquals(expected.layers.size, 2)
      actual.layers.indices.foreach(i => check(s"layer $i", Dim, actual.layers(i), expected.layers(i)))
      check("logits", Vocab, actual.logits, expected.logits)
    }
  }
