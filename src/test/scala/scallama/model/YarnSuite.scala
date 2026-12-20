package scallama.model

import scallama.MadeUpGguf
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.CpuBackend
import scala.util.Using

class YarnSuite extends munit.FunSuite:
  private val shape = AttentionShape(64, 8, 128, 150000f, ropeFactors = false)

  test("YaRN phases and the concentration on each of Q and K") {
    val yarn = Yarn(32f, 4096)
    val freq = shape.frequencies(None, Some(yarn))
    // Python float64 evaluations of the family definition, across the ramp and beyond it.
    for (position, pair, cos, sin) <- Seq(
      (0, 0, 1.3465735902799727, 0.0), (1, 3, 1.2751558371937244, 0.43271009337692556),
      (100, 10, -0.4777688978057966, 1.258966764584725), (4096, 16, -0.3966039270798431, 1.2868433312040524),
      (131071, 22, 0.5722588676465543, 1.2189258478018172), (131071, 12, -0.026097674140958226, -1.3463206696192136),
    ) do
      assertEqualsDouble(yarn.concentration * math.cos(position * freq(pair)), cos, 1e-10)
      assertEqualsDouble(yarn.concentration * math.sin(position * freq(pair)), sin, 1e-10)
    val config = ModelConfig(Architecture.GptOss, 64, 64, 1, IArray(shape), 2, 4096, 1e-5f, 0.125f, 1f, 1f, None, yarn = Some(yarn))
    assertEqualsDouble(config.queryKeyScale, 0.125 * math.pow(1.3465735902799727, 2), 1e-8)
  }

  test("factor one preserves every unscaled frequency exactly") {
    assertEquals(shape.frequencies(None, Some(Yarn(1, 4096))).toSeq, shape.frequencies(None, None).toSeq)
  }

  test("a GPT-OSS YaRN file whose base makes the ramp undefined is refused") {
    val metadata = Seq("general.architecture" -> Meta.Str("gpt-oss"), "gpt-oss.embedding_length" -> Meta.Num(4),
      "gpt-oss.attention.head_count" -> Meta.Num(1), "gpt-oss.block_count" -> Meta.Num(1),
      "gpt-oss.context_length" -> Meta.Num(8), "gpt-oss.feed_forward_length" -> Meta.Num(8),
      "gpt-oss.attention.sliding_window_pattern" -> Meta.Ints(Seq(0)), "gpt-oss.rope.scaling.type" -> Meta.Str("yarn"),
      "gpt-oss.rope.scaling.factor" -> Meta.Real(32f), "gpt-oss.rope.scaling.original_context_length" -> Meta.Num(4096))
    val attention = Seq("attn_q", "attn_k", "attn_v", "attn_output").flatMap { name =>
      Seq(Tensor(s"blk.0.$name.weight", Seq(4, 4)), Tensor(s"blk.0.$name.bias", Seq(4)))
    }
    val tensors = Seq(Tensor("token_embd.weight", Seq(8, 4)), Tensor("output_norm.weight", Seq(4)),
      Tensor("blk.0.attn_norm.weight", Seq(4)), Tensor("blk.0.post_attention_norm.weight", Seq(4)),
      Tensor("blk.0.attn_sinks.weight", Seq(1)), Tensor("blk.0.ffn_gate.weight", Seq(8, 4)),
      Tensor("blk.0.ffn_up.weight", Seq(8, 4)), Tensor("blk.0.ffn_down.weight", Seq(4, 8))) ++ attention
    def load(base: Float): Unit =
      MadeUpGguf.withFile(metadata :+ ("gpt-oss.rope.freq_base" -> Meta.Real(base)), tensors) { file =>
        Using.resource(CpuBackend()) { cpu =>
          val _ = Transformer(cpu, file, maxBatch = 2)
        }
      }
    load(150000f)
    intercept[IllegalArgumentException](load(1f))
  }
