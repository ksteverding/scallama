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

  /** The config of a made-up decoder with heads of 128 components, whose header asks for YaRN by `scaling`. */
  private def config(family: String, scaling: (String, Meta)*)(more: (String, Meta)*): ModelConfig =
    val metadata = MadeUpGguf.decoderMetadata(family, dim = 4, layers = 1, Seq("attention.key_length" -> Meta.Num(128), "rope.freq_base" -> Meta.Real(1e6f)).concat(more)
      .concat((("type" -> Meta.Str("yarn")) +: scaling).map((name, value) => s"rope.scaling.$name" -> value)).map((name, value) => s"$family.$name" -> value)*)
    MadeUpGguf.withFile(metadata, MadeUpGguf.denseDecoder(4))(ModelConfig.fromGguf)

  private val deepSeek = Seq("factor" -> Meta.Real(4f), "original_context_length" -> Meta.Num(32768))
  private val ministral = Seq("factor" -> Meta.Real(16f), "original_context_length" -> Meta.Num(16384), "yarn_beta_fast" -> Meta.Real(32f),
    "yarn_beta_slow" -> Meta.Real(1f), "yarn_log_multiplier" -> Meta.Real(1f))

  test("the names of the publisher's configuration, as the Ollama store's files have them, give the same YaRN") {
    val own = ministral.map((name, value) => Map("yarn_beta_fast" -> "beta_fast", "yarn_beta_slow" -> "beta_slow", "yarn_log_multiplier" -> "mscale_all_dim").getOrElse(name, name) -> value)
    assertEquals(config("mistral3", own :+ ("mscale" -> Meta.Real(1f))*)().yarn, config("mistral3", ministral*)().yarn)
    intercept[IllegalArgumentException](config("mistral3", own :+ ("mscale" -> Meta.Real(0.5f))*)())
  }

  /** Expected values are Python float64 evaluations of `_compute_yarn_parameters` of transformers. */
  private def checkFrequencies(config: ModelConfig)(expected: (Int, Double)*): Unit =
    val table = config.attention.head.frequencies(None, config.yarn)
    for (pair, frequency) <- expected do assertEqualsDouble(table(pair) / frequency, 1.0, 1e-6, clues(pair))

  test("a Qwen3 file with YaRN gets the ramp between whole pairs and the concentration its factor gives") {
    val c = config("qwen3", deepSeek*)()
    checkFrequencies(c)(0 -> 1.0, 23 -> 0.006978305848598663, 24 -> 0.005375321490790102, 31 -> 0.0008029597275452302,
      39 -> 6.490394320837028e-05, 40 -> 4.445698525097307e-05, 63 -> 3.102344401879299e-07)
    assertEqualsDouble(c.queryKeyScale / c.attentionScale, 1.138629436111989 * 1.138629436111989, 1e-6)
    // One set of frequencies holds for every position, so rows can be cut and pages shared.
    assert(c.cutsRows && c.allowsSharedKv)
    assertEquals(c.automaticContext, c.trainedContext)
  }

  test("YaRN takes the turns of its ramp and the scale of attention from the file") {
    // With the log multiplier of the Ministral 3 files nothing is left of the concentration.
    val plain = config("llama", ministral*)()
    assertEqualsDouble(plain.queryKeyScale / plain.attentionScale, 1.0, 1e-6)
    val other = config("llama", "factor" -> Meta.Real(16f), "original_context_length" -> Meta.Num(16384), "yarn_beta_fast" -> Meta.Real(64f),
      "yarn_beta_slow" -> Meta.Real(2f), "attn_factor" -> Meta.Real(0.5f))()
    checkFrequencies(other)(0 -> 1.0, 16 -> 0.03162277660168379, 17 -> 0.025482967479793464, 30 -> 0.0004359350827447827,
      37 -> 2.1238802055890994e-05, 63 -> 7.755861004698247e-08)
    assertEqualsDouble(other.queryKeyScale / other.attentionScale, Math.pow(0.5 * 1.2772588722239782, 2), 1e-6)
  }

  test("a YaRN factor of one is no scaling, and what YaRN is not computed for is refused by its reason") {
    assertEquals(config("qwen3", "factor" -> Meta.Real(1f))().yarn, None)
    def refused(family: String, scaling: (String, Meta)*)(more: (String, Meta)*)(reason: String): Unit =
      val message = intercept[Exception](config(family, scaling*)(more*)).getMessage
      assert(message.contains(reason), message)
    refused("qwen3", "factor" -> Meta.Real(4f))()("qwen3.rope.scaling.original_context_length")
    refused("qwen3", deepSeek*)("rope.dimension_count" -> Meta.Num(64))("the whole head turns")
    refused("qwen3", deepSeek :+ ("yarn_ext_factor" -> Meta.Real(0.5f))*)()("yarn_ext_factor")
    refused("gemma3", deepSeek*)("attention.sliding_window" -> Meta.Num(4))("windowed layers")
  }
