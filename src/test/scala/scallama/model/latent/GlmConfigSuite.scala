package scallama.model.latent

import scallama.MadeUpGguf.{Meta, Tensor, withFile}
import scallama.gguf.GgufError
import scallama.model.{Architecture, ModelConfig}

class GlmConfigSuite extends munit.FunSuite:
  private val metadata = GlmFixture.metadata.toMap
  private lazy val tensors = GlmFixture.tensors.map(t => Tensor(t.name, t.dims))

  test("the latent row, expanded key and expanded value have independent widths") {
    withFile(GlmFixture.metadata, Nil) { file =>
      val c = GlmConfig.fromGguf(file)
      assertEquals(c.rowWidth, 9)
      assertEquals(c.rank, 5)
      assertEquals(c.keyWidth, 7)
      assertEquals(c.plain, 3)
      assertEquals(c.rotary, 4)
      assertEquals(c.value, 10)
      assertEquals(c.queryRank, 6)
      assertEquals(c.heads, 2)
      assertEquals(c.used, 2)
    }
  }

  test("the public loader still refuses deepseek2") {
    withFile(GlmFixture.metadata, tensors) { file =>
      val error = intercept[IllegalArgumentException](ModelConfig.fromGguf(file))
      assertEquals(error.getMessage, Architecture.unsupported("deepseek2"))
    }
  }

  test("the architecture and the typed latent attention fields are required") {
    for key <- metadata.keys do
      for fields <- Seq(metadata.removed(key), metadata.updated(key, Meta.Ints(Seq(1)))) do
        withFile(fields.toSeq, Nil) { file =>
          val error = intercept[GgufError](GlmConfig.fromGguf(file))
          assert(error.getMessage.contains(key), clues(key, error.getMessage))
        }
  }

  private def refusesField(field: String, value: Meta): Unit =
    withFile(metadata.updated(field, value).toSeq, Nil) { file =>
      val error = intercept[IllegalArgumentException](GlmConfig.fromGguf(file))
      assert(error.getMessage.contains(field), clues(field, value, error.getMessage))
    }

  private def refusesSetting(field: String, value: Meta): Unit = refusesField("deepseek2." + field, value)

  test("only model files with the right architecture and vocabulary can load") {
    refusesField("general.architecture", Meta.Str("llama"))
    refusesField("general.type", Meta.Str("adapter"))
    refusesField("tokenizer.ggml.tokens", Meta.Strings(Seq("one")))
    refusesField("prism.hadamard.block_size", Meta.Num(8))
  }

  test("the stored lengths must match the latent rank and even rotary tail") {
    for (field, value) <- Seq(
      "attention.head_count_kv" -> 2, "attention.q_lora_rank" -> 0, "attention.kv_lora_rank" -> 0,
      "attention.key_length" -> 7, "attention.value_length" -> 10, "attention.key_length_mla" -> 4,
      "attention.value_length_mla" -> 0, "context_length" -> 0, "block_count" -> 1,
    ) do refusesSetting(field, Meta.Num(value))
    val odd = metadata.updated("deepseek2.rope.dimension_count", Meta.Num(3)).updated("deepseek2.attention.key_length", Meta.Num(8))
    withFile(odd.toSeq, Nil) { file =>
      val error = intercept[IllegalArgumentException](GlmConfig.fromGguf(file))
      assert(error.getMessage.contains("rope.dimension_count"), error.getMessage)
    }
  }

  test("each head projection, cache page and expert matrix has to fit in an array") {
    for field <- Seq("attention.head_count", "block_count", "embedding_length") do
      refusesSetting(field, Meta.Num(Int.MaxValue))
  }

  test("a different attention graph or expert selection rule cannot pass as GLM") {
    for (field, value) <- Seq(
      "nextn_predict_layers" -> Meta.Num(1), "attention.scale" -> Meta.Real(0.5f), "attention.causal" -> Meta.Bool(false),
      "rope.scaling.type" -> Meta.Str("yarn"), "leading_dense_block_count" -> Meta.Num(2),
      "expert_shared_count" -> Meta.Num(2), "expert_gating_func" -> Meta.Num(1), "expert_weights_norm" -> Meta.Bool(false),
      "expert_group_count" -> Meta.Num(2), "expert_group_used_count" -> Meta.Num(2),
      "expert_used_count" -> Meta.Num(0), "expert_used_count" -> Meta.Num(5), "expert_weights_floor" -> Meta.Real(0f),
    ) do refusesSetting(field, value)
  }

  test("normalization, rotation and routing require finite positive constants") {
    for
      field <- Seq("attention.layer_norm_rms_epsilon", "rope.freq_base", "expert_weights_scale")
      value <- Seq(0f, Float.NaN, Float.PositiveInfinity)
    do refusesSetting(field, Meta.Real(value))
  }

  test("the group must contain two experts to score its best pair") {
    val tiny = metadata.updated("deepseek2.expert_count", Meta.Num(1)).updated("deepseek2.expert_used_count", Meta.Num(1))
    withFile(tiny.toSeq, Nil) { file =>
      val error = intercept[IllegalArgumentException](GlmConfig.fromGguf(file))
      assert(error.getMessage.contains("expert_count"))
    }
  }
