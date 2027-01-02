package scallama.model

import scallama.{EngineOptions, LoadParts, MadeUpGguf, Vocabulary}
import scallama.MadeUpGguf.{Meta, Tensor, decoderMetadata as model, denseDecoder, gemmaPerLayerDecoder, turned}
import scallama.backend.{CpuBackend, MemoryFault}
import scallama.cuda.CudaError
import scallama.gguf.{GgmlType, GgufError, TensorInfo}
import scallama.tokenizer.Tokenizer
import scala.util.{Failure, Success, Try, Using}

/** Files whose metadata or tensors are of a shape the engine's reading assumes away: a turned
  * width that is not whole Hadamard blocks, a per-layer list shorter than the model, a
  * projection width the file does not name, and kind embeddings that are not F32. Each is
  * refused by name at load rather than read as if it had the usual shape.
  */
class LoadRefusalSuite extends munit.FunSuite:
  import DecoderLoad.*

  private def embedding(dim: Int) = Tensor("token_embd.weight", Seq(8, dim))
  private def block(layer: Int, dim: Int) = Tensor(s"blk.$layer.attn_norm.weight", Seq(dim))

  private def refused(metadata: Seq[(String, Meta)], tensors: Seq[Tensor])(expected: String*): Unit =
    val thrown = intercept[IllegalArgumentException] {
      MadeUpGguf.withFile(metadata, tensors)(ModelConfig.fromGguf)
    }
    for text <- expected do assert(thrown.getMessage.contains(text), thrown.getMessage)

  test("a part that finds no room names the memory that lacks it, the card's or the host's"):
    def said(error: RuntimeException) = intercept[IllegalArgumentException](LoadParts.component("draft model")(throw error)).getMessage
    assertEquals(said(CudaError("cuMemAlloc failed", outOfMemory = true)), "the draft model does not fit in GPU memory. cuMemAlloc failed")
    final class HostShort extends RuntimeException("5 more bytes") with MemoryFault:
      def outOfMemory = true
      def terminal = false
    assertEquals(said(HostShort()), "the draft model does not fit in memory. 5 more bytes")

  test("a long pass checks how many rows its batches hold"):
    MadeUpGguf.withFile(model("llama", 4, 1), decoderTensors) { file =>
      intercept[ArithmeticException](Transformer.passRows(ModelConfig.fromGguf(file), (1 << 30) + 1))
    }

  test("logit rows cannot wrap to a small buffer"):
    MadeUpGguf.withFile(model("llama", 4, 1), decoderTensors) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val config = ModelConfig.fromGguf(file)
        val stack = Layers[cpu.type](Weights[cpu.type](cpu, file, config), config, 1)
        intercept[IllegalArgumentException](PassOutput[cpu.type](stack, config.copy(vocabSize = (1 << 27) + 1), 1, None))
      }
    }

  test("a pass cannot wrap into a small buffer"):
    MadeUpGguf.withFile(model("llama", 4, 1), decoderTensors) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val config = ModelConfig.fromGguf(file)
        val stack = Layers[cpu.type](Weights[cpu.type](cpu, file, config), config, 1)
        intercept[IllegalArgumentException](LayerPass[cpu.type](stack, config, file, 1, (1 << 30) + 1, None))
      }
    }

  test("a delta matrix cannot wrap to zero"):
    val settings = model("qwen35", 4, 1, "qwen35.ssm.state_size" -> Meta.Num(65536), "qwen35.ssm.inner_size" -> Meta.Num(65536),
      "qwen35.ssm.group_count" -> Meta.Num(1), "qwen35.ssm.time_step_rank" -> Meta.Num(1), "qwen35.ssm.conv_kernel" -> Meta.Num(3))
    MadeUpGguf.withFile(settings, Seq(embedding(4), block(0, 4))) { file =>
      intercept[ArithmeticException](ModelConfig.fromGguf(file).memory)
    }

  test("a short convolution cannot wrap its history to zero"):
    val settings = model("lfm2", 4, 1, "lfm2.attention.head_count_kv" -> Meta.Num(0), "lfm2.shortconv.l_cache" -> Meta.Num((1 << 30) + 1))
    MadeUpGguf.withFile(settings, Seq(embedding(4), block(0, 4))) { file =>
      intercept[ArithmeticException](ModelConfig.fromGguf(file).memory)
    }

  test("extra input layers cannot wrap a row to the width of one layer"):
    MadeUpGguf.withFile(model("llama", 4, 1, "llama.n_deepstack_layers" -> Meta.Num(1 << 30)), decoderTensors) { file =>
      intercept[ArithmeticException](ModelConfig.fromGguf(file).inputWidth)
    }

  test("a turned embedding table also transforms the input of the tied output"):
    val metadata = model("llama", dim = 4, layers = 1,
      "prism.hadamard.inverse_weight_names" -> Meta.Strings(Seq("token_embd.weight")),
      "prism.hadamard.tied_output" -> Meta.Bool(true),
    ) ++ turned(4, 4, "blk.0.attn_q.weight")
    val table = embedding(4).copy(f32 = 1f +: Seq.fill(31)(0f))
    MadeUpGguf.withFile(metadata, table +: decoderTensors.tail) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val config = ModelConfig.fromGguf(file)
        val weights = Weights[cpu.type](cpu, file, config)
        val stack = Layers[cpu.type](weights, config, 1)
        val row = cpu.alloc(4)
        weights.embed(0, row, 0)
        assertEquals(row.toList, List(0.5f, -0.5f, 0.5f, -0.5f))
        val scores = cpu.alloc(8)
        stack.multiply(row, 1, 4)(weights.output -> scores)
        assertEquals(scores.toList, 1f :: List.fill(7)(0f))
      }
    }

  test("a split prefix validates the turned vocabulary without placing a second copy"):
    val metadata = model("llama", dim = 4, layers = 1) ++ turned(4, 4, "output.weight")
    MadeUpGguf.withFile(metadata, decoderTensors :+ Tensor("output.weight", Seq(8, 4))) { file =>
      val host = new CpuBackend:
        override def weight(t: TensorInfo): Weight =
          assertNotEquals(t.name, "output.weight")
          super.weight(t)
      Using.resource(host) { cpu =>
        val _ = Weights[cpu.type](cpu, file, ModelConfig.fromGguf(file), end = Some(1))
      }
    }

  test("a turned weight whose input width is not whole Hadamard blocks is refused by name"):
    val metadata = model("qwen3", dim = 6, layers = 1,
      "prism.hadamard.block_size" -> Meta.Num(4),
      "prism.hadamard.weight_names" -> Meta.Strings(Seq("blk.0.attn_q.weight")),
    )
    val tensors = Seq(embedding(6), Tensor("blk.0.attn_q.weight", Seq(6, 6)))
    refused(metadata, tensors)("blk.0.attn_q.weight", "4")

  test("a per-layer list shorter than the layer count is refused by the key it is under"):
    val metadata = model("qwen3", dim = 4, layers = 2,
      "qwen3.attention.head_count_kv" -> Meta.Ints(Seq(1)),
    )
    refused(metadata, Seq(embedding(4), block(0, 4), block(1, 4)))("attention.head_count_kv", "2")

  test("a non-linear position scaling that is not supported is refused by name"):
    val metadata = model("llama", dim = 4, layers = 1,
      "llama.rope.scaling.type" -> Meta.Str("dynamic"),
      "llama.rope.scaling.factor" -> Meta.Real(2f),
    )
    refused(metadata, decoderTensors)("position scaling", "dynamic")

  test("an embedding model that does not name the width it projects to is refused"):
    val metadata = model("gemma-embedding2", dim = 4, layers = 1)
    refused(metadata, Seq(embedding(4), block(0, 4)))("embedding_length_out")

  test("kind embeddings that are not F32 of the model's width are refused"):
    val metadata = model("lfm2", dim = 4, layers = 2,
      "lfm2.decision.block_count" -> Meta.Num(1),
    )
    val tensors = Seq(embedding(4), block(0, 4), block(1, 4), Tensor("token_types.weight", Seq(3, 4), GgmlType.F16))
    refused(metadata, tensors)("token_types.weight", "F32")

  test("an embedding, output or final norm whose shape disagrees with the model is refused by its name"):
    def load(table: Seq[Int], output: Seq[Int], norm: Seq[Int], expected: String): Unit =
      val metadata = model("llama", dim = 4, layers = 1)
      val tensors = Seq(Tensor("token_embd.weight", table), Tensor("output.weight", output), Tensor("output_norm.weight", norm),
        Tensor("blk.0.attn_norm.weight", Seq(4)))
      MadeUpGguf.withFile(metadata, tensors) { file =>
        val config = ModelConfig.fromGguf(file)
        val placed = new java.util.concurrent.atomic.AtomicInteger
        val cpu = new CpuBackend():
          override def weight(t: TensorInfo): Weight =
            placed.incrementAndGet()
            super.weight(t)
        try
          val thrown = intercept[IllegalArgumentException] {
            Weights[cpu.type](cpu, file, config, end = Some(0))
          }
          assert(thrown.getMessage.contains(expected), thrown.getMessage)
          assertEquals(placed.get(), 0)
        finally cpu.close()
      }
    load(Seq(8, 5), Seq(8, 4), Seq(4), "token_embd.weight")
    load(Seq(8, 4), Seq(6, 4), Seq(4), "output.weight")
    load(Seq(8, 4), Seq(8, 4), Seq(3), "output_norm.weight")
    load(Seq(8, 4), Seq(8, 4), Seq(2, 3), "output_norm.weight")

  test("a final norm stored in any shape of the model's width is read as one vector"):
    val metadata = model("llama", dim = 4, layers = 1)
    val tensors = Seq(embedding(4), Tensor("output.weight", Seq(8, 4)), Tensor("output_norm.weight", Seq(2, 2)),
      Tensor("blk.0.attn_norm.weight", Seq(4)))
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val config = ModelConfig.fromGguf(file)
      val cpu    = CpuBackend()
      try
        val weights = Weights[cpu.type](cpu, file, config, end = Some(0))
        assertEquals((weights.outNorm.get.rows, weights.outNorm.get.cols), (2, 2))
        assertEquals(weights.outNorm.get.data.toSeq, Seq(0f, 0f, 0f, 0f))
      finally cpu.close()
    }

  test("a final norm stored as one row of the model's width is accepted"):
    val metadata = model("llama", dim = 4, layers = 1)
    val tensors = Seq(embedding(4), Tensor("output.weight", Seq(8, 4)), Tensor("output_norm.weight", Seq(1, 4)),
      Tensor("blk.0.attn_norm.weight", Seq(4)))
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val config = ModelConfig.fromGguf(file)
      val cpu    = CpuBackend()
      try
        val weights = Weights[cpu.type](cpu, file, config, end = Some(0))
        assertEquals((weights.outNorm.get.rows, weights.outNorm.get.cols), (1, 4))
      finally cpu.close()
    }

  test("dimensions of one around a final norm or a projection leave the same tensor"):
    val llama = model("llama", dim = 4, layers = 1)
    val normed = Seq(embedding(4), Tensor("output.weight", Seq(8, 4)), Tensor("output_norm.weight", Seq(1, 1, 4)),
      Tensor("blk.0.attn_norm.weight", Seq(4)))
    MadeUpGguf.withFile(llama, normed) { file =>
      val config = ModelConfig.fromGguf(file)
      val cpu    = CpuBackend()
      try
        val weights = Weights[cpu.type](cpu, file, config, end = Some(0))
        assertEquals((weights.outNorm.get.rows, weights.outNorm.get.cols), (1, 4))
      finally cpu.close()
    }
    val embeddingModel = model("gemma-embedding2", dim = 4, layers = 1, "gemma-embedding2.embedding_length_out" -> Meta.Num(3))
    val projected = Seq(embedding(4), Tensor("output.weight", Seq(3, 1, 4)), Tensor("output_norm.weight", Seq(4)),
      Tensor("blk.0.attn_norm.weight", Seq(4)))
    MadeUpGguf.withFile(embeddingModel, projected) { file =>
      val config = ModelConfig.fromGguf(file)
      val cpu    = CpuBackend()
      try
        val weights = Weights[cpu.type](cpu, file, config, end = Some(0))
        val (projection, _) = weights.projection.getOrElse(fail("the projected output was not placed"))
        assertEquals((projection.rows, projection.cols), (3, 4))
      finally cpu.close()
    }

  test("an output the model's route never reads is not checked against the vocabulary"):
    val metadata = model("lfm2", dim = 4, layers = 1,
      "lfm2.decision.type" -> Meta.Str("lfm2-d1-omni"),
      "lfm2.attention.causal" -> Meta.Bool(false),
    )
    val tensors = Seq(embedding(4), Tensor("output.weight", Seq(6, 4)), Tensor("output_norm.weight", Seq(4)),
      Tensor("blk.0.attn_norm.weight", Seq(4)))
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val config = ModelConfig.fromGguf(file)
      assert(config.decision.isDefined)
      val cpu = CpuBackend()
      try
        val weights = Weights[cpu.type](cpu, file, config, end = Some(0))
        assertEquals((weights.output.rows, weights.output.cols), (6, 4))
      finally cpu.close()
    }

  test("a lettered decision model requires an output row for every vocabulary token"):
    val metadata = model("lfm2", dim = 4, layers = 1, "lfm2.decision.type" -> Meta.Str("lfm2-d1"))
    loadDecoder(metadata, decoderTensors :+ Tensor("output.weight", Seq(8, 4)))
    assert(rejectsLoad(loadDecoder(metadata, decoderTensors :+ Tensor("output.weight", Seq(6, 4)))))

  test("llama experts load with the feed-forward width when no expert width is declared"):
    val metadata = model("llama", dim = 4, layers = 1,
      "llama.expert_count" -> Meta.Num(8), "llama.expert_used_count" -> Meta.Num(2))
    for declared <- Seq(None, Some(6)) do
      val width = declared.getOrElse(8)
      val expertWidth = declared.map(w => "llama.expert_feed_forward_length" -> Meta.Num(w))
      val tensors = decoderTensors.filterNot(_.name.startsWith("blk.0.ffn_")) ++ Seq(
        Tensor("blk.0.ffn_norm.weight", Seq(4)), Tensor("blk.0.ffn_gate_inp.weight", Seq(8, 4)),
        Tensor("blk.0.ffn_gate_exps.weight", Seq(8, width, 4)), Tensor("blk.0.ffn_up_exps.weight", Seq(8, width, 4)),
        Tensor("blk.0.ffn_down_exps.weight", Seq(8, 4, width)))
      loadDecoder(metadata ++ expertWidth, tensors)

  test("dense feed-forward matrices fit their workspace and agree on the hidden width"):
    val metadata = model("qwen3", dim = 4, layers = 1)
    val oversized = Map("blk.0.ffn_gate.weight" -> Seq(10, 4), "blk.0.ffn_up.weight" -> Seq(10, 4),
      "blk.0.ffn_down.weight" -> Seq(4, 10))
    val tensors = decoderTensors.map(t => oversized.get(t.name).fold(t)(dims => t.copy(dims = dims)))
    val mismatched = decoderTensors.map { t =>
      if t.name == "blk.0.ffn_up.weight" then t.copy(dims = Seq(6, 4)) else t
    }
    assertEquals(Seq(tensors, mismatched).map(t => rejectsLoad(loadDecoder(metadata, t))), Seq(true, true))

  test("singleton embedding dimensions cannot change the token row stride"):
    val metadata = model("llama", dim = 4, layers = 1)
    val table = Tensor("token_embd.weight", Seq(8, 4, 1), f32 = (1 to 32).map(_.toFloat))
    val tensors = table +: decoderTensors.tail
    val result = Try(MadeUpGguf.withFile(metadata, tensors) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val decoder = Transformer(cpu, file, maxBatch = 2)
        val row = new Array[Float](4)
        decoder.embedding(1, row, 0)
        row.toList
      }
    })
    result match
      case Success(row) => assertEquals(row, List(5f, 6f, 7f, 8f))
      case Failure(_: IllegalArgumentException) | Failure(_: GgufError) => ()
      case Failure(error) => throw error

  test("a short convolution cannot silently ignore a turned output projection"):
    val name = "blk.0.shortconv.out_proj.weight"
    val metadata = model("lfm2", dim = 4, layers = 1,
      "lfm2.attention.head_count_kv" -> Meta.Num(0), "lfm2.shortconv.l_cache" -> Meta.Num(3))
    val tensors = decoderTensors.filterNot(t => t.name.startsWith("blk.0.attn_") && t.name != "blk.0.attn_norm.weight")
    val conv = tensors ++ Seq(Tensor("blk.0.shortconv.in_proj.weight", Seq(12, 4)),
      Tensor("blk.0.shortconv.conv.weight", Seq(4, 3)), Tensor(name, Seq(4, 4)))
    loadDecoder(metadata, conv)
    assert(rejectsLoad(loadDecoder(metadata ++ turned(2, 4, name), conv)))

  test("turned weights require usable blocks and signs for their input width at load"):
    val name = "blk.0.attn_q.weight"
    val tensors = denseDecoder(12)
    val metadata = model("qwen3", dim = 12, layers = 1)
    val nonPowerOfTwo = rejectsLoad(loadDecoder(metadata ++ turned(3, 12, name), tensors))
    val missingSigns = rejectsLoad(loadDecoder(metadata ++ turned(2, 4, name), tensors))
    assertEquals((nonPowerOfTwo, missingSigns), (true, true))

  test("a per-layer projection and norm fit the per-layer input workspace"):
    val metadata = model("gemma4", dim = 4, layers = 1, "gemma4.embedding_length_per_layer_input" -> Meta.Num(2))
    val tensors = gemmaPerLayerDecoder :+ Tensor("per_layer_token_embd.weight", Seq(8, 2))
    val shapes = Seq("per_layer_model_proj.weight" -> Seq(3, 4), "per_layer_proj_norm.weight" -> Seq(1))
    val refused = shapes.map { (name, dims) =>
      rejectsLoad(loadDecoder(metadata, tensors.map(t => if t.name == name then t.copy(dims = dims) else t)))
    }
    assertEquals(refused, Seq(true, true))

  test("a declared layer count beyond the tensor directory is refused before its arrays"):
    val metadata = model("qwen3", dim = 4, layers = 10000)
    val tensors  = Seq(embedding(4), Tensor("blk.0.attn_norm.weight", Seq(4)))
    refused(metadata, tensors)("block_count", "10000")

  test("a layer with no tensors below the declared count is refused before its arrays"):
    val metadata = model("qwen3", dim = 4, layers = 2)
    val tensors  = Seq(embedding(4), Tensor("blk.0.attn_norm.weight", Seq(4)))
    refused(metadata, tensors)("block_count", "layer 1")

  test("block tensors past the model's layers do not cover a gap below them"):
    val metadata = model("qwen3", dim = 4, layers = 2)
    val tensors  = Seq(embedding(4), Tensor("blk.0.attn_norm.weight", Seq(4)), Tensor("blk.7.attn_norm.weight", Seq(4)))
    refused(metadata, tensors)("block_count", "layer 1")

  test("an unused zero sliding-window head width is accepted"):
    val metadata = model("llama", dim = 4, layers = 1,
      "llama.attention.key_length_swa" -> Meta.Num(0),
    )
    val tensors = Seq(embedding(4), Tensor("blk.0.attn_norm.weight", Seq(4)))
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val config = ModelConfig.fromGguf(file)
      assertEquals(config.attention.map(_.headDim).toList, List(2))
    }

  test("an all-windowed model whose unused global head width is zero loads"):
    val metadata = model("gemma3", dim = 4, layers = 1,
      "gemma3.attention.head_count_kv" -> Meta.Num(1),
      "gemma3.attention.key_length" -> Meta.Num(0),
      "gemma3.attention.key_length_swa" -> Meta.Num(2),
      "gemma3.attention.sliding_window" -> Meta.Num(4),
    )
    val tensors = Seq(embedding(4), Tensor("blk.0.attn_norm.weight", Seq(4)))
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val config = ModelConfig.fromGguf(file)
      assertEquals(config.attention.map(_.headDim).toList, List(2))
      assertEquals(config.qDim, 4)
      assertEqualsFloat(config.attentionScale, (1.0 / Math.sqrt(2.0)).toFloat, 1e-6f)
    }

  test("a zero key/value head count is refused on a layer of attention, full or windowed"):
    def check(headCountKv: Int, architecture: String, windowed: Boolean): Unit =
      val metadata = model(architecture, dim = 4, layers = 1,
        s"$architecture.attention.head_count_kv" -> Meta.Num(headCountKv),
      ) ++ (if windowed then Seq(
        s"$architecture.attention.key_length_swa" -> Meta.Num(2),
        s"$architecture.attention.sliding_window" -> Meta.Num(4),
      ) else Nil)
      val tensors = Seq(embedding(4), Tensor("blk.0.attn_norm.weight", Seq(4)))
      refused(metadata, tensors)("attention.head_count_kv", "0", "layer 0")
    check(0, "qwen3", windowed = false)
    check(0, "gemma3", windowed = true)

  test("a key/value head count that does not divide the query heads is refused by its key"):
    val metadata = model("qwen3", dim = 8, layers = 1,
      "qwen3.attention.head_count_kv" -> Meta.Num(3),
    )
    val tensors = Seq(embedding(8), Tensor("blk.0.attn_norm.weight", Seq(8)))
    refused(metadata, tensors)("attention.head_count_kv", "3", "does not divide")

  test("a recurrent layer keeps its zero key/value count"):
    val metadata = model("lfm2", dim = 4, layers = 2,
      "lfm2.attention.head_count_kv" -> Meta.Ints(Seq(2, 0)),
      "lfm2.shortconv.l_cache" -> Meta.Num(3),
    )
    val tensors = Seq(embedding(4), block(0, 4), block(1, 4))
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val config = ModelConfig.fromGguf(file)
      assertEquals(config.attention.map(_.kvHeads).toList, List(2, 0))
      assertEquals(config.recurrent.toList, List(false, true))
    }

  test("a zero sliding-window head width is refused on a windowed layer"):
    val metadata = model("gemma3", dim = 4, layers = 1,
      "gemma3.attention.sliding_window" -> Meta.Num(4),
      "gemma3.attention.key_length_swa" -> Meta.Num(0),
    )
    val tensors = Seq(embedding(4), Tensor("blk.0.attn_norm.weight", Seq(4)))
    refused(metadata, tensors)("attention.key_length_swa", "0")

  test("a layer-count subtraction that overflows is refused by its key"):
    val metadata = model("qwen3", dim = 4, layers = Int.MaxValue,
      "qwen3.nextn_predict_layers" -> Meta.Num(Int.MinValue),
    )
    refused(metadata, Seq(embedding(4), Tensor("blk.0.attn_norm.weight", Seq(4))))("block_count")

  test("a loop-slot count that overflows is refused by its key"):
    val metadata = Seq(
      "general.architecture" -> Meta.Str("inkling2_loop"),
      "inkling2_loop.embedding_length" -> Meta.Num(4),
      "inkling2_loop.attention.head_count" -> Meta.Num(2),
      "inkling2_loop.block_count" -> Meta.Num(2),
      "inkling2_loop.loop.count" -> Meta.Num(Int.MaxValue),
      "inkling2_loop.loop.start" -> Meta.Num(0),
      "inkling2_loop.loop.end" -> Meta.Num(2),
      "inkling2_loop.context_length" -> Meta.Num(8),
      "inkling2_loop.expert_feed_forward_length" -> Meta.Num(8),
      "inkling2_loop.vocab_size_unpadded" -> Meta.Num(8),
    )
    val tensors = Seq(Tensor("blk.0.ffn_norm.weight", Seq(4)), Tensor("blk.1.ffn_norm.weight", Seq(4)))
    refused(metadata, tensors)("loop.count")

  test("an oversized windowed query width is refused before a rotary table is sized"):
    val metadata = model("gemma3", dim = 4, layers = 1,
      "gemma3.attention.head_count_kv" -> Meta.Num(1),
      "gemma3.attention.key_length" -> Meta.Num(2),
      "gemma3.attention.key_length_swa" -> Meta.Num(Int.MaxValue),
      "gemma3.attention.sliding_window" -> Meta.Num(4),
    )
    val tensors = Seq(embedding(4), block(0, 4))
    refused(metadata, tensors)("attention.head_count", Int.MaxValue.toString)

  test("a key or value head width that overflows is refused by its key"):
    val metadata = model("qwen3", dim = 4, layers = 1,
      "qwen3.attention.head_count_kv" -> Meta.Num(Int.MaxValue),
    )
    refused(metadata, Seq(embedding(4), Tensor("blk.0.attn_norm.weight", Seq(4))))("attention.head_count_kv", Int.MaxValue.toString)

  test("a Gemma 3 file that reads its text both ways is refused, and a model that makes vectors is named"):
    val metadata = model("gemma3", dim = 4, layers = 1, "gemma3.attention.causal" -> Meta.Bool(false), "gemma3.pooling_type" -> Meta.Num(1))
    refused(metadata, denseDecoder(4))("gemma3.attention.causal", "embeddinggemma-2:740m")

  test("zero attention heads are refused by their key before a width is divided"):
    val metadata = model("qwen3", dim = 4, layers = 1,
      "qwen3.attention.head_count" -> Meta.Num(0),
    )
    refused(metadata, Seq(embedding(4)))("attention.head_count", "0")

  private def scoredVocabulary(scores: Option[Seq[Float]], types: Seq[Int], tokens: Seq[String] = Seq("a", "b", "c")): Seq[(String, Meta)] =
    Seq(
      "general.architecture" -> Meta.Str("gemma3"),
      "tokenizer.ggml.model" -> Meta.Str("llama"),
      "tokenizer.ggml.tokens" -> Meta.Strings(tokens),
      "tokenizer.ggml.token_type" -> Meta.Ints(types),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(0),
    ) ++ scores.map(values => "tokenizer.ggml.scores" -> Meta.Floats(values))

  private def refusedVocabulary(metadata: Seq[(String, Meta)])(expected: String*): Unit =
    val thrown = intercept[IllegalArgumentException](MadeUpGguf.withFile(metadata, Nil)(Tokenizer.fromGguf))
    for text <- expected do assert(thrown.getMessage.contains(text), thrown.getMessage)

  test("a tokenizer with more entries than the model's embedding table is refused by its key"):
    val metadata = model("llama", dim = 4, layers = 1,
      "tokenizer.ggml.model" -> Meta.Str("gpt2"),
      "tokenizer.ggml.tokens" -> Meta.Strings((0 until 9).map(i => ('a' + i).toChar.toString)),
      "tokenizer.ggml.token_type" -> Meta.Ints(Seq.fill(9)(1)),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(0),
    )
    val tensors = Seq(embedding(4), block(0, 4))
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val config    = ModelConfig.fromGguf(file)
      val tokenizer = Tokenizer.fromGguf(file)
      val thrown    = intercept[IllegalArgumentException](Vocabulary.checked(config, tokenizer, embeddingRows = 8))
      assert(thrown.getMessage.contains("embedding table"), thrown.getMessage)
    }

  test("a SentencePiece vocabulary that cannot write every byte is refused while loading, not at the first such text"):
    val metadata = model("gemma3", dim = 4, layers = 1) ++ scoredVocabulary(Some(Seq.fill(8)(0f)), Seq.fill(8)(1), ('a' to 'h').map(_.toString))
      .filterNot(_._1 == "general.architecture")
    def checked(more: (String, Meta)*): Unit = MadeUpGguf.withFile(metadata ++ more, Seq(embedding(4), block(0, 4))) { file =>
      Vocabulary.checked(ModelConfig.fromGguf(file), Tokenizer.fromGguf(file), embeddingRows = 8): Unit
    }
    val thrown = intercept[IllegalArgumentException](checked())
    assert(thrown.getMessage.contains("byte tokens"), thrown.getMessage)
    checked("tokenizer.ggml.unknown_token_id" -> Meta.Num(1))

  test("a SentencePiece vocabulary reads a score only for a joined entry, so a single character may lack one"):
    // In Scheme.Scored, `joinedByScore` reads `scores(id)` only for `left + right`, two
    // neighbours whose text is an entry. A one-character entry is never such a join and is
    // emitted by its entry alone, as is a byte fallback; neither reads a score. The unigram
    // tokenizer (t5) instead reads every matched entry's score, single characters included.
    MadeUpGguf.withFile(scoredVocabulary(Some(Seq(0f, 0f)), Seq(1, 1, 1)), Nil) { file =>
      val tokenizer = Tokenizer.fromGguf(file)
      assertEquals(tokenizer.encode("c").toList, List(2))
      assertEquals(tokenizer.encode("ab").toList, List(0, 1))
    }

  test("a SentencePiece vocabulary missing the score of a joined entry is refused by its key"):
    refusedVocabulary(scoredVocabulary(Some(Seq(0f)), Seq(1, 1), Seq("a", "bc")))("tokenizer.ggml.scores", "bc")

  test("a unigram vocabulary reads every matched entry's score, so a missing one is still refused"):
    val metadata = scoredVocabulary(Some(Seq(0f, 0f)), Seq(1, 1, 1)).map {
      case ("tokenizer.ggml.model", _) => "tokenizer.ggml.model" -> Meta.Str("t5")
      case pair                        => pair
    } ++ Seq("tokenizer.ggml.unknown_token_id" -> Meta.Num(0))
    refusedVocabulary(metadata)("tokenizer.ggml.scores")

  test("a scored vocabulary without scores is refused by its key"):
    refusedVocabulary(scoredVocabulary(None, Seq(1, 1, 1)))("tokenizer.ggml.scores", "missing")

  test("a scored vocabulary whose types do not match its tokens is refused by its key"):
    refusedVocabulary(scoredVocabulary(Some(Seq(0f, 0f, 0f)), Seq(1, 1)))("tokenizer.ggml.token_type", "2")

  test("a scored vocabulary with more scores than tokens is read by the scores of its tokens"):
    MadeUpGguf.withFile(scoredVocabulary(Some(Seq(0f, 0f, 0f, 0f)), Seq(1, 1, 1)), Nil) { file =>
      val tokenizer = Tokenizer.fromGguf(file)
      assertEquals(tokenizer.vocabSize, 3)
      assertEquals(tokenizer.encode("ab").toList, List(0, 1))
    }

  test("a scored vocabulary with more types than tokens is read by the types of its tokens"):
    MadeUpGguf.withFile(scoredVocabulary(Some(Seq(0f, 0f, 0f)), Seq(1, 1, 1, 1)), Nil) { file =>
      assertEquals(Tokenizer.fromGguf(file).vocabSize, 3)
    }

  /** An input-only encoder whose table keeps rows past its tokenizer, as a Nomic conversion
    * does: the tokenizer's entries, not the padded table, name the IDs it writes.
    */
  private def paddedEncoder(table: Int, entries: Int, cls: Int = 1): (Seq[(String, Meta)], Seq[Tensor]) =
    val metadata = Seq(
      "general.architecture" -> Meta.Str("nomic-bert"),
      "nomic-bert.embedding_length" -> Meta.Num(4),
      "nomic-bert.attention.head_count" -> Meta.Num(2),
      "nomic-bert.block_count" -> Meta.Num(1),
      "nomic-bert.context_length" -> Meta.Num(8),
      "nomic-bert.feed_forward_length" -> Meta.Num(8),
      "tokenizer.ggml.model" -> Meta.Str("bert"),
      "tokenizer.ggml.tokens" -> Meta.Strings((0 until entries).map(i => ('a' + i).toChar.toString)),
      "tokenizer.ggml.token_type" -> Meta.Ints(Seq.fill(entries)(1)),
      "tokenizer.ggml.unknown_token_id" -> Meta.Num(0),
      "tokenizer.ggml.cls_token_id" -> Meta.Num(cls),
      "tokenizer.ggml.seperator_token_id" -> Meta.Num(2),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(3),
    )
    (metadata, Seq(Tensor("token_embd.weight", Seq(table, 4)), Tensor("blk.0.attn_output_norm.weight", Seq(4))))

  test("an encoder's embedding table padded past its tokenizer is accepted"):
    val (metadata, tensors) = paddedEncoder(table = 10, entries = 8)
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val config = ModelConfig.fromGguf(file)
      assertEquals(config.vocabSize, 10)
      val tokenizer = Vocabulary.checked(config, Tokenizer.fromGguf(file), embeddingRows = 10)
      assertEquals(tokenizer.vocabSize, 8)
    }

  test("a special ID in an encoder's padded rows is a row of its table"):
    val (metadata, tensors) = paddedEncoder(table = 10, entries = 8, cls = 9)
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val config    = ModelConfig.fromGguf(file)
      val tokenizer = Vocabulary.checked(config, Tokenizer.fromGguf(file), embeddingRows = 10)
      assertEquals(tokenizer.bos, Some(9))
    }

  test("a tokenizer with more entries than an encoder's embedding table is refused by its key"):
    val (metadata, tensors) = paddedEncoder(table = 8, entries = 9)
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val config    = ModelConfig.fromGguf(file)
      val tokenizer = Tokenizer.fromGguf(file)
      val thrown    = intercept[IllegalArgumentException](Vocabulary.checked(config, tokenizer, embeddingRows = 8))
      assert(thrown.getMessage.contains("embedding table"), thrown.getMessage)
    }

  test("an encoder's special ID outside its embedding table is refused by its key"):
    val (metadata, tensors) = paddedEncoder(table = 10, entries = 8, cls = 10)
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val config    = ModelConfig.fromGguf(file)
      val tokenizer = Tokenizer.fromGguf(file)
      val thrown    = intercept[IllegalArgumentException](Vocabulary.checked(config, tokenizer, embeddingRows = 10))
      assert(thrown.getMessage.contains("cls_token_id"), thrown.getMessage)
    }

  /** A noncausal embedding model whose table keeps rows past its tokenizer, as EmbeddingGemma
    * conversions do, with the EOS it writes in a padded row.
    */
  private def paddedEmbeddingGemma(table: Int, entries: Int, eos: Int): (Seq[(String, Meta)], Seq[Tensor]) =
    val metadata = Seq(
      "general.architecture" -> Meta.Str("gemma-embedding2"),
      "gemma-embedding2.embedding_length" -> Meta.Num(4),
      "gemma-embedding2.attention.head_count" -> Meta.Num(2),
      "gemma-embedding2.block_count" -> Meta.Num(1),
      "gemma-embedding2.context_length" -> Meta.Num(8),
      "gemma-embedding2.feed_forward_length" -> Meta.Num(8),
      "gemma-embedding2.embedding_length_out" -> Meta.Num(4),
      "gemma-embedding2.attention.causal" -> Meta.Bool(false),
      "tokenizer.ggml.model" -> Meta.Str("llama"),
      "tokenizer.ggml.tokens" -> Meta.Strings((0 until entries).map(i => ('a' + i).toChar.toString)),
      "tokenizer.ggml.token_type" -> Meta.Ints(Seq.fill(entries)(1)),
      "tokenizer.ggml.scores" -> Meta.Floats(Seq.fill(entries)(0f)),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(eos),
      "tokenizer.ggml.unknown_token_id" -> Meta.Num(0),
    )
    (metadata, Seq(Tensor("token_embd.weight", Seq(table, 4)), Tensor("blk.0.attn_norm.weight", Seq(4))))

  test("a noncausal embedding model's table padded past its tokenizer is accepted"):
    val (metadata, tensors) = paddedEmbeddingGemma(table = 10, entries = 8, eos = 9)
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val config = ModelConfig.fromGguf(file)
      assertEquals((config.architecture, config.causal), (Architecture.GemmaEmbedding2, false))
      assertEquals(config.vocabSize, 10)
      val tokenizer = Vocabulary.checked(config, Tokenizer.fromGguf(file), embeddingRows = 10)
      assertEquals(tokenizer.vocabSize, 8)
      assertEquals(tokenizer.endTokens, Set(9))
    }

  test("a noncausal embedding model's special ID outside its table is refused by its key"):
    val (metadata, tensors) = paddedEmbeddingGemma(table = 10, entries = 8, eos = 10)
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val config    = ModelConfig.fromGguf(file)
      val tokenizer = Tokenizer.fromGguf(file)
      val thrown    = intercept[IllegalArgumentException](Vocabulary.checked(config, tokenizer, embeddingRows = 10))
      assert(thrown.getMessage.contains("eos_token_id"), thrown.getMessage)
    }

  /** The same family and geometry in two files, the target with a tokenizer and the draft
    * without one unless `draftTokenizer` says otherwise.
    */
  private def draftPair(table: Int, eos: Option[Int], draftTokenizer: Seq[(String, Meta)])(check: (scallama.gguf.GgufFile, scallama.gguf.GgufFile) => Unit): Unit =
    def metadata = Seq(
      "general.architecture" -> Meta.Str("qwen3"),
      "qwen3.embedding_length" -> Meta.Num(4),
      "qwen3.attention.head_count" -> Meta.Num(2),
      "qwen3.block_count" -> Meta.Num(1),
      "qwen3.context_length" -> Meta.Num(8),
      "qwen3.feed_forward_length" -> Meta.Num(8),
    )
    val targetMetadata = metadata ++ Seq(
      "tokenizer.ggml.model" -> Meta.Str("gpt2"),
      "tokenizer.ggml.tokens" -> Meta.Strings(Seq.tabulate(8)(i => ('a' + i).toChar.toString)),
      "tokenizer.ggml.token_type" -> Meta.Ints(Seq.fill(8)(1)),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(0),
    )
    val draftMetadata = metadata ++ eos.map("tokenizer.ggml.eos_token_id" -> Meta.Num(_)) ++ draftTokenizer
    val targetTensors = Seq(Tensor("token_embd.weight", Seq(8, 4)), Tensor("blk.0.attn_norm.weight", Seq(4)))
    val draftTensors  = Seq(Tensor("token_embd.weight", Seq(table, 4)), Tensor("blk.0.attn_norm.weight", Seq(4)))
    MadeUpGguf.withFile(targetMetadata, targetTensors) { target =>
      MadeUpGguf.withFile(draftMetadata, draftTensors) { draft =>
        check(target, draft)
      }
    }

  test("a weights-only draft, even one that names a tokenizer without its entries, is read in the target's tokenizer"):
    draftPair(table = 8, eos = Some(0), draftTokenizer = Seq("tokenizer.ggml.model" -> Meta.Str("gpt2"))) { (target, draft) =>
      val config  = ModelConfig.fromGguf(target)
      val decoder = LoadParts.Decoder(Some(draft), target, EngineOptions(draftModel = Some("draft")), config)
      assert(decoder.invalid.isEmpty, decoder.invalid)
      assert(decoder.standalone.isDefined)
    }

  test("a draft with token strings but no token types is read in the target's tokenizer"):
    val tokenizer = Seq(
      "tokenizer.ggml.model" -> Meta.Str("gpt2"),
      "tokenizer.ggml.tokens" -> Meta.Strings(Seq.tabulate(8)(i => ('a' + i).toChar.toString)),
    )
    draftPair(table = 8, eos = Some(0), draftTokenizer = tokenizer) { (target, draft) =>
      val config  = ModelConfig.fromGguf(target)
      val decoder = LoadParts.Decoder(Some(draft), target, EngineOptions(draftModel = Some("draft")), config)
      assert(decoder.invalid.isEmpty, decoder.invalid)
      assert(decoder.standalone.isDefined)
    }

  test("a draft's own tokenizer is not read, so its entries may not fit its table"):
    val tokenizer = Seq(
      "tokenizer.ggml.model" -> Meta.Str("gpt2"),
      "tokenizer.ggml.tokens" -> Meta.Strings(Seq.tabulate(9)(i => ('a' + i).toChar.toString)),
      "tokenizer.ggml.token_type" -> Meta.Ints(Seq.fill(9)(1)),
    )
    draftPair(table = 8, eos = Some(0), draftTokenizer = tokenizer) { (target, draft) =>
      val config  = ModelConfig.fromGguf(target)
      val decoder = LoadParts.Decoder(Some(draft), target, EngineOptions(draftModel = Some("draft")), config)
      assert(decoder.invalid.isEmpty, decoder.invalid)
      assert(decoder.standalone.isDefined)
    }

  test("a named draft whose own EOS differs from the target's is still refused"):
    draftPair(table = 8, eos = Some(1), draftTokenizer = Nil) { (target, draft) =>
      val config = ModelConfig.fromGguf(target)
      val thrown = intercept[IllegalArgumentException] {
        LoadParts.Decoder(Some(draft), target, EngineOptions(draftModel = Some("draft")), config)
      }
      assert(thrown.getMessage.contains("same vocabulary and EOS"), thrown.getMessage)
    }

/** One dense decoder layer, loaded through a transformer, and whether that load is refused. */
private[model] object DecoderLoad:
  def decoderTensors: Seq[Tensor] = denseDecoder(4)

  def loadDecoder(metadata: Seq[(String, Meta)], tensors: Seq[Tensor]): Unit =
    MadeUpGguf.withFile(metadata, tensors) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val _ = Transformer(cpu, file, maxBatch = 2)
      }
    }

  def rejectsLoad(load: => Unit): Boolean = Try(load) match
    case Failure(_: IllegalArgumentException) | Failure(_: GgufError) => true
    case Failure(error) => throw error
    case Success(_)     => false
