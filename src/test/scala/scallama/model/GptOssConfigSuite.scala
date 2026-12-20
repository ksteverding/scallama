package scallama.model

import scallama.MadeUpGguf
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.{Activation, CpuBackend}
import scallama.gguf.{Dequant, TensorInfo}
import scala.util.{Failure, Success, Try, Using}

import scallama.backend.RopePairing

class GptOssConfigSuite extends scallama.GptOssFixture:
  test("20b header determines the dimensions, alternating windows, positional scale and experts") {
    with20b { file =>
      val c = ModelConfig.fromGguf(file)
      assertEquals(c.architecture, Architecture.GptOss)
      assertEquals(c.architecture.ropePairing, RopePairing.SplitHalf)
      assertEquals((c.layers, c.heads, c.dim, c.ffnDim, c.vocabSize, c.trainedContext), (24, 64, 2880, 2880, 201088, 131072))
      assertEquals(c.experts, Some(ExpertShape(32, 4, 2880)))
      assertEquals((c.normEps, c.attentionScale), (1e-5f, 0.125f))
      assertEquals(c.yarn, Some(Yarn(32, 4096)))
      c.attention.zipWithIndex.foreach { (shape, layer) =>
        assertEquals((shape.kvHeads, shape.headDim, shape.ropeBase), (8, 64, 150000f))
        assertEquals(shape.window, if layer % 2 == 0 then 128 else ModelConfig.Unlimited)
      }
    }
  }

  test("expert routing requires between one and all available experts per token") {
    val metadata = Seq("general.architecture" -> Meta.Str("qwen3moe"), "qwen3moe.embedding_length" -> Meta.Num(4),
      "qwen3moe.attention.head_count" -> Meta.Num(2), "qwen3moe.block_count" -> Meta.Num(1),
      "qwen3moe.context_length" -> Meta.Num(8), "qwen3moe.feed_forward_length" -> Meta.Num(8),
      "qwen3moe.expert_count" -> Meta.Num(2), "qwen3moe.expert_feed_forward_length" -> Meta.Num(8))
    val tensors = Seq(Tensor("token_embd.weight", Seq(8, 4)), Tensor("output_norm.weight", Seq(4)),
      Tensor("blk.0.attn_norm.weight", Seq(4)), Tensor("blk.0.attn_q.weight", Seq(4, 4)), Tensor("blk.0.attn_k.weight", Seq(4, 4)),
      Tensor("blk.0.attn_v.weight", Seq(4, 4)), Tensor("blk.0.attn_output.weight", Seq(4, 4)), Tensor("blk.0.ffn_norm.weight", Seq(4)),
      Tensor("blk.0.ffn_gate_inp.weight", Seq(2, 4)), Tensor("blk.0.ffn_gate_exps.weight", Seq(2, 8, 4)),
      Tensor("blk.0.ffn_up_exps.weight", Seq(2, 8, 4)), Tensor("blk.0.ffn_down_exps.weight", Seq(2, 4, 8)))
    val accepted = (0 to 3).filter { used =>
      val load = Try(MadeUpGguf.withFile(metadata :+ ("qwen3moe.expert_used_count" -> Meta.Num(used)), tensors) { file =>
        Using.resource(CpuBackend()) { cpu =>
          val _ = Transformer(cpu, file, maxBatch = 2)
        }
      })
      load match
        case Success(_) => true
        case Failure(_: IllegalArgumentException) => false
        case Failure(error) => throw error
    }
    assertEquals(accepted.toList, List(1, 2))
  }

  test("invalid decision calibration cannot reverse scores or add a bias to another key"):
    val metadata = MadeUpGguf.decoderMetadata("lfm2", dim = 4, layers = 1, "lfm2.decision.type" -> Meta.Str("lfm2-d1"))
    val tensors = Seq(Tensor("token_embd.weight", Seq(8, 4)), Tensor("blk.0.attn_norm.weight", Seq(4)))
    def accepted(key: String, value: Float): Try[DecisionHead] =
      MadeUpGguf.withFile(metadata :+ (s"lfm2.decision.$key" -> Meta.Real(value)), tensors) { file =>
        Try(ModelConfig.fromGguf(file).decision.get)
      }
    val badTemperatures = Seq(-1f, 0f, Float.NaN, Float.PositiveInfinity).flatMap { value =>
      accepted("temperature.choice", value) match
        case Success(head) => head.temperatures.get("choice").map(_ => value.toString)
        case Failure(_: IllegalArgumentException) => None
        case Failure(error) => throw error
    }
    val badBiases = Seq("score_bias.2.unexpected.1" -> 10f, "score_bias.2.1" -> Float.NaN).flatMap { (key, value) =>
      accepted(key, value) match
        case Success(head) => head.levelBias.get((2, 1)).map(_ => key)
        case Failure(_: IllegalArgumentException) => None
        case Failure(error) => throw error
    }
    assertEquals(badTemperatures ++ badBiases, Seq.empty[String])

  test("an explicit per-layer mask or period overrides the alternating GPT-OSS default") {
    def local(period: Option[Int], mask: Option[IArray[Int]] = None) = (0 until 4).filter(ModelConfig.gptOssWindow(4, period, mask))
    assertEquals(local(None).toList, List(0, 2))
    assertEquals(local(Some(3)).toList, List(0, 1, 3))
    assertEquals(local(Some(0)).toList, List(0, 1, 2, 3))
    assertEquals(local(Some(1), Some(IArray(0, 1, 0, 1))).toList, List(1, 3))
  }

  test("layer zero adds each attention bias once and uses the file's pre-FFN norm") {
    with20b { file =>
      // Zero the products to isolate offsets. Real layer loading, bias placement and residual
      // addition still run, without allocating the vocabulary projection or expanding experts.
      val cpu = new CpuBackend():
        override def weight(t: TensorInfo): Weight = CpuBackend.Matrix.mapped(t)
        override def matmul(x: Buf, n: Int)(products: (Weight, Buf)*): Unit =
          products.foreach((w, y) => java.util.Arrays.fill(y, 0, n * w.rows, 0f))
        override def expertFfn(x: Buf, n: Int, router: Weight, experts: Experts, used: Int, activation: Activation, out: Buf): Unit =
          java.util.Arrays.fill(out, 0, n * experts.dim, 0f)
      Using.resource(cpu) { backend =>
        val config = ModelConfig.fromGguf(file)
        val weights = Weights(backend, file, config, end = Some(1))
        assertEquals(weights.blocks(0).ffnNorm.flatMap(_.stored).map(_.name), Some("blk.0.post_attention_norm.weight"))
        val layer = Layers(weights, config, 1)
        val x = Array.tabulate(config.dim)(i => (i % 7 - 3) / 8f)
        def bias(name: String) = Dequant.all(file.tensor(s"blk.0.attn_$name.bias"))
        val expected = x.lazyZip(bias("output")).map(_ + _)
        layer(0, x, 1, Nil, staged = Some { (q, k, v, attention) =>
          for (actual, name) <- Seq(q -> "q", k -> "k", v -> "v") do assertEquals(actual.toSeq, bias(name).toSeq)
          java.util.Arrays.fill(attention, 0f)
        })
        assertEquals(x.toSeq, expected.toSeq)
      }
    }
  }
