package scallama.model

import scallama.MadeUpGguf.{Meta, Tensor, decoderMetadata, denseDecoder}
import DecoderLoad.loadDecoder

class UnusedWeightsSuite extends munit.FunSuite:
  private val llama = decoderMetadata("llama", dim = 4, layers = 1)
  private val gemma = decoderMetadata("gemma4", dim = 4, layers = 1)

  private val decoder = denseDecoder(4) :+ Tensor("output.weight", Seq(8, 4))

  private def bias(name: String, width: Int) =
    Tensor(s"$name.bias", Seq(width), f32 = Seq(1f).padTo(width, 0f))

  private def warnings(load: => Unit): String =
    val log = new java.io.ByteArrayOutputStream
    Console.withErr(log)(load)
    log.toString

  for extra <- Seq(
    bias("output", 8), bias("output_norm", 4),
    bias("blk.0.attn_norm", 4), bias("blk.0.ffn_norm", 4),
    bias("blk.0.ffn_gate", 8), bias("blk.0.ffn_up", 8), bias("blk.0.ffn_down", 4),
  ) do
    test(s"loading a decoder names the unsupported bias ${extra.name}"):
      val message = warnings(loadDecoder(llama, decoder :+ extra))
      assert(message.contains(extra.name), message)

  test("Gemma 4 cannot apply a learned gain when it normalizes values"):
    val gain = Tensor("blk.0.attn_v_norm.weight", Seq(2), f32 = Seq(2f, 1f))
    val message = warnings(loadDecoder(gemma, decoder :+ gain))
    assert(message.contains(gain.name), message)

  test("attention biases, query and key gains and a separate vision bias still load"):
    val message = warnings(loadDecoder(llama, decoder ++ Seq(
      bias("blk.0.attn_q", 4), bias("blk.0.attn_k", 4), bias("blk.0.attn_v", 4), bias("blk.0.attn_output", 4),
      Tensor("blk.0.attn_q_norm.weight", Seq(2)), Tensor("blk.0.attn_k_norm.weight", Seq(2)), bias("v.blk.0.ffn_up", 8),
    )))
    assertEquals(message, "")

  test("the output bias is absent from the logits and the loader says so"):
    import scallama.backend.CpuBackend
    import scala.util.Using
    val extra = bias("output", 8)
    val message = warnings {
      scallama.MadeUpGguf.withFile(llama, denseDecoder(4) :+ extra) { file =>
        Using.resource(CpuBackend()) { cpu =>
          val model = Transformer(cpu, file, maxBatch = 2)
          Using.resource(model.newSession(4)) { session =>
            // All weights are zero. With the bias, the first logit would be one.
            assertEquals(session.eval(Array(Input.token(0))).toList, List.fill(8)(0f))
          }
        }
      }
    }
    assert(message.contains(extra.name), message)

  test("the same bias in many layers takes one line, which counts the layers"):
    val layers = 3
    val blocks = (0 until layers).flatMap(i => decoder.filter(_.name.startsWith("blk.")).map(t => t.copy(name = t.name.replace("blk.0", s"blk.$i"))))
    val extra = (0 until layers).map(i => bias(s"blk.$i.ffn_up", 8))
    val message = warnings(loadDecoder(decoderMetadata("llama", dim = 4, layers), decoder.filterNot(_.name.startsWith("blk.")) ++ blocks ++ extra))
    assertEquals(message.linesIterator.size, 1, message)
    assert(message.contains("'blk.0.ffn_up.bias' and 2 more like it"), message)

  test("a Phi file with fused attention projections also names its unused fused bias"):
    val extra = bias("blk.0.attn_qkv", 12)
    val fused = decoder.filterNot(t => Set("blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight")(t.name)) :+
      Tensor("blk.0.attn_qkv.weight", Seq(12, 4))
    val message = warnings(loadDecoder(decoderMetadata("phi3", 4, 1), fused :+ extra))
    assert(message.contains(extra.name), message)

  test("Qwen3.5 names an extra feed-forward gain beside the gain it uses"):
    val used = Tensor("blk.0.post_attention_norm.weight", Seq(4))
    val message = warnings(loadDecoder(decoderMetadata("qwen35", 4, 1), decoder :+ used))
    assert(message.contains("blk.0.ffn_norm.weight"), message)

  test("the Gemma embedding projection also ignores output.bias"):
    val meta = decoderMetadata("gemma-embedding2", 4, 1, "gemma-embedding2.attention.causal" -> Meta.Bool(false),
      "gemma-embedding2.embedding_length_out" -> Meta.Num(8))
    val message = warnings(loadDecoder(meta, decoder :+ bias("output", 8)))
    assert(message.contains("output.bias"), message)
