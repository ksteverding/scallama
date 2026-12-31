package scallama.model.latent

import java.io.RandomAccessFile
import java.nio.file.Files
import scala.util.Using
import scallama.MadeUpGguf.{Meta, Tensor, bytes, withFile}
import scallama.gguf.GgmlType.{F16, F32, Q4_K, Q5_K, Q6_K, Q8_0}
import scallama.gguf.GgufFile

class GlmLoaderSuite extends munit.FunSuite:
  private lazy val tensors = GlmFixture.tensors.map(t => Tensor(t.name, t.dims))

  private def checkRefusal(name: String)(file: GgufFile): Unit =
    val c = GlmConfig.fromGguf(file)
    val error = intercept[IllegalArgumentException](GlmWeights.validate(file, c))
    assert(error.getMessage.contains(name), clues(name, error.getMessage))

  private def refusesTensor(name: String, directory: Seq[Tensor]): Unit =
    withFile(GlmFixture.metadata, directory)(checkRefusal(name))

  test("every tensor is required with its exact axes and an allowed storage type") {
    for (t, i) <- tensors.zipWithIndex do
      val wrong = if t.dims.length == 1 then 1 +: t.dims else t.dims.dropRight(2) ++ t.dims.takeRight(2).reverse
      refusesTensor(t.name, tensors.patch(i, Nil, 1))
      refusesTensor(t.name, tensors.updated(i, t.copy(dims = wrong)))
      refusesTensor(t.name, tensors.updated(i, t.copy(tpe = F16)))
  }

  test("extra projections, biases and prediction blocks are refused") {
    for name <- Seq("blk.0.attn_q_b.bias", "blk.0.attn_q_norm.weight", "blk.1.attn_kv_b.weight",
      "blk.1.ffn_gate.weight", "blk.3.nextn.eh_proj.weight")
    do refusesTensor(name, tensors :+ Tensor(name, Seq(1)))
  }

  test("loading checks every expert selection bias, including the last entry of the last block") {
    val name = "blk.2.exp_probs_b.bias"
    for value <- Seq(Float.NaN, Float.NegativeInfinity) do
      val bad = tensors.map(t => if t.name == name then t.copy(f32 = Seq(0f, 0f, 0f, value)) else t)
      withFile(GlmFixture.metadata, bad) { file =>
        val error = intercept[IllegalArgumentException](GlmModel.load(file).close())
        assert(error.getMessage.contains(name), error.getMessage)
      }
  }

  test("a nonfinite router cannot silently exclude a routed expert") {
    val name = "blk.2.ffn_gate_inp.weight"
    val bad = tensors.map(t => if t.name == name then t.copy(f32 = Vector.fill(31)(0f) :+ Float.NaN) else t)
    refusesTensor(name, bad)
  }

  // The model parameters and tensor directory from research/glm-4.7-flash.md.
  private val settings = Seq(
    "block_count" -> Meta.Num(47), "context_length" -> Meta.Num(202752), "embedding_length" -> Meta.Num(2048),
    "vocab_size" -> Meta.Num(154880), "attention.head_count" -> Meta.Num(20), "attention.head_count_kv" -> Meta.Num(1),
    "attention.q_lora_rank" -> Meta.Num(768), "attention.kv_lora_rank" -> Meta.Num(512),
    "attention.key_length" -> Meta.Num(576), "attention.value_length" -> Meta.Num(512),
    "attention.key_length_mla" -> Meta.Num(256), "attention.value_length_mla" -> Meta.Num(256),
    "attention.layer_norm_rms_epsilon" -> Meta.Real(1e-5f), "rope.dimension_count" -> Meta.Num(64),
    "rope.freq_base" -> Meta.Real(1000000f), "feed_forward_length" -> Meta.Num(10240),
    "leading_dense_block_count" -> Meta.Num(1), "expert_feed_forward_length" -> Meta.Num(1536),
    "expert_count" -> Meta.Num(64), "expert_used_count" -> Meta.Num(4), "expert_shared_count" -> Meta.Num(1),
    "expert_group_count" -> Meta.Num(1), "expert_group_used_count" -> Meta.Num(1), "expert_gating_func" -> Meta.Num(2),
    "expert_weights_norm" -> Meta.Bool(true), "expert_weights_scale" -> Meta.Real(1.8f),
  )

  private val globals = Seq(Tensor("token_embd.weight", Seq(154880, 2048), Q4_K), Tensor("output_norm.weight", Seq(2048)),
    Tensor("output.weight", Seq(154880, 2048), Q6_K))
  private val attention = Seq(
    Tensor("attn_norm.weight", Seq(2048)), Tensor("ffn_norm.weight", Seq(2048)),
    Tensor("attn_q_a.weight", Seq(768, 2048), Q4_K), Tensor("attn_q_a_norm.weight", Seq(768)),
    Tensor("attn_q_b.weight", Seq(5120, 768), Q4_K), Tensor("attn_kv_a_mqa.weight", Seq(576, 2048), Q8_0),
    Tensor("attn_kv_a_norm.weight", Seq(512)), Tensor("attn_k_b.weight", Seq(20, 512, 192), Q8_0),
    Tensor("attn_v_b.weight", Seq(20, 256, 512), Q8_0), Tensor("attn_output.weight", Seq(2048, 5120), Q4_K),
  )
  private val dense = Seq(Tensor("ffn_gate.weight", Seq(10240, 2048), Q4_K), Tensor("ffn_up.weight", Seq(10240, 2048), Q4_K),
    Tensor("ffn_down.weight", Seq(2048, 10240), Q6_K))
  private val sixBit = (1 to 4).toSet ++ (7 to 37 by 3) ++ (40 to 46)
  private def routed(layer: Int): Seq[Tensor] = Seq(
    Tensor("ffn_gate_inp.weight", Seq(64, 2048)), Tensor("exp_probs_b.bias", Seq(64)),
    Tensor("ffn_gate_exps.weight", Seq(64, 1536, 2048), Q4_K), Tensor("ffn_up_exps.weight", Seq(64, 1536, 2048), Q4_K),
    Tensor("ffn_down_exps.weight", Seq(64, 2048, 1536), if sixBit(layer) then Q6_K else Q4_K),
    Tensor("ffn_gate_shexp.weight", Seq(1536, 2048), Q5_K), Tensor("ffn_up_shexp.weight", Seq(1536, 2048), Q5_K),
    Tensor("ffn_down_shexp.weight", Seq(2048, 1536), Q6_K),
  )

  test("the processor loads all 844 entries of the GLM-4.7-Flash Q4_K_M directory") {
    val fields = ("general.architecture" -> Meta.Str("deepseek2")) +: settings.map((key, v) => s"deepseek2.$key" -> v)
    val directory = globals ++ (0 until 47).flatMap { i =>
      val feed = if i == 0 then dense else routed(i)
      (attention ++ feed).map(t => t.copy(name = s"blk.$i.${t.name}"))
    }
    val header = bytes(fields, directory, header = true)
    // Write only the header. The sparse tail covers the original file after its aligned header.
    val weightBytes = 18312339808L - 9475936L
    val path = Files.createTempFile(java.nio.file.Path.of("target"), "glm-flash", ".gguf")
    try
      Using.resource(new RandomAccessFile(path.toFile, "rw")) { out =>
        out.write(header)
        out.setLength(header.length + weightBytes)
      }
      Using.resource(GgufFile.open(path)) { file =>
        val stored = file.storedTensors.values
        assertEquals(stored.size, 844)
        assertEquals(stored.iterator.map(_.data.byteSize()).sum, weightBytes)
        assertEquals(stored.groupMapReduce(_.tpe)(_ => 1)(_ + _), Map(F32 -> 281, Q4_K -> 260, Q5_K -> 92, Q6_K -> 70, Q8_0 -> 141))
        Using.resource(GlmModel.load(file)) { model =>
          val c = model.config
          assertEquals(c.layers, 47)
          assertEquals(c.context, 202752)
          assertEquals(c.vocab, 154880)
          assertEquals(c.heads, 20)
          assertEquals(c.rowWidth, 576)
          assertEquals(c.keyWidth, 256)
          assertEquals(c.plain, 192)
          assertEquals(c.value, 256)
          assertEquals(c.used, 4)
          assertEquals(c.scale, 1.8f)
        }
      }
    finally Files.delete(path)
  }
