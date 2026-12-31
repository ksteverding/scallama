package scallama.model

import scallama.MadeUpGguf.{Meta, Tensor, decoderMetadata, denseDecoder, meta, withFile}

class ModelDefaultsSuite extends munit.FunSuite:
  test("the dense draft resumes probing at the position it announces") {
    val gate = DenseDraftCost(_ => 100e6, 100e6, 3e6).gate(Some(1))
    val log = new java.io.ByteArrayOutputStream
    Console.withErr(log) {
      for position <- 1 to 8 do gate.completed(position, 120000000L, 1, 0)
    }
    assertEquals(log.toString, f"Dense draft paused (observed ${120.0}%.1f ms/token, plain ${100.0}%.1f ms/token). Probing after 4 positions." + System.lineSeparator())
    val next = 8 + DenseDraftGate.FirstProbe
    assertEquals(next, 12)
    assertEquals(gate.start(4, next - 1, greedy = true), 0)
    assertEquals(gate.start(4, next, greedy = true), 1)
  }

  test("Gemma 3 windows keep the fallback base even when global layers name a different one") {
    def read(extra: (String, Meta)*) =
      withFile(decoderMetadata("gemma3", 4, 1, extra*), denseDecoder(4))(ModelConfig.fromGguf)
    val plain = read()
    val window = read("gemma3.attention.sliding_window" -> Meta.Num(4), "gemma3.rope.freq_base" -> Meta.Real(1e6f))
    assertEquals(plain.attention.head.ropeBase, 10000f)
    assertEquals(window.attention.head.ropeBase, plain.attention.head.ropeBase)
    assertEquals(plain.layerNormEps, 1e-5f)
    assertEquals(read("gemma3.attention.layer_norm_epsilon" -> Meta.Real(1e-4f)).layerNormEps, 1e-4f)
  }

  test("Lightning names the largest number of experts per token it accepts") {
    LightningFiles.tiny { original =>
      val fields = original.metadata.map((k, v) => k -> meta(v)).updated("nemotron_h_moe.expert_used_count", Meta.Num(33))
      withFile(fields.toSeq, Nil) { file =>
        val error = intercept[IllegalArgumentException](ModelConfig.fromGguf(file))
        assertEquals(error.getMessage, "requirement failed: nemotron_h_moe.expert_used_count is 33, expected at most 32")
      }
    }
  }

  test("NemoChonk names the largest group count it accepts") {
    val fields = decoderMetadata("nemochonk", 4, 1, "nemochonk.hyper_connection.count" -> Meta.Num(3),
      "nemochonk.ssm.group_count" -> Meta.Num(257))
    val tensors = denseDecoder(4) ++ Seq(Tensor("output.weight", Seq(8, 4)), Tensor("hc_head_read.weight", Seq(3)))
    withFile(fields, tensors) { file =>
      val error = intercept[IllegalArgumentException](ModelConfig.fromGguf(file))
      assertEquals(error.getMessage, "requirement failed: nemochonk.ssm.group_count is 257, expected at most 256")
    }
  }
