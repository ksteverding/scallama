package scallama.model

import java.nio.{ByteBuffer, ByteOrder}
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}
import scala.util.Using
import scallama.gguf.{Dequant, GgmlType, GgufFile}

class GemmaAssistantConfigSuite extends munit.FunSuite:
  private val local = AttentionShape(2, 1, 4, 10000f, false)
  private val full  = AttentionShape(2, 1, ModelConfig.Unlimited, 1000000f, true)
  private val target = ModelConfig(Architecture.Gemma4, 8, 16, 2,
    IArray(local, full, local.copy(borrowed = Some(0)), full.copy(borrowed = Some(1))),
    4, 32, 1e-6f, 1f, 1f, 1f, None)

  /** Tiny two-block assistant. Both kinds of attention have identical KV dimensions. */
  private def fixture[A](change: Map[String, Seq[Int]] => Map[String, Seq[Int]] = identity,
      arch: String = "gemma4-assistant", vocab: Seq[String] = Seq("a", "b", "c", "d"))(run: GgufFile => A): A =
    val common = Map("block_count" -> 2, "embedding_length" -> 4, "embedding_length_out" -> 8, "attention.head_count" -> 2,
      "attention.head_count_kv" -> 1, "feed_forward_length" -> 8, "context_length" -> 32, "nextn_predict_layers" -> 2,
      "attention.shared_kv_layers" -> 2, "attention.key_length" -> 2, "attention.value_length" -> 2,
      "attention.key_length_swa" -> 2, "attention.value_length_swa" -> 2, "attention.sliding_window" -> 4,
      "rope.dimension_count" -> 2, "rope.dimension_count_swa" -> 2)
    val ints = if arch == "gemma4" then common ++ Map("embedding_length" -> 8, "nextn_predict_layers" -> 0, "attention.shared_kv_layers" -> 0)
      else common
    val floats = Map("rope.freq_base" -> 1000000f, "rope.freq_base_swa" -> 10000f, "attention.layer_norm_rms_epsilon" -> 1e-6f)
    val globals = Map("nextn.pre_projection.weight" -> Seq(4, 16), "nextn.post_projection.weight" -> Seq(8, 4),
      "token_embd.weight" -> Seq(4, 4), "output_norm.weight" -> Seq(4), "rope_freqs.weight" -> Seq(1))
    val layer = Map("attn_norm" -> Seq(4), "attn_q" -> Seq(4, 4), "attn_q_norm" -> Seq(2), "attn_output" -> Seq(4, 4),
      "post_attention_norm" -> Seq(4), "ffn_norm" -> Seq(4), "ffn_gate" -> Seq(8, 4), "ffn_up" -> Seq(8, 4),
      "ffn_down" -> Seq(4, 8), "post_ffw_norm" -> Seq(4), "layer_output_scale" -> Seq(1))
    val matrices = if arch == "gemma4" then Map("token_embd.weight" -> Seq(4, 8), "output_norm.weight" -> Seq(8),
      "blk.0.attn_norm.weight" -> Seq(8), "blk.1.attn_norm.weight" -> Seq(8),
      "blk.0.attn_k.weight" -> Seq(2, 8), "blk.0.attn_v.weight" -> Seq(2, 8), "blk.1.attn_k.weight" -> Seq(2, 8))
      else globals ++ (for i <- 0 until 2; (name, dims) <- layer yield s"blk.$i.$name.weight" -> dims)
    val tensors = change(matrices).toSeq
    val b = ByteBuffer.allocate(16384).order(ByteOrder.LITTLE_ENDIAN)
    def string(value: String): Unit =
      val data = value.getBytes(StandardCharsets.UTF_8)
      b.putLong(data.length).put(data): Unit
    b.putInt(0x46554747).putInt(3).putLong(tensors.length).putLong(ints.size + floats.size + 3L)
    string("general.architecture")
    b.putInt(8)
    string(arch)
    string("tokenizer.ggml.tokens")
    b.putInt(9).putInt(8).putLong(vocab.length)
    vocab.foreach(string)
    for (key, n) <- ints do
      string(s"$arch.$key")
      b.putInt(4).putInt(n)
    for (key, v) <- floats do
      string(s"$arch.$key")
      b.putInt(6).putFloat(v)
    string(s"$arch.attention.sliding_window_pattern")
    b.putInt(9).putInt(7).putLong(2).put(1.toByte).put(0.toByte)
    val offsets = tensors.scanLeft(0L)((offset, tensor) => offset + Math.ceilDiv(tensor._2.product * 4, 32) * 32L)
    tensors.lazyZip(offsets).foreach { (tensor, offset) =>
      val (name, dims) = tensor
      string(name)
      b.putInt(dims.length)
      dims.reverse.foreach(d => b.putLong(d))
      b.putInt(0).putLong(offset)
    }
    val path = Files.createTempFile("gemma-assistant-config", ".gguf")
    try
      Files.write(path, b.array.take(Math.ceilDiv(b.position(), 32) * 32 + offsets.last.toInt))
      Using.resource(GgufFile.open(path))(run)
    finally Files.delete(path)

  test("KV source follows attention kind even when sliding and full layers have identical shapes") {
    fixture() { file =>
      val c = GemmaAssistantConfig.geometry(file, target)
      assertEquals(c.attention.toList, List(local.copy(borrowed = Some(0)), full.copy(borrowed = Some(1))))
      val bad = target.copy(attention = IArray(local, full.copy(kvHeads = 2)))
      assert(intercept[IllegalArgumentException](GemmaAssistantConfig.geometry(file, bad)).getMessage.contains("KV layer 1"))
    }
  }

  test("graph loading checks architecture, backbone, vocabulary and named tensor dimensions") {
    fixture(arch = "gemma4")(g => assert(intercept[IllegalArgumentException](GemmaAssistantConfig.geometry(g, target)).getMessage.contains("expected a gemma4-assistant")))
    fixture() { g =>
      assert(intercept[IllegalArgumentException](GemmaAssistantConfig.geometry(g, target.copy(dim = 6))).getMessage.contains("backbone width"))
      assert(intercept[IllegalArgumentException](GemmaAssistantConfig.geometry(g, target.copy(vocabSize = 5))).getMessage.contains("token_embd.weight"))
    }
    fixture(_.updated("nextn.pre_projection.weight", Seq(16, 4))) { g =>
      assert(intercept[IllegalArgumentException](GemmaAssistantConfig.geometry(g, target)).getMessage.contains("nextn.pre_projection"))
    }
    fixture(_ - "blk.1.post_ffw_norm.weight") { g =>
      assert(intercept[IllegalArgumentException](GemmaAssistantConfig.geometry(g, target)).getMessage.contains("blk.1.post_ffw_norm"))
    }
  }

  test("same-shaped targets require identical token IDs and a known checkpoint pair") {
    fixture() { assistant =>
      fixture(arch = "gemma4", vocab = Seq("b", "a", "c", "d")) { t =>
        assert(intercept[IllegalArgumentException](GemmaAssistantConfig.fromGguf(assistant, t)).getMessage.contains("token IDs"))
      }
      fixture(arch = "gemma4") { t =>
        assert(intercept[IllegalArgumentException](GemmaAssistantConfig.fromGguf(assistant, t)).getMessage.contains("unrecognized Gemma target checkpoint"))
      }
    }
  }

  test("only a tied global producer may omit its V projection") {
    fixture(arch = "gemma4") { t =>
      GemmaAssistantConfig.validateTargetKv(t, target, tiedGlobalValues = true)
      assert(intercept[IllegalArgumentException] {
        GemmaAssistantConfig.validateTargetKv(t, target, tiedGlobalValues = false)
      }.getMessage.contains("missing tensor 'blk.1.attn_v.weight'"))
    }
    fixture(_.updated("blk.1.attn_v.weight", Seq(2, 8)), "gemma4") { t =>
      GemmaAssistantConfig.validateTargetKv(t, target, tiedGlobalValues = false)
    }
    fixture(_ - "blk.0.attn_v.weight", "gemma4") { t =>
      assert(intercept[IllegalArgumentException] {
        GemmaAssistantConfig.validateTargetKv(t, target, tiedGlobalValues = true)
      }.getMessage.contains("missing tensor 'blk.0.attn_v.weight'"))
    }
    fixture(_.updated("blk.1.attn_k.weight", Seq(8, 2)), "gemma4") { t =>
      assert(intercept[IllegalArgumentException] {
        GemmaAssistantConfig.validateTargetKv(t, target, tiedGlobalValues = true)
      }.getMessage.contains("blk.1.attn_k.weight"))
    }
  }

  test("a recognized assistant must share its producer's rotary divisors") {
    val draft = Path.of(sys.props("user.home"), ".cache", "scallama", "models", "gemma-4-e2b-it-assistant-ollama.gguf")
    val path = ModelStore.resolve("gemma4:e2b").toOption
    assume(path.isDefined && Files.isRegularFile(draft), "E2B target or assistant is unavailable locally")
    Using.resources(GgufFile.open(path.get), GgufFile.open(draft)) { (producer, assistant) =>
      val _ = GemmaAssistantConfig.fromGguf(assistant, producer)
      val factors = assistant.tensor("rope_freqs.weight")
      assertEquals(factors.tpe, GgmlType.F32)
      val table = factors.data.toArray(java.lang.foreign.ValueLayout.JAVA_BYTE)
      val bytes = Files.readAllBytes(draft)
      val at = bytes.indexOfSlice(table.toIndexedSeq)
      assert(at >= 0)
      val copy = Files.createTempFile("gemma-assistant-divisors", ".gguf")
      try
        val first = Dequant.all(factors).head
        for divisor <- Seq(first / 2, 0f) do
          ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).putFloat(at, divisor)
          Files.write(copy, bytes)
          Using.resource(GgufFile.open(copy)) { changed =>
            assertEquals(Dequant.all(changed.tensor("rope_freqs.weight")).head, divisor)
            val _ = intercept[IllegalArgumentException](GemmaAssistantConfig.fromGguf(changed, producer))
          }
      finally Files.delete(copy)
    }
  }

  for (tag, dim, owners) <- Seq(("e2b", 256, List(13, 13, 13, 14)), ("12b", 1024, List(46, 46, 46, 47))) do
    test(s"installed $tag Ollama GGUF matches its published assistant and last KV producers") {
      val draft = Path.of(sys.props("user.home"), ".cache", "scallama", "models", s"gemma-4-$tag-it-assistant-ollama.gguf")
      val path = ModelStore.resolve(s"gemma4:$tag").toOption
      assume(path.isDefined && Files.isRegularFile(draft), s"$tag target or assistant is unavailable locally")
      Using.resources(GgufFile.open(path.get), GgufFile.open(draft)) { (t, a) =>
        val c = GemmaAssistantConfig.fromGguf(a, t)
        assertEquals(c.dim, dim)
        assertEquals(c.vocabSize, 262144)
        assertEquals(c.attention.map(_.borrowed).toList, owners.map(Some(_)))
      }
    }
