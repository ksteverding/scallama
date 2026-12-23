package scallama.model

import java.nio.{ByteBuffer, ByteOrder}
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import scallama.gguf.GgufFile
import scala.util.{Random, Using}

/** A model with recurrent layers, written to a temporary file: two recurrent layers
  * separated by a KV layer. Shared by the recovery and scheduler suites.
  */
private[scallama] object RecurrentModelFile:
  def file[A](delta: Boolean, tokenizer: Boolean = false, context: Int = 64)(body: GgufFile => A): A =
    val d = 32
    val arch = if delta then "qwen35" else "lfm2"
    val settings = Seq("block_count" -> 3, "embedding_length" -> d, "feed_forward_length" -> d, "attention.head_count" -> 1, "context_length" -> context) ++
      (if delta then Seq("ssm.state_size" -> d, "ssm.group_count" -> 1, "ssm.time_step_rank" -> 1, "ssm.inner_size" -> d, "ssm.conv_kernel" -> 3)
       else Seq("shortconv.l_cache" -> 3))
    val global = Seq("token_embd.weight" -> Seq(d, d), "output_norm.weight" -> Seq(d))
    val tensors = global ++ (0 until 3).flatMap { i =>
      val norms = Seq("attn_norm", if delta then "post_attention_norm" else "ffn_norm").map(_ + ".weight" -> Seq(d))
      val ffn = Seq("ffn_gate", "ffn_up", "ffn_down").map(_ + ".weight" -> Seq(d, d))
      val mixer =
        if i == 1 then Seq("attn_q", "attn_k", "attn_v", "attn_output").map(_ + ".weight" -> Seq(d, d))
        else if delta then Seq(
          "attn_qkv.weight" -> Seq(3 * d, d), "attn_gate.weight" -> Seq(d, d), "ssm_beta.weight" -> Seq(1, d), "ssm_alpha.weight" -> Seq(1, d),
          "ssm_out.weight" -> Seq(d, d), "ssm_conv1d.weight" -> Seq(3 * d, 3), "ssm_dt.bias" -> Seq(1), "ssm_a" -> Seq(1), "ssm_norm.weight" -> Seq(d),
        )
        else Seq("shortconv.in_proj.weight" -> Seq(3 * d, d), "shortconv.conv.weight" -> Seq(d, 3), "shortconv.out_proj.weight" -> Seq(d, d))
      (norms ++ ffn ++ mixer).map((name, shape) => s"blk.$i.$name" -> shape)
    }
    val offsets = tensors.scanLeft(0) { case (at, (_, shape)) =>
      at + Math.ceilDiv(shape.product * 4, 32) * 32
    }
    val bytes = ByteBuffer.allocate(8192 + offsets.last).order(ByteOrder.LITTLE_ENDIAN)
    def string(s: String): Unit =
      val raw = s.getBytes(StandardCharsets.UTF_8)
      bytes.putLong(raw.length).put(raw): Unit
    bytes.putInt(0x46554747).putInt(3).putLong(tensors.size).putLong(settings.size + (if delta then 3 else 2) + (if tokenizer then 4 else 0))
    string("general.architecture")
    bytes.putInt(8)
    string(arch)
    settings.foreach { (key, v) =>
      string(s"$arch.$key")
      bytes.putInt(5).putInt(v)
    }
    string(s"$arch.attention." + (if delta then "recurrent_layers" else "head_count_kv"))
    bytes.putInt(9).putInt(5).putLong(3)
    (if delta then Seq(1, 0, 1) else Seq(0, 1, 0)).foreach(bytes.putInt)
    if delta then
      // An uneven M-RoPE split, with two extra pairs that keep the time coordinate.
      string(s"$arch.rope.dimension_sections")
      bytes.putInt(9).putInt(5).putLong(4)
      Seq(8, 4, 4, 0).foreach(bytes.putInt)
    if tokenizer then
      string("tokenizer.ggml.model")
      bytes.putInt(8)
      string("gpt2")
      string("tokenizer.ggml.tokens")
      bytes.putInt(9).putInt(8).putLong(d)
      (0 until d).foreach(i => string(s"t$i"))
      string("tokenizer.ggml.token_type")
      bytes.putInt(9).putInt(5).putLong(d)
      (0 until d).foreach(_ => bytes.putInt(1))
      string("tokenizer.ggml.eos_token_id")
      bytes.putInt(5).putInt(0): Unit
    tensors.lazyZip(offsets).foreach { (tensor, at) =>
      string(tensor(0))
      bytes.putInt(tensor(1).length)
      tensor(1).reverse.foreach(v => bytes.putLong(v))
      bytes.putInt(0).putLong(at)
    }
    val first = Math.ceilDiv(bytes.position(), 32) * 32
    val rng = Random(37)
    tensors.zip(offsets).foreach { case ((name, shape), offset) =>
      bytes.position(first + offset)
      for _ <- 0 until shape.product do bytes.putFloat(if name.contains("norm") then 1f else if name.endsWith("ssm_a") then -0.4f else (rng.nextGaussian() * 0.15).toFloat)
    }
    val path = Files.createTempFile("scallama-recurrent", ".gguf")
    try
      Files.write(path, bytes.array.take(bytes.position()))
      Using.resource(GgufFile.open(path))(body)
    finally Files.delete(path)
