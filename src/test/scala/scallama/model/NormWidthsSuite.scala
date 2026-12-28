package scallama.model

import scallama.MadeUpGguf.{Meta, Tensor, decoderMetadata, denseDecoder}
import DecoderLoad.loadDecoder

class NormWidthsSuite extends munit.FunSuite:
  private val metadata = decoderMetadata("gemma3", dim = 8, layers = 1)
  private val tensors = denseDecoder(8) ++ Seq(
    Tensor("blk.0.attn_q_norm.weight", Seq(4)),
    Tensor("blk.0.attn_k_norm.weight", Seq(4)),
    Tensor("blk.0.post_attention_norm.weight", Seq(8)),
    Tensor("blk.0.post_ffw_norm.weight", Seq(8)),
  )

  for norm <- tensors if norm.name.endsWith("norm.weight") do
    val width = norm.dims.head
    for actual <- Seq(width - 1, width + 1) do
      test(s"loading names ${norm.name} with $actual values instead of $width"):
        val changed = tensors.map(t => if t.name == norm.name then t.copy(dims = Seq(actual)) else t)
        val error = intercept[IllegalArgumentException](loadDecoder(metadata, changed))
        for text <- Seq(norm.name, actual.toString, width.toString) do
          assert(error.getMessage.contains(text), error.getMessage)

  test("a gain can span several rows if it has one value per coordinate"):
    loadDecoder(metadata, tensors.map { t =>
      if t.name.endsWith("norm.weight") then t.copy(dims = Seq(2, t.dims.head / 2)) else t
    })

  test("a decoder without query, key or post-block gains still loads"):
    loadDecoder(decoderMetadata("llama", dim = 8, layers = 1), denseDecoder(8))

  test("Qwen3.5 uses post_attention_norm before its feed-forward block"):
    val key = "blk.0.post_attention_norm.weight"
    def load(width: Int): Unit =
      val changed = denseDecoder(8).map {
        case t if t.name == "blk.0.ffn_norm.weight" => t.copy(name = key, dims = Seq(width))
        case t => t
      }
      loadDecoder(decoderMetadata("qwen35", dim = 8, layers = 1), changed)
    load(8)
    val message = intercept[IllegalArgumentException](load(7)).getMessage
    assert(message.contains(key), message)

  private val shared = decoderMetadata("gemma4", 8, 3, "gemma4.attention.shared_kv_layers" -> Meta.Num(1),
    "gemma4.attention.sliding_window" -> Meta.Num(4), "gemma4.attention.sliding_window_pattern" -> Meta.Ints(Seq(1, 0, 1)))
  private val blocks = tensors ++ (1 to 2).flatMap(i => tensors.filter(_.name.startsWith("blk.")).map(t => t.copy(name = t.name.replace("blk.0", s"blk.$i"))))

  test("a layer that borrows keys and values still normalizes its own queries"):
    val key = "blk.2.attn_q_norm.weight"
    loadDecoder(shared, blocks)
    val changed = blocks.map(t => if t.name == key then t.copy(dims = Seq(3)) else t)
    val message = intercept[IllegalArgumentException](loadDecoder(shared, changed)).getMessage
    assert(message.contains(key), message)

  test("a layer that borrows keys and values names the biases it ignores"):
    val extra = Seq("blk.2.attn_q.bias", "blk.2.attn_output.bias")
    val log = new java.io.ByteArrayOutputStream
    Console.withErr(log)(loadDecoder(shared, blocks ++ extra.map(name => Tensor(name, Seq(8)))))
    for name <- extra do assert(log.toString.contains(name), log.toString)
