package scallama.model

import scallama.backend.DeltaShape
import scallama.gguf.GgmlType.{IQ2_S, IQ3_S, MXFP4, Q4_K, Q5_K, Q6_K, Q8_0}

class LargeDecoderHeaderSuite extends munit.FunSuite:
  import Architecture.*

  private final case class Layout(layers: Int, dim: Int, ffn: Int, vocab: Int, context: Int)
  private final case class Attention(heads: Int, base: Float, kv: Int = 8, width: Int = 128)

  private def decoder(id: String, family: Architecture, layout: Layout, attention: Attention,
      experts: Option[ExpertShape] = None, yarn: Option[Yarn] = None): Unit =
    test(s"$id maps every decoder block with its published dimensions") {
      BigHeaders.open(id) { file =>
        val c = ModelConfig.fromGguf(file)
        assertEquals(c.architecture, family)
        assertEquals(Layout(c.layers, c.dim, c.ffnDim, c.vocabSize, c.trainedContext), layout)
        assertEquals(c.experts, experts)
        assertEquals(c.yarn, yarn)
        assertEquals(c.heads, attention.heads)
        assertEquals(c.qDim, attention.heads * attention.width)
        assertEquals(c.kvDim, attention.kv * attention.width)
        if id == "ornith" || id == "ornith122" then
          assertEquals(file[Int]("qwen35moe.nextn_predict_layers"), 1)
          assertEquals(file[Int]("qwen35moe.block_count"), c.layers + 1)
        val hybrid = family == Qwen35Moe
        assertEquals(c.delta, Option.when(hybrid)(DeltaShape(16, 64, 128, 4)))
        assertEquals(c.sharedExpertWidth, Option.when(hybrid)(1024))
        assertEquals(c.deepstack, if family == Qwen3Vl then 3 else 0)
        for i <- 0 until layout.layers do
          val recurrent = hybrid && i % 4 != 3
          val local = family == GptOss && i % 2 == 0
          val expected = AttentionShape(attention.width, if recurrent then 0 else attention.kv,
            if local then 128 else ModelConfig.Unlimited, attention.base,
            ropeFactors = !recurrent && !local, rotated = Option.when(hybrid && !recurrent)(64))
          assertEquals(c.recurrent(i), recurrent, clues(i))
          assertEquals(c.attention(i), expected, clues(i))

        assertEquals(file.tensor("output.weight").tpe, if family == GptOss then Q8_0 else if id == "mixiq" then Q5_K else Q6_K)
        val gate = file.tensor(if experts.isDefined then "blk.0.ffn_gate_exps.weight" else "blk.0.ffn_gate.weight")
        assertEquals(gate.tpe, if family == GptOss then MXFP4 else if id == "mixiq" then IQ2_S else Q4_K)
        if id == "mixiq" then
          val routed = file.tensors.values.filter(_.name.endsWith("_exps.weight"))
          assertEquals(routed.groupMapReduce(_.tpe)(_ => 1)(_ + _), Map(IQ2_S -> 161, IQ3_S -> 7))
        // One gate tensor alone has 2^31 entries in both 397B models and more in Coder.
        val rows = experts.fold(layout.ffn.toLong)(e => e.count.toLong * e.hidden)
        assertEquals(gate.elems, rows * layout.dim)
        assertEquals(gate.data.byteSize(), gate.tpe.byteSize(rows * layout.dim))
        BigHeaders.mapWeights(file, c)
      }
    }

  private val hybridHeads = Attention(32, 10000000f, kv = 2, width = 256)
  for id <- Seq("q122", "ornith122") do
    decoder(id, Qwen35Moe, Layout(48, 3072, 1024, 248320, 262144), hybridHeads, Some(ExpertShape(256, 8, 1024)))
  // Ornith includes a prediction block after the same 60 target layers.
  for id <- Seq("q397", "ornith") do
    decoder(id, Qwen35Moe, Layout(60, 4096, 1024, 248320, 262144), hybridHeads, Some(ExpertShape(512, 10, 1024)))
  decoder("q235", Qwen3Moe, Layout(94, 4096, 12288, 151936, 262144), Attention(64, 5000000f, kv = 4), Some(ExpertShape(128, 8, 1536)))
  decoder("coder", Qwen3Moe, Layout(62, 6144, 8192, 151936, 262144), Attention(96, 10000000f), Some(ExpertShape(160, 8, 2560)))
  decoder("vl", Qwen3Vl, Layout(64, 5120, 25600, 151936, 262144), Attention(64, 5000000f))
  decoder("q32", Qwen3, Layout(64, 5120, 25600, 151936, 40960), Attention(64, 1000000f))
  decoder("q72", Qwen2, Layout(80, 8192, 29696, 152064, 32768), Attention(64, 1000000f))

  decoder("gptoss", GptOss, Layout(36, 2880, 2880, 201088, 131072), Attention(64, 150000f, width = 64),
    Some(ExpertShape(128, 4, 2880)), Some(Yarn(32, 4096)))
  decoder("llama70", Llama, Layout(80, 8192, 28672, 128256, 131072), Attention(64, 500000f))
  decoder("llama405b", Llama, Layout(126, 16384, 53248, 128256, 131072), Attention(128, 500000f))
  decoder("devstral", Llama, Layout(88, 12288, 28672, 131072, 262144), Attention(96, 1000000f),
    yarn = Some(Yarn(64, 4096, betaFast = 4f, logMultiplier = 1f, wholePairs = true)))
  for id <- Seq("mixtral", "mixiq") do
    decoder(id, Llama, Layout(56, 6144, 16384, 32768, 65536), Attention(48, 1000000f), Some(ExpertShape(8, 2, 16384)))
  decoder("large2b", Llama, Layout(88, 12288, 28672, 32768, 131072), Attention(96, 1000000f))
