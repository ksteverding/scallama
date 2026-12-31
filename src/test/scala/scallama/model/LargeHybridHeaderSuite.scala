package scallama.model

import scallama.backend.{ExpertGating, ExpertRouting, RouterBiasSpace}
import scallama.gguf.{GgmlType, GgufFile}
import scallama.gguf.GgmlType.*

class LargeHybridHeaderSuite extends munit.FunSuite:
  private final case class Widths(model: Int, latent: Int, hidden: Int, shared: Int)
  private final case class Formats(up: GgmlType, down: GgmlType, projection: GgmlType, router: GgmlType)

  private def checkExperts(file: GgufFile, layer: Int, widths: Widths, formats: Formats, sharedDown: GgmlType): Unit =
    def check(name: String, format: GgmlType, dims: Int*): Unit =
      val t = file.tensor(s"blk.$layer.$name")
      assertEquals(t.shape.toSeq, dims, t.name)
      assertEquals(t.tpe, format, t.name)
      assertEquals(t.data.byteSize(), format.byteSize(dims.foldLeft(1L)(_ * _)), t.name)

    import widths.*
    check("ffn_gate_inp.weight", formats.router, 512, model)
    check("exp_probs_b.bias", F32, 512)
    check("ffn_latent_down.weight", formats.projection, latent, model)
    check("ffn_latent_up.weight", formats.projection, model, latent)
    check("ffn_up_exps.weight", formats.up, 512, hidden, latent)
    check("ffn_down_exps.weight", formats.down, 512, latent, hidden)
    check("ffn_up_shexp.weight", formats.projection, shared, model)
    check("ffn_down_shexp.weight", sharedDown, model, shared)

  private val flashWidths = Widths(5632, 1536, 7168, 7168)
  private val flashBf16 = Formats(MXFP4, MXFP4, BF16, BF16)
  private val sharedQ6 = Set(3, 4, 5, 8, 11, 17, 20, 23, 29, 32, 38, 41, 44, 46, 48, 49, 52)

  private def checkFlashLayers(c: ModelConfig): Unit =
    // In the publisher's hybrid_layer_pattern each attention layer follows a mixer with no feed-forward block.
    val attention = Set(3, 7, 11, 15, 19, 23, 27, 32, 36, 40, 44, 48)
    val dense = Set(0, 1, 50, 51)
    val noFeed = attention.map(_ - 1)
    val nemo = c.nemo.get
    assertEquals(c.recurrent.toSeq, Seq.tabulate(52)(i => !attention(i)))
    assertEquals(nemo.dense.toSeq, Seq.tabulate(52)(i => if dense(i) then 22528 else 0))
    assertEquals(nemo.routed.toSeq, Seq.tabulate(52)(i => if dense(i) || noFeed(i) then 0 else flashWidths.hidden))

  for (id, predictions, formats) <- Seq(
    ("flash", 0, Formats(MXFP4, MXFP4, Q8_0, F32)),
    ("flash2", 0, Formats(MXFP4, Q2_K, Q8_0, F32)),
    ("flash434", 1, flashBf16),
    ("flashiq", 1, Formats(IQ2_XXS, IQ2_XXS, Q6_K, BF16)),
    ("flashq4", 1, Formats(MXFP4, MXFP4, Q4_K, F32)),
  ) do
    test(s"$id has Flash routing and decay, with 52 decoder layers") {
      BigHeaders.open(id) { file =>
        assertEquals(file[Float]("nemochonk.ssm.decay_min"), -20f)
        assertEquals(file[String]("nemochonk.router_bias_space"), "logit")

        assertEquals(file[Int]("nemochonk.block_count"), 52 + predictions)
        assertEquals(file.get[Int]("nemochonk.nextn_predict_layers").getOrElse(0), predictions)
        assertEquals(file.tensors.size, 1348 + 26 * predictions)
        val (prediction, base) = file.tensors.values.partition(_.name.startsWith("blk.52."))
        assertEquals(base.iterator.map(_.elems).sum, 422_234_747_987L)
        assertEquals(prediction.size, 26 * predictions)
        assertEquals(prediction.iterator.map(_.elems).sum, 11_540_386_560L * predictions)
        val widths = file[IArray[Int]]("nemochonk.expert_feed_forward_length")
        val layers = widths.indices.filter(widths(_) > 0)
        assertEquals(layers.size, 36 + predictions)
        for l <- layers do
          // The prediction block in the IQ2 file keeps MXFP4 experts.
          val types = if id == "flashiq" && l == 52 then flashBf16 else formats
          val down = if id == "flashq4" && sharedQ6(l) then Q6_K else types.projection
          checkExperts(file, l, flashWidths, types, down)
        if formats.up == MXFP4 then assertEquals(file.tensor("blk.3.ffn_up_exps.weight").data.byteSize(), 2994733056L)

        val c = ModelConfig.fromGguf(file)
        assertEquals(c.architecture, Architecture.NemoChonk)
        assertEquals(c.delta.get.decayMin, -20f)
        assertEquals(c.expertRouting, ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = 3.16f, biasSpace = RouterBiasSpace.Logit))
        assertEquals(c.layers, 52)
        assertEquals(c.dim, flashWidths.model)
        assertEquals(c.heads, 32)
        assertEquals(c.kvDim, 256)
        assertEquals(c.recurrent.count(identity), 40)
        assertEquals(c.nemo.get.latent, flashWidths.latent)
        assertEquals(c.nemo.get.dense.count(_ == 22528), 4)
        assertEquals(c.nemo.get.routed.count(_ == flashWidths.hidden), 36)
        checkFlashLayers(c)
        assertEquals(c.experts, Some(ExpertShape(512, 10, 7168)))
        assertEquals(c.indexer, Some(IndexerShape(8, 128, 2048, block = 1)))
        assertEquals(c.trainedContext, 1048576)
        assertEquals(c.statePlanes(2048), Seq(52428800L, 13516800L))
        assertEquals(c.statePlanes(1048576), Seq(52428800L, 13516800L, 6442450944L))
        BigHeaders.mapWeights(file, c)
      }
    }

  private val superWidths = Widths(4096, 1024, 2688, 5376)
  for (id, widths, formats) <- Seq(
    ("super3", superWidths, Formats(Q4_K, Q5_1, Q8_0, F32)),
    ("super35", superWidths, Formats(Q4_0, Q4_0, Q8_0, F32)),
    ("ultra3", Widths(8192, 2048, 5120, 10240), Formats(Q4_K, Q5_K, Q8_0, F32)),
  ) do
    test(s"$id loads with latent experts and maps every decoder weight") {
      BigHeaders.open(id) { file =>
        val ultra = id == "ultra3"
        val layers = if ultra then 108 else 88
        val expertCount = if ultra then 48 else 40
        val attentionIdx = if ultra then IndexedSeq(7, 14, 23, 32, 39, 48, 57, 64, 73, 82, 89, 98)
          else IndexedSeq(7, 16, 25, 36, 47, 58, 69, 78)
        val c = ModelConfig.fromGguf(file)
        val l = c.lightning.get
        assertEquals(c.architecture, Architecture.NemotronHMoe)
        assertEquals(c.layers, layers)
        assertEquals(c.dim, widths.model)
        assertEquals(c.heads, widths.model / 128)
        assertEquals(c.kvDim, 256)
        assertEquals(c.vocabSize, 131072)
        assertEquals(c.trainedContext, 1048576)
        assertEquals(c.normEps, 1e-5f)
        assertEquals(c.experts, Some(ExpertShape(512, 22, widths.hidden)))
        assertEquals(c.sharedExpertWidth, Some(widths.shared))
        assertEquals(c.expertRouting, ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = 5f))
        assertEquals(l.latent, Some(widths.latent))
        assertEquals(l.blocks.indices.filter(l.blocks(_) == LightningBlock.Attention), attentionIdx)
        assertEquals(l.blocks.count(_ == LightningBlock.Experts), expertCount)
        assertEquals(c.recurrent.count(identity), expertCount)
        val expertLayers = l.blocks.indices.filter(l.blocks(_) == LightningBlock.Experts)
        for layer <- expertLayers do
          val types = if layer == 107 then formats.copy(down = Q6_K) else formats
          checkExperts(file, layer, widths, types, Q8_0)
        BigHeaders.mapWeights(file, c)
      }
    }
