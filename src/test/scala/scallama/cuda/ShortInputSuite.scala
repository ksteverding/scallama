package scallama.cuda

import java.lang.foreign.{Arena, ValueLayout}
import java.nio.{ByteBuffer, ByteOrder}
import scala.concurrent.duration.Duration
import scala.util.Using
import scallama.{CardSuite, ExpertFixture, Fixtures, MadeUpGguf, SoftCard}
import scallama.backend.{Activation, Backend, CpuBackend, StablePass}
import scallama.gguf.{GgmlType, GgufFile, TensorInfo}
import scallama.model.{Architecture, DenseRequest, ExpertShape, ModelConfig, SlidingWindowFixture}

private[cuda] object WideRows:
  def request(architecture: Architecture, file: GgufFile): DenseRequest =
    val config = ModelConfig.fromGguf(file).copy(architecture = architecture, experts = Some(ExpertShape(24, 4, 256)))
    DenseRequest(file, config, 512, 1024, 1)

  /** @param stores  formats of which the model's file has a matrix too, so that their kernels are compiled with the others
    * @param mixture formats of the experts in the model's file
    */
  def withDevice(architecture: Architecture, stable: Boolean = false, experts: Option[String] = None, products: Option[String] = None,
      stores: Seq[GgmlType] = Nil, mixture: Seq[GgmlType] = Nil)(run: CudaBackend => Unit): Unit =
    def on(file: GgufFile) =
      Using.resource(CudaBackend(productsBy = products, expertsBy = experts, stableBatching = stable, dense = Some(request(architecture, file))))(run)
    def matrix(name: String, tpe: GgmlType, shape: Int*) = MadeUpGguf.Tensor(name, shape, tpe, raw = Seq.fill(tpe.byteSize(shape.product).toInt)(0))
    SlidingWindowFixture.modelFile(1, everywhere = true) { file =>
      val more = stores.map(tpe => matrix(s"extra.$tpe.weight", tpe, 1, 256)) ++ mixture.zipWithIndex.map((t, i) => matrix(s"blk.0.ffn_${i}_exps.weight", t, 2, 1, 256))
      if more.isEmpty then on(file) else MadeUpGguf.withFile(Nil, more)(other => on(file.supplied(other, more.map(_.name))))
    }

class ShortInputSuite extends CardSuite:
  import KernelRows.Added
  override val cardLimit = Duration(3, "min")

  // Use the target's shape to select its row precision without loading 12B weights.
  private def withDevice(stable: Boolean, warps: Int = 2, tiles: Int = 9, products: String = "rows")(run: CudaBackend => Unit): Unit =
    assume(Fixtures.hasCuda, "requires CUDA")
    SlidingWindowFixture.modelFile(1, everywhere = true) { file =>
      val small = ModelConfig.fromGguf(file)
      val config = small.copy(dim = 3840, ffnDim = 15360, attention = IArray.fill(48)(small.attention.head))
      val request = DenseRequest(file, config, 32, 64, 1)
      Using.resource(CudaBackend(productsBy = Some(products), dense = Some(request), stableBatching = stable,
        rowWarps = Some(warps), rowTiles = Some(tiles)))(run)
    }

  private def compare(gpu: CudaBackend, matrices: Seq[TensorInfo], sizes: Seq[Int], tolerance: Double): Unit =
    val cols = matrices.head.cols
    val gain = Fixtures.f32Tensor("gain", 1, cols, Fixtures.randomVector(cols, 123))
    def on(b: Backend) =
      val weights = matrices.map(b.weight)
      val scale = b.weight(gain)
      (n: Int) =>
        def input(width: Int, seed: Int) =
          val x = b.alloc(n * width)
          b.write(x, Fixtures.randomVector(n * width, seed), n * width)
          x
        def read(buf: b.Buf, width: Int) =
          val data = new Array[Float](n * width)
          b.read(buf, 0, data)
          data
        val x = input(cols, 15 + n)
        val to = weights.zip(matrices).map((w, t) => w -> b.alloc(n * t.rows))
        def result = to.zip(matrices).map((p, t) => read(p._2, t.rows))
        b.matmul(x, n)(to*)
        val plain = result
        b.normalizedMatmul(x, scale, n, cols, 1e-6f, b.alloc(n * cols))(to*)
        val normalized = result
        val gated = matrices.indices.map { i =>
          val w = matrices(i).rows
          val dst = input(w, i)
          b.gatedMatmulAdding(input(cols, 22), input(cols, 23), n, cols, Activation.Gelu)(weights(i), w, dst, b.alloc(n * w))
          read(dst, w)
        }
        plain ++ normalized ++ gated
    Using.resource(CpuBackend()) { cpu =>
      val check = on(cpu)
      val actual = on(gpu)
      for n <- sizes do
        val reference = check(n)
        for (result, i) <- actual(n).zipWithIndex do
          val error = Fixtures.relativeError(result, reference(i))
          assert(error < tolerance, clues(n, i, cols, error))
    }

  test("wide rows cover the quantized weights in Gemma 4 12B, QAT and Q8_0") {
    val weights = Set(GgmlType.Q4_K, GgmlType.Q6_K, GgmlType.Q4_0, GgmlType.Q8_0, GgmlType.IQ4_NL, GgmlType.IQ4_XS, GgmlType.NVFP4,
      GgmlType.IQ1_M, GgmlType.IQ2_XXS, GgmlType.IQ2_XS, GgmlType.IQ2_S, GgmlType.IQ3_XXS, GgmlType.IQ3_S)
    assertEquals(GgmlType.values.filter(t => t.blockElems > 1 && DenseEntries.accepts(t)).toSet, weights)
    assert(!DenseEntries.accepts(GgmlType.Q5_K))
  }

  test("dense Gemma 4 12B refuses Q5_K and keeps Q5_K and Q8_0 off wide tiles") {
    import scallama.MadeUpGguf.Tensor
    def raw(t: TensorInfo) = Tensor(t.name, t.shape.toSeq, t.tpe, raw = t.data.toArray(ValueLayout.JAVA_BYTE).toSeq)
    def denseEntries(denseType: GgmlType): DenseEntries =
      val dim = 256
      val meta = MadeUpGguf.decoderMetadata("gemma4", dim, 1)
      val embd = Tensor("token_embd.weight", Seq(8, dim), f32 = Seq.fill(8 * dim)(0.1f))
      val norm = Tensor("blk.0.attn_norm.weight", Seq(dim), f32 = Seq.fill(dim)(1f))
      val w0 = ExpertFixture.quantized("blk.0.attn_q.weight", IArray(dim, dim), denseType, 17)
      MadeUpGguf.withFile(meta, Seq(embd, norm, raw(w0))) { file =>
        val small = ModelConfig.fromGguf(file)
        val config = small.copy(dim = 3840, ffnDim = 15360, attention = IArray.fill(48)(small.attention.head), experts = None)
        val req = DenseRequest(file, config, 32, 64, 1)
        DenseEntries(req, packed = false, None, gather = false, None)
      }
    assert(denseEntries(GgmlType.Q4_K).wide)
    assert(denseEntries(GgmlType.Q8_0).wide)
    assert(!denseEntries(GgmlType.Q5_K).wide, "dense Gemma 4 12B must not enable 16-bit inputs for Q5_K")
    assert(!denseEntries(GgmlType.Q4_K).wideExperts)
    withDevice(false) { gpu =>
      val kernels = gpu.setup.kernels
      assert(kernels.wideInputs && !kernels.wideExperts && !kernels.extendedWide)
      assertEquals(kernels.integer.keySet, Set(GgmlType.Q4_K, GgmlType.Q6_K, GgmlType.Q8_0, GgmlType.Q4_0))
      val expectedFew = if gpu.setup.driver.hasIntegerTensorCores then Set(GgmlType.Q4_K, GgmlType.Q4_0, GgmlType.Q6_K) else Set.empty[GgmlType]
      assertEquals(kernels.few.keySet, expectedFew)
      assert(kernels.fewGrouped.isEmpty)
    }
  }

  test("Flint and Qwen4 share the base wide expert readers, routed Gemma 4 and Qwen3.5 use the extended set") {
    import Architecture.*
    SlidingWindowFixture.modelFile(1, everywhere = true) { file =>
      val r = WideRows.request(Architecture.Qwen4, file)
      def choice(config: ModelConfig) =
        val entries = DenseEntries(r.copy(config = config), packed = false, None, gather = false, None)
        (entries.wide, entries.wideExperts, entries.extendedExperts)
      val dense = r.config.copy(architecture = Gemma4, dim = 3840, attention = IArray.fill(48)(r.config.attention.head), experts = None)
      val routed = Seq(Flint, Qwen4, Qwen3Moe, GptOss, Gemma4, Qwen35Moe).map(a => choice(r.config.copy(architecture = a)))
      assertEquals(routed :+ choice(dense), Seq(
        (false, true, false), (false, true, false), (false, false, false),
        (false, false, false), (false, true, true), (false, true, true), (true, false, false)))
    }
  }

  test("a router that is loaded as floats does not keep Gemma 4's experts at 8 bits") {
    import scallama.MadeUpGguf.Tensor
    val (dim, hidden, count) = (256, 256, 4)
    val embd = Tensor("token_embd.weight", Seq(8, dim), f32 = Seq.fill(8 * dim)(0.1f))
    val norm = Tensor("blk.0.attn_norm.weight", Seq(dim), f32 = Seq.fill(dim)(1f))
    def experts(gateUp: String) = Seq(
      ExpertFixture.quantized(s"blk.0.$gateUp.weight", IArray(count, 2 * hidden, dim), GgmlType.Q4_K, 26),
      ExpertFixture.quantized("blk.0.ffn_down_exps.weight", IArray(count, dim, hidden), GgmlType.Q4_K, 27),
      ExpertFixture.quantized("blk.0.ffn_gate_inp.weight", IArray(count, dim), GgmlType.Q2_K, 28)).flatMap(ExpertFixture.stored)
    def wide(gateUp: String) = MadeUpGguf.withFile(MadeUpGguf.decoderMetadata("gemma4", dim, 1), Seq(embd, norm) ++ experts(gateUp)) { file =>
      val config = ModelConfig.fromGguf(file).copy(experts = Some(ExpertShape(count, 2, hidden)))
      DenseEntries(DenseRequest(file, config, 64, 128, 1), packed = false, None, gather = false, None).extendedExperts
    }
    assert(wide("ffn_gate_up_exps"))
    assert(!wide("ffn_up_exps"), "a router in Q2_K has no reader for 16-bit inputs")
  }

  test("a partial pool keeps wide expert inputs at full precision on the processor") {
    import scallama.cpu.{ExpertArithmetic, ExpertTrial}
    import Architecture.*
    SlidingWindowFixture.modelFile(1, everywhere = true) { file =>
      val r = WideRows.request(Architecture.Qwen4, file)
      val choices = Seq(Flint, Qwen4, Gemma4, Qwen35Moe, Qwen3Moe, GptOss).map { architecture =>
        val request = r.copy(config = r.config.copy(architecture = architecture))
        val entries = DenseEntries(request, packed = false, None, gather = false, None)
        ExpertTrial.automatic(entries.wideExperts)
      }
      val full = Some(ExpertArithmetic.Float32)
      assertEquals(choices, Seq(full, full, full, full, None, None))
    }
  }

  /** What is chosen for a Qwen4 of one layer: 16-bit inputs, their readers for all formats, and the
    * formats that are compiled for it. `behind` is the format of a prediction layer's experts and dense matrix.
    */
  private def qwen4Wide(expType: GgmlType, downType: GgmlType, denseType: GgmlType = GgmlType.Q4_K, scaledDown: Boolean = false,
      behind: Option[(GgmlType, GgmlType)] = None, table: Option[GgmlType] = None, change: DenseRequest => DenseRequest = identity): (Boolean, Boolean, Set[Added]) =
    import scallama.MadeUpGguf.{Meta, Tensor}
    val (dim, hidden, count) = (256, 256, 4)
    val meta = MadeUpGguf.decoderMetadata("qwen3moe", dim, 1) ++ Seq(
      "qwen3moe.expert_count" -> Meta.Num(count),
      "qwen3moe.expert_used_count" -> Meta.Num(2),
      "qwen3moe.expert_feed_forward_length" -> Meta.Num(hidden),
    )
    val embd = Tensor("token_embd.weight", Seq(8, dim), f32 = Seq.fill(8 * dim)(0.1f))
    val norm = Tensor("blk.0.attn_norm.weight", Seq(dim), f32 = Seq.fill(dim)(1f))
    def layer(i: Int, experts: GgmlType, down: GgmlType, dense: GgmlType) = Seq(
      ExpertFixture.quantized(s"blk.$i.attn_q.weight", IArray(dim, dim), dense, 21),
      ExpertFixture.quantized(s"blk.$i.ffn_gate_exps.weight", IArray(count, hidden, dim), experts, 22),
      ExpertFixture.quantized(s"blk.$i.ffn_up_exps.weight", IArray(count, hidden, dim), experts, 23),
      ExpertFixture.quantized(s"blk.$i.ffn_down_exps.weight", IArray(count, dim, hidden), down, 24)).flatMap(ExpertFixture.stored)
    val extra = Option.when(scaledDown)(Tensor("blk.0.ffn_down_exps.scale", Seq(count), f32 = Seq.fill(count)(1f)))
    val lookup = table.toSeq.flatMap(tpe => ExpertFixture.stored(ExpertFixture.quantized("per_layer_token_embd.weight", IArray(8, dim), tpe, 25)))
    MadeUpGguf.withFile(meta, Seq(embd, norm) ++ layer(0, expType, downType, denseType) ++ extra ++ lookup ++ behind.toSeq.flatMap((experts, dense) => layer(1, experts, experts, dense))) { file =>
      val small = ModelConfig.fromGguf(file)
      val config = small.copy(architecture = Architecture.Qwen4, experts = Some(ExpertShape(count, 2, hidden)))
      val entries = DenseEntries(change(DenseRequest(file, config, 64, 128, 1)), packed = false, None, gather = false, None)
      assert(!entries.extendedExperts)
      (entries.wideExperts, entries.extendedWide, entries.added)
    }

  test("Qwen4's prediction layer counts for its inputs and kernels only where it is loaded, and its n-gram table never") {
    import GgmlType.*
    // Published NVFP4 files keep this layer in BF16, whose experts have no 16-bit reader.
    val behind = Some((BF16, IQ4_NL))
    assertEquals(qwen4Wide(Q4_K, Q6_K, behind = behind), (true, false, Set.empty))
    assertEquals(qwen4Wide(Q4_K, Q6_K, behind = behind, change = _.copy(predictionMode = DenseRequest.Prediction.Layer)), (false, false, Set(Added.Uneven)))
    assertEquals(qwen4Wide(Q4_K, Q6_K, behind = Some((Q8_0, Q4_K)), change = _.copy(predictionMode = DenseRequest.Prediction.Layer)), (true, true, Set.empty))
    assertEquals(qwen4Wide(Q4_K, Q6_K, table = Some(IQ4_NL)), (true, false, Set.empty))
  }

  test("Qwen4 reads Q5_K and Q8_0 experts at 16 bits, with the readers of those formats only where its file has them") {
    import GgmlType.*
    assertEquals(qwen4Wide(Q4_K, Q6_K, Q8_0), (true, false, Set.empty))
    for (experts, down, dense) <- Seq((Q5_K, Q4_K, Q4_K), (Q4_K, Q5_K, Q4_K), (Q4_K, Q8_0, Q4_K), (Q8_0, Q8_0, Q4_K), (Q4_K, Q6_K, Q5_K)) do
      assertEquals(qwen4Wide(experts, down, dense), (true, true, Set.empty), clues(experts, down, dense))
    // What Unsloth's Q4_K_M and UD-IQ3_XXS files mix, and files of one added format alone.
    assertEquals(qwen4Wide(IQ4_XS, Q5_K, Q8_0), (true, true, Set(Added.Uneven)))
    assertEquals(qwen4Wide(IQ3_XXS, IQ3_S, IQ4_XS), (true, false, Set(Added.Uneven, Added.Codebook)))
    for group <- Added.values; tpe <- group.formats do
      assertEquals(qwen4Wide(tpe, tpe, tpe), (true, false, Set(group)), clues(tpe))
      assertEquals(qwen4Wide(Q4_K, Q6_K, tpe), (true, false, Set(group)), clues(tpe))
    // A down matrix that the card writes anew counts as the Q8_0 it becomes there.
    for scaled <- Seq(true, false) do assertEquals(qwen4Wide(Q4_K, Q5_1, scaledDown = scaled), (true, true, Set.empty), clues(scaled))
    // No reader at 16 bits: one such matrix keeps the whole file at 8.
    assertEquals(qwen4Wide(Q3_K, Q4_K), (false, false, Set.empty))
    assertEquals(qwen4Wide(Q4_K, Q4_K, Q2_K), (false, false, Set.empty))

    assume(Fixtures.hasCuda, "requires CUDA")
    WideRows.withDevice(Architecture.Qwen4) { gpu =>
      val kernels = gpu.setup.kernels
      val products = gpu.setup.products
      val tensor = gpu.setup.driver.hasIntegerTensorCores
      assert(kernels.wideInputs && kernels.wideExperts && !kernels.extendedWide)
      assertEquals(kernels.integer.keySet, Set(GgmlType.Q4_K, GgmlType.Q6_K, GgmlType.Q8_0, GgmlType.Q4_0))
      assertEquals(kernels.integer.filter(_._2.experts.isDefined).keySet, Set(GgmlType.Q4_K, GgmlType.Q6_K))
      assertEquals(kernels.few.keySet, if tensor then Set(GgmlType.Q4_K, GgmlType.Q4_0, GgmlType.Q6_K) else Set.empty[GgmlType])
      assertEquals(kernels.fewGrouped.keySet, if tensor then Set(GgmlType.Q4_K, GgmlType.Q6_K) else Set.empty[GgmlType])
      assertEquals(products.rowsThrough(GgmlType.Q8_0), 0)
      assertEquals(products.rowsThrough(GgmlType.Q5_K), 0)
      // Through wide tiles, or wide rows on a card without them: float16 moved Qwen4 past its bound on a Quadro RTX 6000.
      assertEquals(products.rowsThrough(GgmlType.Q4_K), 96)
      assertEquals(products.rowsThrough(GgmlType.Q6_K), 96)
      if products.batched(64).isDefined then
        Using.resource(Arena.ofConfined()) { arena =>
          val q8 = gpu.weight(ExpertFixture.quantized("q8", IArray(256, 256), GgmlType.Q8_0, 29, arena))
          val q4 = gpu.weight(ExpertFixture.quantized("q4", IArray(256, 256), GgmlType.Q4_K, 30, arena))
          assertEquals(products.route(q8, 64), Calibration.Route.Float16)
          if tensor then assertEquals(products.route(q4, 64), Calibration.Route.RowWise)
        }
    }
    // One Q5_K matrix in the file brings the readers of Q5_K and Q8_0, for dense products and experts.
    WideRows.withDevice(Architecture.Qwen4, stores = Seq(GgmlType.Q5_K)) { gpu =>
      val kernels = gpu.setup.kernels
      assert(kernels.wideInputs && kernels.wideExperts && kernels.extendedWide && kernels.added.isEmpty)
      assertEquals(kernels.integer.filter(_._2.experts.isDefined).keySet, Set(GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K, GgmlType.Q8_0))
      for tpe <- Seq(GgmlType.Q5_K, GgmlType.Q8_0) do assertEquals(gpu.setup.products.rowsThrough(tpe), 96)
    }
  }

  // On a card without tensor cores the two formats have no wide tiles, and the rows have to do it: float16 moved Qwen4 past its bound there.
  test("small batches of Qwen4 stay on 16-bit integers on every kind of card") {
    assume(Fixtures.hasCuda, "requires CUDA")
    for kind <- SoftCard.kinds do SoftCard.as(kind) {
      WideRows.withDevice(Architecture.Qwen4) { gpu =>
        for tpe <- Seq(GgmlType.Q4_K, GgmlType.Q6_K) do assertEquals(gpu.setup.products.rowsThrough(tpe), 96, clues(kind, tpe))
      }
    }
  }

  test("a model with IQ4_XS gets the kernels of IQ4_NL, IQ4_XS and NVFP4, one with IQ3_S those of the codebook formats, and others neither") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val formats = KernelRows.AddedFormats
    for (stores, expected) <- Seq(Nil -> Set.empty[GgmlType], Seq(GgmlType.IQ4_XS) -> Added.Uneven.formats, Seq(GgmlType.IQ3_S) -> Added.Codebook.formats) do
      WideRows.withDevice(Architecture.Qwen4, stores = stores) { gpu =>
        val kernels = gpu.setup.kernels
        assertEquals(kernels.integer.keySet.intersect(formats), expected)
        assertEquals(kernels.matmul.keySet.intersect(formats), expected)
        assertEquals(kernels.fewGrouped.keySet.intersect(formats), if gpu.setup.driver.hasIntegerTensorCores then expected else Set.empty[GgmlType])
        // A weight whose kernels are not there is rewritten, and gives the same product but for its scales, which
        // are rounded by up to 1/2048 (`Recode`): with IQ3_S that showed beside the 5e-4 that the inputs lose.
        for (tpe, most) <- Seq(GgmlType.IQ4_XS -> 5e-4, GgmlType.IQ3_S -> 1e-3) do
          Using.resource(Arena.ofShared())(arena => compare(gpu, Seq(ExpertFixture.quantized("m", IArray(17, 768), tpe, 77, arena)), Seq(1, 9), most))
      }
  }

  test("Gemma 4 12B rows, normalized projections and gated residuals keep more than eight bits of each input") {
    for tiles <- Seq(9, 2) do withDevice(false, tiles = tiles) { gpu =>
      assertEquals(gpu.setup.kernels.q4Singleton, Kernels.Q4SingleRow.Wide)
      Using.resource(Arena.ofShared()) { arena =>
        for cols <- Seq(768, 3840, 15360) do
          val matrices = Seq(GgmlType.Q4_K, GgmlType.Q6_K, GgmlType.Q4_K, GgmlType.Q8_0, GgmlType.Q4_0).zipWithIndex.map { (tpe, i) =>
            ExpertFixture.quantized(s"m$i", IArray(13 + i, cols), tpe, 7792 + i, arena)
          }
          compare(gpu, matrices, (1 to 9) ++ Seq(16, 17, 31, 32, 33), 2e-4)
      }
    }
  }

  test("Qwen4 and Gemma 4 MoE keep the ordinary layout with a second model or unsupported expert weights") {
    def wide(r: DenseRequest) = DenseEntries(r, packed = false, None, gather = false, None).wideExperts
    SlidingWindowFixture.modelFile(1, everywhere = true) { file =>
      val r = WideRows.request(Architecture.Qwen4, file)
      assert(wide(r))
      assert(wide(r.copy(config = r.config.copy(architecture = Architecture.Gemma4))))
      assert(!wide(r.copy(draft = Some(file))))
      assert(!wide(r.copy(config = r.config.copy(experts = None))))
      assert(!wide(r.copy(config = r.config.copy(architecture = Architecture.Llama))))
    }
    SlidingWindowFixture.modelFile(1, everywhere = true, routedFirst = true) { file =>
      assert(!wide(WideRows.request(Architecture.Qwen4, file)))
    }
  }

  test("Qwen4 uses wide dense rows, with grouped expert tiles where available") {
    assume(Fixtures.hasCuda, "requires CUDA")
    WideRows.withDevice(Architecture.Qwen4, products = Some("rows")) { gpu =>
      val kernels = gpu.setup.kernels
      val tensor = gpu.setup.driver.hasIntegerTensorCores
      assert(kernels.wideInputs && !kernels.extendedWide)
      val formats = Seq(GgmlType.Q4_K, GgmlType.Q6_K)
      for tpe <- formats do
        assert(kernels.integer(tpe).experts.isDefined)
        assertEquals(kernels.fewGrouped.contains(tpe), tensor)
      Using.resource(Arena.ofShared()) { arena =>
        for cols <- Seq(256, 768, 2048) do
          val matrices = (formats :+ GgmlType.Q4_0 :+ GgmlType.Q8_0).zipWithIndex.map { (tpe, i) =>
            ExpertFixture.quantized(s"m$i", IArray(17 + i, cols), tpe, 510 + i, arena)
          }
          compare(gpu, matrices, Seq(1, 4, 8, 9, 17, 31, 32, 33, 64, 127, 256, 257), 3e-4)
      }
    }
  }

  test("IQ4_NL, IQ4_XS and NVFP4 matrices keep more than eight bits of each input") {
    assume(Fixtures.hasCuda, "requires CUDA")
    WideRows.withDevice(Architecture.Qwen4, products = Some("rows"), stores = Seq(GgmlType.IQ4_NL)) { gpu =>
      Using.resource(Arena.ofShared()) { arena =>
        for cols <- Seq(256, 768, 2048) do
          val matrices = Seq(GgmlType.IQ4_NL, GgmlType.IQ4_XS, GgmlType.NVFP4).zipWithIndex.map { (tpe, i) =>
            assertEquals(gpu.setup.products.rowsThrough(tpe), 96)
            ExpertFixture.quantized(s"m$i", IArray(17 + i, cols), tpe, 710 + i, arena)
          }
          compare(gpu, matrices, Seq(1, 2, 3, 4, 8, 9, 17, 31, 32, 33, 64, 127, 256, 257), 3e-4)
      }
    }
  }

  test("a stable decode advances by the full input row in every plane") {
    withDevice(true) { gpu =>
      val kernels = gpu.setup.kernels
      assertEquals(kernels.q4Singleton, Kernels.Q4SingleRow.Canonical)
      assert(gpu.describe.exists(_.contains("canonical, 16-bit inputs")))
      assertEquals(kernels.integer(GgmlType.Q4_K).forRows(1).name, "matmul_q4_groups_i16_n1")
      assertEquals(kernels.integer(GgmlType.Q6_K).forRows(1).name, "matmul_q6_groups_i16_n1")
      assertEquals(kernels.integer(GgmlType.Q8_0).forRows(1).name, "matmul_q8_0_i16_n1")
      assert(kernels.integer.values.forall(_.experts.isEmpty))
      val formats = if gpu.setup.driver.hasIntegerTensorCores then Set(GgmlType.Q4_K, GgmlType.Q4_0, GgmlType.Q6_K) else Set.empty[GgmlType]
      assertEquals(kernels.few.keySet, formats)
      assert(kernels.tiled.isEmpty && kernels.laid.isEmpty)
      val n = 9
      val (cols, rows) = (3840, 19)
      val inputs = Array.tabulate(n)(i => Fixtures.randomVector(cols, 231 + i))
      for format <- Seq(GgmlType.Q4_K, GgmlType.Q6_K, GgmlType.Q4_0, GgmlType.Q8_0) do
        val w = gpu.weight(ExpertFixture.quantized("matrix", IArray(rows, cols), format, 31))
        def run(data: Array[Float], count: Int) =
          val x = gpu.alloc(data.length)
          gpu.write(x, data, data.length)
          val out = gpu.alloc(rows * count)
          gpu.stablePass(StablePass.Decode)(gpu.matmul(x, count)(w -> out))
          val result = new Array[Float](rows * count)
          gpu.read(out, 0, result)
          result
        val each = inputs.flatMap(x => run(x, 1))
        assertEquals(run(inputs.flatten, n).toSeq, each.toSeq)
    }
  }

  private def quantizeReference(inputs: Array[Float], n: Int, cols: Int, codeBytes: Int): (Array[Array[Int]], Array[Array[Float]], Array[Array[Float]]) =
    val groups = cols / 32
    val limit = if codeBytes == 2 then 32767f else 127f
    val xq = Array.ofDim[Int](n, cols)
    val xd = Array.ofDim[Float](n, groups)
    val xs = Array.ofDim[Float](n, groups)
    for t <- 0 until n; g <- 0 until groups do
      val base = t * cols + g * 32
      val amax = (0 until 32).foldLeft(0f)((m, i) => math.max(m, math.abs(inputs(base + i))))
      val d = amax / limit
      val inv = if amax > 0f then limit / amax else 0f
      xd(t)(g) = d
      val sum = (0 until 32).foldLeft(0) { (acc, i) =>
        val q = Math.rint((inputs(base + i) * inv).toDouble).toInt
        xq(t)(g * 32 + i) = q
        acc + q
      }
      xs(t)(g) = d * sum.toFloat
    (xq, xd, xs)

  private def warpDownSum(vals: Array[Float]): Float =
    val cur = vals.clone()
    for o <- Seq(16, 8, 4, 2, 1) do
      for l <- 0 until 32 - o do cur(l) = cur(l) + cur(l + o)
    cur(0)

  private def exactPowerInputs(n: Int, cols: Int, limit: Int, rng: scala.util.Random): Array[Float] =
    val inputs = new Array[Float](n * cols)
    for t <- 0 until n; g <- 0 until cols / 32 do
      val exp = ((t * 5 + g * 9) % 13) - 6
      val scale = Math.scalb(1f, exp)
      val base = t * cols + g * 32
      // Element 0 pins amax = limit * scale so every quantized code and group scale is exact.
      inputs(base) = (if ((t + g) & 1) == 0 then limit else -limit).toFloat * scale
      for i <- 1 until 32 do
        val q = rng.nextInt(2 * limit + 1) - limit
        inputs(base + i) = q.toFloat * scale
    inputs

  private def exactPowerQ4Weights(rows: Int, blocks: Int, rng: scala.util.Random): Array[Byte] =
    val pow6 = Array(1, 2, 4, 8, 16, 32)
    val raw = new Array[Byte](rows * blocks * 144)
    val buf = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
    for r <- 0 until rows; ib <- 0 until blocks do
      val b = (r * blocks + ib) * 144
      val dExp = ((r * 7 + ib * 11) % 15) - 7
      val dmExp = ((r * 5 + ib * 13 + 3) % 15) - 7
      val d = (if ((r + ib) & 1) == 0 then 1f else -1f) * Math.scalb(1f, dExp)
      val dmin = (if ((r + ib * 3) & 1) == 0 then 1f else -1f) * Math.scalb(1f, dmExp)
      val _ = buf.putShort(b, java.lang.Float.floatToFloat16(d))
      val _ = buf.putShort(b + 2, java.lang.Float.floatToFloat16(dmin))
      val sc = Array.fill(8)(pow6(rng.nextInt(pow6.length)))
      val mn = Array.fill(8)(pow6(rng.nextInt(pow6.length)))
      for j <- 0 until 4 do
        raw(b + 4 + j) = ((sc(j) & 63) | ((sc(j + 4) >>> 4) << 6)).toByte
        raw(b + 8 + j) = ((mn(j) & 63) | ((mn(j + 4) >>> 4) << 6)).toByte
        raw(b + 12 + j) = ((sc(j + 4) & 0xf) | ((mn(j + 4) & 0xf) << 4)).toByte
      for i <- 0 until 128 do raw(b + 16 + i) = rng.nextInt(256).toByte
    raw

  private def exactPowerQ6Weights(rows: Int, blocks: Int, rng: scala.util.Random): Array[Byte] =
    val powScales = Array[Byte](1, -1, 2, -2, 4, -4, 8, -8, 16, -16, 32, -32, 64, -64)
    val raw = new Array[Byte](rows * blocks * 210)
    val buf = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
    for r <- 0 until rows; ib <- 0 until blocks do
      val b = (r * blocks + ib) * 210
      for i <- 0 until 192 do raw(b + i) = rng.nextInt(256).toByte
      for i <- 0 until 16 do raw(b + 192 + i) = powScales(rng.nextInt(powScales.length))
      // Wide power-of-two exponent spread with alternating signs makes cross-block
      // accumulation non-associative in FP32 while keeping each block term exact.
      val exp = ((r * 7 + ib * 11) % 15) - 7
      val d = (if ((r + ib) & 1) == 0 then 1f else -1f) * Math.scalb(1f, exp)
      val _ = buf.putShort(b + 208, java.lang.Float.floatToFloat16(d))
    raw

  // Independent bit-exact reference for Q4_K row products (8-bit and 16-bit inputs).
  // Power-of-two block, sub-block, min, and group scales keep every multiplication
  // exact so FMA contraction cannot differ while forcing FP32 rounding across terms,
  // offset subtraction, block iterations, and lane/warp reductions.
  private def q4RowReference(rawWeights: Array[Byte], inputs: Array[Float], rows: Int, cols: Int, n: Int, warps: Int, codeBytes: Int): Seq[Int] =
    val nb = cols / 256
    val (xq, xd, xs) = quantizeReference(inputs, n, cols, codeBytes)
    def u8(at: Int): Int = rawWeights(at) & 0xff
    def blockHalf(at: Int): Float =
      java.lang.Float.float16ToFloat((u8(at) | (u8(at + 1) << 8)).toShort)
    def scaleMin(b: Int, j: Int): (Float, Float) =
      if j < 4 then
        ((u8(b + 4 + j) & 63).toFloat, (u8(b + 8 + j) & 63).toFloat)
      else
        (((u8(b + 8 + j) & 0xf) | ((u8(b + j) >>> 6) << 4)).toFloat,
         ((u8(b + 8 + j) >>> 4) | ((u8(b + 4 + j) >>> 6) << 4)).toFloat)

    val out = new Array[Int](n * rows)
    for r <- 0 until rows; t <- 0 until n do
      val rowOff = r * nb * 144
      val warpTotals = Array.tabulate(warps) { w =>
        val lanes = Array.tabulate(32) { lane =>
          val within = w * 32 + lane
          val c = within % 8
          val g = c / 2
          val xo = 64 * g + 16 * (c % 2)
          Iterator.iterate(within / 8)(_ + 4 * warps).takeWhile(_ < nb).foldLeft(0f) { (acc, ib) =>
            val b = rowOff + ib * 144
            val d = blockHalf(b)
            val dmin = blockHalf(b + 2)
            val (s1, m1) = scaleMin(b, 2 * g)
            val (s2, m2) = scaleMin(b, 2 * g + 1)
            val ds1 = d * s1
            val ds2 = d * s2
            val om1 = dmin * m1
            val om2 = dmin * m2
            val qBase = b + 16 + 16 * c
            val xBase = 256 * ib + xo
            val (ia, jb) = (0 until 16).foldLeft((0, 0)) { case ((sa, sb), j) =>
              val byte = u8(qBase + j)
              (sa + (byte & 0xf) * xq(t)(xBase + j),
               sb + (byte >>> 4) * xq(t)(xBase + 32 + j))
            }
            val g0 = 8 * ib + 2 * g
            val term = (ds1 * ia.toFloat) * xd(t)(g0) + (ds2 * jb.toFloat) * xd(t)(g0 + 1)
            val blockAcc = if c % 2 == 0 then term - (om1 * xs(t)(g0) + om2 * xs(t)(g0 + 1)) else term
            acc + blockAcc
          }
        }
        warpDownSum(lanes)
      }
      val total = warpTotals.foldLeft(0f)(_ + _)
      out(t * rows + r) = java.lang.Float.floatToRawIntBits(total)
    out.toSeq

  // Independent bit-exact reference for Q6_K row products (both 8-bit and 16-bit
  // quantized inputs). Using exact power-of-two block, sub-block, and group scales keeps
  // each individual term free of FMA-contraction ambiguity while forcing IEEE-754 rounding
  // across the four sub-block terms, across block iterations (including odd tails), and
  // across lane/warp reductions.
  private def q6RowReference(rawWeights: Array[Byte], inputs: Array[Float], rows: Int, cols: Int, n: Int, warps: Int, codeBytes: Int): Seq[Int] =
    val nb = cols / 256
    val (xq, xd, _) = quantizeReference(inputs, n, cols, codeBytes)
    def u8(at: Int): Int = rawWeights(at) & 0xff
    def blockHalf(at: Int): Float =
      val bits = (u8(at) | (u8(at + 1) << 8)).toShort
      java.lang.Float.float16ToFloat(bits)

    val out = new Array[Int](n * rows)
    for r <- 0 until rows; t <- 0 until n do
      val rowOff = r * nb * 210
      val warpTotals = Array.tabulate(warps) { w =>
        val lanes = Array.tabulate(32) { lane =>
          val within = w * 32 + lane
          val half = (within / 8) % 2
          val k = within % 8
          val is = k / 4
          Iterator.iterate(within / 16)(_ + 2 * warps).takeWhile(_ < nb).foldLeft(0f) { (acc, ib) =>
            val b = rowOff + ib * 210
            val d = blockHalf(b + 208)
            val scBase = b + 192 + 8 * half + is
            val f0 = d * rawWeights(scBase).toFloat
            val f1 = d * rawWeights(scBase + 2).toFloat
            val f2 = d * rawWeights(scBase + 4).toFloat
            val f3 = d * rawWeights(scBase + 6).toFloat
            val xo = 256 * ib + 128 * half + 4 * k
            val g0 = 8 * ib + 4 * half
            val (a0, a1, a2, a3) = (0 until 4).foldLeft((0, 0, 0, 0)) { case ((s0, s1, s2, s3), j) =>
              val qa = u8(b + 64 * half + 4 * k + j)
              val qb = u8(b + 64 * half + 4 * k + 32 + j)
              val qh = u8(b + 128 + 32 * half + 4 * k + j)
              val w0 = ((qa & 0xf) | ((qh & 3) << 4)) - 32
              val w1 = ((qb & 0xf) | (((qh >>> 2) & 3) << 4)) - 32
              val w2 = ((qa >>> 4) | (((qh >>> 4) & 3) << 4)) - 32
              val w3 = ((qb >>> 4) | (((qh >>> 6) & 3) << 4)) - 32
              (s0 + w0 * xq(t)(xo + j),
               s1 + w1 * xq(t)(xo + 32 + j),
               s2 + w2 * xq(t)(xo + 64 + j),
               s3 + w3 * xq(t)(xo + 96 + j))
            }
            val t0 = (f0 * a0.toFloat) * xd(t)(g0)
            val t1 = (f1 * a1.toFloat) * xd(t)(g0 + 1)
            val t2 = (f2 * a2.toFloat) * xd(t)(g0 + 2)
            val t3 = (f3 * a3.toFloat) * xd(t)(g0 + 3)
            acc + (((t0 + t1) + t2) + t3)
          }
        }
        warpDownSum(lanes)
      }
      val total = warpTotals.foldLeft(0f)(_ + _)
      out(t * rows + r) = java.lang.Float.floatToRawIntBits(total)
    out.toSeq

  test("two Q6_K inputs match an independent bit-exact reference across paired blocks and odd tails") {
    assume(Fixtures.hasCuda, "requires CUDA")
    for warps <- Seq(1, 2, 4) do
      def check(gpu: CudaBackend): Unit = Using.resource(Arena.ofShared()) { arena =>
        val codeBytes = gpu.setup.kernels.codeBytes
        val limit = if codeBytes == 2 then 32767 else 127
        for blocks <- Seq(1, 2 * warps, 4 * warps, 4 * warps + 1) do
          val (rows, cols) = (13, 256 * blocks)
          val rng = new scala.util.Random(42L + 97L * warps + 13L * blocks + codeBytes)
          val rawWeights = exactPowerQ6Weights(rows, blocks, rng)
          val weights = gpu.weight(TensorInfo("q6_order", IArray(rows, cols), GgmlType.Q6_K,
            arena.allocateFrom(ValueLayout.JAVA_BYTE, rawWeights*)))
          val inputs = exactPowerInputs(2, cols, limit, rng)
          val x = gpu.alloc(2 * cols)
          gpu.write(x, inputs, 2 * cols)
          val out = gpu.alloc(2 * rows)
          gpu.matmul(x, 2)(weights -> out)
          val actual = new Array[Float](2 * rows)
          gpu.read(out, 0, actual)
          val actualBits = actual.map(java.lang.Float.floatToRawIntBits).toSeq
          val expectedBits = q6RowReference(rawWeights, inputs, rows, cols, 2, warps, codeBytes)
          assertEquals(actualBits, expectedBits, clues(warps, cols, codeBytes))
      }
      withDevice(false, warps)(check)
      Using.resource(CudaBackend(productsBy = Some("rows"), rowWarps = Some(warps), rowTiles = Some(9)))(check)
  }

  test("16-bit Q4_K and Q6_K row products match independent bit-exact references for 2 to 8 inputs") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val rows = 13 // odd row count exercises full blocks, clamped trailing second row, and exited warps
    for warps <- Seq(1, 2, 4) do
      withDevice(false, warps) { gpu =>
        Using.resource(Arena.ofShared()) { arena =>
          val codeBytes = gpu.setup.kernels.codeBytes
          assertEquals(codeBytes, 2)
          for (tpe, blocksList) <- Seq(
                GgmlType.Q4_K -> Seq(1, 8 * warps + 1),
                GgmlType.Q6_K -> Seq(1, 4 * warps + 1),
              )
              blocks <- blocksList
              n <- 2 to 8
          do
            val cols = 256 * blocks
            val rng = new scala.util.Random(101L + 31L * warps + 17L * blocks + 7L * n + tpe.ordinal)
            val rawWeights =
              if tpe == GgmlType.Q4_K then exactPowerQ4Weights(rows, blocks, rng)
              else exactPowerQ6Weights(rows, blocks, rng)
            val weights = gpu.weight(TensorInfo(s"${tpe}_n${n}_w$warps", IArray(rows, cols), tpe,
              arena.allocateFrom(ValueLayout.JAVA_BYTE, rawWeights*)))
            val inputs = exactPowerInputs(n, cols, 32767, rng)
            val x = gpu.alloc(n * cols)
            gpu.write(x, inputs, n * cols)
            val out = gpu.alloc(n * rows)
            gpu.matmul(x, n)(weights -> out)
            val actual = new Array[Float](n * rows)
            gpu.read(out, 0, actual)
            val actualBits = actual.map(java.lang.Float.floatToRawIntBits).toSeq
            val expectedBits =
              if tpe == GgmlType.Q4_K then q4RowReference(rawWeights, inputs, rows, cols, n, warps, codeBytes)
              else q6RowReference(rawWeights, inputs, rows, cols, n, warps, codeBytes)
            assertEquals(actualBits, expectedBits, clues(tpe, n, warps, cols))
        }
      }
  }

  test("stable singleton dots agree bit for bit across warp counts") {
    val (cols, rows) = (15360, 37)
    val data = Fixtures.randomVector(cols, 216)
    val matrices = Seq(GgmlType.Q4_K, GgmlType.Q6_K).map(t => ExpertFixture.quantized("matrix", IArray(rows, cols), t, 76))
    def products(warps: Int) =
      val result = new Array[Float](matrices.size * rows)
      withDevice(true, warps) { gpu =>
        val x = gpu.alloc(cols)
        gpu.write(x, data, cols)
        for (matrix, i) <- matrices.zipWithIndex do
          val out = gpu.alloc(rows)
          gpu.stablePass(StablePass.Decode)(gpu.matmul(x, 1)(gpu.weight(matrix) -> out))
          val read = new Array[Float](rows)
          gpu.read(out, 0, read)
          read.copyToArray(result, i * rows): Unit
      }
      result
    val baseline = products(1)
    for w <- Seq(2, 3, 8, 16) do
      val variant = products(w)
      val changed = baseline.indices.count(i => baseline(i) != variant(i))
      assertEquals(changed, 0, clues(w))
  }

  test("each signed Q4_0 dot cancels before applying a large scale") {
    val (rows, cols) = (5, 256)
    val bytes = Array.tabulate[Byte](rows * cols / 32 * 18) { i =>
      i % 18 match
        case 0 => 0xff.toByte // largest finite half, little endian
        case 1 => 0x7b.toByte
        case _ => 0x79.toByte // 16 positive and 16 negative unit codes
    }
    Using.resource(Arena.ofConfined()) { arena =>
      val matrix = TensorInfo("cancel", IArray(rows, cols), GgmlType.Q4_0, arena.allocateFrom(ValueLayout.JAVA_BYTE, bytes*))
      for (warps, tiles) <- Seq((1, 9), (2, 9), (4, 9), (2, 2)) do
        withDevice(false, warps, tiles) { gpu =>
          val weight = gpu.weight(matrix)
          val counts = if tiles == 2 then Seq(2, 7, 9, 16, 17, 32, 33) else Seq(1, 2, 3, 4, 8)
          for n <- counts do
            val x = gpu.alloc(cols * n)
            val out = gpu.alloc(rows * n)
            val values = Array.tabulate(n * cols)(i => if i / cols % 2 == 0 then 1e36f else 1f)
            gpu.write(x, values, values.length)
            gpu.matmul(x, n)(weight -> out)
            val result = new Array[Float](rows * n)
            gpu.read(out, 0, result)
            assert(result.forall(_ == 0f), clues(n, warps, tiles, result.take(10).toSeq))
        }
    }
  }

  test("Q6 scale products can exceed a signed int when both halves have the same sign") {
    val bytes = new Array[Byte](210)
    // All codes are -32 and all signed scales are -128. With 32767
    // as activation, the integer dot for one group needs 33 signed bits.
    java.util.Arrays.fill(bytes, 192, 208, Byte.MinValue)
    val _ = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).putShort(208, java.lang.Float.floatToFloat16(1f))
    Using.resource(Arena.ofConfined()) { arena =>
      val matrix = TensorInfo("extreme", IArray(1, 256), GgmlType.Q6_K, arena.allocateFrom(ValueLayout.JAVA_BYTE, bytes*))
      for stable <- Seq(false, true) do
        withDevice(stable) { gpu =>
          val x = gpu.alloc(256)
          val out = gpu.alloc(1)
          val w = gpu.weight(matrix)
          for value <- Seq(32767f, -32767f) do
            gpu.write(x, Array.fill(256)(value), 256)
            gpu.matmul(x, 1)(w -> out)
            val result = new Array[Float](1)
            gpu.read(out, 0, result)
            assertEquals(result.head, value * 256 * 32 * 128, clues(stable))
        }
    }
  }

  test("short input scales use the full range for tiny groups and carry NaN") {
    withDevice(false) { gpu =>
      val data = new Array[Float](96)
      data(0) = 1e-35f
      data(1) = -1e-35f
      data(64) = 1f
      data(71) = Float.NaN
      val (x, codes, scales, sums) = (gpu.alloc(96), gpu.alloc(48), gpu.alloc(3), gpu.alloc(3))
      gpu.write(x, data, data.length)
      gpu.setup.kernels.quantize.launch(1, 1, 256)(x.ptr, codes.ptr, scales.ptr, sums.ptr, data.length)
      Using.resource(Arena.ofConfined()) { arena =>
        val values = arena.allocate(2L * data.length)
        gpu.setup.driver.download(codes.ptr, values)
        val packed = values.toArray(ValueLayout.JAVA_SHORT)
        assertEquals(packed.take(2).map(_.toInt).toSeq, Seq(32767, -32767))
        assert(packed.slice(2, 64).forall(_ == 0))
        val d = new Array[Float](3)
        val s = new Array[Float](3)
        gpu.read(scales, 0, d)
        gpu.read(sums, 0, s)
        assertEquals(d(0), 1e-35f / 32767f)
        assertEquals(d(1), 0f)
        assertEquals(s.take(2).toSeq, Seq(0f, 0f))
        assert(d(2).isNaN && s(2).isNaN)
      }
    }
  }

  test("packed Q4_K products preserve input tails and can share a half input with cuBLAS") {
    withDevice(false, products = "half-tiles") { gpu =>
      assume(gpu.setup.driver.hasAsyncCopies)
      val cols = 768
      val weights = Seq(128, 257, 384).zipWithIndex.map { (rows, i) =>
        ExpertFixture.quantized(s"m$i", IArray(rows, cols), GgmlType.Q4_K, 633 + i)
      }
      val packed = gpu.weight(weights.head)
      val route = gpu.setup.products.route
      assertEquals(route(packed, 12), Calibration.Route.HalfTiles)
      assertEquals(route(packed, 128 * 65535), Calibration.Route.HalfTiles)
      for w <- Seq(packed.copy(ptr = packed.ptr + 4), packed.copy(rows = 129), packed.copy(cols = 257)) do
        assertNotEquals(route(w, 128), Calibration.Route.HalfTiles)
      assertNotEquals(route(packed, 128 * 65535 + 1), Calibration.Route.HalfTiles)
      compare(gpu, weights, Seq(12, 63, 64, 127, 128, 129, 257), 0.002)
    }
  }

  test("a finite Q4_K dot survives overflow of a half partial or a decoded weight") {
    withDevice(false, products = "half-tiles") { gpu =>
      assume(gpu.setup.driver.hasAsyncCopies)
      val bytes = new Array[Byte](128 * 144)
      val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
      // Every row is constant. The first half fits in FP16. The second needs FP32.
      for r <- 0 until 128 do
        val at = r * 144
        val _ = buffer.putShort(at, java.lang.Float.floatToFloat16(if r < 64 then 1f else 4096f))
        java.util.Arrays.fill(bytes, at + 4, at + 8, (if r < 64 then 1 else 255).toByte)
        java.util.Arrays.fill(bytes, at + 12, at + 16, (if r < 64 then 1 else 15).toByte)
        java.util.Arrays.fill(bytes, at + 16, at + 144, 0x11.toByte)
      Using.resource(Arena.ofConfined()) { arena =>
        val weight = gpu.weight(TensorInfo("extreme", IArray(128, 256), GgmlType.Q4_K, arena.allocateFrom(ValueLayout.JAVA_BYTE, bytes*)))
        val data = Array.tabulate(256)(i => if i == 0 then 1032f else if i < 128 then 1024f else -1024f)
        val (x, out) = (gpu.alloc(256), gpu.alloc(128))
        gpu.write(x, data, data.length)
        gpu.write(out, Array.fill(128)(5f), 128)
        val kernels = gpu.setup.kernels
        val half = gpu.setup.products.halfInput(1, 256)
        kernels.convert(kernels.toHalf, x.ptr, half, 256L)
        kernels.packedHalf.get.launch(1, 1, 256)(weight.ptr, half, out.ptr, 128, 256, 1, 1)
        val result = new Array[Float](128)
        gpu.read(out, 0, result)
        assertEquals(result.toSeq, Seq.fill(64)(13f) ++ Seq.fill(64)(4096f * 63 * 8 + 5))
      }
    }
  }
