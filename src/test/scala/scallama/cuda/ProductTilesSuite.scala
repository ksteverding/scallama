package scallama.cuda

import java.lang.Float.{float16ToFloat, floatToFloat16}
import java.lang.foreign.{Arena, ValueLayout}
import scala.collection.mutable
import scala.util.{Try, Using}
import scallama.{ExpertFixture, Fixtures, dot}
import scallama.backend.StablePass
import scallama.cuda.CudaBackend.DevWeight
import scallama.gguf.{Dequant, GgmlType, TensorInfo}
import scallama.model.Architecture

class ProductTilesSuite extends munit.FunSuite:
  // Three sets of kernels, each of which may have to be compiled first.
  override val munitTimeout = scala.concurrent.duration.Duration(3, "min")
  private val formats = Seq(GgmlType.Q4_K -> "q4_k", GgmlType.Q5_K -> "q5_k", GgmlType.Q6_K -> "q6_k")
  private lazy val integerTiles = Using.resource(Driver())(_.hasIntegerTensorCores)

  private def check(gpu: CudaBackend, format: GgmlType, n: Int, kernel: String, calls: Int = 1, half: Boolean = false): Unit =
    Using.resource(Arena.ofConfined()) { host =>
      val rows = 19
      val cols = 768
      val tensor = ExpertFixture.quantized("weight", IArray(rows, cols), format, 51, host)
      val w = gpu.weight(tensor)
      val decoded = Dequant.all(tensor)
      val weights = if half then decoded.map(v => float16ToFloat(floatToFloat16(v))) else decoded
      // Every group peaks at 127 times a binary scale, so quantization preserves every input.
      val inputs = Array.tabulate(n * cols) { i =>
        val code = if i % 32 == 0 then 127 else (i * 19 + i / cols * 7) % 251 - 125
        Math.scalb(code.toFloat, i / 32 % 4 - 5)
      }
      val dots = Array.tabulate(n * rows)(i => dot(inputs, i / rows * cols, weights, i % rows * cols, cols))
      val x = gpu.alloc(inputs.length)
      val out = gpu.alloc(dots.length)
      val via = gpu.alloc(dots.length)
      gpu.write(x, inputs, inputs.length)
      for adding <- Seq(false, true) do
        val residual = Array.tabulate(dots.length)(i => (i % 23 - 11) / 8f)
        gpu.write(out, if adding then residual else Array.fill(dots.length)(Float.NaN), dots.length)
        val counts = mutable.Map.empty[String, Int]
        EncoderCounters.counting(counts) {
          if adding then gpu.matmulAdding(x, n)(w, rows, out, via)
          else gpu.matmul(x, n)(w -> out)
        }
        val result = new Array[Float](dots.length)
        gpu.read(out, 0, result)
        assertEquals(counts.getOrElse(kernel, 0), calls, clues(format, n, adding, kernel, counts))
        val expected = dots.indices.map(i => (dots(i) + (if adding then residual(i) else 0f)).toFloat).toArray
        val error = Fixtures.relativeError(result, expected)
        assert(error < (if half then 2e-4 else 1e-5), clues(format, n, adding, kernel, error))
    }

  test("a finite weight outside half range still has a zero product with a zero input") {
    assume(Fixtures.hasCuda, "needs CUDA")
    assume(Using.resource(Driver())(driver => Try(Using.resource(Cublas(driver))(_ => ())).isSuccess), "needs cuBLAS")
    Using.resources(CudaBackend(productsBy = Some("float16")), Arena.ofConfined()) { (gpu, host) =>
      val (rows, cols) = (8, 256)
      // The basis vectors pick out every decoded weight. The last input is zero.
      val inputs = Array.tabulate((cols + 1) * cols)(i => if i / cols == i % cols then 1f else 0f)
      val x = gpu.alloc(inputs.length)
      val y = gpu.alloc((cols + 1) * rows)
      gpu.write(x, inputs, inputs.length)
      for tpe <- gpu.setup.kernels.dequant.keys do
        val tensor =
          val made = ExpertFixture.quantized("weight", IArray(rows, cols), tpe, 157, host)
          if tpe == GgmlType.NVFP4 then made.copy(factors = Some(IArray(100f))) else made
        for b <- 0L until tensor.data.byteSize() by tpe.blockBytes.toLong do
          // Q2_0 levels span -1 to 2. Alternate the sign to overflow both ways.
          val positive = b / tpe.blockBytes % 2 == 0
          def scale(at: Long): Unit =
            tensor.data.set(ValueLayout.JAVA_SHORT_UNALIGNED, b + at, floatToFloat16(if positive then 65504f else -65504f))
          tpe match
            case GgmlType.F32   => tensor.data.set(ValueLayout.JAVA_FLOAT_UNALIGNED, b, if positive then 131072f else -131072f)
            case GgmlType.BF16  => tensor.data.set(ValueLayout.JAVA_SHORT_UNALIGNED, b, (if positive then 0x4800 else 0xc800).toShort)
            case GgmlType.MXFP4 => tensor.data.set(ValueLayout.JAVA_BYTE, b, 145.toByte)
            case GgmlType.NVFP4 => for i <- 0L until 4L do tensor.data.set(ValueLayout.JAVA_BYTE, b + i, 0x7e.toByte)
            case GgmlType.Q2_K  => scale(80); scale(82)
            case GgmlType.Q3_K  => scale(108)
            case GgmlType.IQ1_M => ExpertFixture.scaleIq1m(tensor.data, b, if positive then 65504f else -65504f)
            case GgmlType.Q6_K  => scale(208)
            case GgmlType.Q4_K | GgmlType.Q5_K => scale(0); scale(2)
            case _ => scale(0)
        val decoded = Dequant.all(tensor)
        assert(decoded.forall(java.lang.Float.isFinite), tpe.toString)
        assert(decoded.exists(_ > 65504) && decoded.exists(_ < -65504), clues(tpe, decoded.min, decoded.max))
        val weight = gpu.weight(tensor)
        val calls = mutable.Map.empty[String, Int]
        EncoderCounters.counting(calls)(gpu.matmul(x, cols + 1)(weight -> y))
        assertEquals(calls.getOrElse("cublas_gemm_f16", 0), 1, clues(tpe, calls))
        val actual = new Array[Float]((cols + 1) * rows)
        gpu.read(y, 0, actual)
        for i <- actual.indices do
          val v = if i / rows == cols then 0f else decoded(i % rows * cols + i / rows)
          val expected = float16ToFloat(floatToFloat16(Math.clamp(v, -65504f, 65504f)))
          assertEquals(actual(i), expected, clues(tpe, i, v))
    }
  }

  test("Q2_K and Q3_K keep their packed rows and decode into cuBLAS operands for batches") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val types = Seq(GgmlType.Q2_K -> "q2_k", GgmlType.Q3_K -> "q3_k")
    Using.resource(CudaBackend(productsBy = Some("rows"), rowWarps = Some(2))) { gpu =>
      val kernels = gpu.setup.kernels
      assertEquals(kernels.dequant.keySet + GgmlType.F16, kernels.matmul.keySet)
      for (format, name) <- types; n <- Seq(1, 3, 8, 16) do
        check(gpu, format, n, s"matmul_${name}_i8_n${n.min(8)}", calls = Math.ceilDiv(n, 8))
    }
    val blas = Using.resource(Driver())(driver => Try(Using.resource(Cublas(driver))(_ => ())).isSuccess)
    if blas then Using.resource(CudaBackend(productsBy = Some("float16"))) { gpu =>
      for (format, _) <- types do check(gpu, format, 19, "cublas_gemm_f16", half = true)
    }
  }

  test("Q4_K, Q5_K and Q6_K launch the small, laid-out and few-row tiles and agree with host-decoded dots") {
    assume(Fixtures.hasCuda && integerTiles, "needs a compile target with integer tensor cores")
    for from <- Seq(Int.MaxValue, 0) do
      Using.resource(CudaBackend(tiledMaxRows = Some(512), largerTilesFrom = Some(from))) { gpu =>
        for (format, name) <- formats do
          val kernel =
            if from == 0 then if format == GgmlType.Q6_K then "async_q6_k_64x32" else s"tiled_${name}_j1"
            else s"gemm_${name}_i8_c1"
          check(gpu, format, 32, kernel)
      }
    Using.resource(CudaBackend(gemmMinBatch = Int.MaxValue, tiledMaxRows = Some(0), rowTiles = Some(1))) { gpu =>
      for (format, name) <- formats; (n, suffix) <- Seq(8 -> "", 9 -> "_t2", 16 -> "_t2", 17 -> "_t4", 32 -> "_t4") do
        check(gpu, format, n, s"few_${name}_i8$suffix")
    }
  }

  test("few-row integer tiles keep their resident blocks per multiprocessor") {
    assume(Fixtures.hasCuda && integerTiles, "needs a compile target with integer tensor cores")
    // Minimum blocks at 256 threads, in order of 8, 16 and 32 inputs: the lower of what the
    // RTX A4000 (sm_86) and the RTX 4090 (sm_89) hold (with launch bounds guaranteeing the
    // bounded entries on every SM >= 8.0 target). The Q4_K single and four-tile wide kernels
    // hold two blocks per SM again; the Q6_K single wide kernels trade a third block for
    // hoisted loads, matching 8-bit few_q6_k_i8; the dense Q8_0 single wide kernel is expected
    // to hold four blocks per SM with its launch bound, which limits registers only: a target
    // with less shared memory per SM than those measured could hold fewer.
    val measured = Using.resource(Driver())(d => Set("sm_86", "sm_89")(d.target.arch))
    def checkTiles(gpu: CudaBackend, wide: Boolean, extended: Boolean = false): Unit =
      val kernels = gpu.setup.kernels
      assertEquals(kernels.wideInputs, wide)
      assertEquals(kernels.extendedWide, extended)
      import GgmlType.*
      def check(family: Map[GgmlType, Kernels.FewRows[kernels.Kernel]], format: GgmlType, one: Int, two: Int, four: Int): Unit =
        for (rows, minimum) <- Seq(8 -> one, 16 -> two, 32 -> four) do
          val tile = family(format).forRows(rows)
          val bounded =
            if !wide then rows == 8 && (family eq kernels.few) && (format == Q4_K || format == Q6_K)
            else if family eq kernels.few then format == Q4_K || format == Q5_K || format == Q6_K || (format == Q4_0 && rows == 8) || (format == Q8_0 && (rows == 8 || rows == 32))
            else format == Q4_K || format == Q5_K || (format == Q6_K && rows != 32) || (format == Q8_0 && rows == 32)
          val blocks = tile.residentBlocks(Kernels.RowsPerBlock * Kernels.Warp)
          if measured || bounded then assert(blocks >= minimum, clues(tile.name, blocks, minimum))
      if wide then
        check(kernels.few, Q4_K, 2, 2, 2)
        check(kernels.few, Q6_K, 2, 2, 2)
        check(kernels.few, Q4_0, 6, 4, 3)
        check(kernels.fewGrouped, Q4_K, 2, 2, 2)
        check(kernels.fewGrouped, Q6_K, 2, 2, 2)
        if extended then
          check(kernels.few, Q5_K, 2, 2, 2)
          check(kernels.few, Q8_0, 4, 3, 2)
          check(kernels.fewGrouped, Q5_K, 2, 2, 2)
          check(kernels.fewGrouped, Q8_0, 4, 3, 2)
      else
        check(kernels.few, Q4_K, 2, 3, 2)
        check(kernels.few, Q5_K, 2, 2, 2)
        check(kernels.few, Q6_K, 2, 2, 2)
        check(kernels.few, Q4_0, 6, 5, 3)
        check(kernels.few, MXFP4, 6, 4, 2)
        check(kernels.fewGrouped, Q4_K, 1, 2, 2)
        check(kernels.fewGrouped, Q5_K, 2, 2, 2)
        check(kernels.fewGrouped, Q6_K, 3, 2, 2)
        check(kernels.fewGrouped, Q4_0, 5, 4, 2)
    Using.resource(CudaBackend())(checkTiles(_, wide = false))
    WideRows.withDevice(Architecture.Qwen4)(checkTiles(_, wide = true, extended = false))
    WideRows.withDevice(Architecture.Gemma4)(checkTiles(_, wide = true, extended = true))
  }

  test("wide Q5_K, Q8_0, IQ4_NL, IQ4_XS, NVFP4 and the IQ1, IQ2 and IQ3 formats few-row tiles and row kernels match host-decoded dots across widths") {
    assume(Fixtures.hasCuda && integerTiles, "needs a compile target with integer tensor cores")
    WideRows.withDevice(Architecture.Gemma4, products = Some("rows"), stores = Seq(GgmlType.IQ4_XS, GgmlType.IQ3_S)) { gpu =>
      val kernels = gpu.setup.kernels
      assert(kernels.wideInputs && kernels.wideExperts && kernels.extendedWide)
      Using.resource(Arena.ofConfined()) { host =>
        val cases = Seq(
          (GgmlType.Q5_K, "q5_k", 19, 768),
          (GgmlType.Q8_0, "q8_0", 19, 768),
          (GgmlType.Q8_0, "q8_0", 19, 704),
          (GgmlType.Q8_0, "q8_0", 19, 64),
          (GgmlType.IQ4_NL, "iq4_nl", 19, 768),
          (GgmlType.IQ4_NL, "iq4_nl", 19, 704),
          (GgmlType.IQ4_XS, "iq4_xs", 19, 768),
          (GgmlType.NVFP4, "nvfp4", 19, 768),
          (GgmlType.NVFP4, "nvfp4", 19, 64),
          (GgmlType.IQ1_M, "iq1_m", 19, 768),
          (GgmlType.IQ2_XXS, "iq2_xxs", 19, 768),
          (GgmlType.IQ2_XS, "iq2_xs", 19, 768),
          (GgmlType.IQ2_S, "iq2_s", 19, 768),
          (GgmlType.IQ3_XXS, "iq3_xxs", 19, 768),
          (GgmlType.IQ3_S, "iq3_s", 19, 768),
        )
        for (format, name, rows, cols) <- cases do
          val tensor = ExpertFixture.quantized(s"wide_${name}_$cols", IArray(rows, cols), format, 61 + cols, host)
          val decoded = Dequant.all(tensor)
          val w = gpu.weight(tensor)
          val groups = cols / 32
          // Exercise row-wise matmul_*_i16_n{1,4,8} directly.
          for n <- Seq(1, 4, 8) do
            val inputs = Array.tabulate(n * cols) { i =>
              val code = if i % 32 == 0 then 127 else (i * 19 + i / cols * 7) % 251 - 125
              Math.scalb(code.toFloat, i / 32 % 4 - 5)
            }
            val expected = Array.tabulate(n * rows)(i => dot(inputs, i / rows * cols, decoded, i % rows * cols, cols).toFloat)
            val x = gpu.alloc(inputs.length)
            val out = gpu.alloc(expected.length)
            gpu.write(x, inputs, inputs.length)
            val counts = mutable.Map.empty[String, Int]
            EncoderCounters.counting(counts)(gpu.matmul(x, n)(w -> out))
            assertEquals(counts.getOrElse(s"matmul_${name}_i16_n$n", 0), 1, clues(format, cols, n, counts))
            assertEquals(counts.getOrElse("quantize_i16", 0), 1, clues(format, cols, n, counts))
            val got = new Array[Float](expected.length)
            gpu.read(out, 0, got)
            val err = Fixtures.relativeError(got, expected)
            assert(err < 2e-4, clues(format, cols, n, counts, err))
          // Exercise dense few_*_i16{,_t2,_t4} for 1, 4, 8, 9, 16, 17, 31, 32 inputs, adding=false and true.
          val driver = gpu.setup.driver
          val memory = gpu.setup.arena
          val out = memory.alloc(32L * rows * 4L)
          for (n, suffix) <- Seq(1 -> "", 4 -> "", 8 -> "", 9 -> "_t2", 16 -> "_t2", 17 -> "_t4", 31 -> "_t4", 32 -> "_t4") do
            val inputs = Array.tabulate(n * cols) { i =>
              val code = if i % 32 == 0 then 127 else (i * 23 + i / cols * 11) % 251 - 125
              Math.scalb(code.toFloat, i / 32 % 4 - 5)
            }
            val dots = Array.tabulate(n * rows)(i => dot(inputs, i / rows * cols, decoded, i % rows * cols, cols))
            val x = memory.alloc(inputs.length * 4L)
            driver.upload(x, inputs, inputs.length)
            val xq = memory.alloc(inputs.length.toLong * 2L)
            val xd = memory.alloc(n.toLong * groups * 4L)
            val xs = memory.alloc(n.toLong * groups * 4L)
            kernels.quantize.launch(Kernels.blocks(groups, Kernels.RowsPerBlock), n, Kernels.RowsPerBlock * Kernels.Warp)(x, xq, xd, xs, cols)
            val tile = kernels.few(format).forRows(n)
            assertEquals(tile.name, s"few_${name}_i16$suffix")
            val shared = if cols >= 512 then 2 else 1
            val grid = Kernels.blocks(rows, 16 * (Kernels.RowsPerBlock / shared))
            for adding <- Seq(false, true) do
              val residual = Array.tabulate(dots.length)(i => (i % 19 - 9) / 8f)
              driver.upload(out, if adding then residual else Array.fill(dots.length)(Float.NaN), dots.length)
              tile.launch(grid, 1, Kernels.RowsPerBlock * Kernels.Warp)(
                w.ptr, w.ptr, w.ptr, out, out, out, rows, 0, 0, grid, 0, xq, xd, xs, cols, n, if adding then 1 else 0, shared)
              val got = new Array[Float](dots.length)
              driver.download(out, got)
              val expected = dots.indices.map(i => (dots(i) + (if adding then residual(i) else 0f)).toFloat).toArray
              val err = Fixtures.relativeError(got, expected)
              assert(err < 2e-4, clues(format, cols, n, adding, tile.name, err))
      }
    }
  }

  test("wide Q4_0 few-row tiles agree with host-decoded dots at even and odd weight alignments") {
    assume(Fixtures.hasCuda && integerTiles, "needs a compile target with integer tensor cores")
    WideRows.withDevice(Architecture.Qwen4) { gpu =>
      val driver = gpu.setup.driver
      val kernels = gpu.setup.kernels
      val memory = gpu.setup.arena
      Using.resource(Arena.ofConfined()) { host =>
        val (rows, cols) = (19, 512)
        val tensor = ExpertFixture.quantized("q4_0_align", IArray(rows, cols), GgmlType.Q4_0, 89, host)
        val decoded = Dequant.all(tensor)
        val raw = memory.alloc(tensor.data.byteSize() + 1L + WeightUpload.Padding)
        for n <- Seq(1, 4, 9, 16, 17, 25, 32) do
          val inputs = Array.tabulate(n * cols) { i =>
            val code = if i % 32 == 0 then 127 else (i * 17 + i / cols * 13) % 251 - 125
            Math.scalb(code.toFloat, i / 32 % 4 - 5)
          }
          val expected = Array.tabulate(n * rows)(i => dot(inputs, i / rows * cols, decoded, i % rows * cols, cols).toFloat)
          val groups = cols / 32
          val x = memory.alloc(inputs.length * 4L)
          driver.upload(x, inputs, inputs.length)
          val xq = memory.alloc(inputs.length.toLong * 2L)
          val xd = memory.alloc(n.toLong * groups * 4L)
          val xs = memory.alloc(n.toLong * groups * 4L)
          kernels.quantize.launch(Kernels.blocks(groups, Kernels.RowsPerBlock), n, Kernels.RowsPerBlock * Kernels.Warp)(x, xq, xd, xs, cols)
          val out = memory.alloc(expected.length * 4L)
          val tile = kernels.few(GgmlType.Q4_0).forRows(n)
          val grid = Kernels.blocks(rows, 16 * (Kernels.RowsPerBlock / 2))
          def runAt(offset: Long): Array[Float] =
            val w = raw + offset
            driver.upload(w, tensor.data)
            driver.upload(out, Array.fill(expected.length)(Float.NaN), expected.length)
            tile.launch(grid, 1, Kernels.RowsPerBlock * Kernels.Warp)(w, w, w, out, out, out, rows, 0, 0, grid, 0, xq, xd, xs, cols, n, 0, 2)
            val got = new Array[Float](expected.length)
            driver.download(out, got)
            got
          val even = runAt(0L)
          val odd = runAt(1L)
          val err = Fixtures.relativeError(even, expected)
          assert(err < 2e-4, clues(n, tile.name, err))
          assertEquals(odd.toSeq, even.toSeq, clues(n, tile.name))
      }
    }
  }

  test("Q4_K, Q5_K and Q6_K tile requests fall back on targets without integer tensor cores") {
    assume(Fixtures.hasCuda && !integerTiles, "needs a compile target without integer tensor cores")
    val blas = Using.resource(Driver())(driver => Try(Using.resource(Cublas(driver))(_ => ())).isSuccess)
    Using.resource(CudaBackend(tiledMaxRows = Some(512), rowTiles = Some(1))) { gpu =>
      for (format, name) <- formats do
        val row = s"matmul_${name}_i8_n8"
        check(gpu, format, 8, row)
        if blas then check(gpu, format, 16, "cublas_gemm_f16", half = true)
        else check(gpu, format, 16, row, calls = 2)
    }
  }

  test("a row of a scored prompt has the same products to the bit however many rows are multiplied with it") {
    assume(Fixtures.hasCuda && integerTiles, "needs a compile target with integer tensor cores")
    Using.resources(CudaBackend(productsBy = Some("")), Arena.ofConfined()) { (gpu, host) =>
      val (rows, most) = (300, 700)
      val random = scala.util.Random(77)
      val inputs = Array.fill(most * 1024)(random.nextGaussian().toFloat)
      // Both widths align groups of 32. Give a few rows exact integer codes at a binary scale.
      val samples = Seq(0, 6, 128, most - 1)
      for cols <- Seq(992, 1024); row <- samples; i <- row * cols until (row + 1) * cols do
        val code = if i % 32 == 0 then 127 else random.nextInt(251) - 125
        inputs(i) = Math.scalb(code.toFloat, i / 32 % 4 - 5)
      val (x, out) = (gpu.alloc(inputs.length), gpu.alloc(most * rows))
      gpu.write(x, inputs, inputs.length)
      // (Q8_0 weights of 992 columns have half a step of the blocks for 1024 at their end, and go to other tiles.)
      for (format, cols) <- Seq(GgmlType.Q8_0 -> 1024, GgmlType.Q8_0 -> 992, GgmlType.Q2_0 -> 1024, GgmlType.Q4_K -> 1024, GgmlType.Q5_K -> 1024, GgmlType.Q6_K -> 1024) do
        val tensor = ExpertFixture.quantized("weight", IArray(rows, cols), format, 78, host)
        val w = gpu.weight(tensor)
        def multiplied(n: Int) =
          val made = Array.fill(n * rows)(Float.NaN)
          gpu.write(out, made, made.length)
          gpu.stablePass(StablePass.Alike) {
            assertEquals(gpu.setup.products.route(w, n), Calibration.Route.Laid, clues(format, cols, n))
            gpu.matmul(x, n)(w -> out)
          }
          gpu.read(out, 0, made)
          assert(made.forall(_.isFinite), clues(format, cols, n))
          made
        val whole = multiplied(most)
        val decoded = Dequant.all(tensor)
        for row <- samples do
          val expected = Array.tabulate(rows)(i => dot(inputs, row * cols, decoded, i * cols, cols).toFloat)
          val error = Fixtures.relativeError(whole.slice(row * rows, (row + 1) * rows), expected)
          assert(error < 1e-5, clues(format, cols, row, error))
        // From one row to the widest tiles, and a tile that is full, just begun or almost empty.
        for n <- Seq(1, 7, 16, 32, 33, 57, 64, 65, 103, 128, 129, 160, 256, 300, 512) do
          val alone = multiplied(n)
          assertEquals(alone.indices.count(i => alone(i) != whole(i)), 0, clues(format, cols, n))
    }
  }

  test("a tile override preserves the selected row sharing for formats without few-row kernels") {
    val plans = RowPlans(false, None, tilesFrom = Some(1))
    for format <- Seq(GgmlType.Q8_0, GgmlType.Q2_0) do
      val cols = 4096
      val _ = plans.chosen(format, cols)
      plans.take(format, cols, 3, RowSharing.Way.Rows(4))
      assertEquals(plans.way(format, cols, 3, independent = false, canonicalQ4 = false), RowSharing.Way.Rows(4))
  }

  test("a Q4_0 tile override preserves one-warp cancellation without integer tensor cores") {
    assume(Fixtures.hasCuda && !integerTiles, "needs a compile target without integer tensor cores")
    Using.resources(CudaBackend(rowTiles = Some(1)), Arena.ofConfined()) { (gpu, host) =>
      val n = 2
      val cols = 512
      val format = GgmlType.Q4_0
      // Nibble 9 decodes to one at unit scale.
      val bytes = host.allocate(format.byteSize(cols), 2).fill(0x99.toByte)
      for block <- 0 until cols / format.blockElems do
        bytes.set(ValueLayout.JAVA_SHORT, block.toLong * format.blockBytes, floatToFloat16(1f))
      val w = gpu.weight(TensorInfo("ones", IArray(1, cols), format, bytes))
      // One warp cancels opposite blocks in the same lanes. Two warps overflow with opposite signs.
      val large = Math.scalb(127f, 121)
      val inputs = new Array[Float](n * cols)
      for row <- 0 until n; block <- Seq(0, 1, 8, 9) do
        inputs(row * cols + block * format.blockElems) = if block < 8 then large else -large
      val x = gpu.alloc(inputs.length)
      val out = gpu.alloc(n)
      val result = Array.fill(n)(Float.NaN)
      gpu.write(x, inputs, inputs.length)
      gpu.write(out, result, n)
      gpu.matmul(x, n)(w -> out)
      gpu.read(out, 0, result)
      assertEquals(result.toSeq, Seq(0f, 0f))
    }
  }

  test("Q4_K, Q6_K, Q8_0 and Q2_0 tiles keep a zero dot finite when weight and input scales overflow FP32 together") {
    assume(Fixtures.hasCuda && integerTiles, "needs a compile target with integer tensor cores")
    Using.resources(Driver(), Arena.ofConfined()) { (driver, host) =>
      val memory = DeviceMemory(driver)
      val k = Kernels(driver, exact = false, Kept.byDefault, memory)
      try
        val (rows, cols, n) = (16, 256, 32)
        val groups = cols / 32
        val maxScale = Math.scalb(1f, 105)
        // Input has 1e37 only in column 1 of each group (unclamped scale ~7.87e34 would overflow FP32
        // times 65504); weights are nonzero only in column 0 at max float16 scale (65504, times -128 in Q6_K).
        val xFloat = Array.tabulate(n * cols)(i => if i % 32 == 1 then 1e37f else 0f)
        val x = memory.alloc(xFloat.length * 4L)
        driver.upload(x, xFloat, xFloat.length)
        val xq = memory.alloc(xFloat.length.toLong)
        val xd = memory.alloc(n.toLong * groups * 4L)
        val xs = memory.alloc(n.toLong * groups * 4L)
        k.quantize.launch(Kernels.blocks(groups, Kernels.RowsPerBlock), n, Kernels.RowsPerBlock * Kernels.Warp)(x, xq, xd, xs, cols)
        val gotScales = new Array[Float](n * groups)
        val gotSums = new Array[Float](n * groups)
        driver.download(xd, gotScales)
        driver.download(xs, gotSums)
        assert(gotScales.forall(_ == maxScale), clues("quantize_i8", gotScales.take(4).toSeq))
        assert(gotSums.forall(_.isFinite), clues("quantize_i8 sums", gotSums.take(4).toSeq))
        // Verify norm_quantize, norm_quantize_keep, and gated_quantize enforce the same input scale bound.
        val xNorm = memory.alloc(cols * 4L)
        driver.upload(xNorm, Array.tabulate(cols)(i => if i % 32 == 1 then 1f else 0f), cols)
        val hugeGain = memory.alloc(cols * 4L)
        driver.upload(hugeGain, Array.fill(cols)(1e37f), cols)
        val keepOut = memory.alloc(cols * 4L)
        val ones = memory.alloc(cols * 4L)
        driver.upload(ones, Array.fill(cols)(1f), cols)
        val xdOne = memory.alloc(groups * 4L)
        val xsOne = memory.alloc(groups * 4L)
        val xqOne = memory.alloc(cols.toLong)
        val oneScales = new Array[Float](groups)
        for (label, launch) <- Seq(
          "norm_quantize" -> (() => k.normQuantize.launch(1, 1, 256)(xNorm, hugeGain, xqOne, xdOne, xsOne, cols, 1e-6f)),
          "norm_quantize_keep" -> (() => k.normQuantizeKeep.launch(1, 1, 256)(xNorm, hugeGain, keepOut, xqOne, xdOne, xsOne, cols, 1e-6f)),
          "gated_quantize" -> (() => k.gatedQuantize.launch(1, 1, 256)(x, ones, xqOne, xdOne, xsOne, cols, 3)),
        ) do
          driver.upload(xdOne, Array.fill(groups)(Float.NaN), groups)
          launch()
          driver.download(xdOne, oneScales)
          assert(oneScales.forall(_ == maxScale), clues(label, oneScales.toSeq))
        val words = Kernels.blocks(n, 32).toLong * Kernels.blocks(cols, 128) * Kernels.tileWords(32)
        val tiles = memory.alloc(words * 4L)
        k.toTiles.get.launch(Kernels.blocks(cols, 128), Kernels.blocks(n, 32), 256)(xq, xd, xs, tiles, cols, n, 32)
        // Also verify to_tiles itself clamps raw unclamped scales (1e35) passed directly.
        val rawXd = memory.alloc(n.toLong * groups * 4L)
        driver.upload(rawXd, Array.fill(n * groups)(1e35f), n * groups)
        val rawXs = memory.alloc(n.toLong * groups * 4L)
        driver.upload(rawXs, Array.fill(n * groups)(0f), n * groups)
        val rawTiles = memory.alloc(words * 4L)
        k.toTiles.get.launch(Kernels.blocks(cols, 128), Kernels.blocks(n, 32), 256)(xq, rawXd, rawXs, rawTiles, cols, n, 32)
        val out = memory.alloc(rows.toLong * n * 4L)
        val maxHalf = floatToFloat16(65504f)
        def checkFormat(tpe: GgmlType, fillBlock: (java.lang.foreign.MemorySegment, Long) => Unit): Unit =
          val rowBytes = tpe.byteSize(cols.toLong)
          val seg = host.allocate(rowBytes * rows)
          for r <- 0 until rows; b <- 0 until cols / tpe.blockElems do fillBlock(seg, r * rowBytes + b.toLong * tpe.blockBytes)
          val w = memory.alloc(seg.byteSize() + 16)
          driver.upload(w, seg)
          val launches = Seq(
            "gemm" -> (() => k.tiled(tpe).byInputs(0).launch(1, 1, 256)(w, xq, xd, xs, out, rows, cols, n)),
            "laid" -> (() => k.laid(tpe).byInputs(0).launch(1, 1, 256)(w, tiles, out, rows, cols, n)),
            "laid_raw_to_tiles" -> (() => k.laid(tpe).byInputs(0).launch(1, 1, 256)(w, rawTiles, out, rows, cols, n)),
          ) ++ k.asyncTiles.get(tpe).toSeq.flatMap(_.all.map(t =>
            s"async_${t.bm}x${t.bn}" -> (() => t.kernel.launch(1, 1, t.threads)(w, xq, xd, out, rows, cols, n))
          )) ++ Option.when(CrewTiles.takes(tpe, cols) && k.directTiles.takes(tpe, cols))("crew" -> (() =>
            k.directTiles.launch(DevWeight(w, tpe, rows, cols), Products.Quantized(xq, xd, xs), out, n)))
          for (label, launch) <- launches do
            val got = Array.fill(rows * n)(Float.NaN)
            driver.upload(out, got, got.length)
            launch()
            driver.download(out, got)
            assert(got.forall(_ == 0f), clues(tpe, label, got.take(4).toSeq))
        checkFormat(GgmlType.Q4_K, (s, at) => {
          s.set(ValueLayout.JAVA_SHORT, at, maxHalf)
          s.set(ValueLayout.JAVA_SHORT, at + 2, 0.toShort)
          for j <- 0 until 4 do s.set(ValueLayout.JAVA_BYTE, at + 4 + j, 63.toByte)
          s.set(ValueLayout.JAVA_BYTE, at + 16, 1.toByte) // col 0 = 1, col 1 = 0
        })
        checkFormat(GgmlType.Q5_K, (s, at) => {
          s.set(ValueLayout.JAVA_SHORT, at, maxHalf)
          s.set(ValueLayout.JAVA_SHORT, at + 2, 0.toShort)
          for j <- 0 until 4 do s.set(ValueLayout.JAVA_BYTE, at + 4 + j, 63.toByte)
          s.set(ValueLayout.JAVA_BYTE, at + 16, 1.toByte) // high bit in col 0, 0 in col 1
          s.set(ValueLayout.JAVA_BYTE, at + 48, 1.toByte) // col 0 = 17, col 1 = 0
        })
        checkFormat(GgmlType.Q6_K, (s, at) => {
          for i <- 0 until 128 do s.set(ValueLayout.JAVA_BYTE, at + i, 0x00.toByte)
          for i <- 0 until 64 do s.set(ValueLayout.JAVA_BYTE, at + 128 + i, 0xaa.toByte) // q = 32 -> q - 32 = 0 everywhere
          for j <- 0 until 16 do s.set(ValueLayout.JAVA_BYTE, at + 192 + j, (-128).toByte) // max |d * sc| = 65504 * 128
          s.set(ValueLayout.JAVA_SHORT, at + 208, maxHalf)
        })
        checkFormat(GgmlType.Q8_0, (s, at) => {
          s.set(ValueLayout.JAVA_SHORT, at, maxHalf)
          s.set(ValueLayout.JAVA_BYTE, at + 2, 1.toByte) // col 0 = 1, col 1 = 0
        })
        checkFormat(GgmlType.Q2_0, (s, at) => {
          s.set(ValueLayout.JAVA_SHORT, at, maxHalf)
          for j <- 0 until 16 do s.set(ValueLayout.JAVA_BYTE, at + 2 + j, 0x55.toByte) // all q = 1 -> q - 1 = 0
        })
      finally
        k.unload()
        memory.release()
    }
  }

  test("Q8_0, Q2_0 and Q6_K async and non-256-multiple tiles match host-decoded dots across shapes") {
    assume(Fixtures.hasCuda && integerTiles, "needs a compile target with integer tensor cores")
    val cases = Seq(
      (GgmlType.Q8_0, 133, 96, 130),
      (GgmlType.Q8_0, 19, 160, 32),
      (GgmlType.Q2_0, 133, 192, 130),
      (GgmlType.Q2_0, 19, 64, 32),
      (GgmlType.Q6_K, 133, 512, 130),
    )
    Using.resources(Driver(), Arena.ofConfined()) { (driver, host) =>
      val memory = DeviceMemory(driver)
      val k = Kernels(driver, exact = false, Kept.byDefault, memory)
      try
        for (tpe, rows, cols, n) <- cases do
          val tensor = ExpertFixture.quantized("w", IArray(rows, cols), tpe, 73, host)
          val decoded = Dequant.all(tensor)
          val w = memory.alloc(tensor.data.byteSize() + 16)
          driver.upload(w, tensor.data)
          val inputs = Array.tabulate(n * cols) { i =>
            val code = if i % 32 == 0 then 127 else (i * 23 + i / cols * 11) % 251 - 125
            Math.scalb(code.toFloat, i / 32 % 4 - 5)
          }
          val expected = Array.tabulate(n * rows)(i => dot(inputs, i / rows * cols, decoded, i % rows * cols, cols).toFloat)
          val groups = cols / 32
          val x = memory.alloc(inputs.length * 4L)
          driver.upload(x, inputs, inputs.length)
          val xq = memory.alloc(inputs.length.toLong)
          val xd = memory.alloc(n.toLong * groups * 4L)
          val xs = memory.alloc(n.toLong * groups * 4L)
          k.quantize.launch(Kernels.blocks(groups, 8), n, 256)(x, xq, xd, xs, cols)
          val out = memory.alloc(expected.length * 4L)
          val got = new Array[Float](expected.length)
          // (Q8_0 weights with half a step of 64 columns at the end go to the tiles of inputs laid out before.)
          for tile <- k.asyncTiles.get(tpe).toSeq.flatMap(_.all) do
            driver.upload(out, Array.fill(expected.length)(Float.NaN), expected.length)
            tile.kernel.launch(Kernels.blocks(rows, tile.bm), Kernels.blocks(n, tile.bn), tile.threads)(w, xq, xd, out, rows, cols, n)
            driver.download(out, got)
            val err = Fixtures.relativeError(got, expected)
            assert(err < 1e-5, clues(tpe, rows, cols, n, tile.bm, tile.bn, err))
          assertEquals(k.directTiles.takes(tpe, cols), tpe != GgmlType.Q8_0 && k.asyncTiles.contains(tpe), clues(tpe, cols))
          val (laid, laidInputs) = k.laid(tpe).forRows(n)
          val tiles = memory.alloc(Kernels.blocks(n, laidInputs).toLong * Kernels.blocks(cols, 128) * Kernels.tileWords(laidInputs) * 4L)
          k.toTiles.get.launch(Kernels.blocks(cols, 128), Kernels.blocks(n, laidInputs), 256)(xq, xd, xs, tiles, cols, n, laidInputs)
          driver.upload(out, Array.fill(expected.length)(Float.NaN), expected.length)
          laid.launch(Kernels.blocks(rows, Kernels.TileRows), Kernels.blocks(n, laidInputs), 256)(w, tiles, out, rows, cols, n)
          driver.download(out, got)
          val errLaid = Fixtures.relativeError(got, expected)
          assert(errLaid < 1e-5, clues(tpe, "laid", rows, cols, n, errLaid))
          // Verify small-tile gemm_* on the same non-256-multiple width.
          val (gemm, inputsPerBlock) = k.tiled(tpe).forRows(n)
          driver.upload(out, Array.fill(expected.length)(Float.NaN), expected.length)
          gemm.launch(Kernels.blocks(rows, 128), Kernels.blocks(n, inputsPerBlock), 256)(w, xq, xd, xs, out, rows, cols, n)
          driver.download(out, got)
          val errGemm = Fixtures.relativeError(got, expected)
          assert(errGemm < 1e-5, clues(tpe, "gemm", rows, cols, n, errGemm))
      finally
        k.unload()
        memory.release()
    }
  }
