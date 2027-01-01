package scallama.cuda

import scallama.{CardSuite, Fixtures}
import scallama.Fixtures.{f32Tensor, randomVector, relativeError}
import scallama.backend.{Activation, Backend, CpuBackend, Loudness, RopePairing, Rotation, Span}
import scallama.gguf.{GgmlType, TensorInfo}
import java.lang.foreign.{Arena, MemorySegment}
import scala.util.Using

class NormElementwiseSuite extends CardSuite:
  private def q8Weight(rows: Int, cols: Int, seed: Long): TensorInfo =
    val rng    = new scala.util.Random(seed)
    val blocks = rows * (cols / 32)
    val bytes  = new Array[Byte](blocks * 34)
    val scale  = java.lang.Float.floatToFloat16(0.0625f)
    for b <- 0 until blocks do
      val at = b * 34
      bytes(at) = (scale & 0xff).toByte
      bytes(at + 1) = ((scale >> 8) & 0xff).toByte
      for j <- 0 until 32 do bytes(at + 2 + j) = (rng.nextInt(15) - 7).toByte
    val seg = Arena.global().allocate(bytes.length.toLong, 64)
    seg.copyFrom(MemorySegment.ofArray(bytes))
    TensorInfo("q8w", IArray(rows, cols), GgmlType.Q8_0, seg)

  test("rmsNorm keeps large finite rows nonzero on CUDA, including 8192-wide sum overflow") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CpuBackend(), CudaBackend()) { (cpu, gpu) =>
      for (n, dim, scale) <- Seq((2, 64, 1e20f), (2, 8192, 1e18f), (1, 1024, Float.MaxValue / 4f)) do
        val input = Array.tabulate(n * dim)(i => if i % 2 == 0 then scale else -scale)
        val gain  = f32Tensor("gain", 1, dim, Array.tabulate(dim)(i => 0.5f + (i % 7) * 0.25f))
        def run(b: Backend): Array[Float] =
          val (x, out) = (b.alloc(input.length), b.alloc(input.length))
          b.write(x, input, input.length)
          b.rmsNorm(x, b.weight(gain), n, dim, 1e-6f, out)
          val res = new Array[Float](input.length)
          b.read(out, 0, res)
          res
        val (want, got) = (run(cpu), run(gpu))
        assert(got.forall(_.isFinite), clues(dim, scale, got.take(4).toSeq))
        assert(relativeError(got, want) < 1e-5, clues(dim, scale, want.take(4).toSeq, got.take(4).toSeq))
    }
  }

  test("fused query normalization survives overflow of a square or of the sum across warps") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CpuBackend(), CudaBackend()) { (cpu, gpu) =>
      for (dim, peak) <- Seq(96 -> 1e20f, 512 -> 1.5e18f, 128 -> Float.MaxValue) do
        val input = Array.tabulate(dim)(i => if i % 2 == 0 then peak else -peak / 2)
        val gain = f32Tensor("gain", 1, dim, Array.tabulate(dim)(i => 0.5f + (i % 7) * 0.25f))
        val rotation = Rotation(Array.fill(dim / 2)(0.125), RopePairing.Adjacent)
        def run(b: Backend): Array[Float] =
          val x = b.alloc(dim)
          b.write(x, input, dim)
          b.prepareQueries(x, Span(0, 1, 3), 1, dim, Some(b.weight(gain)), 1e-6f, rotation)
          val result = new Array[Float](dim)
          b.read(x, 0, result)
          result
        val (want, got) = (run(cpu), run(gpu))
        assert(relativeError(got, want) < 1e-5, clues(dim, peak, want.take(4).toSeq, got.take(4).toSeq))
    }
  }

  for encoder <- Seq(false, true) do test(s"layer normalization preserves nearly constant and high-variance rows in place, encoder=$encoder") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend()) { gpu =>
      for dim <- Seq(384, 513, 1024, 1025, 3072) do
        val input = Array.fill(dim)(10.1f) ++ Array.tabulate(dim)(i => if i % 2 == 0 then 1e20f else -1e20f) ++
          Array.tabulate(dim)(i => if i % 2 == 0 then 10.1f else Math.nextUp(10.1f)) ++
          Array.tabulate(dim)(i => math.sin(i).toFloat)
        val gain = gpu.weight(f32Tensor("gain", 1, dim, Array.fill(dim)(1f)))
        val bias = gpu.weight(f32Tensor("bias", 1, dim, new Array[Float](dim)))
        val x = gpu.alloc(input.length)
        gpu.write(x, input, input.length)
        val eps = 1e-12f
        if encoder then
          val update = gpu.alloc(input.length)
          gpu.write(update, Array.fill(input.length)(-1f), input.length)
          gpu.encoderOps.postNorm(x, update, gain, bias, 4, dim, eps, Some(gain))
        else gpu.layerNorm(x, gain, bias, 4, dim, eps, x)
        val result = new Array[Float](input.length)
        gpu.read(x, 0, result)
        for (row, r) <- input.grouped(dim).zipWithIndex do
          val mean = row.iterator.map(_.toDouble).sum / dim
          val deviation = math.sqrt(row.iterator.map(v => (v - mean) * (v - mean)).sum / dim + eps)
          val error = row.indices.map(i => math.abs(result(r * dim + i) - (row(i) - mean) / deviation)).max
          assert(error < 1e-5, clues(dim, r, error))
    }
  }

  test("layerNorm handles variance and mean FP32 overflow on CUDA") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CpuBackend(), CudaBackend()) { (cpu, gpu) =>
      val cases = Seq(
        // Variance overflow with zero mean.
        (2, 1024, Array.tabulate(2 * 1024)(i => if i % 2 == 0 then 1e20f else -1e20f)),
        // Sum/mean overflow with large positive values, and opposing halves (+Inf + -Inf = NaN in FP32).
        (2, 1024, Array.tabulate(2 * 1024)(i => if i % 2 == 0 then 1e37f else 3e37f)),
        (1, 1024, Array.tabulate(1024)(i => if i < 512 then 1e37f else -1e37f)),
      )
      for (n, dim, input) <- cases do
        val gain = f32Tensor("gain", 1, dim, Array.tabulate(dim)(i => 1f + (i % 5) * 0.1f))
        val bias = f32Tensor("bias", 1, dim, Array.tabulate(dim)(i => -0.25f + (i % 3) * 0.5f))
        def run(b: Backend): Array[Float] =
          val (x, out) = (b.alloc(input.length), b.alloc(input.length))
          b.write(x, input, input.length)
          b.layerNorm(x, b.weight(gain), b.weight(bias), n, dim, 1e-5f, out)
          val res = new Array[Float](input.length)
          b.read(out, 0, res)
          res
        val (want, got) = (run(cpu), run(gpu))
        assert(got.forall(_.isFinite), clues(got.take(4).toSeq))
        assert(relativeError(got, want) < 1e-4, clues(want.take(4).toSeq, got.take(4).toSeq))
    }
  }

  test("residual with post-norm keeps large finite updates nonzero on CUDA") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CpuBackend(), CudaBackend()) { (cpu, gpu) =>
      val (n, dim) = (2, 4096)
      val xInit    = randomVector(n * dim, 11)
      val yInit    = Array.tabulate(n * dim)(i => if i % 2 == 0 then 1e20f else -1e20f)
      val gain     = f32Tensor("gain", 1, dim, Array.tabulate(dim)(i => 0.75f + (i % 4) * 0.25f))
      def run(b: Backend): Array[Float] =
        val (x, y) = (b.alloc(xInit.length), b.alloc(yInit.length))
        b.write(x, xInit, xInit.length)
        b.write(y, yInit, yInit.length)
        b.residual(x, y, n, dim, Some(b.weight(gain)), 1e-6f, 0.5f)
        val res = new Array[Float](xInit.length)
        b.read(x, 0, res)
        res
      val (want, got) = (run(cpu), run(gpu))
      assert(got.forall(_.isFinite), clues(got.take(4).toSeq))
      assert(relativeError(got, want) < 1e-5, clues(want.take(4).toSeq, got.take(4).toSeq))
    }
  }

  test("fused norm_quantize, norm_quantize_keep, and norm_half keep large finite rows nonzero") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val (rows, dim) = (32, 2048)
    val q8          = q8Weight(rows, dim, 21)
    val f32         = f32Tensor("f32w", rows, dim, randomVector(rows * dim, 22))
    val gain        = f32Tensor("gain", 1, dim, Array.tabulate(dim)(i => 0.5f + (i % 5) * 0.2f))
    val input       = Array.tabulate(2 * dim)(i => if i % 2 == 0 then 1e20f else -1e20f)
    Using.resources(CpuBackend(), CudaBackend(), CudaBackend(gemmMinBatch = 1, productsBy = Some("float16"))) { (cpu, gpu, gpuHalf) =>
      def runOne(b: Backend, w: TensorInfo, n: Int): Array[Float] =
        val (x, norm, out) = (b.alloc(n * dim), b.alloc(n * dim), b.alloc(n * rows))
        b.write(x, input, n * dim)
        b.normalizedMatmul(x, b.weight(gain), n, dim, 1e-6f, norm)(b.weight(w) -> out)
        val res = new Array[Float](n * rows)
        b.read(out, 0, res)
        res
      // norm_quantize (Q8_0 row-wise integer path)
      val wantQ8 = runOne(cpu, q8, 1)
      val gotQ8  = runOne(gpu, q8, 1)
      assert(relativeError(gotQ8, wantQ8) < 0.02, clues(wantQ8.take(4).toSeq, gotQ8.take(4).toSeq))
      // norm_half (forced float16 / cuBLAS path)
      val wantHalf = runOne(cpu, q8, 2)
      val gotHalf  = runOne(gpuHalf, q8, 2)
      assert(relativeError(gotHalf, wantHalf) < 0.02, clues(wantHalf.take(4).toSeq, gotHalf.take(4).toSeq))
      // norm_quantize_keep (mixed Q8_0 + F32 row-wise path)
      def runMixed(b: Backend): (Array[Float], Array[Float]) =
        val (x, norm, out1, out2) = (b.alloc(dim), b.alloc(dim), b.alloc(rows), b.alloc(rows))
        b.write(x, input, dim)
        b.normalizedMatmul(x, b.weight(gain), 1, dim, 1e-6f, norm)(b.weight(q8) -> out1, b.weight(f32) -> out2)
        val (r1, r2) = (new Array[Float](rows), new Array[Float](rows))
        b.read(out1, 0, r1)
        b.read(out2, 0, r2)
        (r1, r2)
      val (want1, want2) = runMixed(cpu)
      val (got1, got2)   = runMixed(gpu)
      assert(relativeError(got1, want1) < 0.02, clues(want1.take(4).toSeq, got1.take(4).toSeq))
      assert(relativeError(got2, want2) < 1e-4, clues(want2.take(4).toSeq, got2.take(4).toSeq))
    }
  }

  test("in-place norm_quantize_keep matches the CPU (one block per row when it writes over its input)") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val (n, dim, rows) = (8, 4096, 32)
    val q8             = q8Weight(rows, dim, 31)
    val f32            = f32Tensor("f32w", rows, dim, randomVector(rows * dim, 32))
    val gain           = f32Tensor("gain", 1, dim, randomVector(dim, 33).map(_ + 1.5f))
    val input          = randomVector(n * dim, 34)
    Using.resources(CpuBackend(), CudaBackend()) { (cpu, gpu) =>
      // normalized == x on mixed Q8_0 + F32 path (triggers norm_quantize_keep with dim = 4096). A race
      // between blocks sharing a row rarely shows in so small a launch: this checks the values only.
      def runInPlaceNorm(b: Backend): (Array[Float], Array[Float]) =
        val (x, out1, out2) = (b.alloc(input.length), b.alloc(n * rows), b.alloc(n * rows))
        b.write(x, input, input.length)
        b.normalizedMatmul(x, b.weight(gain), n, dim, 1e-6f, x)(b.weight(q8) -> out1, b.weight(f32) -> out2)
        val (r1, r2) = (new Array[Float](n * rows), new Array[Float](n * rows))
        b.read(out1, 0, r1)
        b.read(out2, 0, r2)
        (r1, r2)
      val (want1, want2) = runInPlaceNorm(cpu)
      val (got1, got2)   = runInPlaceNorm(gpu)
      assert(relativeError(got1, want1) < 0.02, clues(want1.take(4).toSeq, got1.take(4).toSeq))
      assert(relativeError(got2, want2) < 1e-4, clues(want2.take(4).toSeq, got2.take(4).toSeq))
    }
  }

  test("clamp, activations, gated_value, saturated half conversion, and spectrogram propagate NaN") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CpuBackend(), CudaBackend(), CudaBackend(gemmMinBatch = 1, productsBy = Some("float16"))) { (cpu, gpu, gpuHalf) =>
      // clamp(NaN) stays NaN
      val clampIn = Array(Float.NaN, -10f, 0.25f, 10f, Float.NegativeInfinity, Float.PositiveInfinity)
      def runClamp(b: Backend): Array[Float] =
        val x = b.alloc(clampIn.length)
        b.write(x, clampIn, clampIn.length)
        b.clamp(x, -1.5f, 0.75f, clampIn.length)
        val out = new Array[Float](clampIn.length)
        b.read(x, 0, out)
        out
      val (wantC, gotC) = (runClamp(cpu), runClamp(gpu))
      assert(gotC(0).isNaN, clues(gotC.toSeq))
      assertEquals(gotC.drop(1).toSeq, wantC.drop(1).toSeq)

      // Every Activation preserves NaN and agrees on extreme finite inputs
      val actIn = Array(Float.NaN, -1e38f, -1000f, -1f, 0f, 1f, 1000f, 1e38f)
      for act <- Activation.values do
        def runAct(b: Backend): Array[Float] =
          val x = b.alloc(actIn.length)
          b.write(x, actIn, actIn.length)
          b.activate(x, actIn.length, act)
          val out = new Array[Float](actIn.length)
          b.read(x, 0, out)
          out
        val (wantA, gotA) = (runAct(cpu), runAct(gpu))
        assert(gotA(0).isNaN, clues(act, gotA.toSeq))
        for i <- 1 until actIn.length do
          assert(gotA(i).isFinite, clues(act, i, actIn(i), gotA(i), wantA(i)))
          assertEqualsFloat(gotA(i), wantA(i), Math.max(1e-4f, Math.abs(wantA(i)) * 1e-4f), clues(act, i))

      // GptOss gated(finite, NaN) stays NaN
      val gateIn = Array(1.0f, Float.NaN, 1.0f, 2.0f)
      val upIn   = Array(Float.NaN, 1.0f, 2.0f, -10f)
      def runGated(b: Backend): Array[Float] =
        val (g, u) = (b.alloc(gateIn.length), b.alloc(upIn.length))
        b.write(g, gateIn, gateIn.length)
        b.write(u, upIn, upIn.length)
        b.gated(g, u, gateIn.length, Activation.GptOss)
        val out = new Array[Float](gateIn.length)
        b.read(g, 0, out)
        out
      val (wantG, gotG) = (runGated(cpu), runGated(gpu))
      assert(gotG(0).isNaN && gotG(1).isNaN, clues(gotG.toSeq))
      assertEqualsFloat(gotG(2), wantG(2), 1e-4f)
      assertEqualsFloat(gotG(3), wantG(3), 1e-4f)

      // saturated(NaN) via gated_half (cuBLAS float16 route) keeps NaN instead of turning it into -65504
      val (rows, dim) = (16, 64)
      val q8          = q8Weight(rows, dim, 41)
      val gNan        = Array.fill(dim)(1f)
      val uNan        = Array.tabulate(dim)(i => if i == 0 then Float.NaN else 1f)
      val (gBuf, uBuf, outBuf) = (gpuHalf.alloc(dim), gpuHalf.alloc(dim), gpuHalf.alloc(rows))
      gpuHalf.write(gBuf, gNan, dim)
      gpuHalf.write(uBuf, uNan, dim)
      gpuHalf.gatedMatmul(gBuf, uBuf, 1, dim, Activation.GptOss)(gpuHalf.weight(q8) -> outBuf)
      val halfOut = new Array[Float](rows)
      gpuHalf.read(outBuf, 0, halfOut)
      assert(halfOut.exists(_.isNaN), clues(halfOut.take(4).toSeq))

      // spectrogram propagates NaN through LogPower and LogMagnitude floors
      val size = 16
      val bins = size / 2 + 1
      val win  = f32Tensor("win", 1, size, Array.fill(size)(1f))
      val flt  = f32Tensor("flt", 4, bins, Array.fill(4 * bins)(1f))
      val samples = Array.tabulate(size)(i => if i == 0 then Float.NaN else 0.1f)
      for loudness <- Seq(Loudness.LogPower(1e-10), Loudness.LogMagnitude(1e-6), Loudness.LogPowerAnd(1e-5)) do
        val (sBuf, oBuf) = (gpu.alloc(size), gpu.alloc(4))
        gpu.write(sBuf, samples, size)
        gpu.spectrogram(sBuf, 1, size, size, gpu.weight(win), gpu.weight(flt), 4, loudness, oBuf)
        val spec = new Array[Float](4)
        gpu.read(oBuf, 0, spec)
        assert(spec.forall(_.isNaN), clues(loudness, spec.toSeq))
    }
  }

  test("zero-element launches and top(k = 0) succeed as no-ops on CUDA") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend()) { gpu =>
      val x    = gpu.alloc(512)
      val y    = gpu.alloc(512)
      val gain = gpu.weight(f32Tensor("g", 1, 64, Array.fill(64)(1f)))
      val taps = gpu.weight(f32Tensor("t", 64, 9, Array.fill(64 * 9)(1f)))
      gpu.write(x, Array.tabulate(512)(_.toFloat), 512)
      gpu.add(x, y, 0)
      gpu.scale(x, 2f, 0)
      gpu.clamp(x, -1f, 1f, 0)
      gpu.softCap(x, 30f, 0)
      gpu.activate(x, 0, Activation.Silu)
      gpu.gated(x, y, 0, Activation.Silu)
      gpu.rmsNorm(x, gain, 0, 64, 1e-6f, y)
      gpu.layerNorm(x, gain, gain, 0, 64, 1e-6f, y)
      gpu.residual(x, y, 0, 64, Some(gain), 1e-6f, 1f)
      gpu.columns(x, 0, 64, 0, 32, y)
      gpu.unzip(x, 0, 32, y, y)
      gpu.gateBy(x, y, 0, 32)
      gpu.gridConv(x, 4, 0, 16, taps, y)
      gpu.halvingConv(x, 4, 4, 4, taps, 4, true, -1, 0, y)
      gpu.rowConv(x, 0, 16, taps, 3, 1, y)
      gpu.hadamard(x, 0, 64, 64, None, y)
      assertEquals(gpu.top(x, 0, 512, 2), IndexedSeq.empty)
      val emptyK = gpu.top(x, 1, 512, 0)
      assertEquals(emptyK.length, 1)
      assertEquals(emptyK.head.indices.length, 0)
    }
  }

  test("TopRows handles 262,145-token vocabularies on GPU with ties, -Inf, and NaN") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val width = 262145 // gemma3:4b and gemma3:27b vocabulary size (1 over 256 * 1024)
    assert(TopRows.workspace(width, 4) > 0L)
    val n = 3
    val rng = new scala.util.Random(77)
    val logits = Array.tabulate(n * width) { idx =>
      val row = idx / width
      val col = idx % width
      if row == 0 then (rng.nextGaussian() * 3.0).toFloat
      else if row == 1 then if col % 3000 == 0 then 9.5f else -5f - (col % 17)
      else if col == width - 1 then 12.0f else if col == 0 then Float.NaN else Float.NegativeInfinity
    }
    // Put a tie right on the final element (index 262144) in row 0.
    logits(12345) = 25.0f
    logits(width - 1) = 25.0f
    Using.resources(CpuBackend(), CudaBackend()) { (cpu, gpu) =>
      val (cb, gb) = (cpu.alloc(logits.length), gpu.alloc(logits.length))
      cpu.write(cb, logits, logits.length)
      gpu.write(gb, logits, logits.length)
      for k <- Seq(1, 20, 64) do
        val want = cpu.top(cb, n, width, k)
        val got  = gpu.top(gb, n, width, k)
        for row <- 0 until 2 do
          assertEquals(got(row).indices.toList, want(row).indices.toList, clues(row, k))
          assertEquals(got(row).values.toList, want(row).values.toList, clues(row, k))
        // Row 2 has one finite winner at the last index (262144), one NaN, and -Inf elsewhere.
        assertEquals(got(2).indices.head, width - 1, clues(k))
        assertEquals(got(2).values.head, 12.0f, clues(k))
        if k > 1 then assertEquals(got(2).indices(1), 1, clues(k))
    }
  }

  test("single-read norms and norm_quantize_half match CPU across narrow, non-128-multiple, and wide dims") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CpuBackend(), CudaBackend()) { (cpu, gpu) =>
      // Narrow (32), non-128-multiple (96, 2880 like gpt-oss), register-cached (4096), and >6144 fallback (6400).
      for (n, dim) <- Seq((3, 32), (4, 96), (64, 2880), (64, 4096), (64, 6400)) do
        val input = randomVector(n * dim, dim + n)
        val gain  = f32Tensor("gain", 1, dim, randomVector(dim, dim + 1).map(_ + 1.2f))
        val bias  = f32Tensor("bias", 1, dim, randomVector(dim, dim + 2))
        val q8    = q8Weight(32, dim, dim + 3)
        val f32   = f32Tensor("f32w", 32, dim, randomVector(32 * dim, dim + 4))
        def runNorms(b: Backend): (Array[Float], Array[Float], Array[Float], Array[Float]) =
          val (x, y, o1, o2, p1, p2) = (b.alloc(input.length), b.alloc(input.length), b.alloc(input.length), b.alloc(input.length), b.alloc(n * 32), b.alloc(n * 32))
          b.write(x, input, input.length)
          b.write(y, input, input.length)
          b.rmsNorm(x, b.weight(gain), n, dim, 1e-6f, o1)
          b.layerNorm(x, b.weight(gain), b.weight(bias), n, dim, 1e-5f, o2)
          b.residual(y, o1, n, dim, Some(b.weight(gain)), 1e-6f, 0.75f)
          // Mixed Q8_0 + F32 triggers norm_quantize_half at prompt sizes (n = 64 -> F32 uses cuBLAS Float16, Q8_0 uses tiles)
          b.normalizedMatmul(x, b.weight(gain), n, dim, 1e-6f, o1)(b.weight(q8) -> p1, b.weight(f32) -> p2)
          val (r1, r2, r3, r4) = (new Array[Float](input.length), new Array[Float](input.length), new Array[Float](n * 32), new Array[Float](n * 32))
          b.read(o2, 0, r1); b.read(y, 0, r2); b.read(p1, 0, r3); b.read(p2, 0, r4)
          (r1, r2, r3, r4)
        val (wLn, wRes, wQ8, wF32) = runNorms(cpu)
        val (gLn, gRes, gQ8, gF32) = runNorms(gpu)
        assert(relativeError(gLn, wLn) < 1e-4, clues("layerNorm", n, dim))
        assert(relativeError(gRes, wRes) < 1e-4, clues("residual", n, dim))
        assert(relativeError(gQ8, wQ8) < 0.02, clues("norm_q_half q8", n, dim))
        assert(relativeError(gF32, wF32) < 0.02, clues("norm_q_half f32", n, dim))
    }
  }

  test("hadamard and spectrogram match CPU across block sizes, in-place, signs, and loudness kinds") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CpuBackend(), CudaBackend()) { (cpu, gpu) =>
      val (n, width) = (4, 1024)
      val input      = randomVector(n * width, 91)
      val signs      = f32Tensor("signs", 1, width, Array.tabulate(width)(i => if i % 3 == 0 then -1f else 1f))
      for block <- Seq(2, 4, 32, 64, 128, 256, 512, 1024); withSigns <- Seq(false, true); inPlace <- Seq(false, true) do
        def runH(b: Backend): Array[Float] =
          val x   = b.alloc(input.length)
          val out = if inPlace then x else b.alloc(input.length)
          b.write(x, input, input.length)
          b.hadamard(x, n, width, block, Option.when(withSigns)(b.weight(signs)), out)
          val res = new Array[Float](input.length)
          b.read(out, 0, res)
          res
        val (want, got) = (runH(cpu), runH(gpu))
        assert(relativeError(got, want) < 1e-5, clues(block, withSigns, inPlace))

      val (frames, hop, size, bands) = (16, 160, 400, 80)
      val bins    = size / 2 + 1
      val samples = randomVector((frames - 1) * hop + size, 92)
      val window  = f32Tensor("win", 1, size, Array.tabulate(size)(i => (0.5 - 0.5 * Math.cos(2.0 * Math.PI * i / size)).toFloat))
      val filters = f32Tensor("flt", bands, bins, randomVector(bands * bins, 93).map(Math.abs))
      for loudness <- Seq(Loudness.LogPower(1e-10), Loudness.LogMagnitude(1e-6), Loudness.LogPowerAnd(1e-5)) do
        def runS(b: Backend): Array[Float] =
          val (s, o) = (b.alloc(samples.length), b.alloc(frames * bands))
          b.write(s, samples, samples.length)
          b.spectrogram(s, frames, hop, size, b.weight(window), b.weight(filters), bands, loudness, o)
          val res = new Array[Float](frames * bands)
          b.read(o, 0, res)
          res
        val (want, got) = (runS(cpu), runS(gpu))
        assert(relativeError(got, want) < 1e-5, clues(loudness))
    }
  }

  test("normalizedMatmul does not drop non-integer projections alongside Float16 projections") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val (n, dim, rows) = (64, 256, 32)
    val q8             = q8Weight(rows, dim, 101)
    val f32            = f32Tensor("f32w", rows, dim, randomVector(rows * dim, 102))
    val gain           = f32Tensor("gain", 1, dim, randomVector(dim, 103).map(_ + 1.2f))
    val input          = randomVector(n * dim, 104)
    Using.resources(CpuBackend(), CudaBackend(productsBy = Some("float16"))) { (cpu, gpuHalf) =>
      val (cx, cnorm, co1, co2) = (cpu.alloc(input.length), cpu.alloc(input.length), cpu.alloc(n * rows), cpu.alloc(n * rows))
      cpu.write(cx, input, input.length)
      cpu.normalizedMatmul(cx, cpu.weight(gain), n, dim, 1e-6f, cnorm)(cpu.weight(q8) -> co1, cpu.weight(f32) -> co2)
      val (w1, w2) = (new Array[Float](n * rows), new Array[Float](n * rows))
      cpu.read(co1, 0, w1); cpu.read(co2, 0, w2)

      val (gx, gnorm, go1, go2) = (gpuHalf.alloc(input.length), gpuHalf.alloc(input.length), gpuHalf.alloc(n * rows), gpuHalf.alloc(n * rows))
      gpuHalf.write(gx, input, input.length)
      gpuHalf.write(go2, Array.fill(n * rows)(-999f), n * rows)
      // q8 routes to Float16; rowOnly f32 routes to RowWise (non-integer), so rest is non-empty with integer(rest) == None.
      val rowOnlyF32 = gpuHalf.weight(f32).copy(rowOnly = true)
      gpuHalf.normalizedMatmul(gx, gpuHalf.weight(gain), n, dim, 1e-6f, gnorm)(gpuHalf.weight(q8) -> go1, rowOnlyF32 -> go2)
      val (g1, g2) = (new Array[Float](n * rows), new Array[Float](n * rows))
      gpuHalf.read(go1, 0, g1); gpuHalf.read(go2, 0, g2)
      assert(relativeError(g1, w1) < 0.02, clues(w1.take(4).toSeq, g1.take(4).toSeq))
      assert(relativeError(g2, w2) < 1e-4, clues(w2.take(4).toSeq, g2.take(4).toSeq))
    }
  }
