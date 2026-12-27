package scallama.cuda

import scallama.{ExpertFixture, Fixtures}
import scallama.backend.{Backend, CpuBackend, StreamMixer, StreamSize}
import scallama.gguf.GgmlType
import scallama.model.Architecture
import scala.concurrent.duration.Duration
import scala.util.{Random, Using}

/** A mixer of a few rows in the three kernels of `streams.cu` (`CudaStreams.fused`) against the
  * same mixer apart, its norm, products, small, up product and join one after another, on random
  * weights. Compare each batched result to its single-row counterpart too.
  */
class FusedMixerSuite extends munit.FunSuite:
  override val munitTimeout = Duration(3, "min")

  private def compare(count: Int, dim: Int, downType: GgmlType, shares: Boolean, wide: Boolean = false): Unit =
    assume(Fixtures.hasCuda, "needs CUDA")
    def check(gpu: CudaBackend): Unit =
      if wide then assert(gpu.setup.kernels.wideInputs)
      val size = StreamSize(count, dim)
      val width = size.width
      val random = Random(count * 1000 + dim)
      val state = Array.fill(width)(random.nextGaussian().toFloat)
      val gain = Array.fill(width)(1f + 0.1f * random.nextGaussian().toFloat)
      val gainWeight = gpu.weight(scallama.gguf.TensorInfo("gain", IArray(width), GgmlType.F32,
        java.lang.foreign.Arena.ofAuto().allocate(width * 4L, 4).copyFrom(java.lang.foreign.MemorySegment.ofArray(gain))))
      val mixer = StreamMixer(gainWeight,
        gpu.weight(ExpertFixture.quantized("down", IArray(256, width), downType, 1)),
        gpu.weight(ExpertFixture.quantized("up", IArray(width, 256), GgmlType.Q4_K, 2)),
        Option.when(shares)(gpu.weight(ExpertFixture.quantized("shares", IArray(count, width), downType, 3))))
      assert(CudaStreams.fuses(size, mixer), clues(mixer))
      val streams = gpu.streamOps.get
      def run(rows: Array[Float], apart: Boolean = false): (Array[Float], Array[Float]) =
        val n = rows.length / width
        val (x, mixed, into) = (gpu.alloc(rows.length), gpu.alloc(n * dim), gpu.alloc(n * count))
        gpu.write(x, rows, rows.length)
        if apart then streams.apart(x, n, size, 1e-6f, mixer, mixed, into) else streams.mix(x, n, size, 1e-6f, mixer, mixed, into)
        val (joined, shared) = (new Array[Float](n * dim), new Array[Float](n * count))
        gpu.read(mixed, 0, joined)
        if shares then gpu.read(into, 0, shared)
        (joined, shared)
      val ((joined, shared), (apartJoined, apartShared)) = (run(state), run(state, apart = true))
      val largest = apartJoined.map(math.abs).max
      val worst = joined.indices.map(i => math.abs(joined(i) - apartJoined(i))).max
      assert(largest > 0.01f, clues(largest))
      assert(worst <= 1e-4f * largest, clues(worst, largest))
      shared.indices.foreach(i => assertEqualsFloat(shared(i), apartShared(i), 1e-5f, clues(i)))
      // The second row takes the double-precision fallback (overflow in the sum of squares).
      val inputs = Seq.tabulate(8) { row =>
        val scale = if row == 1 then 1e20f else 1f
        Array.fill(width)(scale * random.nextGaussian().toFloat)
      }
      // Rows beyond what goes through the scratch at a time find their own streams and shares.
      val long = Array.fill((CudaStreams.PieceRows + 3) * width)(random.nextGaussian().toFloat)
      val (whole, cut) = (run(long, apart = true), CudaStreams.PieceRows * width)
      for (part, first) <- Seq(run(long.take(cut), apart = true) -> 0, run(long.drop(cut), apart = true) -> CudaStreams.PieceRows) do
        assert(part._1.sameElements(whole._1.slice(first * dim, first * dim + part._1.length)), clues(first))
        assert(part._2.sameElements(whole._2.slice(first * count, first * count + part._2.length)), clues(first))
      val alone = inputs.map(row => run(row))
      for n <- Seq(2, 3, 4, 8) do
        val (values, weights) = run(inputs.take(n).flatten.toArray)
        assert(values.sameElements(alone.take(n).flatMap(_._1)), clues(n, "values"))
        assert(weights.sameElements(alone.take(n).flatMap(_._2)), clues(n, "shares"))
    if wide then WideRows.withDevice(Architecture.Qwen4)(check)
    else Using.resource(CudaBackend())(check)

  test("fused Qwen4 mixers use the same wide inputs as separate products") {
    for tpe <- Seq(GgmlType.Q4_K, GgmlType.Q6_K) do compare(4, 2048, tpe, shares = true, wide = true)
  }

  test("Qwen4's mixer of attention, Q4_K with shares, joins as apart") { compare(4, 2048, GgmlType.Q4_K, shares = true) }
  test("Qwen4's mixer of the feed-forward block, Q6_K with shares, joins as apart") { compare(4, 2048, GgmlType.Q6_K, shares = true) }
  test("a mixer of two narrow streams without shares joins as apart") { compare(2, 256, GgmlType.Q4_K, shares = false) }
  test("a mixer of three streams, with shares, joins as apart") { compare(3, 512, GgmlType.Q6_K, shares = true) }

  test("a mixer wider than the register cache uses the same gains for every row") {
    compare(2, 6400, GgmlType.Q4_K, shares = true)
  }

  test("a mixer the fused kernels do not take goes apart") {
    import CudaBackend.DevWeight
    val (size, ptr) = (StreamSize(4, 2048), DevPtr.Null)
    def mixer(low: Int, up: GgmlType = GgmlType.Q4_K, staged: Boolean = false) =
      StreamMixer(DevWeight(ptr, GgmlType.F32, 1, size.width), DevWeight(ptr, GgmlType.Q4_K, low, size.width, staged = staged),
        DevWeight(ptr, up, size.width, low), None)
    assert(CudaStreams.fuses(size, mixer(256)))
    assert(!CudaStreams.fuses(size, mixer(512)))
    assert(!CudaStreams.fuses(size, mixer(256, up = GgmlType.Q8_0)))
    assert(!CudaStreams.fuses(size, mixer(256, staged = true)))
    assert(!CudaStreams.fuses(StreamSize(8, 1024), mixer(256)))
  }

  test("the shared expert contributes exactly what gate, add and stream update did separately") {
    assume(Fixtures.hasCuda, "needs CUDA")
    def check(b: Backend): Unit =
      for count <- Seq(2, 3, 4); (n, dim) <- Seq(1 -> 2048, 3 -> 17, 65 -> 256) do
        val size = StreamSize(count, dim)
        val elements = n * size.width
        def initialized(data: Array[Float]) =
          val buf = b.alloc(data.length)
          b.write(buf, data, data.length)
          buf
        def run(fused: Boolean) =
          val state = initialized(Fixtures.randomVector(elements, 47))
          val routed = initialized(Fixtures.randomVector(n * dim, 49))
          val shares = initialized(Fixtures.randomVector(n * count, 50))
          val expert = initialized(Fixtures.randomVector(n * dim, 52))
          val gate = initialized(Fixtures.randomVector(n, 53))
          if fused then b.addSharedToStreams(state, n, size, routed, shares, expert, gate)
          else
            b.gateBy(expert, gate, n, dim)
            b.add(routed, expert, n * dim)
            b.addToStreams(state, n, size, routed, shares)
          val result = new Array[Float](elements)
          b.read(state, 0, result)
          result
        val expected = run(false)
        val joined = run(true)
        assert(joined.sameElements(expected), clues(count, n, dim, Fixtures.relativeError(joined, expected)))
    Using.resource(CpuBackend())(check)
    Using.resource(CudaBackend())(check)
  }

  test("stream_norm and mix_norm keep large finite rows nonzero and tiny inputs finite") {
    assume(Fixtures.hasCuda, "needs CUDA")
    import scallama.backend.CpuBackend
    Using.resources(CpuBackend(), CudaBackend(exact = true), CudaBackend()) { (cpu, gpuExact, gpu) =>
      val size = StreamSize(2, 256)
      val width = size.width
      val gainArr = Array.tabulate(width)(i => 0.5f + (i % 7) * 0.25f)
      val gainT = Fixtures.f32Tensor("gain", 1, width, gainArr)
      val downT = ExpertFixture.quantized("down", IArray(256, width), GgmlType.Q4_K, 11)
      val upT   = ExpertFixture.quantized("up", IArray(width, 256), GgmlType.Q4_K, 12)
      val shT   = ExpertFixture.quantized("shares", IArray(size.count, width), GgmlType.Q4_K, 13)

      // 1. Large finite state (|x| = 1e20) must not overflow sum-of-squares to 0 in stream_norm or mix_norm.
      val bigState = Array.tabulate(width)(i => if i % 2 == 0 then 1e20f else -2e20f)
      def runCpu(st: Array[Float]): (Array[Float], Array[Float]) =
        val mixer = StreamMixer(cpu.weight(gainT), cpu.weight(downT), cpu.weight(upT), Some(cpu.weight(shT)))
        val (x, mixed, into) = (cpu.alloc(width), cpu.alloc(size.dim), cpu.alloc(size.count))
        cpu.write(x, st, width)
        cpu.mixStreams(x, 1, size, 1e-6f, mixer, mixed, into)
        val (j, s) = (new Array[Float](size.dim), new Array[Float](size.count))
        cpu.read(mixed, 0, j); cpu.read(into, 0, s)
        (j, s)
      def runGpu(b: CudaBackend, st: Array[Float], gain: scallama.gguf.TensorInfo, fused: Boolean): (Array[Float], Array[Float]) =
        val mixer = StreamMixer(b.weight(gain), b.weight(downT), b.weight(upT), Some(b.weight(shT)))
        val streams = b.streamOps.get
        val (x, mixed, into) = (b.alloc(width), b.alloc(size.dim), b.alloc(size.count))
        b.write(x, st, width)
        if fused then streams.fused(x, 1, size, 1e-6f, mixer, mixed, into) else streams.apart(x, 1, size, 1e-6f, mixer, mixed, into)
        val (j, s) = (new Array[Float](size.dim), new Array[Float](size.count))
        b.read(mixed, 0, j); b.read(into, 0, s)
        (j, s)
      val (wantJ, wantS)   = runCpu(bigState)
      val (exactJ, exactS) = runGpu(gpuExact, bigState, gainT, fused = false)
      val (apartJ, apartS) = runGpu(gpu, bigState, gainT, fused = false)
      val (fusedJ, fusedS) = runGpu(gpu, bigState, gainT, fused = true)
      assert(wantJ.exists(math.abs(_) > 0.1f))
      assert(Fixtures.relativeError(exactJ, wantJ) < 1e-4, clues(exactJ.take(4).toSeq, wantJ.take(4).toSeq))
      assert(Fixtures.relativeError(exactS, wantS) < 1e-4, clues(exactS.toSeq, wantS.toSeq))
      assert(Fixtures.relativeError(fusedJ, apartJ) < 1e-4, clues(fusedJ.take(4).toSeq, apartJ.take(4).toSeq))
      assert(Fixtures.relativeError(fusedS, apartS) < 1e-4, clues(fusedS.toSeq, apartS.toSeq))

      // 2. Tiny finite values after norm (0 < amax < 127 / Float.MaxValue) must not overflow 127 / amax in mix_norm.
      val tinyGain = Fixtures.f32Tensor("tiny", 1, width, Array.tabulate(width)(i => if i % 4 == 0 then 0f else 1e-37f))
      val unitState = Array.tabulate(width)(i => if i % 2 == 0 then 1f else -1f)
      val (_, tinyApartS) = runGpu(gpu, unitState, tinyGain, fused = false)
      val (tinyFusedJ, tinyFusedS) = runGpu(gpu, unitState, tinyGain, fused = true)
      assert(tinyFusedJ.forall(_.isFinite) && tinyFusedS.forall(_.isFinite), clues(tinyFusedJ.take(4).toSeq, tinyFusedS.toSeq))
      tinyFusedS.indices.foreach(i => assertEqualsFloat(tinyFusedS(i), tinyApartS(i), 1e-5f, clues(i)))
    }
  }

  test("ngram_gate propagates NaN and avoids FP32 dot overflow, and empty stream ops do not fail") {
    assume(Fixtures.hasCuda, "needs CUDA")
    import scallama.backend.{Backend, CpuBackend, MemorySize, NgramWeights, Span}
    Using.resources(CpuBackend(), CudaBackend()) { (cpu, gpu) =>
      val size = StreamSize(2, 64)
      val width = size.width
      val identKey   = Fixtures.f32Tensor("k", width, size.dim, Array.tabulate(width * size.dim)(i => if (i / size.dim) % size.dim == i % size.dim then 1f else 0f))
      val identVal   = Fixtures.f32Tensor("v", size.dim, size.dim, Array.tabulate(size.dim * size.dim)(i => if i / size.dim == i % size.dim then 1f else 0f))
      val unitGain   = Fixtures.f32Tensor("g", 1, width, Array.fill(width)(1f))
      val bigGain    = Fixtures.f32Tensor("bg", 1, width, Array.fill(width)(1e20f))
      val nanGain    = Fixtures.f32Tensor("ng", 1, width, Array.tabulate(width)(i => if i == 0 then Float.NaN else 1f))
      val zeroTaps   = Fixtures.f32Tensor("t", width, 2, Array.fill(width * 2)(0f))

      def runNgram(b: Backend, kGain: scallama.gguf.TensorInfo, qGain: scallama.gguf.TensorInfo, stateIn: Array[Float]): Array[Float] =
        val w = NgramWeights(b.weight(identKey), b.weight(identVal), b.weight(kGain), b.weight(qGain), b.weight(unitGain), b.weight(zeroTaps))
        val (st, rows) = (b.alloc(width), b.alloc(size.dim))
        b.write(st, stateIn, width)
        b.write(rows, Array.fill(size.dim)(1f), size.dim)
        val mem = b.memory(0, MemorySize(0, 0, history = width))
        b.ngramInput(st, rows, 1, Seq(b.Continued(mem, Span(0, 1, 0))), size, 1e-6f, w, kernel = 2, dilation = 1)
        val out = new Array[Float](width)
        b.read(st, 0, out)
        out

      // 1. NaN in key must propagate through ngram_gate to NaN (not be turned into finite ~0.5 by fmaxf).
      val baseState = Array.tabulate(width)(i => if i % 2 == 0 then 1f else -1f)
      val nanCpu = runNgram(cpu, nanGain, unitGain, baseState)
      val nanGpu = runNgram(gpu, nanGain, unitGain, baseState)
      assert(nanCpu.take(size.dim).forall(_.isNaN), clues(nanCpu.take(4).toSeq))
      assert(nanGpu.take(size.dim).forall(_.isNaN), clues(nanGpu.take(4).toSeq))

      // 2. Large opposing key*query (sum cancels to ~0 in FP64, but overflows +Inf + -Inf = NaN in FP32).
      val cancelState = Array.tabulate(width)(i => if i % size.dim < size.dim / 2 then 1f else -1f)
      val bigCpu = runNgram(cpu, bigGain, bigGain, cancelState)
      val bigGpu = runNgram(gpu, bigGain, bigGain, cancelState)
      assert(bigCpu.forall(_.isFinite) && bigGpu.forall(_.isFinite), clues(bigCpu.take(4).toSeq, bigGpu.take(4).toSeq))
      assert(Fixtures.relativeError(bigGpu, bigCpu) < 1e-4, clues(bigCpu.take(4).toSeq, bigGpu.take(4).toSeq))

      // 3. Empty (n = 0) stream operations do not fail on CUDA.
      val (st, x, sh) = (gpu.alloc(width), gpu.alloc(size.dim), gpu.alloc(size.count))
      val mixer = StreamMixer(gpu.weight(unitGain), gpu.weight(Fixtures.f32Tensor("d0", 4, width, new Array[Float](4 * width))),
        gpu.weight(Fixtures.f32Tensor("u0", width, 4, new Array[Float](width * 4))), None)
      gpu.spread(x, 0, size, st)
      gpu.mixStreams(st, 0, size, 1e-6f, mixer, x, sh)
      gpu.addToStreams(st, 0, size, x, sh)
      val nw = NgramWeights(gpu.weight(identKey), gpu.weight(identVal), gpu.weight(unitGain), gpu.weight(unitGain), gpu.weight(unitGain), gpu.weight(zeroTaps))
      gpu.ngramInput(st, x, 0, Seq.empty, size, 1e-6f, nw, kernel = 2, dilation = 1)
    }
  }

  for rows <- Seq(29, CudaStreams.PieceRows + 29) do test(s"row-parallel ngram_conv and register-cached stream_norm match CPU across multi-row batches and pieces, $rows rows") {
    assume(Fixtures.hasCuda, "needs CUDA")
    import scallama.backend.{Backend, CpuBackend, MemorySize, NgramWeights, Span}
    Using.resources(CpuBackend(), CudaBackend(exact = true)) { (cpu, gpu) =>
      val size = StreamSize(4, 128)
      val width = size.width
      val (kernel, dilation) = (4, 3)
      val kept = (kernel - 1) * dilation
      val rng = Random(404)
      val stateIn = Array.fill(rows * width)(rng.nextGaussian().toFloat)
      val rowsIn  = Array.fill(rows * size.dim)(rng.nextGaussian().toFloat)
      val keyT    = Fixtures.f32Tensor("k", width, size.dim, Array.fill(width * size.dim)(rng.nextGaussian().toFloat * 0.1f))
      val valT    = Fixtures.f32Tensor("v", size.dim, size.dim, Array.fill(size.dim * size.dim)(rng.nextGaussian().toFloat * 0.1f))
      val kgT     = Fixtures.f32Tensor("kg", 1, width, Array.fill(width)(1f + 0.1f * rng.nextGaussian().toFloat))
      val qgT     = Fixtures.f32Tensor("qg", 1, width, Array.fill(width)(1f + 0.1f * rng.nextGaussian().toFloat))
      val cgT     = Fixtures.f32Tensor("cg", 1, width, Array.fill(width)(1f + 0.1f * rng.nextGaussian().toFloat))
      val tapsT   = Fixtures.f32Tensor("t", width, kernel, Array.fill(width * kernel)(rng.nextGaussian().toFloat * 0.25f))

      def weights(b: Backend) = NgramWeights(b.weight(keyT), b.weight(valT), b.weight(kgT), b.weight(qgT), b.weight(cgT), b.weight(tapsT))
      def run(b: Backend, passes: Seq[Seq[(Int, Int, Int)]]): Array[Float] =
        val w = weights(b)
        val (st, x) = (b.alloc(stateIn.length), b.alloc(rowsIn.length))
        b.write(st, stateIn, stateIn.length)
        b.write(x, rowsIn, rowsIn.length)
        val mems = passes.flatten.map(_(0)).distinct.map(_ -> b.memory(0, MemorySize(0, 0, history = kept * width))).toMap
        for pass <- passes do
          val runs = pass.map((seq, r0, n) => b.Continued(mems(seq), Span(r0, n, 0)))
          b.ngramInput(st, x, rows, runs, size, 1e-6f, w, kernel, dilation)
        val out = new Array[Float](stateIn.length)
        b.read(st, 0, out)
        out

      val whole = Seq(Seq((0, 0, rows)))
      val want  = run(cpu, whole)
      val got   = run(gpu, whole)
      assert(Fixtures.relativeError(got, want) < 1e-4, clues(got.take(4).toSeq, want.take(4).toSeq))
      // Single-row decode path (fused history update) vs multi-row prompt path (ngram_history):
      val multi = Seq(Seq((0, 0, 12), (1, 12, 1), (2, 13, rows - 13)))
      assert(Fixtures.relativeError(run(gpu, multi), run(cpu, multi)) < 1e-4)
      val oneEach = Seq(Seq((0, 0, 1), (1, 1, 1), (2, 2, 1)))
      assert(Fixtures.relativeError(run(gpu, oneEach), run(cpu, oneEach)) < 1e-4)

      // Keep decoding until even the oldest tap has seen the history shift.
      def decode(b: Backend) =
        val w = weights(b)
        val memories = Seq.fill(3)(b.memory(0, MemorySize(0, 0, history = kept * width)))
        val (st, x) = (b.alloc(3 * width), b.alloc(3 * size.dim))
        (0 to kept + 1).map { step =>
          b.write(st, Fixtures.randomVector(3 * width, 700 + step), 3 * width)
          b.write(x, Fixtures.randomVector(3 * size.dim, 800 + step), 3 * size.dim)
          val runs = memories.zipWithIndex.map((mem, i) => b.Continued(mem, Span(i, 1, step)))
          b.ngramInput(st, x, 3, runs, size, 1e-6f, w, kernel, dilation)
          val result = new Array[Float](3 * width)
          b.read(st, 0, result)
          result.grouped(width).toVector
        }
      val expected = decode(cpu)
      val actual = decode(gpu)
      for step <- expected.indices; i <- expected(step).indices do
        val error = Fixtures.relativeError(actual(step)(i), expected(step)(i))
        assert(error < 1e-4, clues(step, i, error))
    }
  }

  private def pairs(backend: Backend): Unit =
    val random = Random(472)
    def values(n: Int) = Array.fill(n)(random.nextGaussian().toFloat)
    def data(xs: Array[Float]): backend.Buf =
      val buffer = backend.alloc(xs.length)
      backend.write(buffer, xs, xs.length)
      buffer
    def gain(n: Int): backend.Weight =
      val bytes = java.lang.foreign.Arena.ofAuto().allocate(n * 4L, 4).copyFrom(java.lang.foreign.MemorySegment.ofArray(values(n)))
      backend.weight(scallama.gguf.TensorInfo("gain", IArray(n), GgmlType.F32, bytes))

    for (n, dim) <- Seq((1, 31), (2, 2048), (130, 128)) do
      val size = StreamSize(4, dim)
      val width = size.width
      val states = values((n + 1) * width)
      val embeds = values(n * dim)
      states(width + 1) = 1e26f
      embeds(dim - 1) = -1e25f
      val (e, h) = (data(embeds), data(states))
      val (ge, gh) = (gain(dim), gain(width))
      val out = backend.alloc(2 * n * width)
      backend.pairStreams(e, h, ge, gh, 1, n, size, 1e-6f, out)
      val result = new Array[Float](2 * n * width)
      backend.read(out, 0, result)
      backend.rmsNorm(e, ge, n, dim, 1e-6f, e)
      backend.rmsNorm(h, gh, n, width, 1e-6f, h, first = 1)
      backend.read(e, 0, embeds)
      backend.read(h, 0, states)
      val expected = Array.tabulate(result.length) { i =>
        val row = i / (2 * width)
        if i / dim % 2 == 0 then embeds(row * dim + i % dim)
        else states((row + 1) * width + i % (2 * width) / (2 * dim) * dim + i % dim)
      }
      val worst = result.indices.map(i => math.abs(result(i) - expected(i))).max
      assert(worst <= 2e-5f, clues(n, dim, worst))

  test("prediction pairs each CPU stream with the next embedding") { Using.resource(CpuBackend())(pairs) }
  test("prediction pairs each CUDA stream with the next embedding") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend())(pairs)
  }
