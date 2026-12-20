package scallama.cuda

import java.lang.foreign.Arena
import scala.util.Using
import scallama.{ExpertFixture, Fixtures}
import scallama.backend.{Backend, CpuBackend}
import scallama.gguf.{Dequant, GgmlType}

class Bf16ProjectionSuite extends munit.FunSuite:
  test("biased QKV and output with residual match the processor and the separate device operations") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resources(Arena.ofShared(), CpuBackend(), CudaBackend()) { (arena, cpu, gpu) =>
      // An incomplete output CTA, an incomplete input vector group, and the scalar-load fallback.
      for (cols, qr, kr) <- Seq((2880, 35, 9), (71, 17, 5)); n <- Seq(1, 2) do
        def matrix(rows: Int, width: Int, seed: Int) = ExpertFixture.quantized("matrix", IArray(rows, width), GgmlType.BF16, seed, arena)
        def vector(width: Int, seed: Int) = Fixtures.f32Tensor("vector", 1, width, Fixtures.randomVector(width, seed))
        val weights = Seq(matrix(qr, cols, 5), matrix(kr, cols, 6), matrix(kr, cols, 7))
        val biases = Seq(vector(qr, 8), vector(kr, 9), vector(kr, 10))
        val gain = vector(cols, 11)
        val wo = matrix(cols, qr, 12)
        val ob = vector(cols, 13)
        val input = Fixtures.randomVector(n * cols, 14)
        def run(b: Backend, joined: Boolean) =
          def read(buf: b.Buf, size: Int) =
            val result = new Array[Float](size)
            b.read(buf, 0, result)
            result
          val x = b.alloc(input.length)
          b.write(x, input, input.length)
          val normalized = b.alloc(input.length)
          val norm = b.weight(gain)
          val parts = weights.map(w => b.weight(w) -> b.alloc(n * w.rows))
          val offsets = biases.map(w => Some(b.weight(w)))
          val Seq(q, k, v) = parts.runtimeChecked
          if joined then b.normalizedBiasedQkv(x, norm, n, cols, 1e-5f, normalized)(q, k, v, qr, kr, offsets)
          else
            b.rmsNorm(x, norm, n, cols, 1e-5f, normalized)
            b.matmul(normalized, n)(parts*)
            b.qkvBias(q._2, k._2, v._2, n, qr, kr, offsets)
          val (w, bias, via) = (b.weight(wo), b.weight(ob), b.alloc(n * cols))
          if joined then b.biasedMatmulAdding(q._2, n)(w, bias, cols, x, via)
          else
            b.matmul(q._2, n)(w -> via)
            b.addBias(via, bias, n, cols)
            b.residual(x, via, n, cols, None, 1e-5f)
          parts.zip(weights).map((p, t) => read(p._2, n * t.rows)) :+ read(x, n * cols)
        val ref = run(cpu, false)
        val separate = run(gpu, false)
        val fused = run(gpu, true)
        for i <- ref.indices do
          assert(Fixtures.relativeError(fused(i), ref(i)) < 2e-5, clues(cols, n, i))
          assert(java.util.Arrays.equals(fused(i), separate(i)), clues(cols, n, i))
    }
  }

  // G05a-005: the row kernel puts one input row on grid Y, whose limit is 65,535.
  test("a BF16 product takes more input rows than one launch dimension holds") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resources(Arena.ofShared(), CudaBackend(exact = true)) { (arena, gpu) =>
      val (rows, cols, n) = (2, 8, 65536)
      val t = ExpertFixture.quantized("matrix", IArray(rows, cols), GgmlType.BF16, 31, arena)
      val ref = Dequant.all(t)
      val input = Fixtures.randomVector(n * cols, 32)
      val x = gpu.alloc(input.length)
      gpu.write(x, input, input.length)
      val out = gpu.alloc(n * rows)
      gpu.matmul(x, n)(gpu.weight(t) -> out)
      val got = new Array[Float](n * rows)
      gpu.read(out, 0, got)
      val expected = Array.tabulate(n * rows)(i => scallama.sumOf(cols)(j => ref(i % rows * cols + j).toDouble * input(i / rows * cols + j)).toFloat)
      assert(Fixtures.relativeError(got, expected) < 2e-6, clues(got.takeRight(4).toSeq, expected.takeRight(4).toSeq))
    }
  }

  test("matmul_bf16_rows matches matmul_bf16 bit-for-bit across batch sizes, odd widths, and unaligned offsets") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resources(Driver(), Arena.ofConfined()) { (driver, host) =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, Kept.byDefault, memory)
      try
        for (rows, cols) <- Seq((19, 64), (17, 71), (25, 768)) do
          val weight = ExpertFixture.quantized("bf16", IArray(rows, cols), GgmlType.BF16, rows * 13 + cols, host)
          val raw = weight.data.toArray(java.lang.foreign.ValueLayout.JAVA_BYTE)
          val maxN = Kernels.MaxRowsPerPass
          val xHost = Fixtures.randomVector(maxN * cols, 401L + cols)
          val xDev = memory.alloc(xHost.length * 4L)
          driver.upload(xDev, xHost, xHost.length)
          val outRef = memory.alloc(maxN.toLong * rows * 4L)
          val outNew = memory.alloc(maxN.toLong * rows * 4L)
          for offset <- Seq(0, 8, 17) do
            val padded = new Array[Byte](offset + raw.length)
            System.arraycopy(raw, 0, padded, offset, raw.length)
            val seg = host.allocate(padded.length.toLong)
            seg.copyFrom(java.lang.foreign.MemorySegment.ofArray(padded))
            val wDev = memory.alloc(padded.length.toLong)
            driver.upload(wDev, seg)
            val wPtr = wDev + offset.toLong
            for n <- 2 to maxN do
              kernels.floatMatmul(GgmlType.BF16, wPtr, xDev, outRef, rows, cols, n)
              kernels.bf16RowsMatmul(wPtr, xDev, outNew, rows, cols, n)
              val ref = new Array[Float](n * rows)
              val got = new Array[Float](n * rows)
              driver.download(outRef, ref)
              driver.download(outNew, got)
              assert(java.util.Arrays.equals(got, ref), clues(rows, cols, offset, n))
      finally
        kernels.unload()
        memory.release()
    }
  }

  test("CudaBackend matmul on large BF16 matrices matches the processor for multi-row decode, where the rows kernel is the choice") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resources(Arena.ofShared(), CudaBackend(gemmMinBatch = 9, foresight = false)) { (arena, gpu) =>
      // Large enough to exceed RowsPerBlock * multiprocessors on any GPU so bf16Stacked triggers.
      val (rows, cols) = (2048, 256)
      // The two kernels agree bit for bit (above), so the result cannot tell which ran: the choice is asked.
      val choice = RowProducts(gpu.setup.driver, gpu.setup.products.kernels, None, None, throttled = false)
      for n <- Seq(2, 4, 8) do assert(choice.bf16Stacked(n, rows, cols), clues(n))
      val t = ExpertFixture.quantized("bf16_large", IArray(rows, cols), GgmlType.BF16, 73, arena)
      val ref = Dequant.all(t)
      val w = gpu.weight(t)
      for n <- Seq(2, 4, 8) do
        val input = Fixtures.randomVector(n * cols, 700L + n)
        val x = gpu.alloc(input.length)
        gpu.write(x, input, input.length)
        val out = gpu.alloc(n * rows)
        gpu.matmul(x, n)(w -> out)
        val got = new Array[Float](n * rows)
        gpu.read(out, 0, got)
        val expected = Array.tabulate(n * rows)(i => scallama.sumOf(cols)(j => ref(i % rows * cols + j).toDouble * input(i / rows * cols + j)).toFloat)
        assert(Fixtures.relativeError(got, expected) < 1e-5, clues(n))
    }
  }

  test("biased QKV requires the normalized input and all three output widths to match") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resources(Arena.ofShared(), CudaBackend()) { (arena, b) =>
      def matrix(rows: Int) =
        b.weight(ExpertFixture.quantized("matrix", IArray(rows, 64), GgmlType.BF16, 7, arena)) -> b.alloc(rows * 2)
      def vector(width: Int) = b.weight(Fixtures.f32Tensor("vector", 1, width, Array.fill(width)(1f)))
      val q = matrix(32)
      val k = matrix(16)
      val v = matrix(16)
      val biases = Seq(32, 16, 16).map(width => Some(vector(width)))
      def filled() =
        val buf = b.alloc(128)
        b.write(buf, Array.fill(128)(1f), 128)
        buf
      val x = filled()
      // Leave room even for a kernel that reads more columns than the normalizer writes.
      val scratch = filled()
      for n <- Seq(1, 2); (dim, query, kv) <- Seq((32, 32, 16), (64, 31, 16), (64, 32, 15)) do
        val before = Array.fill(64)(-1f)
        b.write(q._2, before, before.length)
        intercept[IllegalArgumentException] {
          b.normalizedBiasedQkv(x, vector(dim), n, dim, 1e-5f, scratch)(q, k, v, query, kv, biases)
        }
        val after = new Array[Float](64)
        b.read(q._2, 0, after)
        assert(after.sameElements(before), clues(n, dim, query, kv))
    }
  }

  test("all projections added to a residual require its width before changing either operand") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resources(Arena.ofShared(), CudaBackend()) { (arena, b) =>
      val w = b.weight(ExpertFixture.quantized("matrix", IArray(16, 64), GgmlType.BF16, 19, arena))
      val bias = b.weight(Fixtures.f32Tensor("bias", 1, 16, Array.fill(16)(1f)))
      val data = Array.fill(128)(1f)
      def filled() =
        val buf = b.alloc(data.length)
        b.write(buf, data, data.length)
        buf
      val x = filled()
      val up = filled()
      val via = filled()
      val into = filled()
      for n <- Seq(1, 2) do
        intercept[IllegalArgumentException](b.matmulAdding(x, n)(w, 15, into, via))
        intercept[IllegalArgumentException](b.biasedMatmulAdding(x, n)(w, bias, 15, into, via))
        intercept[IllegalArgumentException](b.gatedMatmulAdding(x, up, n, 64, scallama.backend.Activation.Silu)(w, 15, into, via))
      for buf <- Seq(x, up, via, into) do
        val after = new Array[Float](data.length)
        b.read(buf, 0, after)
        assert(after.sameElements(data))
    }
  }

  test("a malformed final bias is rejected before any projection or bias is written") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resources(Arena.ofShared(), CudaBackend()) { (arena, b) =>
      val w = b.weight(ExpertFixture.quantized("matrix", IArray(16, 16), GgmlType.BF16, 15, arena))
      def vector(cols: Int) = b.weight(Fixtures.f32Tensor("bias", 1, cols, Array.fill(cols)(1f)))
      val norm = vector(16)
      val bad = Seq(Some(norm), None, Some(vector(17)))
      val data = Array.fill(32)(3f)
      def buffer() =
        val buf = b.alloc(data.length)
        b.write(buf, data, data.length)
        buf
      val q = buffer()
      val k = buffer()
      val v = buffer()
      val x = buffer()
      val scratch = buffer()
      for n <- Seq(1, 2) do
        intercept[IllegalArgumentException](b.qkvBias(q, k, v, n, 16, 16, bad))
        intercept[IllegalArgumentException](b.normalizedBiasedQkv(x, norm, n, 16, 1e-5f, scratch)(w -> q, w -> k, w -> v, 16, 16, bad))
      for buf <- Seq(q, k, v, x, scratch) do
        val after = new Array[Float](data.length)
        b.read(buf, 0, after)
        assert(after.sameElements(data))
    }
  }
