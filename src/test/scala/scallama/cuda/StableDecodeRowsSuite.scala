package scallama.cuda

import java.lang.Float.{floatToFloat16, floatToRawIntBits}
import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import java.nio.{ByteBuffer, ByteOrder}
import scallama.{CardSuite, ExpertFixture, Fixtures}
import scallama.backend.StablePass
import scallama.cuda.CudaBackend.DevWeight
import scallama.cuda.Products.Quantized
import scallama.cuda.RowSharing.Way
import scallama.gguf.{GgmlType, TensorInfo}
import scallama.model.Architecture
import scala.concurrent.duration.Duration
import scala.util.{Random, Using}

class StableDecodeRowsSuite extends CardSuite:
  override val cardLimit = Duration(3, "min")
  private val cols = 768

  test("a kept row plan rejects stacks beyond eight input rows") {
    val candidates = RowSharing.Candidates(Seq(1, 2), Seq.empty, stacks = Seq(2, 4))
    val narrow = "1 s2x1 1 1 1 1 1 1"
    assert(candidates.read(s"$narrow eights eights").isDefined)
    val malformed = Seq(s"$narrow s2x1 eights", s"$narrow eights s2x1")
    assertEquals(malformed.filter(plan => candidates.read(plan).isDefined), Seq.empty[String])
  }

  private def weights(host: Arena, format: GgmlType, rows: Int, cols: Int = cols): TensorInfo =
    val rng = Random(41L + rows)
    val bytes = new Array[Byte](rows * cols / format.blockElems * format.blockBytes)
    rng.nextBytes(bytes)
    val packed = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
    for at <- 0 until bytes.length by format.blockBytes do
      val scale = if format == GgmlType.Q6_K then at + 208 else at
      val _ = packed.putShort(scale, floatToFloat16((1 + rng.nextInt(29)) / 991f))
      if format == GgmlType.Q4_K || format == GgmlType.Q5_K then
        val _ = packed.putShort(at + 2, floatToFloat16((1 + rng.nextInt(31)) / 997f))
    val segment = host.allocate(bytes.length, 64)
    segment.copyFrom(MemorySegment.ofArray(bytes))
    TensorInfo(format.toString, IArray(rows, cols), format, segment, None)

  test("two and three inputs in a joined grid overwrite and add like isolated singleton launches") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(Driver(), Arena.ofConfined()) { (driver, host) =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory, stableBatching = true)
      try
        def upload(bytes: MemorySegment): DevPtr =
          val native = host.allocate(bytes.byteSize())
          native.copyFrom(bytes)
          val ptr = memory.alloc(bytes.byteSize())
          driver.upload(ptr, native)
          ptr

        val routing = RowProducts(driver, kernels, None, None, throttled = false)
        val tiled = RowProducts(driver, kernels, None, Some(2), throttled = false)
        val rng = Random(827)
        val values = Array.fill(3 * cols)((rng.nextInt(255) - 127).toByte)
        val scales = Array.fill(values.length / 32)((1 + rng.nextInt(47)) / 997f)
        val sums = scales.indices.map(i => scales(i) * values.slice(32 * i, 32 * (i + 1)).iterator.map(_.toInt).sum).toArray
        val input = Quantized(upload(MemorySegment.ofArray(values)), upload(MemorySegment.ofArray(scales)), upload(MemorySegment.ofArray(sums)))
        val guard = -123456.5f

        for format <- kernels.integer.keys do
          val matrices = Seq(3, 11, 17).map { rows =>
            val w = format match
              case GgmlType.MXFP4 | GgmlType.Q4_0 | GgmlType.Q2_K | GgmlType.Q3_K | GgmlType.IQ1_M =>
                ExpertFixture.quantized("expert", IArray(rows, cols), format, rows, host)
              case _ => weights(host, format, rows)
            DevWeight(upload(w.data), format, rows, cols)
          }
          if kernels.few.contains(format) then
            // Only the tile entry takes a row count. Check the direct launch
            // and the split after the third matrix against isolated tiles.
            for count <- 2 to 4 do
              val live = (matrices :+ matrices.head).take(count)
              def tiles(together: Boolean): Seq[Vector[Int]] =
                val products = live.map(w => w -> upload(MemorySegment.ofArray(Array.fill(3 * w.rows)(Float.NaN))))
                if together then tiled.launches(3, input, products, independent = false)
                else products.foreach(p => tiled.launch(3, input, Seq(p), adding = false))
                products.map { (w, out) =>
                  val result = new Array[Float](3 * w.rows)
                  driver.download(out, result)
                  assert(result.forall(_.isFinite))
                  result.iterator.map(floatToRawIntBits).toVector
                }
              assertEquals(tiles(true), tiles(false), clues(format, count))
          val layouts = Seq(Way.Rows(2)) ++ kernels.integer(format).singletonGroups.map(_ => Way.Groups(2))
          for n <- Seq(2, 3); count <- Seq(2, 3); adding <- Seq(false, true); layout <- layouts do
            val live = matrices.take(count)
            val initial = live.map { w =>
              Array(guard) ++ Array.tabulate(n * w.rows)(i => if adding then (i * 11 - 7) / 17f else Float.NaN) ++ Array(guard)
            }
            def run(together: Boolean): Seq[Vector[Int]] =
              val outputs = initial.map(a => upload(MemorySegment.ofArray(a)))
              if together then
                routing.launch(n, input, live.zip(outputs.map(_.floats(1))), adding, Some(layout), independent = true)
              else
                // Separate projections and one input per launch keep both grid coordinates at their own origins.
                for lane <- 0 until n; (w, out) <- live.zip(outputs) do
                  val x = Quantized(input.values + lane.toLong * cols, input.scales.floats(lane * (cols / 32)), input.sums.floats(lane * (cols / 32)))
                  routing.launch(1, x, Seq(w -> out.floats(1 + lane * w.rows)), adding, Some(layout))
              outputs.zip(initial).map { (out, start) =>
                val result = new Array[Float](start.length)
                driver.download(out, result)
                assertEquals(result.head, guard)
                assertEquals(result.last, guard)
                assert(result.forall(_.isFinite))
                assert(result.slice(1, result.length - 1).distinct.length > 1)
                result.iterator.map(floatToRawIntBits).toVector
              }
            assertEquals(run(true), run(false), clues(format, n, count, adding, layout))
      finally
        kernels.unload()
        memory.release()
    }
  }

  test("a stack of weight rows makes what each row makes by itself, for every number of input rows") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(Driver(), Arena.ofConfined()) { (driver, host) =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory, stacksEverywhere = true)
      try
        def upload(bytes: MemorySegment): DevPtr =
          val native = host.allocate(bytes.byteSize())
          native.copyFrom(bytes)
          val ptr = memory.alloc(bytes.byteSize())
          driver.upload(ptr, native)
          ptr
        val routing = RowProducts(driver, kernels, None, None, throttled = false)
        val rng = Random(331)
        val most = Kernels.MaxRowsPerPass
        val values = Array.fill(most * cols)((rng.nextInt(255) - 127).toByte)
        val scales = Array.fill(values.length / 32)((1 + rng.nextInt(47)) / 997f)
        val sums = scales.indices.map(i => scales(i) * values.slice(32 * i, 32 * (i + 1)).iterator.map(_.toInt).sum).toArray
        val input = Quantized(upload(MemorySegment.ofArray(values)), upload(MemorySegment.ofArray(scales)), upload(MemorySegment.ofArray(sums)))
        for format <- Seq(GgmlType.Q4_K, GgmlType.Q6_K, GgmlType.MXFP4, GgmlType.Q4_0) do
          // Rows that a stack of four does not divide, and one matrix of more rows than a block holds.
          val matrices = Seq(3, 11, 70).map { rows =>
            val weight = ExpertFixture.quantized("matrix", IArray(rows, cols), format, rows, host)
            DevWeight(upload(weight.data), format, rows, cols)
          }
          assertEquals(kernels.integer(format).stacked.keySet, Kernels.StackedRows.toSet, clues(format))
          val stacks = for k <- Kernels.StackedRows; w <- 1 to RowSharing.MostForStacked yield (w, k)
          for n <- 2 to most; adding <- Seq(false, true) do
            val initial = matrices.map(w => Array.tabulate(n * w.rows)(i => if adding then (i * 11 - 7) / 17f else Float.NaN))
            def run(way: Way): Seq[Vector[Int]] =
              val outputs = initial.map(a => upload(MemorySegment.ofArray(a)))
              routing.launch(n, input, matrices.zip(outputs), adding, Some(way))
              outputs.zip(initial).map { (out, start) =>
                val result = new Array[Float](start.length)
                driver.download(out, result)
                assert(result.forall(_.isFinite))
                result.iterator.map(floatToRawIntBits).toVector
              }
            // As many warps on a stack as on a row by itself: more warps on a row sum it in another order.
            for (warps, rows) <- stacks do assertEquals(run(Way.Stacked(warps, rows)), run(Way.Rows(warps)), clues(format, n, adding, warps, rows))
      finally
        kernels.unload()
        memory.release()
    }
  }

  test("stable decode uses singleton arithmetic above the ordinary batch threshold and restores tuning after an exception") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CudaBackend(gemmMinBatch = 2, rowTiles = Some(1), foresight = false, stableBatching = true), Arena.ofConfined()) { (gpu, host) =>
      val n = 9
      val matrices = Seq(3, 11, 17).map(r => gpu.weight(weights(host, GgmlType.Q4_K, r)))
      val values = Array.tabulate(n, cols)((i, j) => (((i + 5) * (j + 11)) % 373 - 186) / 79f)
      val x = gpu.alloc(n * cols)
      val out = matrices.map(w => gpu.alloc(n * w.rows))
      def run(lanes: Seq[Int]): Seq[Vector[Int]] =
        gpu.write(x, lanes.iterator.flatMap(values(_)).toArray, lanes.length * cols)
        gpu.matmul(x, lanes.length)(matrices.zip(out)*)
        matrices.zip(out).map { (w, y) =>
          val result = new Array[Float](lanes.length * w.rows)
          gpu.read(y, 0, result)
          assert(result.forall(_.isFinite))
          result.iterator.map(floatToRawIntBits).toVector
        }
      val lanes = (0 until n).reverse
      val normal = run(lanes)
      val solo = lanes.map(i => gpu.stableDecode(run(Seq(i))))
      intercept[IllegalStateException] {
        gpu.stableDecode {
          gpu.stableDecode(())
          for width <- Seq(2, 3, n) do
            val expected = matrices.indices.map(j => solo.take(width).flatMap(_(j)).toVector)
            assertEquals(run(lanes.take(width)), expected, clues(width))
          throw IllegalStateException("leave the pass")
        }
      }
      assertEquals(run(lanes), normal)
    }
  }

  test("the rows of a check, two to eight of them, have the bits of single rows in every stored format") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(foresight = false))(checked)
  }

  test("the rows of a check have the bits of single rows with 16-bit inputs too") {
    assume(Fixtures.hasCuda, "needs CUDA")
    WideRows.withDevice(Architecture.Qwen4, stores = Seq(GgmlType.Q5_K)) { gpu =>
      assert(gpu.setup.kernels.wideInputs && gpu.setup.kernels.extendedWide)
      checked(gpu)
    }
  }

  private def checked(gpu: CudaBackend): Unit =
    Using.resource(Arena.ofConfined()) { host =>
      // So wide a row is shared by more warps for one input than for several, which sums it in another order.
      val (rows, cols) = (130, 4096)
      // Float weights are read once for several rows from four rows on, and no check has more than eight.
      val most = KernelRows.MaxRowsPerPass
      val values = Array.tabulate(most, cols)((i, j) => (((i + 5) * (j + 11)) % 373 - 186) / 79f)
      def floats(format: GgmlType): TensorInfo =
        val rng = Random(43)
        val data = host.allocate(rows.toLong * cols * format.blockBytes, 64)
        scallama.loop(rows * cols) { i =>
          val value = rng.nextGaussian().toFloat / 7
          format match
            case GgmlType.F32 => data.setAtIndex(ValueLayout.JAVA_FLOAT, i, value)
            case GgmlType.F16 => data.setAtIndex(ValueLayout.JAVA_SHORT, i, floatToFloat16(value))
            case _ => data.setAtIndex(ValueLayout.JAVA_SHORT, i, (floatToRawIntBits(value) >>> 16).toShort)
        }
        TensorInfo(format.toString, IArray(rows, cols), format, data)
      val stored = Seq(GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K).map(weights(host, _, rows, cols)) ++
        Seq(GgmlType.MXFP4, GgmlType.Q4_0, GgmlType.Q8_0, GgmlType.Q2_0, GgmlType.Q2_K, GgmlType.Q3_K).map(ExpertFixture.quantized("matrix", IArray(rows, cols), _, rows, host)) ++
        Seq(GgmlType.F32, GgmlType.F16, GgmlType.BF16).map(floats)
      val x = gpu.alloc(most * cols)
      val out = gpu.alloc(most * rows)
      for t <- stored do
        val w = gpu.weight(t)
        def run(lanes: Seq[Int]): Vector[Int] =
          gpu.write(x, lanes.iterator.flatMap(values(_)).toArray, lanes.length * cols)
          gpu.matmul(x, lanes.length)(w -> out)
          val result = new Array[Float](lanes.length * rows)
          gpu.read(out, 0, result)
          assert(result.forall(_.isFinite), clues(t.tpe))
          result.iterator.map(floatToRawIntBits).toVector
        val alone = (0 until most).map(i => run(Seq(i)))
        for n <- Seq(2, 3, most) do assertEquals(gpu.stablePass(StablePass.Check)(run(0 until n)), alone.take(n).flatten.toVector, clues(t.tpe, n))
    }

  test("quantize_i8 and norm_quantize handle small normal/subnormal scales without reciprocal overflow and propagate NaN") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(Driver(), Arena.ofConfined()) { (driver, host) =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        val width = 96 // 3 groups of 32: small normal, subnormal, and NaN
        val input = new Array[Float](width)
        // Group 0: finite normal floats where 127f / amax overflows FP32 (amax < 3.73e-37)
        input(0) = 1e-37f
        input(1) = -5e-38f
        input(2) = 2.5e-38f
        // Group 1: finite subnormal floats
        input(32) = 1e-40f
        input(33) = -5e-41f
        // Group 2: a single NaN beside finite 1.0f
        for i <- 64 until 96 do input(i) = 1.0f
        input(70) = Float.NaN

        val x = memory.alloc(width * 4L)
        val xq = memory.alloc(width.toLong)
        val xd = memory.alloc(3 * 4L)
        val xs = memory.alloc(3 * 4L)
        driver.upload(x, input, width)

        def checkQuantized(label: String): Unit =
          val codesSeg = host.allocate(width.toLong)
          driver.download(xq, codesSeg)
          val codes = codesSeg.toArray(java.lang.foreign.ValueLayout.JAVA_BYTE)
          val scales = new Array[Float](3)
          val sums = new Array[Float](3)
          driver.download(xd, scales)
          driver.download(xs, sums)
          // Group 0: 1e-37f -> 127, -5e-38f -> -64, 2.5e-38f -> 32, rest 0
          assertEquals(codes(0).toInt, 127, clues(label, "g0[0]"))
          assertEquals(codes(1).toInt, -64, clues(label, "g0[1]"))
          assertEquals(codes(2).toInt, 32, clues(label, "g0[2]"))
          for i <- 3 until 32 do assertEquals(codes(i).toInt, 0, clues(label, s"g0[$i]"))
          assertEquals(scales(0), 1e-37f / 127f, clues(label, "xd[0]"))
          assertEquals(sums(0), (1e-37f / 127f) * (127 - 64 + 32), clues(label, "xs[0]"))
          // Group 1: 1e-40f -> 127, -5e-41f -> -64, rest 0
          assertEquals(codes(32).toInt, 127, clues(label, "g1[0]"))
          assertEquals(codes(33).toInt, -64, clues(label, "g1[1]"))
          for i <- 34 until 64 do assertEquals(codes(i).toInt, 0, clues(label, s"g1[$i]"))
          assertEquals(scales(1), 1e-40f / 127f, clues(label, "xd[1]"))
          assertEquals(sums(1), (1e-40f / 127f) * (127 - 64), clues(label, "xs[1]"))
          // Group 2: NaN must propagate into scales and sums, not vanish into 0
          assert(scales(2).isNaN, clues(label, "xd[2]", scales(2)))
          assert(sums(2).isNaN, clues(label, "xs[2]", sums(2)))

        kernels.quantize.launch(1, 1, Kernels.RowsPerBlock * Kernels.Warp)(x, xq, xd, xs, width)
        checkQuantized("quantize_i8")

        // Also test quantize_group via gated_quantize with identity activation (which = 3)
        val ones = memory.alloc(width * 4L)
        driver.upload(ones, Array.fill(width)(1.0f), width)
        kernels.gatedQuantize.launch(1, 1, 256)(x, ones, xq, xd, xs, width, 3)
        checkQuantized("gated_quantize")
      finally
        kernels.unload()
        memory.release()
    }
  }

  test("q2_0_i8 matches CPU dequantized reference across batch sizes, warp sharing, and odd byte offsets") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(Driver(), Arena.ofConfined()) { (driver, host) =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        val rows = 23
        val width = cols
        val info = weights(host, GgmlType.Q2_0, rows)
        val dense = scallama.gguf.Dequant.all(info)
        val rng = Random(913)
        val most = Kernels.MaxRowsPerPass
        // Lossless int8-representable inputs (max |q| = 127 in every 32-element group) so quantize_i8 is exact.
        val xFloat = new Array[Float](most * width)
        for t <- 0 until most; g <- 0 until width / 32 do
          val scale = (1 + rng.nextInt(19)) / 64f
          val base = t * width + g * 32
          xFloat(base) = scale * (if rng.nextBoolean() then 127 else -127)
          for j <- 1 until 32 do xFloat(base + j) = scale * (rng.nextInt(255) - 127)
        val expected = Array.tabulate(most, rows) { (t, r) =>
          var acc = 0.0
          var j = 0
          while j < width do
            acc += dense(r * width + j).toDouble * xFloat(t * width + j).toDouble
            j += 1
          acc.toFloat
        }
        val xDev = memory.alloc(xFloat.length * 4L)
        driver.upload(xDev, xFloat, xFloat.length)
        val xq = memory.alloc(xFloat.length.toLong)
        val xd = memory.alloc((xFloat.length / 32) * 4L)
        val xs = memory.alloc((xFloat.length / 32) * 4L)
        val groups = xFloat.length / 32
        kernels.quantize.launch((groups + Kernels.RowsPerBlock - 1) / Kernels.RowsPerBlock, 1, Kernels.RowsPerBlock * Kernels.Warp)(xDev, xq, xd, xs, xFloat.length)
        val input = Quantized(xq, xd, xs)
        val routing = RowProducts(driver, kernels, None, None, throttled = false)
        val outDev = memory.alloc(most.toLong * rows * 4L)
        val raw = info.data.toArray(java.lang.foreign.ValueLayout.JAVA_BYTE)
        for offset <- Seq(0, 1, 2) do
          val padded = new Array[Byte](offset + raw.length)
          System.arraycopy(raw, 0, padded, offset, raw.length)
          val seg = host.allocate(padded.length.toLong)
          seg.copyFrom(MemorySegment.ofArray(padded))
          val wDev = memory.alloc(padded.length.toLong)
          driver.upload(wDev, seg)
          val weight = DevWeight(wDev + offset.toLong, GgmlType.Q2_0, rows, width)
          for n <- Seq(1, 2, 4, 8); warps <- Seq(1, 2) do
            val outHost = new Array[Float](n * rows)
            routing.launch(n, input, Seq(weight -> outDev), adding = false, Some(Way.Rows(warps)))
            driver.download(outDev, outHost)
            for t <- 0 until n do
              val actual = outHost.slice(t * rows, (t + 1) * rows)
              val rel = Fixtures.relativeError(expected(t), actual)
              assert(rel < 1e-5, clues(offset, n, warps, t, rel))
      finally
        kernels.unload()
        memory.release()
    }
  }

  test("q5_k_i8 matches CPU dequantized reference across batch sizes, warp sharing, adding, and backend matmul") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(Driver(), Arena.ofConfined()) { (driver, host) =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        val rows = 27
        val width = cols
        val info = weights(host, GgmlType.Q5_K, rows)
        val dense = scallama.gguf.Dequant.all(info)
        val rng = Random(977)
        val most = Kernels.MaxRowsPerPass
        val xFloat = new Array[Float](most * width)
        for t <- 0 until most; g <- 0 until width / 32 do
          val scale = (1 + rng.nextInt(19)) / 64f
          val base = t * width + g * 32
          xFloat(base) = scale * (if rng.nextBoolean() then 127 else -127)
          for j <- 1 until 32 do xFloat(base + j) = scale * (rng.nextInt(255) - 127)
        val expected = Array.tabulate(most, rows) { (t, r) =>
          var acc = 0.0
          var j = 0
          while j < width do
            acc += dense(r * width + j).toDouble * xFloat(t * width + j).toDouble
            j += 1
          acc.toFloat
        }
        val xDev = memory.alloc(xFloat.length * 4L)
        driver.upload(xDev, xFloat, xFloat.length)
        val xq = memory.alloc(xFloat.length.toLong)
        val xd = memory.alloc((xFloat.length / 32) * 4L)
        val xs = memory.alloc((xFloat.length / 32) * 4L)
        val groups = xFloat.length / 32
        kernels.quantize.launch((groups + Kernels.RowsPerBlock - 1) / Kernels.RowsPerBlock, 1, Kernels.RowsPerBlock * Kernels.Warp)(xDev, xq, xd, xs, xFloat.length)
        val input = Quantized(xq, xd, xs)
        val routing = RowProducts(driver, kernels, None, None, throttled = false)
        val wDev = memory.alloc(info.data.byteSize())
        driver.upload(wDev, info.data)
        val weight = DevWeight(wDev, GgmlType.Q5_K, rows, width)
        val outDev = memory.alloc(most.toLong * rows * 4L)
        for n <- Seq(1, 2, 3, 4, 8); warps <- Seq(1, 2, 4); adding <- Seq(false, true) do
          val seed = Array.tabulate(n * rows)(i => if adding then (i * 7 - 13) / 19f else Float.NaN)
          driver.upload(outDev, seed, seed.length)
          routing.launch(n, input, Seq(weight -> outDev), adding = adding, Some(Way.Rows(warps)))
          val outHost = new Array[Float](n * rows)
          driver.download(outDev, outHost)
          for t <- 0 until n do
            val actual = outHost.slice(t * rows, (t + 1) * rows)
            val want = Array.tabulate(rows)(r => if adding then seed(t * rows + r) + expected(t)(r) else expected(t)(r))
            val rel = Fixtures.relativeError(want, actual)
            assert(rel < 1e-5, clues(n, warps, adding, t, rel))
      finally
        kernels.unload()
        memory.release()
    }
    Using.resources(CudaBackend(exact = false, foresight = false), Arena.ofConfined()) { (gpu, host) =>
      val rows = 19
      val info = weights(host, GgmlType.Q5_K, rows)
      val dense = scallama.gguf.Dequant.all(info)
      val w = gpu.weight(info)
      val rng = Random(983)
      for n <- Seq(1, 4, 8) do
        val xFloat = new Array[Float](n * cols)
        for t <- 0 until n; g <- 0 until cols / 32 do
          val scale = (1 + rng.nextInt(19)) / 64f
          val base = t * cols + g * 32
          xFloat(base) = scale * (if rng.nextBoolean() then 127 else -127)
          for j <- 1 until 32 do xFloat(base + j) = scale * (rng.nextInt(255) - 127)
        val x = gpu.alloc(xFloat.length)
        val out = gpu.alloc(n * rows)
        gpu.write(x, xFloat, xFloat.length)
        gpu.matmul(x, n)(w -> out)
        val got = new Array[Float](n * rows)
        gpu.read(out, 0, got)
        for t <- 0 until n do
          val want = Array.tabulate(rows) { r =>
            var acc = 0.0
            var j = 0
            while j < cols do
              acc += dense(r * cols + j).toDouble * xFloat(t * cols + j).toDouble
              j += 1
            acc.toFloat
          }
          val rel = Fixtures.relativeError(want, got.slice(t * rows, (t + 1) * rows))
          assert(rel < 1e-5, clues(n, t, rel))
    }
  }
