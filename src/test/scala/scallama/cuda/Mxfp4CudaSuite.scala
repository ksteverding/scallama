package scallama.cuda

import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import scala.concurrent.duration.*
import scala.util.Using
import scallama.{CardSuite, ExpertFixture, Fixtures}
import scallama.gguf.{Dequant, GgmlType, GgufFile, TensorInfo}
import scallama.model.ModelStore

/** Direct entry points, including alternatives the device's ordinary trials may lose. A
  * binary input scale makes the FP32 and integer paths refer to the same decoded dot.
  */
class Mxfp4CudaSuite extends CardSuite:
  override val cardLimit = 10.minutes
  private val mx = GgmlType.MXFP4
  private val batch = 137
  for exact <- Seq(true, false) do
    test(s"every product of the four-bit and codebook formats agrees with the host decoder, exact=$exact") {
      assume(Fixtures.hasCuda, "requires CUDA")
      Using.resources(Driver(), Arena.ofConfined()) { (driver, host) =>
        val memory = DeviceMemory(driver)
        val k = Kernels(driver, exact, FileStore.byDefault, memory, stacksEverywhere = true)
        def floats(values: Array[Float]): DevPtr =
          val ptr = memory.alloc(values.length * 4L)
          driver.upload(ptr, values, values.length)
          ptr
        def words(values: Array[Long]): DevPtr =
          val ptr = memory.alloc(values.length * 8L)
          driver.upload(ptr, values)
          ptr
        def halves(tpe: GgmlType, w: DevPtr, count: Int): Array[Short] =
          val bytes = count * 2L
          val half = memory.alloc(bytes)
          val decoder = k.dequant(tpe)
          k.convert(decoder.kernel, w, half, count, decoder.perThread)
          val copy = host.allocate(bytes, 2)
          driver.download(half, copy)
          copy.toArray(ValueLayout.JAVA_SHORT)
        def check(tensor: TensorInfo): Unit =
          val (rows, cols) = (tensor.rows, tensor.cols)
          val tpe = tensor.tpe
          val groups = cols / 32
          val weights = Dequant.all(tensor)
          val base = memory.alloc(tensor.data.byteSize() + 32)
          // A matrix within an expert slot need not be word aligned; a Q4_0 or IQ4_NL block starts
          // with a half and is at an even address, NVFP4 is read in words and IQ4_XS in pairs of them.
          val offset = tpe match
            case GgmlType.MXFP4  => 11L
            case GgmlType.NVFP4  => 12L
            case GgmlType.IQ4_XS => 8L
            case _               => 10L
          val w = base + offset
          val stored = host.allocate(tensor.data.byteSize() + WeightUpload.head(tpe), 4)
          WeightUpload.copy(tensor, stored, 0L)
          driver.upload(w, stored)
          val codes = Array.tabulate(batch * cols)(i => ((i * 19 + i / cols * 7) % 63 - 31).toByte)
          val scales = Array.tabulate(groups * batch)(i => Math.scalb(1f, i % 4 - 4))
          val x = codes.indices.map(i => codes(i) * scales(i / 32)).toArray
          val xq = memory.alloc(codes.length)
          val packed = host.allocate(codes.length)
          packed.copyFrom(MemorySegment.ofArray(codes))
          driver.upload(xq, packed)
          val xd = floats(scales)
          val xs = floats(scales.indices.map(i => scales(i) * codes.slice(32 * i, 32 * i + 32).map(_.toInt).sum).toArray)
          val xf = floats(x)
          val expected = Array.tabulate(batch * rows) { i =>
            val a = i / rows * cols
            val b = i % rows * cols
            scallama.sumOf(cols)(c => weights(b + c).toDouble * x(a + c)).toFloat
          }
          val out = memory.alloc((rows * batch + 8) * 4L)
          def compare(label: String, n: Int)(launch: => Unit): Unit =
            val guard = -9137.25f
            val got = Array.fill(n * rows + 8)(guard)
            driver.upload(out, got, got.length)
            launch
            driver.download(out, got)
            val error = Fixtures.relativeError(got.take(n * rows), expected.take(n * rows))
            assert(error < 2e-5, clues(label, tpe, n, rows, cols, error))
            assert(got.drop(n * rows).forall(_ == guard), label)
          assert(halves(tpe, w, weights.length).sameElements(weights.map(java.lang.Float.floatToFloat16)), clues("F16 decode", tpe))
          for n <- (1 to 8) :+ batch do
            compare("FP32 row", n)(k.floatMatmul(tpe, w, xf, out, rows, cols, n, independent = true))
            if exact then
              val single = new Array[Float](rows * n)
              driver.download(out, single)
              compare("FP32 pair", n)(k.floatMatmul(tpe, w, xf, out, rows, cols, n))
              val paired = new Array[Float](single.length)
              driver.download(out, paired)
              assert(java.util.Arrays.equals(single, paired), clues("exact reduction order", n, rows, cols))
          if !exact then
            val f = k.integer(tpe)
            def joined(kernel: k.Kernel, n: Int, grid: Int, threads: Int, shared: Int, counted: Boolean): Unit =
              type Arg = DevPtr | Int | Long | Float
              val args = Seq[Arg](w, w, w, out, out, out, rows, 0, 0, grid, 0, xq, xd, xs, cols)
              kernel.launch(grid, 1, threads)((args ++ Option.when(counted)(n) ++ Seq[Arg](0, shared))*)
            val blocks = Kernels.blocks(rows, 8)
            val bases = words(Array.fill(8)(base.address))
            for n <- 1 to 8 do
              for stack <- (if n == 1 || !Set(mx, GgmlType.Q4_0)(tpe) then Seq(1) else Seq(1, 2, 4)); shared <- Seq(1, 2) do
                val rowKernel = f.forRows(n, stack)
                val held = RowSharing.rowsOfBlock(shared)
                compare(s"row stack=$stack shared=$shared", n)(joined(rowKernel, n, Kernels.blocks(rows, held * stack), held * shared * 32, shared, false))
              val group = new Array[Long](GroupedSlots.Group.Words)
              GroupedSlots.Group.write(group, 0, base.address, 0, n)
              val multi = words(group)
              compare("routed", n)(f.experts.get.routed.launch(blocks, n, 256)(bases, offset, offset, xq, xd, xs, out, out, rows, cols, 1, blocks))
              compare("grouped", n)(f.experts.get.grouped.launch(blocks, 1, 256)(multi, offset, offset, xq, xd, xs, out, out, rows, cols, blocks))
            for few <- k.few.get(tpe); (tiles, i) <- Kernels.TileInputTiles.zipWithIndex; n <- Seq(1, tiles * 8 - 1, tiles * 8) do
              compare(s"few $tiles", n)(joined(few.byTiles(i), n, Kernels.blocks(rows, 8 * 16), 256, 1, true))
            for tiles <- k.tiled.get(tpe); (width, i) <- Kernels.TileInputs.zipWithIndex do
              compare(s"gemm $width", batch)(tiles.byInputs(i).launch(Kernels.blocks(rows, 128), Kernels.blocks(batch, width), 256)(w, xq, xd, xs, out, rows, cols, batch))
            for layout <- k.laid.get(tpe); (width, kernel) <- Kernels.LaidInputs.zip(layout.byInputs).toSeq :+ (128 -> layout.short) do
              val size = Kernels.blocks(batch, width).toLong * Kernels.blocks(cols, 128) * Kernels.tileWords(width)
              val tiles = memory.alloc(size * 4)
              k.toTiles.get.launch(Kernels.blocks(cols, 128), Kernels.blocks(batch, width), 256)(xq, xd, xs, tiles, cols, batch, width)
              compare(s"laid $width", batch)(kernel.launch(Kernels.blocks(rows, 128), Kernels.blocks(batch, width), 256)(w, tiles, out, rows, cols, batch))
            for async <- k.asyncTiles.get(tpe); tile <- async.all do
              compare(s"async ${tile.bm}x${tile.bn}", batch)(
                tile.kernel.launch(Kernels.blocks(rows, tile.bm), Kernels.blocks(batch, tile.bn), tile.threads)(w, xq, xd, out, rows, cols, batch))
        try
          // Gate/up and its transposed down geometry, odd groups and a partial output CTA.
          for (rows, cols) <- Seq(160 -> 96, 96 -> 160, 133 -> 96) do
            check(ExpertFixture.quantized("expert", IArray(rows, cols), mx, rows + cols, host))
          // Q4_0 through the same kernels (mxfp4.cuh, NIB): the same geometries, and a row of
          // 28 groups, which is no multiple of the 256 columns the other formats' tiles need.
          for (rows, cols) <- Seq(160 -> 96, 96 -> 160, 133 -> 96, 40 -> 896) do
            for tpe <- Seq(GgmlType.Q4_0, GgmlType.IQ4_NL) do check(ExpertFixture.quantized("dense", IArray(rows, cols), tpe, rows + cols, host))
          // Blocks of 64 weights with four scales and a factor in front, and of 256 with eight.
          for (rows, cols) <- Seq(160 -> 64, 133 -> 192, 40 -> 896) do check(ExpertFixture.quantized("nv", IArray(rows, cols), GgmlType.NVFP4, rows + cols, host))
          for (rows, cols) <- Seq(160 -> 256, 133 -> 768, 40 -> 1280) do check(ExpertFixture.quantized("xs", IArray(rows, cols), GgmlType.IQ4_XS, rows + cols, host))
          // IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S, whose blocks hold 256 weights.
          for (rows, cols) <- Seq(160 -> 256, 133 -> 768, 40 -> 1280) do
            for tpe <- Seq(GgmlType.IQ1_M, GgmlType.IQ2_XXS, GgmlType.IQ2_XS, GgmlType.IQ2_S, GgmlType.IQ3_XXS, GgmlType.IQ3_S) do
              check(ExpertFixture.quantized(s"iq-$tpe", IArray(rows, cols), tpe, rows + cols + tpe.id, host))
          if exact then
            val bytes = host.allocate(256L * 17)
            for e <- 0 until 256 do
              bytes.set(ValueLayout.JAVA_BYTE, 17L * e, e.toByte)
              for i <- 0 until 16 do bytes.set(ValueLayout.JAVA_BYTE, 17L * e + i + 1, (i | (15 - i) << 4).toByte)
            val ref = Dequant.all(TensorInfo("all scales", IArray(256, 32), mx, bytes))
            val w = memory.alloc(bytes.byteSize() + 1) + 1
            driver.upload(w, bytes)
            for (v, bits) <- ref.zip(halves(mx, w, ref.length)) do
              if v.isNaN then assert(java.lang.Float.float16ToFloat(bits).isNaN)
              // Keep an overflowing scale finite so it can multiply a zero activation.
              else assertEquals(bits, java.lang.Float.floatToFloat16(Math.clamp(v, -65504f, 65504f)))
          if exact then for (tpe, cols, offset) <- Seq(
            (GgmlType.Q4_0, 96, 17L),
            (GgmlType.Q2_0, 128, 17L),
            (GgmlType.Q8_0, 96, 17L),
            (GgmlType.Q5_K, 256, 17L),
            (GgmlType.Q5_K, 512, 0L),
          ) do
            val t = ExpertFixture.quantized(s"dequant-$tpe", IArray(13, cols), tpe, cols + offset.toInt, host)
            val ref = Dequant.all(t)
            val w = memory.alloc(offset + t.data.byteSize()) + offset
            driver.upload(w, t.data)
            assert(halves(tpe, w, ref.length).sameElements(ref.map(java.lang.Float.floatToFloat16)), clues("F16 decode", tpe, cols, offset))
          if exact then for cols <- Seq(33, 64) do
            val (rows, n) = (19, 3)
            val t = ExpertFixture.quantized("dense BF16", IArray(rows, cols), GgmlType.BF16, cols, host)
            val ref = Dequant.all(t)
            val w = memory.alloc(t.data.byteSize())
            driver.upload(w, t.data)
            val x = Fixtures.randomVector(n * cols, cols)
            val result = memory.alloc(n * rows * 4L)
            k.floatMatmul(t.tpe, w, floats(x), result, rows, cols, n)
            val y = new Array[Float](n * rows)
            driver.download(result, y)
            val expected = Array.tabulate(n * rows)(i => scallama.sumOf(cols)(j => ref(i % rows * cols + j).toDouble * x(i / rows * cols + j)).toFloat)
            assert(Fixtures.relativeError(y, expected) < 2e-6, clues("BF16 product", cols))
            assert(halves(t.tpe, w, ref.length).sameElements(ref.map(java.lang.Float.floatToFloat16)), "BF16 to F16")
          ModelStore.resolve("gpt-oss:20b").toOption.foreach { path =>
            Using.resource(GgufFile.open(path)) { file =>
              val t = file.tensor("blk.0.ffn_gate_exps.weight")
              check(t.copy(shape = IArray(17, t.cols), data = t.data.asSlice(0, mx.byteSize(17L * t.cols))))
            }
          }
        finally
          k.unload()
          memory.release()
      }
    }

  private def onCard(exact: Boolean)(body: (Driver, Arena, DeviceMemory, Kernels) => Unit): Unit =
    Using.resources(Driver(), Arena.ofConfined()) { (driver, host) =>
      val memory = DeviceMemory(driver)
      val k = Kernels(driver, exact, FileStore.byDefault, memory, stacksEverywhere = true)
      try body(driver, host, memory, k)
      finally
        k.unload()
        memory.release()
    }

  private def device(driver: Driver, memory: DeviceMemory, values: Array[Float]): DevPtr =
    val ptr = memory.alloc(values.length * 4L)
    driver.upload(ptr, values, values.length)
    ptr

  // G05a-001: exponent byte 252 makes the doubled-level scale 2^124; one code-1 weight times an
  // input of 127/128 is 127 * 2^117, finite, but 2^124 * 127 alone is not.
  test("a few-row MXFP4 tile keeps a finite product finite at a large E8M0 scale") {
    assume(Fixtures.hasCuda, "requires CUDA")
    onCard(exact = false) { (driver, host, memory, k) =>
      assume(k.few.contains(mx), "requires the few-row tensor-core tiles")
      val (rows, cols) = (16, 32)
      val bytes = host.allocate(17L * rows)
      for r <- 0 until rows do
        bytes.set(ValueLayout.JAVA_BYTE, 17L * r, 252.toByte)
        bytes.set(ValueLayout.JAVA_BYTE, 17L * r + 1, 1.toByte)
      val weights = Dequant.all(TensorInfo("large scale", IArray(rows, cols), mx, bytes))
      val w = memory.alloc(bytes.byteSize())
      driver.upload(w, bytes)
      val packed = host.allocate(cols.toLong)
      packed.set(ValueLayout.JAVA_BYTE, 0L, 127.toByte)
      val xq = memory.alloc(cols.toLong)
      driver.upload(xq, packed)
      val scale = Math.scalb(1f, -7)
      val xd = device(driver, memory, Array(scale))
      val xs = device(driver, memory, Array(scale * 127))
      val out = device(driver, memory, new Array[Float](rows))
      val grid = Kernels.blocks(rows, 8 * 16)
      type Arg = DevPtr | Int | Long | Float
      val args = Seq[Arg](w, w, w, out, out, out, rows, 0, 0, grid, 0, xq, xd, xs, cols, 1, 0, 1)
      k.few(mx).byTiles(0).launch(grid, 1, 256)(args*)
      val got = new Array[Float](rows)
      driver.download(out, got)
      val expected = Array.tabulate(rows)(r => (weights(r * cols).toDouble * 127 * scale).toFloat)
      assert(got.forall(_.isFinite), clues(got.toSeq, expected.toSeq))
      assert(Fixtures.relativeError(got, expected) < 2e-5, clues(got.toSeq, expected.toSeq))
    }
  }

  test("a tiled MXFP4 batch keeps a zero dot finite when the scales overflow FP32") {
    assume(Fixtures.hasCuda, "requires CUDA")
    onCard(exact = false) { (driver, host, memory, k) =>
      assume(k.laid.contains(mx), "requires the laid-out tensor-core tiles")
      val (rows, cols, n) = (16, 32, Kernels.LaidInputs(0))
      val bytes = host.allocate(17L * rows)
      for r <- 0 until rows do
        bytes.set(ValueLayout.JAVA_BYTE, 17L * r, 252.toByte)
        bytes.set(ValueLayout.JAVA_BYTE, 17L * r + 1, 1.toByte)
      val w = memory.alloc(bytes.byteSize())
      driver.upload(w, bytes)

      // Only column zero has weight 2^124. In the second half of the batch the input
      // is in column one, so the dot is zero even though the scale product is 2^128.
      val packed = host.allocate(cols.toLong * n)
      for t <- 0 until n do
        packed.set(ValueLayout.JAVA_BYTE, t.toLong * cols + (if t < n / 2 then 0 else 1), 127.toByte)
      val xq = memory.alloc(packed.byteSize())
      driver.upload(xq, packed)
      val scales = Array.tabulate(n)(t => if t < n / 2 then Math.scalb(1f, -7) else 16f)
      val xd = device(driver, memory, scales)
      val xs = device(driver, memory, scales.map(_ * 127))
      val words = Kernels.tileWords(n)
      val tiles = memory.alloc(words * 4L)
      k.toTiles.get.launch(Kernels.blocks(cols, 128), 1, 256)(xq, xd, xs, tiles, cols, n, n)
      val got = Array.fill(rows * n)(Float.NaN)
      val out = device(driver, memory, got)
      k.laid(mx).byInputs(0).launch(1, 1, 256)(w, tiles, out, rows, cols, n)
      driver.download(out, got)
      for i <- got.indices do
        val expected = if i / rows < n / 2 then Math.scalb(127f, 117) else 0f
        assertEquals(got(i), expected, clues(i))
    }
  }

  /** Both MXFP4 tensor-core tile kernels, the smaller (`tiled`) and the laid-out (`laid`), over
    * `rows` rows of one block each whose column 0 is the level of code 1 at exponent byte
    * `exponent`, and `n` inputs of 127 in column `column(t)` at the scale `scale(t)`: what each
    * puts out.
    */
  private def tileKernels(exponent: Int, scale: Int => Float, column: Int => Int = _ => 0)(check: (String, Array[Float], Int, Int) => Unit): Unit =
    onCard(exact = false) { (driver, host, memory, k) =>
      assume(k.tiled.contains(mx) && k.laid.contains(mx), "requires the tensor-core tiles")
      val (rows, cols, n) = (16, 32, Kernels.LaidInputs(0))
      val bytes = host.allocate(17L * rows)
      for r <- 0 until rows do
        bytes.set(ValueLayout.JAVA_BYTE, 17L * r, exponent.toByte)
        bytes.set(ValueLayout.JAVA_BYTE, 17L * r + 1, 1.toByte)
      val w = memory.alloc(bytes.byteSize())
      driver.upload(w, bytes)
      val packed = host.allocate(cols.toLong * n)
      for t <- 0 until n do packed.set(ValueLayout.JAVA_BYTE, t.toLong * cols + column(t), 127.toByte)
      val xq = memory.alloc(packed.byteSize())
      driver.upload(xq, packed)
      val scales = Array.tabulate(n)(scale)
      val xd = device(driver, memory, scales)
      val xs = device(driver, memory, scales.map(_ * 127))
      def run(label: String)(launch: DevPtr => Unit): Unit =
        val got = Array.fill(rows * n)(Float.NaN)
        val out = device(driver, memory, got)
        launch(out)
        driver.download(out, got)
        check(label, got, rows, n)
      run("tiled")(out => k.tiled(mx).byInputs(0).launch(1, 1, 256)(w, xq, xd, xs, out, rows, cols, n))
      val words = Kernels.tileWords(n)
      val tiles = memory.alloc(words * 4L)
      k.toTiles.get.launch(Kernels.blocks(cols, 128), 1, 256)(xq, xd, xs, tiles, cols, n, n)
      run("laid")(out => k.laid(mx).byInputs(0).launch(1, 1, 256)(w, tiles, out, rows, cols, n))
      for async <- k.asyncTiles.get(mx); tile <- async.all do
        run(s"async ${tile.bm}x${tile.bn}")(out => tile.kernel.launch(1, 1, tile.threads)(w, xq, xd, out, rows, cols, n))
    }

  // The tile kernels' fast pass checks the range of its scales, not every product of two: a
  // product past either end of FP32 has to send the block round again, in both kernels.
  test("both MXFP4 tile kernels keep a zero dot zero where the scales overflow FP32") {
    assume(Fixtures.hasCuda, "requires CUDA")
    // Exponent byte 252 is a doubled-level scale of 2^124. Times 2^-7 and 127 it is finite; the
    // second half of the inputs is in column 1, where the weight is zero, at a scale of 16, so
    // that the scales multiply to 2^128 and the dot is zero.
    tileKernels(252, t => if t < 16 then Math.scalb(1f, -7) else 16f, t => if t < 16 then 0 else 1) { (label, got, rows, _) =>
      for i <- got.indices do assertEquals(got(i), if i / rows < 16 then Math.scalb(127f, 117) else 0f, clues(label, i))
    }
  }

  test("both MXFP4 tile kernels keep a contribution whose scales multiply to below FP32") {
    assume(Fixtures.hasCuda, "requires CUDA")
    // Exponent byte 2 is a doubled-level scale of 2^-126; times 3 * 2^-30 it is 3 * 2^-156,
    // which FP32 rounds to zero, but 127 times that is 381 * 2^-156, about 3 * 2^-149.
    val scale = 3f * Math.scalb(1f, -30)
    val expected = (Math.scalb(1.0, -126) * scale * 127).toFloat
    assert(expected > 0f)
    tileKernels(2, _ => scale) { (label, got, _, _) =>
      for i <- got.indices do assertEquals(got(i), expected, clues(label, i))
    }
  }

  // G05a-002: a BF16 up matrix behind a [1, 8, 32] MXFP4 gate starts at DevExperts.upAt = 136,
  // eight bytes off a 16-byte boundary.
  test("a BF16 matrix that starts 8 bytes off a 16-byte boundary multiplies as an aligned one") {
    assume(Fixtures.hasCuda, "requires CUDA")
    onCard(exact = true) { (driver, host, memory, k) =>
      val (rows, cols) = (8, 32)
      val upAt = mx.byteSize(rows.toLong * cols)
      val t = ExpertFixture.quantized("up", IArray(rows, cols), GgmlType.BF16, 21, host)
      val ref = Dequant.all(t)
      val w = memory.alloc(upAt + t.data.byteSize()) + upAt
      driver.upload(w, t.data)
      val x = Fixtures.randomVector(cols, 22)
      val out = memory.alloc(rows * 4L)
      k.floatMatmul(GgmlType.BF16, w, device(driver, memory, x), out, rows, cols, 1)
      val got = new Array[Float](rows)
      driver.download(out, got)
      val expected = Array.tabulate(rows)(r => scallama.sumOf(cols)(c => ref(r * cols + c).toDouble * x(c)).toFloat)
      assert(Fixtures.relativeError(got, expected) < 2e-6, clues(got.toSeq, expected.toSeq))
    }
  }

  // G05a-003: a Q4_0 up matrix behind a [1, 1, 32] MXFP4 gate starts at DevExperts.upAt = 17.
  test("a Q4_0 matrix that starts at an odd byte multiplies as an aligned one") {
    assume(Fixtures.hasCuda, "requires CUDA")
    onCard(exact = true) { (driver, host, memory, k) =>
      val (rows, cols) = (4, 32)
      val upAt = mx.byteSize(cols.toLong)
      val t = ExpertFixture.quantized("up", IArray(rows, cols), GgmlType.Q4_0, 23, host)
      val ref = Dequant.all(t)
      val w = memory.alloc(upAt + t.data.byteSize()) + upAt
      driver.upload(w, t.data)
      val x = Fixtures.randomVector(cols, 24)
      val out = memory.alloc(rows * 4L)
      k.floatMatmul(GgmlType.Q4_0, w, device(driver, memory, x), out, rows, cols, 1)
      val got = new Array[Float](rows)
      driver.download(out, got)
      val expected = Array.tabulate(rows)(r => scallama.sumOf(cols)(c => ref(r * cols + c).toDouble * x(c)).toFloat)
      assert(Fixtures.relativeError(got, expected) < 2e-5, clues(got.toSeq, expected.toSeq))
    }
  }

  test("async cp.async tiles match laid tiles bit for bit for MXFP4, odd-aligned Q4_0 and IQ4_NL") {
    assume(Fixtures.hasCuda, "requires CUDA")
    onCard(exact = false) { (driver, host, memory, k) =>
      assume(k.asyncTiles.contains(mx) && k.laid.contains(mx), "requires async and laid tensor-core tiles")
      for (tpe, offset) <- Seq(mx -> 11L, GgmlType.Q4_0 -> 17L, GgmlType.IQ4_NL -> 18L) do
        val (rows, cols, n) = (133, 96, 137)
        val groups = cols / 32
        val tensor = ExpertFixture.quantized(s"parity-$tpe", IArray(rows, cols), tpe, 73, host)
        val base = memory.alloc(offset + tensor.data.byteSize() + 32)
        val w = base + offset
        driver.upload(w, tensor.data)
        val codes = Array.tabulate(n * cols)(i => ((i * 17 + i / cols * 11) % 63 - 31).toByte)
        val scales = Array.tabulate(groups * n)(i => 0.01f + (i % 19) * 0.03f)
        val packed = host.allocate(codes.length)
        packed.copyFrom(MemorySegment.ofArray(codes))
        val xq = memory.alloc(codes.length)
        driver.upload(xq, packed)
        val xd = device(driver, memory, scales)
        val xs = device(driver, memory, new Array[Float](scales.length))
        val words = Kernels.blocks(n, 128).toLong * Kernels.blocks(cols, 128) * Kernels.tileWords(128)
        val tiles = memory.alloc(words * 4L)
        k.toTiles.get.launch(Kernels.blocks(cols, 128), Kernels.blocks(n, 128), 256)(xq, xd, xs, tiles, cols, n, 128)
        val outRef = memory.alloc(rows.toLong * n * 4L)
        k.laid(tpe).byInputs.last.launch(Kernels.blocks(rows, 128), Kernels.blocks(n, 128), 256)(w, tiles, outRef, rows, cols, n)
        val ref = new Array[Float](rows * n)
        driver.download(outRef, ref)
        val outNew = memory.alloc(rows.toLong * n * 4L)
        for tile <- k.asyncTiles(tpe).all do
          val got = new Array[Float](rows * n)
          driver.zero(outNew, rows.toLong * n * 4L)
          tile.kernel.launch(Kernels.blocks(rows, tile.bm), Kernels.blocks(n, tile.bn), tile.threads)(w, xq, xd, outNew, rows, cols, n)
          driver.download(outNew, got)
          assert(java.util.Arrays.equals(ref, got), clues(tpe, tile.bm, tile.bn))
    }
  }

  test("gemm_q4_0 pads an odd group's missing weight scale with zero instead of duplicating the last block's scale") {
    assume(Fixtures.hasCuda, "requires CUDA")
    onCard(exact = false) { (driver, host, memory, k) =>
      assume(k.tiled.contains(GgmlType.Q4_0), "requires the tensor-core tiles")
      val (rows, cols, n) = (16, 32, 32)
      val bytes = host.allocate(18L * rows)
      // Q4_0 scale = +Inf (0x7c00), nibble 9 -> level +1 in col 0, nibble 8 -> level 0 elsewhere.
      for r <- 0 until rows do
        bytes.set(ValueLayout.JAVA_SHORT, 18L * r, 0x7c00.toShort)
        bytes.set(ValueLayout.JAVA_BYTE, 18L * r + 2, 0x89.toByte)
        for j <- 1 until 16 do bytes.set(ValueLayout.JAVA_BYTE, 18L * r + 2 + j, 0x88.toByte)
      val w = memory.alloc(bytes.byteSize() + 16)
      driver.upload(w, bytes)
      val packed = host.allocate(cols.toLong * n)
      for t <- 0 until n do packed.set(ValueLayout.JAVA_BYTE, t.toLong * cols, 1.toByte)
      val xq = memory.alloc(packed.byteSize())
      driver.upload(xq, packed)
      val xd = device(driver, memory, Array.fill(n)(1f))
      val xs = device(driver, memory, Array.fill(n)(1f))
      val out = device(driver, memory, Array.fill(rows * n)(Float.NaN))
      k.tiled(GgmlType.Q4_0).byInputs(0).launch(1, 1, 256)(w, xq, xd, xs, out, rows, cols, n)
      val got = new Array[Float](rows * n)
      driver.download(out, got)
      // Dot in group 0 is +1 with scale +Inf -> +Inf; padded group 1 must add 0, not +Inf * 0 = NaN.
      assert(got.forall(_ == Float.PositiveInfinity), clues(got.take(4).toSeq))
    }
  }
