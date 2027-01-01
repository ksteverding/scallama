package scallama.cuda

import java.lang.Float.{floatToFloat16, floatToRawIntBits}
import java.lang.foreign.Arena
import java.nio.{ByteBuffer, ByteOrder}
import scala.util.{Random, Using}
import scallama.{CardSuite, Fixtures}
import scallama.gguf.GgmlType
import scallama.gguf.TensorInfo

class HalfRowsSuite extends CardSuite:
  override val cardLimit = scala.concurrent.duration.Duration(3, "min")

  test("matmul_f16_rows matches matmul_f16 bit for bit") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(Driver(), Arena.ofConfined()) { (driver, host) =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        def upload(bytes: java.lang.foreign.MemorySegment): DevPtr =
          val native = host.allocate(bytes.byteSize())
          native.copyFrom(bytes)
          val ptr = memory.alloc(bytes.byteSize())
          driver.upload(ptr, native)
          ptr
        val rng = Random(9001L)
        for n <- 2 to 8; cols <- Seq(768, 770, 64); rows <- Seq(1, 3, 17, 70) do
          val wCount = rows * cols
          val wBuf = ByteBuffer.allocate(wCount * 2).order(ByteOrder.LITTLE_ENDIAN)
          for _ <- 0 until wCount do wBuf.putShort(floatToFloat16((rng.nextFloat() * 2f - 1f) * 0.5f))
          val w = upload(java.lang.foreign.MemorySegment.ofArray(wBuf.array()))
          val xArr = Array.fill(n * cols)(rng.nextFloat() * 2f - 1f)
          val x = upload(java.lang.foreign.MemorySegment.ofArray(xArr))
          val nanArr = Array.fill(n * rows)(Float.NaN)
          val outA = upload(java.lang.foreign.MemorySegment.ofArray(nanArr))
          val outB = upload(java.lang.foreign.MemorySegment.ofArray(nanArr))
          kernels.halfRowsMatmul(w, x, outA, rows, cols, n)
          kernels.floatMatmul(GgmlType.F16, w, x, outB, rows, cols, n)
          val resA = new Array[Float](n * rows)
          val resB = new Array[Float](n * rows)
          driver.download(outA, resA)
          driver.download(outB, resB)
          assert(resA.forall(_.isFinite) && resB.forall(_.isFinite))
          assertEquals(resA.map(floatToRawIntBits).toSeq, resB.map(floatToRawIntBits).toSeq)
      finally
        kernels.unload()
        memory.release()
    }
  }

  test("an override of the float16 rows kernel, either way, leaves the tiles off") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        assume(kernels.fewHalf.isDefined, "needs the float16 tile kernel")
        def tiles(halfRows: Option[Boolean]) = RowProducts(driver, kernels, None, None, throttled = false, halfRows = halfRows).halfTiles(8, 768)
        assert(tiles(None).isDefined, "eight rows go to tiles by the engine's own choice")
        assertEquals(tiles(Some(false)), None)
        assertEquals(tiles(Some(true)), None)
      finally
        kernels.unload()
        memory.release()
    }
  }

  test("the halfRows choice matches the old way") {
    assume(Fixtures.hasCuda, "needs CUDA")
    // an override takes the tiles out: the comparison is of the rows kernel with a warp to a row
    Using.resources(CudaBackend(gemmMinBatch = 9, foresight = false, halfRows = Some(true)), CudaBackend(gemmMinBatch = 9, foresight = false, halfRows = Some(false)), Arena.ofConfined()) { (gpuOn, gpuOff, host) =>
      for cols <- Seq(768, 770); rows <- Seq(3, 17, 70) do
        val count = rows * cols
        val buf = ByteBuffer.allocate(count * 2).order(ByteOrder.LITTLE_ENDIAN)
        val rng = new Random(7L + rows + cols)
        for _ <- 0 until count do buf.putShort(floatToFloat16((rng.nextFloat() * 2f - 1f) * 0.5f))
        val bytes = buf.array()
        val segment = host.allocate(bytes.length, 64)
        segment.copyFrom(java.lang.foreign.MemorySegment.ofArray(bytes))
        val info = TensorInfo("f16", IArray(rows, cols), GgmlType.F16, segment)
        val wOn = gpuOn.weight(info)
        val wOff = gpuOff.weight(info)
        for n <- 2 to 8 do
          val values = Array.tabulate(n * cols)(i => ((i * 37 + 11) % 53 - 26) / 13f)
          val xOn = gpuOn.alloc(n * cols)
          val xOff = gpuOff.alloc(n * cols)
          gpuOn.write(xOn, values, n * cols)
          gpuOff.write(xOff, values, n * cols)
          val outOn = gpuOn.alloc(n * rows)
          val outOff = gpuOff.alloc(n * rows)
          gpuOn.matmul(xOn, n)(Seq(wOn -> outOn)*)
          gpuOff.matmul(xOff, n)(Seq(wOff -> outOff)*)
          val resOn = new Array[Float](n * rows)
          val resOff = new Array[Float](n * rows)
          gpuOn.read(outOn, 0, resOn)
          gpuOff.read(outOff, 0, resOff)
          assert(resOn.forall(_.isFinite) && resOff.forall(_.isFinite))
          assertEquals(resOn.map(floatToRawIntBits).toSeq, resOff.map(floatToRawIntBits).toSeq)
    }
  }

  test("matmul_f16 and matmul_f16_rows handle weights off a 16-byte boundary bit for bit") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(Driver(), Arena.ofConfined()) { (driver, host) =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        val (rows, cols, n) = (17, 64, 4)
        val rng = Random(4201L)
        val wBuf = ByteBuffer.allocate(rows * cols * 2).order(ByteOrder.LITTLE_ENDIAN)
        for _ <- 0 until rows * cols do wBuf.putShort(floatToFloat16((rng.nextFloat() * 2f - 1f) * 0.5f))
        val wSeg = host.allocate(wBuf.capacity().toLong)
        wSeg.copyFrom(java.lang.foreign.MemorySegment.ofArray(wBuf.array()))

        val xArr = Array.fill(n * cols)(rng.nextFloat() * 2f - 1f)
        val xSeg = host.allocate(xArr.length * 4L)
        xSeg.copyFrom(java.lang.foreign.MemorySegment.ofArray(xArr))
        val x = memory.alloc(xSeg.byteSize())
        driver.upload(x, xSeg)

        val wAligned = memory.alloc(wSeg.byteSize())
        driver.upload(wAligned, wSeg)
        val outRef = memory.alloc(n * rows * 4L)
        kernels.floatMatmul(GgmlType.F16, wAligned, x, outRef, rows, cols, n)
        val ref = new Array[Float](n * rows)
        driver.download(outRef, ref)

        // 8 bytes off 16-byte alignment (as behind an MXFP4 matrix) and odd-byte offset.
        for offset <- Seq(8L, 17L) do
          val base = memory.alloc(offset + wSeg.byteSize())
          val wShift = base + offset
          driver.upload(wShift, wSeg)
          val out1 = memory.alloc(n * rows * 4L)
          val out2 = memory.alloc(n * rows * 4L)
          kernels.floatMatmul(GgmlType.F16, wShift, x, out1, rows, cols, n)
          kernels.halfRowsMatmul(wShift, x, out2, rows, cols, n)
          val res1 = new Array[Float](n * rows)
          val res2 = new Array[Float](n * rows)
          driver.download(out1, res1)
          driver.download(out2, res2)
          assertEquals(res1.map(floatToRawIntBits).toSeq, ref.map(floatToRawIntBits).toSeq, clues("matmul_f16", offset))
          assertEquals(res2.map(floatToRawIntBits).toSeq, ref.map(floatToRawIntBits).toSeq, clues("matmul_f16_rows", offset))
      finally
        kernels.unload()
        memory.release()
    }
  }
