package scallama.cuda

import java.lang.Float.{floatToFloat16, floatToRawIntBits}
import java.lang.foreign.{Arena, MemorySegment}
import java.nio.{ByteBuffer, ByteOrder}
import scallama.{CardSuite, Fixtures}
import scallama.gguf.{Dequant, GgmlType, TensorInfo}
import scala.concurrent.duration.Duration
import scala.util.{Random, Using}

class Q4KSingletonRowsSuite extends CardSuite:
  override val cardLimit = Duration(3, "min")
  private val format = GgmlType.Q4_K
  private val rows = 9

  /** The first row detects rounding the scaled activation sum before subtraction.
    * The second detects rounding after the residual addition. The third distinguishes adjacent-group addition
    * from accumulating the groups serially. The remaining rows exercise
    * all six-bit weight/min multipliers, both nibbles and signed activations.
    */
  private def matrix(blocks: Int, rng: Random): TensorInfo =
    val bytes = new Array[Byte](blocks * rows * format.blockBytes)
    val data = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
    for row <- 0 until rows; block <- 0 until blocks do
      val at = (row * blocks + block) * format.blockBytes
      if row >= 3 then
        for i <- 4 until format.blockBytes do bytes(at + i) = rng.nextInt(256).toByte
        val _ = data.putShort(at, floatToFloat16((1 + rng.nextInt(31)) / 512f))
        val _ = data.putShort(at + 2, floatToFloat16(rng.nextInt(32) / 512f))
      else if block == 0 then
        val _ = data.putShort(at, floatToFloat16(1f))
        if row == 0 then
          val _ = data.putShort(at + 2, floatToFloat16(1f))
          bytes(at + 8) = 1  // min multiplier in group 0
          bytes(at + 5) = 1  // scale multiplier in group 1
          bytes(at + 16) = 0x10
        else if row == 1 then
          bytes(at + 5) = 1
          bytes(at + 6) = 1
          bytes(at + 16) = 0x10
          bytes(at + 48) = 1
        else
          for i <- 12 until 16 do bytes(at + i) = 1
          bytes(at + 80) = 0x11
          bytes(at + 112) = 0x11
    TensorInfo("q4", IArray(rows, blocks * format.blockElems), format, MemorySegment.ofArray(bytes))

  /** Adjacent pairs, padded to a power of two. These fixtures have dyadic weight
    * scales, so dequantizing on the host and summing a group gives its exact dot.
    */
  private def adjacent(values: IndexedSeq[Double]): Double =
    if values.size == 1 then values.head
    else adjacent(values.grouped(2).map(_.sum).toVector)

  test("stable batching keeps exact CUDA on its reference rows") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      val exact = Kernels(driver, exact = true, FileStore.byDefault, memory, stableBatching = true)
      try
        assertEquals(exact.q4Singleton, Kernels.Q4SingleRow.Reference)
        assert(exact.integer.isEmpty)
        assertEquals(exact.matmul(format).name, "matmul_q4_k")
      finally
        exact.unload()
        memory.release()
    }
  }

  test("fast singleton Q4_K dots preserve the rounded product at every measured warp count") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(Driver(), Arena.ofConfined()) { (driver, host) =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory, stableBatching = true)
      val standard = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        def upload(data: MemorySegment): DevPtr =
          val native = host.allocate(data.byteSize())
          native.copyFrom(data)
          val device = memory.alloc(data.byteSize())
          driver.upload(device, native)
          device
        val family = kernels.integer(format)
        val historical = standard.integer(format)
        assertEquals(standard.q4Singleton, Kernels.Q4SingleRow.Stock)
        assertEquals(historical.forRows(1).name, "matmul_q4_stock_i8_n1")
        assertEquals(historical.experts.get.routed.name, "matmul_q4_stock_i8_routed")
        assert(historical.singletonGroups.isEmpty)
        assertEquals(kernels.q4Singleton, Kernels.Q4SingleRow.Canonical)
        assertEquals(family.forRows(1).name, "matmul_q4_k_i8_n1")
        assertEquals(family.experts.get.routed.name, "matmul_q4_k_i8_routed")
        assertEquals(family.forRows(2).name, historical.forRows(2).name)
        assertEquals(family.experts.get.grouped.name, "matmul_q4_k_i8_grouped")
        assertEquals(historical.experts.get.grouped.name, "matmul_q4_stock_i8_grouped")
        val standardQ6 = standard.integer(GgmlType.Q6_K)
        assertEquals(standardQ6.forRows(1).name, "matmul_q6_stock_i8_n1")
        assertEquals(standardQ6.experts.get.routed.name, "matmul_q6_stock_i8_routed")
        assert(standardQ6.singletonGroups.isEmpty)
        assertEquals(kernels.integer(GgmlType.Q6_K).forRows(1).name, "matmul_q6_k_i8_n1")
        assert(kernels.integer(GgmlType.Q6_K).singletonGroups.isDefined)
        val layouts = Seq("stock" -> historical.forRows(1), "paired" -> family.forRows(1), "whole" -> family.singletonGroups.getOrElse(fail("missing Q4 whole-group entry")))
        for blocks <- Seq(3, 15, 32, 33, 65) do
          val rng = Random(904L + blocks)
          val weight = matrix(blocks, rng)
          val cols = weight.cols
          val values = Array.tabulate(cols)(i => if i < 256 then 0.toByte else rng.nextInt(256).toByte)
          values(0) = 3
          values(32) = 1
          values(64) = 1
          values(128) = 1
          values(160) = 1
          values(192) = -1
          values(224) = 1
          val scales = Array.fill(cols / 32)((1 + rng.nextInt(63)) / 1024f)
          scales(0) = 1f / 3f
          scales(1) = 1f
          scales(2) = Math.scalb(1f, -24)
          scales(4) = Math.scalb(1f, 60)
          scales(5) = 1f
          scales(6) = scales(4)
          scales(7) = 1f
          val sums = Array.fill(scales.length)(Float.NaN)
          val w = upload(weight.data)
          val x = upload(MemorySegment.ofArray(values))
          val dx = upload(MemorySegment.ofArray(scales))
          val sx = upload(MemorySegment.ofArray(sums))
          val rounded = scales.indices.map(g => values.slice(32 * g, 32 * (g + 1)).iterator.map(_.toInt).sum * scales(g)).toArray
          val legacySums = upload(MemorySegment.ofArray(rounded))
          val out = memory.alloc((rows + 2) * 4L)
          val guard = -514.125f
          // For the random rows sum each 32-weight group before applying its activation
          // scale. The host GGUF decoder is independent of the integer CUDA path.
          val products = Array.tabulate(rows) { row =>
            val decoded = new Array[Float](cols)
            Dequant.row(weight, row, decoded)
            val groups = scales.indices.map { g =>
              (0 until 32).map(k => decoded(32 * g + k).toDouble * values(32 * g + k)).sum * scales(g)
            }
            val blockSums = groups.grouped(8).map(adjacent).toVector
            blockSums.grouped(32).map(tile => adjacent(tile.padTo(32, 0.0))).sum.toFloat
          }
          assertEquals(products(0), (1.0 - 3.0 * (1f / 3f)).toFloat)
          assertEquals(products(1), 1f)
          assertEquals(products(2), 0f)
          for
            (layout, entry) <- layouts
            warps <- 1 to RowSharing.MostWarps.min(entry.maxBlockThreads / Kernels.Warp)
            adding <- Seq(false, true)
          do
            val residual = Array.tabulate(rows)(i => if i == 1 then -1f else (i - 4) / 8f)
            val initial = Array(guard) ++ residual ++ Array(guard)
            driver.upload(out, initial, initial.length)
            val perBlock = RowSharing.rowsOfBlock(warps)
            val grid = Math.ceilDiv(rows, perBlock)
            val y = out.floats(1)
            entry.launch(grid, 1, perBlock * warps * Kernels.Warp)(
              w, w, w, y, y, y, rows, 0, 0, grid, 0, x, dx, if layout == "stock" then legacySums else sx, cols, if adding then 1 else 0, warps,
            )
            val actual = new Array[Float](initial.length)
            driver.download(out, actual)
            assertEquals(actual.head, guard)
            assertEquals(actual.last, guard)
            // Stock multiplies the already-rounded min sum. Row zero cancels exactly there.
            val checked = if layout == "stock" then 0 until 1 else products.indices
            for i <- checked do
              val product = if layout == "stock" then 0f else products(i)
              val expected = if adding then residual(i) + product else product
              assertEquals(floatToRawIntBits(actual(i + 1)), floatToRawIntBits(expected), clues(layout, blocks, warps, adding, i))
      finally
        standard.unload()
        kernels.unload()
        memory.release()
    }
  }
