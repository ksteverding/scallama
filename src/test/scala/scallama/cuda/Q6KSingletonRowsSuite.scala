package scallama.cuda

import java.lang.Float.{floatToFloat16, floatToRawIntBits}
import java.lang.foreign.{Arena, MemorySegment}
import java.nio.{ByteBuffer, ByteOrder}
import scallama.{CardSuite, Fixtures}
import scallama.gguf.{Dequant, GgmlType, TensorInfo}
import scala.concurrent.duration.Duration
import scala.util.{Random, Using}

class Q6KSingletonRowsSuite extends CardSuite:
  // A first start can spend over 30 seconds compiling kernels on a rental host.
  override val cardLimit = Duration(3, "min")

  private val format = GgmlType.Q6_K
  private val rows = 9 // One live row in the final CTA whenever a CTA holds multiple rows.
  private val halfUlp = Math.ulp(1f) / 2

  private def weights(blocks: Int, rng: Random): TensorInfo =
    val bytes = new Array[Byte](rows * blocks * format.blockBytes)
    val packed = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
    for r <- 0 until rows; b <- 0 until blocks do
      val at = (r * blocks + b) * format.blockBytes
      if r < 2 then
        if b < 3 then
          // All quants decode to zero (unsigned 32), except +1 at the start of one group.
          java.util.Arrays.fill(bytes, at + 128, at + 192, 0xaa.toByte)
          val group = r
          bytes(at + 32 * group) = 1
          bytes(at + 192 + 2 * group) = if r == 1 && b == 1 then -1 else 1
          val _ = packed.putShort(at + 208, floatToFloat16(1f))
      else
        for i <- 0 until 208 do bytes(at + i) = rng.nextInt(256).toByte
        val _ = packed.putShort(at + 208, floatToFloat16((1 + rng.nextInt(32)) / 997f))
    TensorInfo("q6", IArray(rows, blocks * format.blockElems), format, MemorySegment.ofArray(bytes))

  // Reference the documented FP64 tree independently of lane placement and warp count.
  // At a FP32 midpoint, evaluating a long scalar FP64 sum in a different order can
  // produce its other neighbour, especially for the synthetic 2^60 cancellation case.
  private def tree(values: IndexedSeq[Double], width: Int): Double =
    val work = values.padTo(width, 0.0).toArray
    Iterator.iterate(width / 2)(_ / 2).takeWhile(_ > 0).foreach { step =>
      for i <- 0 until step do work(i) += work(i + step)
    }
    work(0)

  private def groupedDot(w: Array[Float], x: Array[Byte], scales: Array[Float]): Double =
    val groups = scales.indices.map { g =>
      (0 until 32).iterator.map { lane =>
        val i = 32 * g + lane
        w(i).toDouble * x(i)
      }.sum * scales(g)
    }
    groups.grouped(16).map(tree(_, 16)).grouped(32).map(tile => tree(tile.toIndexedSeq, 32)).sum

  test("singleton fast Q6_K row products overwrite and add the same bits for every supported warp count") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(Driver(), Arena.ofConfined()) { (driver, host) =>
      val memory = DeviceMemory(driver)
      // The canonical family of stable batching: the standard one keeps its float32 singleton.
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory, stableBatching = true)
      try
        val family = kernels.integer(format)
        val distributed = family.forRows(1)
        val whole = family.singletonGroups.getOrElse(fail("missing singleton group kernel"))

        def uploadBytes(bytes: MemorySegment): DevPtr =
          val native = host.allocate(bytes.byteSize())
          native.copyFrom(bytes)
          val ptr = memory.alloc(bytes.byteSize())
          driver.upload(ptr, native)
          ptr

        def uploadFloats(values: Array[Float]): DevPtr =
          val ptr = memory.alloc(values.length * 4L)
          driver.upload(ptr, values, values.length)
          ptr

        // Idle warps, a second step, a full partial-sum tile and its odd successor.
        for blocks <- Seq(3, 33, 64, 65); cancellation <- Seq(false, true) do
          val rng = new Random(621L + blocks)
          val matrix = weights(blocks, rng)
          val cols = matrix.cols
          val values = Array.tabulate(cols) { c =>
            val offset = c % format.blockElems
            if (offset == 0 || offset == 32) && c / format.blockElems < 3 then 1.toByte
            else if c % 32 == 31 then 127.toByte
            else (rng.nextInt(255) - 127).toByte
          }
          val scales = Array.tabulate(cols / 32) {
            case 0 | 16 => halfUlp
            case 8 | 17 => 1f
            case 1 | 9  => if cancellation then Math.scalb(1f, 60) else 1f
            case _      => (1 + rng.nextInt(29)) / 991f
          }
          val sums = Array.tabulate(scales.length)(g => scales(g) * (0 until 32).map(i => values(32 * g + i).toInt).sum)
          val xq = uploadBytes(MemorySegment.ofArray(values))
          val xd = uploadFloats(scales)
          val xs = uploadFloats(sums)
          val weight = uploadBytes(matrix.data)
          val out = memory.alloc((rows + Kernels.RowsPerBlock) * 4L)

          // Decode with the host format reader. For normal ranges also check an independent scalar dot.
          val dots = Array.tabulate(rows) { r =>
            val w = new Array[Float](cols)
            Dequant.row(matrix, r, w)
            val grouped = groupedDot(w, values, scales)
            if !cancellation then
              val scalar = w.indices.iterator.map(c => w(c).toDouble * values(c) * scales(c / 32)).sum
              assertEquals(floatToRawIntBits(grouped.toFloat), floatToRawIntBits(scalar.toFloat), clues(blocks, r))
            grouped
          }
          // The old one-warp path summed (halfUlp + halfUlp) + 1. Two warps summed
          // (halfUlp + 1) + halfUlp. The latter rounded down twice, losing one ULP.
          assertEquals(dots(0), 1.0 + 2.0 * halfUlp)
          // In the stress case row 1 has 2^60, -2^60, then 1. Combining the first
          // and third blocks early loses the unit even with FP64 accumulation.
          assertEquals(dots(1), 1.0)

          for adding <- Seq(false, true) do
            val residual = Array.tabulate(rows)(r => if r % 2 == 0 then r + 0.5f else -r - 0.5f)
            val guard = -12345.5f
            val initial = (if adding then residual else Array.fill(rows)(Float.NaN)) ++ Array.fill(Kernels.RowsPerBlock)(guard)
            def launch(kernel: kernels.Kernel, warps: Int): Array[Float] =
              driver.upload(out, initial, initial.length)
              val rowsPerBlock = RowSharing.rowsOfBlock(warps)
              val grid = Kernels.blocks(rows, rowsPerBlock)
              // The joined entry point takes three matrix slots. Only the first has rows.
              kernel.launch(grid, 1, rowsPerBlock * warps * Kernels.Warp)(
                weight, weight, weight, out, out, out, rows, 0, 0, grid, 0, xq, xd, xs, cols, if adding then 1 else 0, warps,
              )
              val actual = new Array[Float](initial.length)
              driver.download(out, actual)
              assert(actual.drop(rows).forall(_ == guard), clues(blocks, warps, adding, "write past final row"))
              for r <- 0 until rows do
                // Overwrite rounds the dot once. Add consumes that same FP32 product.
                val expected = if adding then residual(r) + dots(r).toFloat else dots(r).toFloat
                assert(actual(r).isFinite, clues(blocks, warps, adding, r, actual(r)))
                assertEquals(floatToRawIntBits(actual(r)), floatToRawIntBits(expected), clues(blocks, warps, adding, r))
              actual

            val baseline = launch(distributed, 1)
            for
              kernel <- Seq(distributed, whole)
              most = RowSharing.MostWarps.min(kernel.maxBlockThreads / Kernels.Warp)
              warps <- (1 to most) ++ (most to 1 by -1)
            do
              val actual = launch(kernel, warps)
              for r <- 0 until rows do
                assertEquals(floatToRawIntBits(actual(r)), floatToRawIntBits(baseline(r)), clues(blocks, warps, adding, r))
      finally
        kernels.unload()
        memory.release()
    }
  }
