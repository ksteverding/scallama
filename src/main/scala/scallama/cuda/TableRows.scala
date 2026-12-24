package scallama.cuda

import java.lang.foreign.MemorySegment
import scallama.backend.AllCores
import scallama.gguf.{GgmlType, TensorInfo}
import Kernels.blocks

/** Rows of a table that stays in host memory, for a pass of many rows: gathered as the file
  * stores them and decoded on the card (`table.cu`). The card waits for these rows, so the host
  * does no more than it must: decoding them there and sending four bytes a value took 10% of a
  * long Qwen4 prompt on an RTX 4090.
  */
private final class TableRows(driver: Driver, memory: DeviceMemory, kernels: Kernels):
  import TableRows.*
  private lazy val decode = kernels.load(File).kernel("table_rows")
  private lazy val norm   = kernels.load(File).kernel("table_rows_norm")
  private val stored = memory.scratch()

  /** The first `n` of `rows` of the table as floats at `out`: false, and nothing done, for a format the card
    * does not decode and for few rows, which the host sooner decodes where they are.
    */
  def apply(table: TensorInfo, rows: Array[Int], n: Int, out: CudaBackend.DevBuf): Boolean =
    val here = Decoded(table.tpe) && n.toLong * table.cols >= ManyValues
    if here then gather(table, rows, n, driver.floatRange(out, 0, Math.multiplyExact(n, table.cols)))
    here

  /** Each of the `n` rows of `dim` values at `x` divided by its root mean square, with `eps` under the root: to
    * the last bit what the host makes of a token read alone (`unitRms`). A warp takes as many rows as leave a
    * multiprocessor at most two warps, eight at the most: 4,096 rows of 6,656 values took 1.25 ms on an RTX 4090
    * with a row a warp and take 0.33 ms with eight, and 100 rows take 0.05 ms with one and 0.10 with eight
    * (`research/experiments/engines/rows_norm.cu`).
    */
  def normalize(x: CudaBackend.DevBuf, n: Int, dim: Int, eps: Float): Unit = if n > 0 then
    val rows = Integer.highestOneBit(2 * Math.ceilDiv(n, 2 * driver.multiprocessors) - 1).min(WarpRows)
    norm.launch(Math.ceilDiv(n, rows), 1, 32)(driver.floatRange(x, 0, Math.multiplyExact(n, dim)), n, dim, eps, rows)

  private def gather(table: TensorInfo, rows: Array[Int], n: Int, out: DevPtr): Unit =
    val width = table.tpe.byteSize(table.cols)
    val bytes = Math.multiplyExact(n.toLong, width)
    val elems = n.toLong * table.cols
    val at = stored(bytes)
    driver.uploadRows(at, n, width) { (native, first, count) =>
      // The rows lie far apart in the file and may have to be read from the disk: a few of them a core at a time.
      AllCores.each(blocks(count, RowsPerTask)) { task =>
        for i <- task * RowsPerTask until Math.min(count, (task + 1) * RowsPerTask) do
          MemorySegment.copy(table.data, rows(first + i) * width, native, i * width, width)
      }
    }
    decode.launch(blocks(elems, 256), 1, 256)(at, out, elems, table.tpe.id)

private object TableRows:
  val File = KernelCache.Input("table.cu")
  /** The formats `table.cu` reads. */
  val Decoded: Set[GgmlType] = Set(GgmlType.F16, GgmlType.BF16, GgmlType.Q4_0, GgmlType.IQ4_NL, GgmlType.Q5_0, GgmlType.Q8_0,
    GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K, GgmlType.IQ4_XS)
  /** The most rows a warp of `table_rows_norm` takes: four sums a row. */
  private val WarpRows    = 8
  private val ManyValues  = 1L << 17
  private val RowsPerTask = 128
