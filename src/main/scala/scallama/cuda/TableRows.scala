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
  private val stored = memory.scratch()

  /** The first `n` of `rows` of the table as floats at `out`: false, and nothing done, for a format the card
    * does not decode and for few rows, which the host sooner decodes where they are.
    */
  def apply(table: TensorInfo, rows: Array[Int], n: Int, out: CudaBackend.DevBuf): Boolean =
    val here = Decoded(table.tpe) && n.toLong * table.cols >= ManyValues
    if here then gather(table, rows, n, driver.floatRange(out, 0, Math.multiplyExact(n, table.cols)))
    here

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
  private val ManyValues  = 1L << 17
  private val RowsPerTask = 128
