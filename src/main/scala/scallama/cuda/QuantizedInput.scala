package scallama.cuda

import scallama.backend.Closing

/** The input of an integer product has one scale and one sum per warp of codes. */
private[cuda] final class QuantizedInput(memory: DeviceMemory, codeBytes: Int, operand: DenseWorkspace.Operand => DeviceMemory#Scratch):
  import DenseWorkspace.Operand

  private val values = operand(Operand.Quantized)
  private val scales = operand(Operand.Scales)
  private val sums   = operand(Operand.Sums)

  def apply(rows: Int, cols: Int): Products.Quantized =
    // A prompt can end in a wider batch of integer rows after the caches took the spare memory.
    val capacity = if memory.warming then rows.max(Kernels.MaxRowsPerPass) else rows
    val table = capacity.toLong * (cols / Kernels.Warp) * 4
    Products.Quantized(values(capacity.toLong * cols * codeBytes), scales(table), sums(table))

  def discard(): Unit = Closing.inOrder(() => values.discard(), () => scales.discard(), () => sums.discard())
