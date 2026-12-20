package scallama.cuda

import scallama.gguf.GgmlType

/** Launches the one-row reduction with one grid Y block per FP32 input row. */
private object RowMatmul:
  import Kernels.{MaxRowsPerPass, RowsPerBlock, Warp, blocks}

  private val MaxGridY = 65535

  def launch(kernel: Driver#Kernel, tpe: GgmlType, w: DevPtr, x: DevPtr, out: DevPtr, rows: Int, cols: Int, n: Int): Unit =
    def launchRows(first: Int, count: Int): Unit =
      kernel.launch(blocks(rows, RowsPerBlock), count, RowsPerBlock * Warp)(
        w, x.floats(first.toLong * cols), out.floats(first.toLong * rows), rows, cols)
    if n > MaxGridY then
      for first <- 0 until n by MaxGridY do launchRows(first, (n - first).min(MaxGridY))
    else launchRows(0, n)

  def launchStacked(kernels: IArray[Driver#Kernel], label: String, w: DevPtr, x: DevPtr, out: DevPtr, rows: Int, cols: Int, n: Int): Unit =
    require(n >= 2 && n <= MaxRowsPerPass, s"$label kernel needs 2 to $MaxRowsPerPass rows, got $n")
    kernels(n - 2).launch(blocks(rows, RowsPerBlock), 1, RowsPerBlock * Warp)(w, x, out, rows, cols)
