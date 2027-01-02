package scallama.model

import scallama.{loop, Sizes}
import scallama.backend.{Activation, Backend, StreamSize}

/** The two convolutions around attention or a feed-forward operation. Both take their
  * coefficients from the same projection of the normalized input. Each call overwrites
  * the preceding result, so the caller supplies the input in a separate buffer.
  */
private[model] final class DFlashConvolution[B <: Backend & Singleton](val backend: B, config: DFlashConfig, blocks: Int):
  import backend.Buf
  import config.{blockSize, convDim, dim}

  require(backend.hasStreams, s"${backend.name} cannot spread DFlash2 convolution coefficients")
  private val buffers = DFlashConvolution.Buffers[Buf](config, blocks)(backend.alloc)
  import buffers.{current, expanded, previous, projected, shifted}
  private val group = StreamSize(config.groupSize, dim = 1)

  // Each block starts without a predecessor. Both convolutions leave these zero rows untouched.
  backend.write(current, new Array[Float](dim), dim)
  loop(blocks)(i => backend.copy(current, 0, shifted, i * blockSize * dim, dim))

  private def checkRows(rows: Int): Unit =
    require(rows > 0 && rows <= blocks.toLong * blockSize && rows % blockSize == 0,
      s"DFlash2 convolution needs whole blocks of $blockSize rows, at most $blocks blocks, got $rows rows")

  /** Convolves the normalized input and keeps the coefficients for `finish`. */
  def prepare(weights: DFlashWeights.Convolution[backend.Weight], x: Buf, rows: Int): Buf =
    checkRows(rows)
    backend.matmul(x, rows)(weights.projection -> projected)
    backend.spread(projected, rows * convDim, group, expanded)
    backend.addBias(expanded, weights.base, rows, 4 * dim)
    convolve(x, rows, from = 0)

  /** Convolves the output or down projection for the same rows, before the residual addition. */
  def finish(x: Buf, rows: Int): Buf =
    checkRows(rows)
    convolve(x, rows, from = 2 * dim)

  private def convolve(x: Buf, rows: Int, from: Int): Buf =
    backend.columns(expanded, rows, 4 * dim, from, dim, current)
    backend.columns(expanded, rows, 4 * dim, from + dim, dim, previous)
    loop(0, rows, blockSize) { row =>
      backend.copy(x, row * dim, shifted, (row + 1) * dim, (blockSize - 1) * dim)
    }
    backend.gated(current, x, rows * dim, Activation.Linear)
    backend.gated(previous, shifted, rows * dim, Activation.Linear)
    backend.add(current, previous, rows * dim)
    current

private[model] object DFlashConvolution:
  private final class Buffers[Buf](config: DFlashConfig, blocks: Int)(allocate: Int => Buf):
    require(blocks > 0, "DFlash2 convolution needs room for at least one block")
    // The configuration checks one block. The expanded coefficients are the largest buffer.
    private val full = Sizes.product(blocks, config.blockSize * 4 * config.dim)("too many rows for DFlash2 convolution")
    val projected = allocate(blocks * config.blockSize * config.convDim)
    val expanded  = allocate(full)
    val current   = allocate(full / 4)
    val previous  = allocate(full / 4)
    val shifted   = allocate(full / 4)
