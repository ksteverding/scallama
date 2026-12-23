package scallama.model

import scallama.loop

/** The gainless RMS normalization of a token embedding before the first layer. */
private[model] object EmbeddingNorm:
  def apply(row: Array[Float], at: Int, dim: Int, eps: Float): Unit =
    val scale = (1.0 / Math.sqrt(scallama.dot(row, at, row, at, dim) / dim + eps)).toFloat
    loop(dim)(i => row(at + i) *= scale)
