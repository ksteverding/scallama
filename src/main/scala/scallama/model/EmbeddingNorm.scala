package scallama.model

/** The gainless RMS normalization of a token embedding before the first layer. */
private[model] object EmbeddingNorm:
  def apply(row: Array[Float], at: Int, dim: Int, eps: Float): Unit = scallama.unitRms(row, at, dim, eps)
