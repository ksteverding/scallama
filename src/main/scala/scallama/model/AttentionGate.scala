package scallama.model

import scallama.gguf.TensorInfo

/** The shape of an attention gate: one value per head (LFM3) or per attention output (Muse Glimmer). */
private[model] object AttentionGate:
  def check(t: TensorInfo, heads: Int, queries: Int, dim: Int): Unit =
    require(t.cols == dim, s"${t.name} is ${t.shape.mkString("[", "×", "]")}, where the model's width is $dim")
    require(t.rows == heads || t.rows == queries,
      s"${t.name} is ${t.shape.mkString("[", "×", "]")}, where the attention gate has one value per head or per attention output")
