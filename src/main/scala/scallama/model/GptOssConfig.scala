package scallama.model

/** What only GPT-OSS files state about their layers. */
private[model] object GptOssConfig:
  /** Which layers attend within the window.
    *
    * A GGUF may give a per-layer array or the period between full-attention layers. A zero period
    * makes every layer local. The published 20b omits both.
    */
  def windowed(layers: Int, period: Option[Int], byLayer: Option[IArray[Int]]): Int => Boolean =
    byLayer match
      case Some(pattern) =>
        require(pattern.length >= layers, "sliding window pattern is shorter than the layer count")
        layer => pattern(layer) != 0
      case None =>
        val span = period.getOrElse(2)
        require(span >= 0, "negative sliding window period")
        layer => span == 0 || layer % span < span - 1
