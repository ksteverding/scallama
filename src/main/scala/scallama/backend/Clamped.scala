package scallama.backend

import scallama.gguf.{Dequant, GgufFile}

/** A product that clamps what it is given and what it gives, where the file has bounds for
  * the weight called `name` (Gemma 4's encoders store them next to their weights).
  *
  * @param out     width of what the product gives
  * @param scratch room for the rows a product is given
  */
final class Clamped[B <: Backend & Singleton](val backend: B, file: GgufFile, name: String)(weight: backend.Weight, val out: Int, scratch: backend.Buf):
  private def bound(which: String, otherwise: Float) = file.tensorOpt(s"$name.$which").fold(otherwise)(Dequant.all(_)(0))
  private def bounds(side: String): (Float, Float) =
    val low = bound(s"${side}_min", Float.MinValue)
    val high = bound(s"${side}_max", Float.MaxValue)
    require(!low.isNaN && !high.isNaN && java.lang.Float.compare(low, high) <= 0, s"$name.${side}_min ($low) must be at most $name.${side}_max ($high)")
    (low, high)
  private val (inLow, inHigh)   = bounds("input")
  private val (outLow, outHigh) = bounds("output")
  private val bounded           = inLow > Float.MinValue || inHigh < Float.MaxValue

  /** `to = clamp(weight · clamp(in))` for `n` rows of `inWidth`; `in` is left as it was. */
  def apply(in: backend.Buf, n: Int, inWidth: Int, to: backend.Buf): Unit =
    if bounded then
      backend.copy(in, 0, scratch, 0, n * inWidth)
      backend.clamp(scratch, inLow, inHigh, n * inWidth)
      backend.matmul(scratch, n)(weight -> to)
    else backend.matmul(in, n)(weight -> to)
    if outLow > Float.MinValue || outHigh < Float.MaxValue then backend.clamp(to, outLow, outHigh, n * out)
