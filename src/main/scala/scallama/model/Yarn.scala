package scallama.model

/** GPT-OSS extends the original context by interpolating the slow rotary frequencies.
  * The transition is linear between one and 32 full revolutions in the original window.
  * Its endpoints are fractional rotary-pair indices.
  */
final case class Yarn(factor: Float, originalContext: Int):
  require(factor >= 1 && factor.isFinite && originalContext > 0, "invalid YaRN scale or original context")
  val concentration: Double = 1 + 0.1 * Math.log(factor)

  private[model] def frequency(unscaled: Double, pair: Int, width: Int, base: Float): Double =
    def boundary(turns: Int) = width * Math.log(originalContext / (2 * Math.PI * turns)) / (2 * Math.log(base))
    val fast = boundary(32)
    val slow = boundary(1)
    val mix = Math.clamp((pair - fast) / (slow - fast), 0.0, 1.0)
    unscaled * (1 - mix + mix / factor)
