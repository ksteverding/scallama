package scallama.backend

import scallama.MulAdd

/** Full-page softmax has non-positive arguments. It rounds x/log(2) to an integer n,
  * approximates exp(x - n log(2)) by its sixth-degree Taylor polynomial, then multiplies by
  * 2^n. `AttentionVectors` evaluates the same float operations in each SIMD lane.
  */
private[backend] object AttentionExp:
  inline val Log2E = 1.4426950408889634f
  inline val MinusLn2 = -0.6931471805599453f
  // At this bias, the distance between two adjacent floats is one. The low bits of the rounded
  // sum encode n, including negative n in two's complement.
  inline val Bias = 12582912f
  // Form 2^(n+24) as a normal float even when the final weight is subnormal.
  inline val ExponentBias = 127 + 24
  inline val Down = 1f / 16777216f
  inline val Min = -104f // exp(-104) already rounds to float zero

  def apply(delta: Float): Float =
    val x = Math.max(delta, Min)
    val rounded = MulAdd(x, Log2E, Bias)
    val r = MulAdd(rounded - Bias, MinusLn2, x)
    val scale = java.lang.Float.intBitsToFloat((java.lang.Float.floatToRawIntBits(rounded) + ExponentBias) << 23)
    val fifth = MulAdd(r, 1f / 720, 1f / 120)
    val fourth = MulAdd(r, fifth, 1f / 24)
    val third = MulAdd(r, fourth, 1f / 6)
    val second = MulAdd(r, third, 0.5f)
    val first = MulAdd(r, second, 1f)
    MulAdd(r, first, 1f) * scale * Down
