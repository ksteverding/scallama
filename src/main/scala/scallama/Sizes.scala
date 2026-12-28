package scallama

private[scallama] object Sizes:
  /** Round a size up to a whole number of units, including the final partial one. */
  inline def aligned(bytes: Long, unit: Long): Long = Math.multiplyExact(Math.ceilDiv(bytes, unit), unit)

  def rgbSize(width: Int, height: Int): Int = Math.multiplyExact(Math.multiplyExact(width, height), 3)

  /** Report the dimensions in the caller's terms when an array or buffer would overflow. */
  inline def product(left: Int, right: Int)(inline message: => String): Int =
    try Math.multiplyExact(left, right)
    catch case _: ArithmeticException => throw IllegalArgumentException(message)
