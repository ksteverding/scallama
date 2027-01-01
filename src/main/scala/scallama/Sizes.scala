package scallama

private[scallama] object Sizes:
  /** Round a size up to a whole number of units, including the final partial one. */
  inline def aligned(bytes: Long, unit: Long): Long = Math.multiplyExact(Math.ceilDiv(bytes, unit), unit)

  /** The number of elements of a buffer with these dimensions. A product that no Int holds is an
    * error here: unchecked it would allocate a small buffer that is then written past its end.
    */
  inline def elements(rows: Int, width: Int): Int = Math.multiplyExact(rows, width)
  inline def elements(count: Int, rows: Int, width: Int): Int = Math.multiplyExact(Math.multiplyExact(count, rows), width)

  def rgbSize(width: Int, height: Int): Int = Math.multiplyExact(Math.multiplyExact(width, height), 3)

  /** Report the dimensions in the caller's terms when an array or buffer would overflow. */
  inline def product(left: Int, right: Int)(inline message: => String): Int =
    try Math.multiplyExact(left, right)
    catch case _: ArithmeticException => throw IllegalArgumentException(message)
