package scallama.backend

/** Turns head vectors that were turned by their position on by a number of positions: a
  * rotary embedding turns each pair of a vector by its position times the pair's frequency,
  * and two turns add up, so a key that was stored turned by `p` and is turned by `by` here is
  * the key of position `p + by`. On the host, for the few rows a backend re-places.
  */
private[scallama] object RotaryTurn:
  /** @param x `rows * heads` head vectors of `headDim` floats, from the first element on */
  def apply(x: Array[Float], rows: Int, heads: Int, headDim: Int, frequencies: Array[Double], pairing: RopePairing, by: Int, packed: Boolean = false): Unit =
    // Undo the self-inverse Q8 basis change before RoPE and restore it afterwards.
    val rotated = packed && KvCacheType.rotatesQ8(headDim)
    if rotated then CpuQ8Kv.rotate(x, 0, rows * heads * headDim)
    val split = pairing.splitPairs(headDim)
    val lead = split.getOrElse(0)
    for i <- 0 until split.getOrElse(headDim / 2) do
      val (cos, sin) = (Math.cos(by * frequencies(i)).toFloat, Math.sin(by * frequencies(i)).toFloat)
      // The leading pairs lie `lead` apart, the others side by side (`CpuBackend.rope`).
      val (first, apart) = if i < lead then (i, lead) else (2 * i, 1)
      for vector <- 0 until rows * heads do
        val a        = vector * headDim + first
        val (xa, xb) = (x(a), x(a + apart))
        x(a) = xa * cos - xb * sin
        x(a + apart) = xa * sin + xb * cos
    if rotated then CpuQ8Kv.rotate(x, 0, rows * heads * headDim)
