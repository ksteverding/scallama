package scallama.backend

/** Rotates head vectors that already carry a rotation for their position by a number of
  * positions. A rotary embedding rotates each pair of a vector by its position times the
  * frequency of that pair. Two rotations add up, so a key stored rotated by `p` and rotated
  * by `by` here is the key of position `p + by`. This runs on the host, for the few rows that
  * a backend moves to another position.
  */
private[scallama] object ApplyRotation:
  /** @param x `rows * heads` head vectors of `headDim` floats, starting at the first element of `x` */
  def apply(x: Array[Float], rows: Int, heads: Int, headDim: Int, frequencies: Array[Double], pairing: RopePairing, by: Int, packed: Boolean = false): Unit =
    // Undo the Q8 basis change (which is its own inverse) before RoPE, then apply it again afterwards.
    val rotated = packed && KvCacheType.rotatesQ8(headDim)
    if rotated then CpuQ8Kv.rotate(x, 0, rows * heads * headDim)
    val split = pairing.splitPairs(headDim)
    val lead = split.getOrElse(0)
    for i <- 0 until split.getOrElse(headDim / 2) do
      val (cos, sin) = (Math.cos(by * frequencies(i)).toFloat, Math.sin(by * frequencies(i)).toFloat)
      // The leading pairs sit `lead` elements apart; the others sit next to each other (`CpuBackend.rope`).
      val (first, apart) = if i < lead then (i, lead) else (2 * i, 1)
      for vector <- 0 until rows * heads do
        val a        = vector * headDim + first
        val (xa, xb) = (x(a), x(a + apart))
        x(a) = xa * cos - xb * sin
        x(a + apart) = xa * sin + xb * cos
    if rotated then CpuQ8Kv.rotate(x, 0, rows * heads * headDim)
