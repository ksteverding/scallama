package scallama

/** A fast product may use different operand precision and reduction order
  * at different batch sizes. Both vectors are normalized by the encoder.
  */
trait EncoderChecks extends munit.Assertions:
  def sameEmbedding(alone: Seq[Double], packed: Seq[Double], fast: Boolean, clue: String): Unit =
    assertEquals(alone.size, packed.size, clue)
    if !fast then assertEquals(alone, packed, clue)
    else
      def squared(v: Seq[Double]) = v.iterator.map(x => x * x).sum
      val cos = alone.lazyZip(packed).map(_ * _).sum / math.sqrt(squared(alone) * squared(packed))
      val delta = alone.lazyZip(packed).map((a, b) => math.abs(a - b)).max
      assert(cos >= 0.99999 && delta <= 0.001, s"$clue alone/packed cosine=$cos max component difference=$delta")
