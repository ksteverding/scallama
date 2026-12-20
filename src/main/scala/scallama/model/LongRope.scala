package scallama.model

/** Phi's long-context checkpoints were trained with two sets of divisors of the rotary
  * frequencies, which the file holds as tensors: one for texts up to `originalContext`
  * positions (all ones in the files seen), one for longer texts, which slows each frequency
  * by a searched factor (LongRoPE). In both cases the components of queries and keys that
  * turn are multiplied by `gain`, so their part of the dot product by its square; the
  * components that do not turn (Phi 4 Mini turns 96 of a head's 128) keep their size.
  *
  * Microsoft's code chooses the set by the length of the text at hand and computes every
  * position anew; an engine that keeps keys cannot change the set under the keys it has kept.
  * So the set is chosen for a conversation as a whole, by the most positions it may reach
  * (llama.cpp chooses so too): where the engine chooses the context it takes the first set's
  * stretch, which is the regime the model answers best in, and a context asked for beyond it
  * runs on the second set from the first position.
  *
  * @param stored the gain the file states; without one it follows from the two contexts
  */
final case class LongRope(originalContext: Int, trainedContext: Int, stored: Option[Float]):
  require(originalContext > 1 && trainedContext > 0, "invalid contexts of long rotary positions")

  require(stored.forall(g => g > 0 && g.isFinite), "LongRoPE attn_factor must be positive and finite")

  val gain: Double = stored.fold {
    val stretch = trainedContext.toDouble / originalContext
    if stretch <= 1 then 1.0 else Math.sqrt(1 + Math.log(stretch) / Math.log(originalContext))
  }(_.toDouble)

  /** Whether a conversation of up to `positions` positions runs on the second set. */
  def long(positions: Int): Boolean = positions > originalContext

  /** The tensor holding the divisors for such a conversation. */
  def divisors(positions: Int): String = if long(positions) then LongRope.Long else LongRope.Short

object LongRope:
  private[model] def sessionCapacity(rope: Option[LongRope], selected: Int, capacity: Int): Int =
    require(rope.forall(r => r.long(selected) || !r.long(capacity)), s"session capacity $capacity exceeds the short LongRoPE regime selected for this transformer")
    capacity

  val Short = "rope_factors_short.weight"
  val Long  = "rope_factors_long.weight"
