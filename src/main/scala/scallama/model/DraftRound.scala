package scallama.model

import scallama.sampling.{Acceptance, Distribution, Sampler}
import scala.annotation.tailrec

/** A target check and the part of it that remains after the answer takes its tokens. */
private[scallama] object DraftRound:
  /** The accepted proposals and any correction. After replaying `known` tokens,
    * the pass reads a pending input unless the previous pass saved its scores.
    */
  final case class CheckResult(kept: Vector[Int], correction: Option[Int], known: Int = 0, pending: Boolean = true):
    /** The generator takes a whole round at once. A stop token counts as accepted
      * if proposed, but stays outside the target cache.
      */
    def consume(stop: Set[Int]): Decision =
      val terminal = kept.lastOption.exists(stop)
      Decision(this, kept.length, if terminal then kept.length - 1 else kept.length, ended = terminal || correction.exists(stop))

  /** Lengths count proposals only. Consumption includes a terminal token. The target
    * rewinds before that token and can go further back to a recurrent checkpoint.
    */
  final case class Decision(result: CheckResult, consumed: Int, retained: Int, ended: Boolean):
    def accepted: Int = result.kept.length
    def retainedRows: Int = result.known + (if result.pending then 1 else 0) + retained
    /** What remains if the reader stops after `taken` tokens of this round.
      * A correction or bonus follows the proposals and does not count toward them.
      */
    def stopped(taken: Int): Decision =
      copy(consumed = consumed.min(taken), retained = retained.min(taken), ended = true)

    def replay: Array[Input] =
      if ended then Array.empty[Input] else Input.tokens(result.kept.slice(retained, consumed).toArray)

  /** Read the target distribution only through the first disagreement. A split
    * model records each comparison before the sampler draws a correction.
    */
  def check(sampler: Sampler, count: Int, target: Int => Distribution, known: Int = 0, pending: Boolean = true,
      note: (Int, Boolean) => Unit = (_, _) => ())(token: Int => Int, from: Int => Option[Distribution]): CheckResult =
    @tailrec def next(i: Int): CheckResult =
      if i == count then CheckResult(Vector.tabulate(i)(token), None, known, pending)
      else
        val p = target(i)
        val correction = from(i) match
          case None =>
            val missed = Acceptance.matching(token(i), sampler.draw(p))
            note(i, missed.isEmpty)
            missed
          case Some(q) => Acceptance.sampled(sampler, token(i), p, q)(accepted => note(i, accepted))
        correction match
          case None => next(i + 1)
          case replacement => CheckResult(Vector.tabulate(i)(token), replacement, known, pending)
    next(0)
