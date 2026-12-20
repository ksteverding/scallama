package scallama.model

import scallama.Top
import SpeculativeGenerator.{Burst, Stats}
import scallama.sampling.{Distribution, Sampler}
import scala.annotation.tailrec
import scala.collection.mutable

/** An assistant bound to one target session. Each burst starts from a normalized target
  * hidden row. The assistant advances its own hidden state with each token embedding and
  * reads the same committed target KV throughout the burst.
  */
private[scallama] trait NativeDraft:
  def seed(row: Int): Unit
  def logits(token: Int): Array[Float]
  def top(token: Int, k: Int): Top = Top.of(logits(token), k)

private[scallama] object NativeSpeculation:
  /** Evaluates the reusable prompt suffix and streams verified bursts on demand. The caller
    * owns the session until it exhausts or abandons the iterator.
    */
  def tokens(
      target: Transformer#Session,
      draft: NativeDraft,
      prompt: Array[Int],
      sampler: Sampler,
      maxTokens: Int,
      stop: Set[Int],
      draftLength: Int,
      minConfidence: Double,
      stats: SpeculativeGenerator.Stats,
      includeStop: Boolean = false,
  ): Iterator[Int] =
    val result = bursts(target, draft, prompt, sampler, maxTokens, stop, draftLength, minConfidence, stats).flatMap(_.counted(stats))
    if includeStop then result else result.takeWhile(id => !stop(id))

  def bursts(target: Transformer#Session, draft: NativeDraft, prompt: Array[Int], sampler: Sampler,
      maxTokens: Int, stop: Set[Int], draftLength: Int, minConfidence: Double, stats: Stats): Iterator[Burst] =
    require(prompt.nonEmpty, "prompt is empty")
    require(draftLength >= 1, "draft length must be positive")
    Rounds(target, draft, prompt, sampler, maxTokens, stop, draftLength, minConfidence, stats).bursts

  private final class Rounds(
      target: Transformer#Session,
      draft: NativeDraft,
      prompt: Array[Int],
      sampler: Sampler,
      maxTokens: Int,
      stop: Set[Int],
      draftLength: Int,
      minConfidence: Double,
      stats: SpeculativeGenerator.Stats,
  ):
    // On entry to a burst the last token of history is pending. Everything before it is
    // committed in the target, and the seed row is the hidden state at that last KV position.
    private val history = mutable.ArrayBuffer.from(prompt)
    private val limit   = Math.min(maxTokens, target.contextSize - prompt.length)
    private def remaining = limit - (history.length - prompt.length)

    def bursts: Iterator[Burst] =
      val inputs = Input.tokens(prompt)
      val shared = target.truncate(Math.min(target.commonPrefix(inputs), prompt.length - 1))
      val logits = target.eval(inputs.drop(shared))
      if remaining <= 0 || !target.capacity.roomForNext then Iterator.empty
      else
        val first = sampler.sample(logits)
        val initial = Iterator.single(Burst(Vector(first), 0))
        if stop(first) then initial
        else
          history += first
          initial ++ Iterator.unfold(Option(0))(_.filter(_ => remaining > 0).map(round))

    private def propose(token: Int): Option[(Int, Distribution)] = sampler.few match
      case Some(k) if minConfidence <= 0 =>
        val q = sampler.distribution(draft.top(token, k))
        Some((sampler.draw(q), q))
      case _ => SpeculativeGenerator.proposal(draft.logits(token), sampler, minConfidence)

    /** Target distribution after each input. Only rows through the first rejection are read
      * by the sampler, but every hidden row can seed the next burst.
      */
    private def verify(inputs: Array[Int]): Int => Distribution = sampler.few match
      case Some(k) =>
        val rows = stats.verifying(target.evalEachTop(inputs, k))
        i => sampler.distribution(rows(i))
      case None =>
        val rows = stats.verifying(target.evalEach(inputs))
        i => sampler.distribution(rows(i))

    /** Removes the rejected suffix and locates the hidden row behind the retained prefix.
      * An evicted prefix needs a replay, whose final hidden is in row zero.
      */
    private def rewind(row: Int): Int =
      val kept = target.truncate(history.length)
      if kept == history.length then row
      else
        stats.verifying(target.eval(Input.tokens(history.drop(kept).toArray))): Unit
        0

    /** A correction or a bonus is sampled by the target and becomes the next pending input. */
    private def pending(token: Int, row: Int): Option[Int] =
      history += token
      Option.unless(stop(token))(row)

    private def round(seedRow: Int): (Burst, Option[Int]) =
      val before = history.length
      val count = target.capacity.proposalRoom(1, remaining.min(draftLength).min(Transformer.MaxLogitRows - 1))
      val proposals = if count == 0 then Vector.empty else stats.proposing {
        draft.seed(seedRow)
        Iterator.unfold(Option(history.last)) { input =>
          scallama.EmbeddingCancellation.check()
          input.flatMap(propose).map { proposal => (proposal, Option.unless(stop(proposal._1))(proposal._1)) }
        }.take(count).toVector
      }
      if proposals.length < count then target.capacity.keepReserved(1 + proposals.length)
      stats.drafted += proposals.length
      val inputs = Array(history.last) ++ proposals.map(_._1)
      val targetAt = verify(inputs)

      def checked(accepted: Int, next: Option[Int]) = (Burst(history.view.drop(before).toVector, accepted), next)

      @tailrec
      def check(i: Int): (Burst, Option[Int]) =
        if i == proposals.length then
          checked(i, Option.when(remaining > 0 && target.capacity.roomForNext)(sampler.draw(targetAt(i))).flatMap(pending(_, i)))
        else
          val (token, q) = proposals(i)
          val p = targetAt(i)
          if sampler.uniform() * q.prob(token) < p.prob(token) then
            if stop(token) then
              checked(i + 1, pending(token, rewind(i)))
            else
              history += token
              check(i + 1)
          else checked(i, pending(sampler.drawExcess(p, q), rewind(i)))

      check(0)
