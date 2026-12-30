package scallama

import scallama.model.Transformer
import scala.collection.mutable

/** How long the assistant's drafts are for several requests, chosen in use, from
  * what the device and text show.
  *
  * A draft of `k` tokens for each of `m` requests makes the pass that checks them `m·k` rows
  * longer and costs `k` steps of the assistant. It gives each request the drafted tokens the
  * model keeps, which are those before the first it rejects. So the tokens a second that a
  * length promises are
  *
  * {{{
  * (others + m · (1 + a1 + a1·a2 + … + a1·…·ak)) / round(others + m · (1 + k), k)
  * }}}
  *
  * where `ai` is the share of drafted tokens kept at position `i` among those that got that
  * far, and `round(r, k)` the time from the end of one pass to the end of the next for `r`
  * rows with drafts of `k`. The time includes proposing, verifying and consuming results.
  * Each assistant sequence count and target output mode has its own timings. (A pass and the
  * steps alone were timed at first. On an RTX 4090 with eight requests, the choice was 10%
  * slower than doing without: what the host does between two passes is hidden behind the
  * device's work where a step is launched early, before the host reaches it, and not where
  * drafts are checked.) The share and the time are measured as work goes, each a mean
  * where the latest counts most. Neither is a fixed number for a card or a model. Where a
  * few more rows cost little (as many as go with one reading of the weights), long drafts
  * help. Where a pass of that many rows takes another route, they may not help. For a text
  * the assistant guesses badly, nothing is drafted.
  *
  * A length whose round has not been timed is tried before the others, the shortest first,
  * and no longer one once a length promises less than the one before it: where drafts of one
  * lose to none, drafts of two and three are not tried (with eight requests each trial is a
  * pass of eight more rows). Once in `Refresh` choices the length next to the best is taken,
  * so that what was timed long ago is timed again: a context that grows makes every pass
  * longer. Repeated trials cut short by the confidence gate wait for that refresh too.
  */
private[scallama] final class DraftLength:
  import DraftLength.*

  private val timings = mutable.Map.empty[Round, Timing].withDefaultValue(Timing())
  /** Trials in a row that were cut short before a full draft. */
  private val shortTrials = mutable.Map.empty[Round, Int].withDefaultValue(0)
  /** How many lengths were chosen for each mix of requests. It says when another length is tried again. */
  private val choices = mutable.Map.empty[Work, Long].withDefaultValue(0L)
  /** By position in a draft: drafted tokens checked there and how many the model kept. Older counts fade. */
  private val counts = FadingCounts(Transformer.MaxLogitRows)
  // The expected round and when its proposal began. Admission or retirement breaks the round.
  private var awaited = Option.empty[(Round, Long)]

  def invalidate(): Unit = awaited = None

  def await(round: Round, start: Long): Unit = awaited = Some(round -> start)

  /** Close the round after its results are consumed, just before proposing again. */
  def finish(rows: Int, dense: Boolean, end: Long): Unit =
    for (round, start) <- awaited if round.rows == rows && round.work.dense == dense do passed(round, end - start)
    invalidate()

  def passed(round: Round, nanos: Long): Unit = timings(round) = timings(round).observe(nanos)

  def attempted(round: Round, full: Boolean): Unit =
    if full then shortTrials.remove(round): Unit else shortTrials(round) += 1

  /** The model checked the token drafted at `place` of a draft and kept it or not; all before it were kept. */
  def checked(place: Int, wasKept: Boolean): Unit = counts.note(place, wasKept)

  /** The draft length for this workload, up to the available room. */
  def choose(work: Work, most: Int): Int =
    if work.lanes <= 0 || most <= 0 then 0
    else
      choices(work) += 1
      val refresh = choices(work) % Refresh == 0
      def known(k: Int) = timings(Round(work, k)).measured.isDefined
      def rate(k: Int) = (work.others + work.lanes * (1 + counts.expected(k))) / timings(Round(work, k)).nanos
      val blocked = (1 to most).find(k => shortTrials(Round(work, k)) >= Trials)
      val limit = blocked.fold(most)(_ - 1)
      if refresh && blocked.isDefined then limit + 1
      else
        // Stop at the first length that promises less than the one before it.
        val worth = (1 to limit).find(k => known(k) && known(k - 1) && rate(k) < rate(k - 1)).getOrElse(limit)
        (0 to worth).find(!known(_)).getOrElse {
          val best = (0 to worth).maxBy(rate)
          if !refresh then best
          else if choices(work) / Refresh % 2 == 0 && best < limit then best + 1
          else if best > 0 then best - 1
          else Math.min(1, limit)
        }

private[scallama] object DraftLength:
  /** How many requests may draft, how many only decode, and whether the target returns every logit. */
  final case class Work(lanes: Int, others: Int, dense: Boolean)
  final case class Round(work: Work, length: Int):
    def rows: Int = work.others + work.lanes * (1 + length)

  /** The mean time of one kind of round or pass, where the latest counts most.
    *
    * Other things can delay a round, such as garbage collection or another program on the card.
    * Such a time says nothing about the draft length: among the first trials the least time counts, and
    * later no round counts for more than `Stall` times the mean. Otherwise one slow trial
    * would keep a length that helps at rest for hundreds of rounds, until enough refreshes
    * outweigh it.
    *
    * @param at when it was last measured, by the clock that `observe` is given
    */
  final case class Timing(count: Int = 0, nanos: Double = 0, at: Long = 0):
    /** @param now a count of what is measured: if `LookupGate.Refresh` or more measurements went by
      *   since the last, this one counts as much as all before it. If omitted, no measurement is old.
      */
    def observe(elapsed: Long, now: Long = 0): Timing =
      val weight = if now - at >= LookupGate.Refresh then 0.5 else Latest
      val mean =
        if count == 0 then elapsed.toDouble
        else if count < Trials then nanos.min(elapsed.toDouble)
        else nanos + (elapsed.toDouble.min(Stall * nanos) - nanos) * weight.max(1.0 / (count + 1))
      Timing(count + 1, mean, now)
    def measured: Option[Double] = Option.when(count >= Trials)(nanos)

  /** How much the latest measurement counts in a mean, once there are more than a few. */
  val Latest = 0.2

  /** A round counts for at most this many times the mean. */
  val Stall = 2.0

  /** How much of an earlier check remains when another is counted: the last hundred or so decide. */
  val Fading = 0.99

  /** Before any check, every position counts as one kept of two. */
  val PriorTried = 2.0
  val PriorKept  = 1.0

  /** Drafted tokens checked and kept by position in a draft. Earlier checks fade (`Fading`). */
  final class FadingCounts(places: Int):
    private val tried = Array.fill(places)(PriorTried)
    private val kept  = Array.fill(places)(PriorKept)

    def note(place: Int, wasKept: Boolean): Unit =
      tried(place) = tried(place) * Fading + 1
      kept(place) = kept(place) * Fading + (if wasKept then 1 else 0)

    /** Expected number of tokens kept from a draft of `k`. A position is reached only if all before it were kept. */
    def expected(k: Int): Double =
      (0 until k).scanLeft(1.0)((reaches, place) => reaches * kept(place) / tried(place)).tail.sum

  /** Rounds of a length that are timed before its time is believed. */
  val Trials = 2

  /** One choice in so many times another length again: one next to the best, or the length
    * whose trials were cut short.
    */
  val Refresh = 64
