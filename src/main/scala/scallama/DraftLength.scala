package scallama

import scallama.model.Transformer
import scala.collection.mutable

/** How long the bursts are that the assistant drafts for several requests: chosen at work,
  * from what this device and this text show.
  *
  * A burst of `k` tokens for each of `m` requests makes the pass that checks them `m·k` rows
  * longer and costs `k` steps of the assistant. It gives each request the drafted tokens the
  * model keeps, which are those before the first it does not. So the tokens a second that a
  * length promises are
  *
  * {{{
  * (others + m · (1 + a1 + a1·a2 + … + a1·…·ak)) / round(others + m · (1 + k), k)
  * }}}
  *
  * where `ai` is the share of the drafted tokens kept at place `i` among those that got so
  * far, and `round(r, k)` the time from the end of one pass to the end of the next, of `r`
  * rows with bursts of `k`. The clock includes proposing, verifying and consuming the
  * verdicts. Each assistant lane count and target output mode has its own timings. (A pass
  * and the steps alone were timed at first, and on an RTX 4090 with eight requests the
  * choice was 10% behind doing without: what the host does between two passes
  * is hidden behind the device's work where a step is given to it ahead, and is not where
  * drafts are checked.) Both are measured here as the work goes, each a mean in which
  * what came last counts most. None of them is a card's or a model's number: where a
  * few more rows cost little (as many as go with one reading of the weights), long bursts
  * pay; where a pass of that many rows goes another way, they may not; and for a text the
  * assistant guesses badly, nothing is drafted.
  *
  * A length whose round has not been timed is tried before the others, the shortest first,
  * and no longer one once a length has promised less than the one before it: where bursts of
  * one lose to none, bursts of two and three are not tried (with eight requests each such
  * trial is a pass of eight more rows). Once in `Refresh` choices the length beside the best
  * is taken, so that what was timed long ago is timed again: a context that grows makes
  * every pass longer. Repeated trials cut short by the confidence gate wait for that refresh too.
  */
private[scallama] final class DraftLength:
  import DraftLength.*

  private val timings = mutable.Map.empty[Round, Timing].withDefaultValue(Timing())
  /** Consecutive trials cut short before a full burst, and the refresh cadence for this mix of requests. */
  private val shortTrials = mutable.Map.empty[Round, Int].withDefaultValue(0)
  private val choices = mutable.Map.empty[Work, Long].withDefaultValue(0L)
  /** By place in a burst: the drafted tokens that were checked there and those of them that were kept, old ones fading. */
  private val counts = FadingCounts(Transformer.MaxLogitRows)
  // The expected pass and when proposing for it began. Admission or retirement breaks the round.
  private var awaited = Option.empty[(Round, Long)]

  def invalidate(): Unit = awaited = None

  def await(round: Round, start: Long): Unit = awaited = Some(round -> start)

  /** Close the round after its verdicts have been consumed, just before proposing again. */
  def finish(rows: Int, dense: Boolean, end: Long): Unit =
    for (round, start) <- awaited if round.rows == rows && round.work.dense == dense do passed(round, end - start)
    invalidate()

  def passed(round: Round, nanos: Long): Unit = timings(round) = timings(round).observe(nanos)

  def attempted(round: Round, full: Boolean): Unit =
    if full then shortTrials.remove(round): Unit else shortTrials(round) += 1

  /** The model checked the token drafted at `place` of a burst (the tokens before it kept), and kept it or not. */
  def checked(place: Int, wasKept: Boolean): Unit = counts.note(place, wasKept)

  /** The burst length for this workload, up to the available room. */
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
        // The lengths up to the first that promises less than the one before it.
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

  /** The mean time of one kind of round or pass, in which what came last counts most.
    *
    * What holds a round up beside its own work, such as a collection of garbage or another program on the
    * card, says nothing of its length: of the first trials the least counts, and later no round for more
    * than `Stall` times the mean. One held-up trial would else keep a length that pays at rest for hundreds
    * of rounds, until enough refreshes have outweighed it.
    *
    * @param at when it was measured last, by the clock that `observe` is given
    */
  final case class Timing(count: Int = 0, nanos: Double = 0, at: Long = 0):
    /** @param now a count of what is measured: where `LookupGate.Refresh` or more went by since the last measurement, this one
      *   is worth as much as all before it. Without one no measurement is old.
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

  /** How many times the mean one round counts for at most. */
  val Stall = 2.0

  /** What is left of an earlier check of a drafted token when another is counted: the last hundred or so decide. */
  val Fading = 0.99

  /** Before any token was checked, every place counts as one kept of two. */
  val PriorTried = 2.0
  val PriorKept  = 1.0

  /** Checked and kept drafted tokens by place in a burst. An earlier check fades (`Fading`). */
  final class FadingCounts(places: Int):
    private val tried = Array.fill(places)(PriorTried)
    private val kept  = Array.fill(places)(PriorKept)

    def note(place: Int, wasKept: Boolean): Unit =
      tried(place) = tried(place) * Fading + 1
      kept(place) = kept(place) * Fading + (if wasKept then 1 else 0)

    /** Tokens of a burst of `k` that can be expected to be kept: a place is reached only where every place before it was kept. */
    def expected(k: Int): Double =
      (0 until k).scanLeft(1.0)((reaches, place) => reaches * kept(place) / tried(place)).tail.sum

  /** Rounds of a length that are timed before its time is believed. */
  val Trials = 2

  /** One choice in so many takes the length beside the best, to time it again. */
  val Refresh = 64
