package scallama

import scallama.model.Transformer
import java.util.Arrays
import scala.collection.mutable

/** How long the assistant's drafts are for several requests, chosen in use, from
  * what the device and text show.
  *
  * A draft of `k` tokens for each of `m` requests makes the pass that checks them `m·k` rows
  * longer. A serial assistant takes `k` steps, a block assistant one pass and up to `k`
  * selection steps. Each request gets the drafted tokens the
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
  * For a serial assistant an untimed length is tried before the others, the shortest first,
  * and no longer one once a length promises less than the one before it: where drafts of one
  * lose to none, drafts of two and three are not tried (with eight requests each trial is a
  * pass of eight more rows). Once in `Refresh` choices the length next to the best is taken,
  * so that what was timed long ago is timed again: a context that grows makes every pass
  * longer.
  *
  * A draft may end before its length, where the proposer is not sure enough of the next token
  * (`Proposer.minConfidence`). That token counts as one the model did not keep. The round counts
  * as one of the length that was allowed, whatever its rows, so `round(r, k)` is the mean over
  * drafts that end early as often as the text makes them.
  */
private[scallama] final class DraftLength:
  import DraftLength.*

  private val timings = mutable.Map.empty[Round, Timing].withDefaultValue(Timing())
  /** How many lengths were chosen for each mix of requests. It says when another length is tried again. */
  private val choices = mutable.Map.empty[Work, Long].withDefaultValue(0L)
  /** By position in a draft: drafted tokens checked there and how many the model kept. Older counts fade. */
  private val counts = FadingCounts(Transformer.MaxLogitRows)
  /** The same for drafts that are computed at once. */
  private val block = BlockCounts(Transformer.MaxLogitRows)
  private val widths = mutable.Map.empty[Work, Int].withDefaultValue(0)
  private val lastDraft = mutable.Map.empty[Work, (Long, Int)].withDefaultValue((0L, 0))

  /** A new text keeps the device timings but supplies its own acceptance rates. */
  def endBlockText(): Unit = block.clear()

  /** Requests that went without a single proposal since it lost (`tryPair`). */
  private val rested = mutable.Map.empty[Work, Int].withDefaultValue(0)
  // The expected round. Admission or retirement breaks it.
  private var awaited = Option.empty[Awaited]

  def invalidate(): Unit = awaited = None

  /** Expects a round whose proposal began at `start` and whose pass reads `rows` rows. */
  def await(round: Round, rows: Int, start: Long): Unit = awaited = Some(Awaited(round, rows, start))

  /** When a check stops between recurrent checkpoints, its next pass repeats accepted
    * rows before taking one ordinary step. Charge the excess over that step to the check.
    */
  def replay(rows: Int, dense: Boolean, end: Long, pending: Int): Unit =
    awaited = awaited.filter(_.matches(rows, dense)).map(_.copy(rows = pending, checked = Some(end)))

  /** Close the round after its results are consumed, just before proposing again. */
  def finish(rows: Int, dense: Boolean, end: Long, steps: Boolean = true): Unit =
    for expected <- awaited if expected.matches(rows, dense) && steps == expected.checked.isEmpty do
      val elapsed = expected.checked.fold(end - expected.start) { checked =>
        val plain = timings(Round(expected.round.work, 0)).measured
        val extra = plain.fold(0L)(step => (end - checked - step.toLong).max(0L))
        checked - expected.start + extra
      }
      passed(expected.round, elapsed)
    invalidate()

  def passed(round: Round, nanos: Long): Unit =
    // Discard stalls early, then average the remaining plain trials before comparing.
    val trials = if round.length == 0 && widths.contains(round.work) then PlainTrials / 2 else Trials
    timings(round) = timings(round).observe(nanos, trials = trials)

  /** The model checked the token drafted at `place` of a draft and kept it or not; all before it were kept. */
  def checked(place: Int, wasKept: Boolean): Unit =
    counts.note(place, wasKept)
    block.note(place, wasKept)

  /** The draft length for this workload, up to the available room.
    *
    * @param whole whether the proposer computes a draft of any length at once (`Proposer.whole`)
    */
  def choose(work: Work, most: Int, whole: Boolean = false): Int =
    if work.lanes <= 0 || most <= 0 then 0
    else if whole then ofBlock(work, most)
    else
      val refresh = refreshes(work)
      def known(k: Int) = isKnown(work, k)
      def rate(k: Int) = promised(work, k)
      // Stop at the first length that promises less than the one before it.
      val worth = (1 to most).find(k => known(k) && known(k - 1) && rate(k) < rate(k - 1)).getOrElse(most)
      (0 to worth).find(!known(_)).getOrElse {
        val best = (0 to worth).maxBy(rate)
        if !refresh then best
        else if choices(work) / Refresh % 2 == 0 && best < most then best + 1
        else if best > 0 then best - 1
        else 1
      }

  /** The tokens a nanosecond of the best length that has been timed. */
  def best(work: Work): Option[Double] =
    val kept = if widths.contains(work) then block.expected else counts.expected
    timings.keysIterator.filter(_.work == work).map(_.length).filter(isKnown(work, _)).map(promised(work, _, kept)).maxOption

  /** Whether a single proposal is taken in this round: 1, or 0 for a round without. Its first rounds
    * run code that is not warm yet, and a few checks say little about a text. So ordinary decode is
    * timed first, and then `PairTrial` rounds are drafted before the two are compared.
    */
  def choosePair(work: Work): Int =
    if !isKnown(work, 0) then 0 else if !isPairTried(work) then 1 else choose(work, 1)

  /** For a single proposal, distinguish a measured loss from a trial of ordinary decode. */
  def prefersPlain(work: Work): Boolean =
    isKnown(work, 0) && isPairTried(work) && promised(work, 1) <= promised(work, 0)

  /** A head that must follow the whole prompt cannot rejoin an answer halfway through.
    * After a loss `PairRest` eligible requests go without it. The next text may be easier to guess,
    * so the one after them starts anew, with nothing known of the times and the checks before.
    */
  def tryPair(work: Work): Boolean =
    if !prefersPlain(work) then true
    else if rested(work) < PairRest then
      rested(work) += 1
      false
    else
      rested.remove(work): Unit
      timings.remove(Round(work, 0)): Unit
      timings.remove(Round(work, 1)): Unit
      counts.clear()
      true

  private def isPairTried(work: Work): Boolean = timings(Round(work, 1)).count >= PairTrial

  /** Counts a choice, and says whether it is one to time a neighbour of the best length again. */
  private def refreshes(work: Work): Boolean =
    choices(work) += 1
    choices(work) % Refresh == 0

  private def isKnown(work: Work, length: Int): Boolean = timings(Round(work, length)).measured.isDefined

  /** Tokens per nanosecond that a timed length promises. */
  private def promised(work: Work, length: Int, expected: Int => Double = counts.expected): Double =
    (work.others + work.lanes * (1 + expected(length))) / timings(Round(work, length)).nanos

  /** Blocks share a fixed cost but can still have a serial head. A longer block may pay
    * when a short one loses. Compare several widths with ordinary steps and keep timing
    * those steps even when the winner is far from zero. A shrinking answer should not
    * start a fresh trial for every number of tokens left.
    */
  private def ofBlock(work: Work, most: Int): Int =
    val refresh = refreshes(work)
    widths(work) = widths(work).max(most)
    val lengths = blockLengths(widths(work)).takeWhile(_ <= most)
    val (last, width) = lastDraft(work)
    val since = choices(work) - last
    val plain = timings(Round(work, 0))
    def time(k: Int) = timings(Round(work, k))
    // While every first proposal has failed, space the initial trials too. The last
    // block bought just one token. Use the same allowance as for later probes.
    def waitFor(loss: Double) = since < math.ceil(loss * 100).toLong.max(BlockProbe)
    def resting = block.rejectedAll && time(width).count > 0 &&
      (plain.count < PlainTrials || waitFor(time(width).nanos / plain.nanos - 1))
    // After the first checks one timing per width is enough to compare.
    def needsTrial(k: Int) = time(k).count == 0 || block.fresh && !isKnown(work, k)
    val chosen = if resting then 0 else lengths.findLast(needsTrial).getOrElse {
      def rate(k: Int) = promised(work, k, block.expected)
      val best = lengths.tail.maxBy(rate)
      if plain.count < PlainTrials then 0
      else if block.fresh then best
      else if rate(best) <= rate(0) then
        // A probe of one can never discover a gain that needs several positions.
        val extra = time(best).nanos / plain.nanos - 1
        // Spend at most one plain step in a hundred on the expected loss of probes.
        val lost = extra - work.lanes * block.expected(best) / (work.lanes + work.others)
        if waitFor(lost) then 0 else best
      else if refresh then 0
      else if choices(work) % Refresh == Refresh / 2 then
        lengths.tail.filter(_ != best).maxByOption(rate).getOrElse(best)
      else best
    }
    if chosen > 0 then lastDraft(work) = (choices(work), chosen)
    else block.forget()
    chosen

private[scallama] object DraftLength:
  /** How many requests may draft, how many only decode, and whether the target returns every logit. */
  final case class Work(lanes: Int, others: Int, dense: Boolean)
  final case class Round(work: Work, length: Int)
  /** @param rows what its pass reads: a draft may have ended before the length of the round */
  private final case class Awaited(round: Round, rows: Int, start: Long, checked: Option[Long] = None):
    def matches(n: Int, dense: Boolean): Boolean = rows == n && round.work.dense == dense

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
    def observe(elapsed: Long, now: Long = 0, trials: Int = Trials): Timing =
      val weight = if now - at >= LookupGate.Refresh then 0.5 else Latest
      val mean =
        if count == 0 then elapsed.toDouble
        else if count < trials then nanos.min(elapsed.toDouble)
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

    def clear(): Unit =
      Arrays.fill(tried, PriorTried)
      Arrays.fill(kept, PriorKept)

    /** Expected number of tokens kept from a draft of `k`. A position is reached only if all before it were kept. */
    def expected(k: Int): Double =
      (0 until k).scanLeft(1.0)((reaches, place) => reaches * kept(place) / tried(place)).tail.sum

  /** Checks of drafts that are computed at once. Such a draft may be long, and in a text that is easy
    * to guess, a position nobody drafted yet is about as sure as the one before it. So the share kept at
    * a position starts from the share before it. The first starts from one of two. While
    * drafts rest, the same weight fades with each ordinary step.
    */
  final class BlockCounts(places: Int):
    private val tried = Array.fill(places)(0.0)
    private val kept  = Array.fill(places)(0.0)

    def note(place: Int, wasKept: Boolean): Unit =
      tried(place) = tried(place) * Fading + 1
      kept(place) = kept(place) * Fading + (if wasKept then 1 else 0)

    def fresh: Boolean = tried(0) == 0
    def rejectedAll: Boolean = !fresh && kept(0) == 0
    def clear(): Unit =
      Arrays.fill(tried, 0.0)
      Arrays.fill(kept, 0.0)

    /** A run of ordinary steps supplies no new evidence. Give the next probe more weight. */
    def forget(): Unit = loop(places) { i =>
      tried(i) *= Fading
      kept(i) *= Fading
    }

    /** Expected number of tokens kept from a draft of `k`. */
    def expected(k: Int): Double =
      val shares = (0 until k).scanLeft(PriorKept / PriorTried) { (before, place) =>
        // The first position has no preceding checks to draw on.
        val prior = if place == 0 then PriorTried else BlockPrior
        (kept(place) + prior * before) / (tried(place) + prior)
      }.tail
      shares.scanLeft(1.0)(_ * _).tail.sum

  /** Do not judge ordinary steps by just the first pair after a run of checks. */
  val PlainTrials = 6
  val BlockProbe = 32

  /** The share kept before a position counts as this many checks of it. */
  val BlockPrior = 12.0

  /** The lengths that are tried of a block of `most` tokens: none, 1, 2, 4 and so on, and all of it. */
  def blockLengths(most: Int): Seq[Int] = 0 +: Iterator.iterate(1)(_ * 2).takeWhile(_ < most).toSeq :+ most

  /** Rounds of a length that are timed before its time is believed. */
  val Trials = 2

  /** Rounds with a single proposal before it is compared with ordinary decode, about a third of a
    * second on a fast card. After two rounds of a cold start Qwen4's layer was ruled out on a
    * Quadro RTX 8000 where it writes code 1.2 times as fast.
    */
  val PairTrial = 32

  /** Requests that go without a single proposal after it lost. A trial costs the reading of one
    * prompt by the head and `PairTrial` rounds, so it can come back soon.
    */
  val PairRest = 3

  /** One choice in so many times another length again, one next to the best. */
  val Refresh = 64
