package scallama

import scallama.model.Transformer
import java.util.Arrays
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
  /** Requests that went without a single proposal since it lost (`tryPair`). */
  private val rested = mutable.Map.empty[Work, Int].withDefaultValue(0)
  // The expected round. Admission or retirement breaks it.
  private var awaited = Option.empty[Awaited]

  def invalidate(): Unit = awaited = None

  /** Expects a round whose proposal began at `start` and whose pass reads `rows` rows. */
  def await(round: Round, rows: Int, start: Long): Unit = awaited = Some(Awaited(round, rows, start))

  /** Close the round after its results are consumed, just before proposing again. */
  def finish(rows: Int, dense: Boolean, end: Long): Unit =
    for expected <- awaited if expected.rows == rows && expected.round.work.dense == dense do passed(expected.round, end - expected.start)
    invalidate()

  def passed(round: Round, nanos: Long): Unit = timings(round) = timings(round).observe(nanos)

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
  def best(work: Work): Option[Double] = timings.keysIterator.filter(_.work == work).map(_.length).filter(isKnown(work, _)).map(promised(work, _)).maxOption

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

  /** The length of a draft that costs the same whatever its length. A long one can pay where a
    * short one does not, so a few lengths up to the longest are timed and compared. A text that is
    * hard to guess ends the drafts, and then no check shows when it turns easy. So what the checks
    * said is forgotten with time, until a draft is worth a try again.
    */
  private def ofBlock(work: Work, most: Int): Int =
    block.forget()
    val refresh = refreshes(work)
    val lengths = blockLengths(most)
    lengths.findLast(!isKnown(work, _)).getOrElse {
      val best = lengths.filter(isKnown(work, _)).maxByOption(promised(work, _, block.expected)).fold(0)(lengths.indexOf(_))
      if !refresh then lengths(best)
      else if choices(work) / Refresh % 2 == 0 then lengths((best + 1).min(lengths.length - 1))
      else lengths((best - 1).max(0))
    }

private[scallama] object DraftLength:
  /** How many requests may draft, how many only decode, and whether the target returns every logit. */
  final case class Work(lanes: Int, others: Int, dense: Boolean)
  final case class Round(work: Work, length: Int)
  /** @param rows what its pass reads: a draft may have ended before the length of the round */
  private final case class Awaited(round: Round, rows: Int, start: Long)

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

    def clear(): Unit =
      Arrays.fill(tried, PriorTried)
      Arrays.fill(kept, PriorKept)

    /** Expected number of tokens kept from a draft of `k`. A position is reached only if all before it were kept. */
    def expected(k: Int): Double =
      (0 until k).scanLeft(1.0)((reaches, place) => reaches * kept(place) / tried(place)).tail.sum

  /** Checks of drafts that are computed at once. Such a draft may be long, and in a text that is easy
    * to guess, a position nobody drafted yet is about as sure as the one before it. So the share kept at
    * a position starts from the share before it, not from one of two. Older checks fade sooner than in
    * `FadingCounts`, since a draft that is too long costs only the rows of its check.
    */
  final class BlockCounts(places: Int):
    private val tried = Array.fill(places)(0.0)
    private val kept  = Array.fill(places)(0.0)

    def note(place: Int, wasKept: Boolean): Unit =
      tried(place) = tried(place) * BlockFading + 1
      kept(place) = kept(place) * BlockFading + (if wasKept then 1 else 0)

    /** Every choice takes a little from what earlier checks said (`ofBlock`). */
    def forget(): Unit = loop(places) { i =>
      tried(i) *= BlockMemory
      kept(i) *= BlockMemory
    }

    /** Expected number of tokens kept from a draft of `k`. */
    def expected(k: Int): Double =
      val shares = (0 until k).scanLeft(PriorKept / PriorTried) { (before, place) =>
        (kept(place) + BlockPrior * before) / (tried(place) + BlockPrior)
      }.tail
      shares.scanLeft(1.0)(_ * _).tail.sum

  /** How much of an earlier check of a block remains when another is counted: the last twenty or so decide. */
  val BlockFading = 0.95

  /** How much of all checks of blocks remains at each choice, so that drafts come back soon after a hard passage. */
  val BlockMemory = 0.985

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
