package scallama

/** Learns how often the model keeps drafts of one class (`PromptLookup.Proposal`) at each
  * position a pass reaches. Measured widths compete on expected tokens per pass time,
  * including tokens from other rows.
  */
private[scallama] final class LookupGate:
  import LookupGate.*

  /** By position in a draft: drafted tokens checked there and how many the model kept.
    * Older counts fade, so the last hundred or so decide.
    */
  private val counts = DraftLength.FadingCounts(PromptLookup.Most + 1)
  /** Steps since the last draft, to count the probes. A pass is one step for each request in it. */
  private var quiet = 0L
  /** Quiet steps before the next probe. Each probe that keeps nothing doubles them.
    * A pass that checked a wrong token took a fifth longer than a step with qwen4
    * on an RTX 4080, and a third longer with a slower processor.
    */
  private var pause = Probe
  /** Whether the request has supplied any evidence of acceptance. */
  private var checked = false
  /** Drafted tokens in recent drafts, and those the model kept. Roughly the last five
    * drafts decide, so a request that starts quoting its text again can draft after a few probes.
    */
  private var drafts = 0.0
  private var held = 0.0
  /** Count of drafts that help, so every `Refresh`-th takes one token more. */
  private var paying = 0L

  def plainTurn(): Unit = quiet += 1

  /** Another request begins: its text may repeat where the one before did not. */
  def begun(): Unit = pause = Probe

  /** The model's result for a draft: `drafted` tokens were checked and the model kept
    * `held` of them, a prefix of the draft. The token after the last kept one was read and
    * rejected. The draft stops there, so no position after it was checked. Only the positions
    * the pass reached are counted: the kept prefix and the first rejection. Only a draft
    * checked by a pass resets the quiet steps.
    */
  def note(drafted: Int, held: Int): Unit =
    drafts = drafts * Recent + drafted
    this.held = this.held * Recent + held
    val heard = math.min(drafted, held + 1)
    if heard > 0 then
      if held > 0 then pause = Probe
      else if quiet >= pause then pause = (2 * pause).min(Rarest)
      quiet = 0
      checked = true
      loop(0, heard, 1)(place => counts.note(place, place < held))

  /** Expected number of tokens the model keeps from a draft of `k`. A position is
    * reached only if the model kept all before it.
    */
  def expected(k: Int): Double = counts.expected(k)

  /** Choose up to `room` rows to add. The pass yields `tokens` expected tokens across its
    * rows. A further `k` rows would add `cost(k)` times its measured duration.
    */
  def draftRows(room: Int, tokens: Double, cost: Int => Option[Double]): Option[Int] =
    quiet += 1
    if keepsLittle then Option.when(room > 0 && quiet >= pause)(1) else choose(room, tokens, cost)

  /** The request keeps too little of what it drafts for a draft to help past its periodic
    * probe, whatever the pass times say. On llama3.2:3b, prose and tool calls kept 15 and
    * 17 % and lost 2 to 6 %; edits and rag kept 41 and 44 % and gained (8 December 2026).
    */
  def keepsLittle: Boolean = drafts >= Evidence && held < MinKept * drafts

  /** A shorter match can be priced again without a second quiet pass. */
  def choose(room: Int, tokens: Double, cost: Int => Option[Double]): Option[Int] =
    if room <= 0 then None
    else
      val measured = (1 to room).flatMap(k => cost(k).map(share => k -> (1 + share)))
      def rate(k: Int, time: Double) = (tokens + expected(k)) / time
      val best = measured.foldLeft(0 -> tokens) { case (winner, (k, time)) =>
        val score = rate(k, time)
        if score > winner._2 then k -> score else winner
      }
      // Try the width next to the best one. When plain wins, one more row can
      // make the first extra row's cost worthwhile. If a measured wider draft
      // lost to a shorter one, do not extend it just because it beats plain.
      val beyond = measured.lastOption.collect {
        case (k, time) if k < room && (k == best._1 || best._1 == 0 && k == 1) &&
            rate(k + 1, time) > best._2 => k + 1
      }
      beyond.orElse(Option.when(best._1 > 0)(refreshed(best._1, room))).orElse(trial(measured.nonEmpty))

  /** Every `Refresh`-th draft that helps gets one token more. A pass may have been timed
    * while experts were missing from the card. What the model keeps at that position is
    * not known until a draft reaches it.
    */
  private def refreshed(best: Int, room: Int): Int =
    paying += 1
    if paying % Refresh == 0 then (best + 1).min(room) else best

  /** A trial with no timed width leaves one plain turn after a check. A request
    * rejected often waits for its periodic probe, even before samples price a width.
    */
  private def trial(timed: Boolean): Option[Int] =
    if timed then Option.when(quiet >= pause)(1)
    else if checked && quiet == 1 then None
    else if checked && expected(1) <= PriorRow then Option.when(quiet >= pause)(1)
    else Some(1)

private object LookupGate:
  /** What one drafted token is worth before any check, in kept tokens: one kept of two
    * tried. An untimed trial continues only while the model's result beats it.
    */
  val PriorRow = DraftLength.PriorKept / DraftLength.PriorTried

  /** Quiet steps between two trials of a draft, and the most after trials that kept nothing. */
  val Probe  = 16
  val Rarest = 128

  /** Every `Refresh`-th draft retries the next longer one. */
  val Refresh = 16

  /** The share of drafted tokens a request must keep to go on drafting beyond its probes. */
  val MinKept = 0.3

  /** The share of old counts left by each new draft. */
  val Recent = 0.8

  /** Recent drafted tokens before the share is read. */
  val Evidence = 4.0
