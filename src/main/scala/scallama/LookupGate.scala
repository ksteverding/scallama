package scallama

/** Acceptance is learned for one class of proposals (`PromptLookup.Proposal`) and per reached
  * position. Measured widths compete on expected tokens per pass time, including tokens
  * supplied by the other lanes.
  */
private[scallama] final class LookupGate:
  import LookupGate.*

  /** By place in a burst: the drafted tokens checked there and those of them the model
    * kept, old ones fading — the last hundred or so decide.
    */
  private val counts = DraftLength.FadingCounts(PromptLookup.Most + 1)
  /** Steps gone by without a burst, to count the probes. A pass is a step of each request in it. */
  private var quiet = 0L
  /** The quiet steps before the next probe. Each probe that keeps nothing doubles them: a pass that also checked one
    * wrong token took a fifth longer than a step with qwen4 on an RTX 4080, a third longer beside a slower processor.
    */
  private var pause = Probe
  /** Whether the request has supplied any evidence of acceptance. */
  private var checked = false
  /** Drafted tokens of the request's recent bursts and those the model kept: the last five
    * bursts or so decide, so a request that turns to quoting drafts again after a few probes.
    */
  private var drafts = 0.0
  private var held = 0.0
  /** Bursts chosen because they pay, to count those that take one token more. */
  private var paying = 0L

  def plainTurn(): Unit = quiet += 1

  /** Another request begins: its text may repeat where the one before did not. */
  def begun(): Unit = pause = Probe

  /** The model's word on a burst: `drafted` tokens were checked, and it kept `held` of
    * them, a prefix of the burst (the token after the last kept one was read and
    * rejected; the burst stops there, so no place behind it was checked). Only the
    * places the pass reached are counted — the kept prefix and the first rejection —
    * and a burst a pass checked is the only thing that spends the quiet steps.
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

  /** The tokens the model can be expected to keep of a burst of `k`: each place is
    * reached only where every place before it was kept.
    */
  def expected(k: Int): Double = counts.expected(k)

  /** Choose up to `room` rows. The pass already yields `tokens` expected tokens across
    * its lanes. A further `k` rows would add `cost(k)` times its measured duration.
    */
  def burst(room: Int, tokens: Double, cost: Int => Option[Double]): Option[Int] =
    quiet += 1
    if keepsLittle then Option.when(room > 0 && quiet >= pause)(1) else choose(room, tokens, cost)

  /** The request keeps too little of what it drafts for a burst to pay beyond its periodic
    * probe, whatever the pass times say: prose and tool calls kept 15 and 17 % on llama3.2:3b
    * and lost 2 to 6 %, edits and rag kept 41 and 44 % and gained (8 December 2026).
    */
  def keepsLittle: Boolean = drafts >= Evidence && held < MinKept * drafts

  /** A shorter match can be repriced without counting a second quiet pass. */
  def choose(room: Int, tokens: Double, cost: Int => Option[Double]): Option[Int] =
    if room <= 0 then None
    else
      val measured = (1 to room).flatMap(k => cost(k).map(share => k -> (1 + share)))
      def rate(k: Int, time: Double) = (tokens + expected(k)) / time
      val best = measured.foldLeft(0 -> tokens) { case (winner, (k, time)) =>
        val score = rate(k, time)
        if score > winner._2 then k -> score else winner
      }
      // Try the neighbour of the best width. Where plain wins, one more row can
      // amortize the first extra row's cost. Once a measured wider burst has lost
      // to a shorter one, do not keep extending it on the strength of beating plain.
      val beyond = measured.lastOption.collect {
        case (k, time) if k < room && (k == best._1 || best._1 == 0 && k == 1) &&
            rate(k + 1, time) > best._2 => k + 1
      }
      beyond.orElse(Option.when(best._1 > 0)(refreshed(best._1, room))).orElse(trial(measured.nonEmpty))

  /** Once in `Refresh` bursts that pay, one token more: how long such a pass takes may have been measured while
    * experts were still missing from the card, and what the model keeps at that place is not known before one is there.
    */
  private def refreshed(best: Int, room: Int): Int =
    paying += 1
    if paying % Refresh == 0 then (best + 1).min(room) else best

  /** A checked cold trial leaves one plain turn. A rejection-heavy request waits for
    * its periodic probe even before enough timing samples exist to price a width.
    */
  private def trial(timed: Boolean): Option[Int] =
    if timed then Option.when(quiet >= pause)(1)
    else if checked && quiet == 1 then None
    else if checked && expected(1) <= PriorRow then Option.when(quiet >= pause)(1)
    else Some(1)

private object LookupGate:
  /** What a drafted token was worth before any was checked, in kept tokens: one kept of
    * two tried. A cold trial keeps coming only while the model's word beats it.
    */
  val PriorRow = DraftLength.PriorKept / DraftLength.PriorTried

  /** Steps of quiet between two trials of a burst, and the most of them after trials that kept nothing. */
  val Probe  = 16
  val Rarest = 128

  /** One burst in so many tries the next longer one again. */
  val Refresh = 16

  /** The share of drafted tokens a request must keep to go on drafting beyond its probes. */
  val MinKept = 0.3

  /** How much of the recent share each burst leaves. */
  val Recent = 0.8

  /** Recent drafted tokens before the share is read. */
  val Evidence = 4.0
