package scallama.model

import scala.collection.mutable
import scallama.{DraftLength, EngineOptions}

private[model] object DenseDraftGate:
  /** The most time one request may lose to speculation, counted in plain steps of the target alone.
    * A pass can take longer than estimated and overrun this. After that no further trial follows.
    */
  val Allowance = 6
  private val Window = 8
  private val MinRounds = 6
  // Wait this many positions after a loss before trying again. Chosen, not measured.
  val FirstProbe = 4
  // How many checks the prior counts as before the first results come in. Chosen, not measured.
  private inline val PriorChecks = 8

  /** Agreement at a position is conditional on reaching it. The counts, step times and target
    * widths can inform another request that uses the same output format.
    */
  final class Checks:
    private val seen = new Array[Double](Transformer.MaxLogitRows)
    private val kept = new Array[Double](seen.length)
    def places: Int = seen.takeWhile(_ > 0).length
    def update(i: Int, accepted: Boolean): Unit =
      seen(i) = seen(i) * DraftLength.Fading + 1
      kept(i) = kept(i) * DraftLength.Fading + (if accepted then 1 else 0)
    def chance(i: Int, prior: Double): Double = (kept(i) + PriorChecks * prior) / (seen(i) + PriorChecks)

  final class Profile:
    val all = Checks()
    private val high = Checks()
    private val low = Checks()
    val passed = mutable.Map.empty[Int, Double]
    val steps = mutable.ArrayDeque.empty[Long]
    def band(p: Double): Checks = if p >= EngineOptions.DefaultDraftConfidence then high else low

  private final case class Paid(position: Int, nanos: Long, tokens: Int)

private[model] final class DenseDraftGate(cost: DenseDraftCost, profile: DenseDraftGate.Profile = DenseDraftGate.Profile()):
  import DenseDraftGate.*
  import profile.*

  // A fresh request has its own spending and pause history, even when it inherits timings.
  private val recent = mutable.ArrayDeque.empty[Paid]
  private var debt = 0.0
  private var spacing = 0
  private val singleton = cost.paired
  private val plain = cost.plain(singleton)
  private def remaining = Allowance * plain - debt
  private def single = passed.getOrElse(1, singleton)
  private def baseline = cost.plain(single)
  private def step = if steps.isEmpty then cost.draftNanos else steps.sum.toDouble / steps.size
  private def target(k: Int) = passed.getOrElse(k + 1, cost.estimate(k + 1, single))
  private def time(k: Int): Double = target(k) + k * step

  def checked(i: Int, accepted: Boolean, confidence: Option[Double] = None): Unit =
    all.update(i, accepted)
    confidence.foreach(p => band(p).update(i, accepted))

  def proposed(nanos: Long): Unit =
    if steps.size == Transformer.MaxLogitRows then steps.removeHead(): Unit
    steps.append(nanos): Unit

  def verified(n: Int, nanos: Long): Unit =
    passed.updateWith(n)(p => Some(p.fold(nanos.toDouble)(old => (old + nanos) / 2))): Unit

  private def choose(limit: Int, confidence: IndexedSeq[Double], price: Int => Double, widths: Seq[Int]): Int =
    val tokens = DenseDraftCost.delivered(limit) { i =>
      val prior = all.chance(i, cost.agreement)
      confidence.lift(i).fold(prior)(p => band(p).chance(i, (prior + p) / 2))
    }
    widths.maxBy(k => tokens(k) / (if k == 0 then baseline else price(k)))

  def width(affordable: Seq[Int]): Int =
    choose(affordable.last, Vector.empty, time, 0 +: affordable)

  private def frontier(limit: Int): Int =
    // Some routes get cheaper with a wider batch. The frontier reaches the cheapest payable width
    // even when a narrower width could lose with every proposed token accepted.
    val viable = (1 to limit).filter(k => time(k) < (1 + k) * baseline)
    val first = viable.minByOption(time).getOrElse(1)
    (all.places + 2).max(first).min(limit)

  private def affordable(limit: Int) = (1 to limit).filter(time(_) <= remaining)
  private def trial(limit: Int, confidence: IndexedSeq[Double], widths: Seq[Int]): Int =
    val viable = widths.filter(k => time(k) < (1 + k) * baseline)
    choose(limit, confidence, time, if viable.isEmpty then widths else viable)
  def probing: Boolean = spacing > 0

  def start(limit: Int, position: Int, greedy: Boolean): Int =
    val widths = affordable(frontier(limit))
    if widths.isEmpty then
      if limit > 0 then cost.limited(remaining, plain)
      0
    else if probing then
      if position - recent.last.position >= spacing then widths.head else 0
    else
      val best = width(widths)
      if best == 0 && recent.lastOption.exists(p => position - p.position < 2) then 0
      else if greedy then widths.last
      else if best == 0 then trial(widths.last, Vector.empty, widths) else best

  /** With no evidence yet about the later text, this has the target check a draft even when the
    * forecast made at load prefers plain steps. Greedy confidence can shorten the draft.
    */
  def lookahead(limit: Int, confidence: IndexedSeq[Double], elapsed: Long): Int =
    val widths = affordable(limit).filter(k => elapsed + (k - confidence.size).max(0) * step + target(k) <= remaining)
    if widths.isEmpty then 0 else trial(limit, confidence, widths)

  def verify(confidence: IndexedSeq[Double], elapsed: Long): Int =
    val n = confidence.size
    val widths = (1 to n).filter(k => target(k) + elapsed <= remaining)
    if widths.isEmpty then 0
    else choose(n, confidence, target, if probing || recent.size < MinRounds then widths else 0 +: widths)

  /** Keeps the common draft KV. If catching up all the missing inputs would spend the trial
    * allowance, it conditions the proposer on the retained prefix and an affordable suffix. The
    * target still judges the actual draft distribution.
    */
  def catchup(limit: Int, missing: Int): Int =
    val reserved = affordable(limit).map(time).maxOption.getOrElse(single)
    ((remaining - reserved).max(0) / step.max(1)).toInt.min(missing)

  def completed(position: Int, nanos: Long, delivered: Int, accepted: Int): Unit =
    debt = (debt + nanos - singleton * delivered).max(0)
    if probing && accepted > 0 then
      spacing = 0
      recent.clear()
    else if probing then spacing = (2 * spacing).min(DraftLength.Refresh)
    if recent.size == Window then recent.removeHead(): Unit
    recent.append(Paid(position, nanos, delivered))
    if !probing && recent.size >= MinRounds && position + delivered - recent.head.position >= Window then
      val observed = recent.map(_.nanos.toDouble).sum / recent.map(_.tokens).sum.max(1)
      if observed >= baseline then
        spacing = FirstProbe
        cost.quiet(baseline, observed)
