package scallama.model

import scallama.median
import scallama.backend.TrialConditions
import scallama.sampling.Sampler
import java.util.concurrent.CompletableFuture
import java.util.concurrent.atomic.AtomicBoolean

private[scallama] object DenseDraftCost:
  /** A time in ns that is measured once. A later measurement does not replace it, and until there is one an estimate is used. */
  private final class Once:
    private val time = new CompletableFuture[Double]
    def set(ns: Double): Unit = time.complete(ns): Unit
    def getOrElse(estimate: Double): Double = time.getNow(estimate)

  // After warmup the median can discard a slow pass. The sample count is chosen, not measured.
  private inline val Samples = 3

  // A displacing draft may also slow every single-row step while proposals are paused.
  // Reserve at most two plain steps for this over the entire usable context.
  val QuietAllowance = 2
  def fitsQuiet(single: Double, plain: Double, positions: Int): Boolean =
    (single - plain) * positions <= QuietAllowance * plain

  /** A correction or bonus is delivered after the accepted prefix. */
  def delivered(limit: Int)(chance: Int => Double): IndexedSeq[Double] =
    val reach = (0 until limit).scanLeft(1.0)((survival, i) => survival * chance(i))
    reach.scanLeft(0.0)(_ + _).tail

  private def sample(session: Transformer#Session)(pass: => Long): TrialConditions.Result[Double] =
    TrialConditions.assessed(() => session.keys.backend.trialReading) {
      pass
      Seq.fill(Samples)(pass).median.toDouble
    }(_ => false)

  def stepTime(session: Transformer#Session, id: Int): TrialConditions.Result[Double] =
    require(session.position == 0)
    val input = Array(Input.token(id))
    def pass(): Long =
      session.truncate(0)
      val start = System.nanoTime()
      val logits = session.eval(input)
      Sampler.probability(logits, scallama.argMax(logits))
      (System.nanoTime() - start).max(1L)
    try sample(session)(pass())
    finally session.truncate(0): Unit

/** Times in ns, including the target layers displaced by the draft. An accepted draft also
  * delivers the target's already computed next token. A rejection delivers a correction instead.
  * Both give the leading one token in the expected yield.
  */
private[scallama] final case class DenseDraftCost(verify: Int => Double, alone: Double, step: Double, sameFamily: Boolean = true, lanes: Int = 1):
  private val measured = DenseDraftCost.Once()
  private val rejected = new AtomicBoolean
  def rejectTrial(): Unit = rejected.set(true)
  def reliable: Boolean = !rejected.get()
  private val announced = new AtomicBoolean
  private val ordinary = DenseDraftCost.Once()
  val agreement: Double = if sameFamily then 0.75 else 0.5
  private val profiles = scala.collection.mutable.Map.empty[Option[Int], DenseDraftGate.Profile]
  private[model] def gate(top: Option[Int]): DenseDraftGate = DenseDraftGate(this, profiles.getOrElseUpdate(top, DenseDraftGate.Profile()))
  def singleRowTime(ns: Long): Unit = ordinary.set(ns.toDouble)
  def paired: Double = checkedWidths.getOrElse(1, ordinary.getOrElse(target(1)))
  private val reference = DenseDraftCost.Once()
  def unpaired(ns: Double): Unit = reference.set(ns)
  def plain(actual: Double): Double = actual.min((reference.getOrElse(alone + paired - target(1)) + actual - paired).max(1))
  private val checkedWidths = scala.collection.mutable.Map.empty[Int, Double]
  private val proposals = scala.collection.mutable.Map.empty[Int, Double]
  private[model] def checked(n: Int): Boolean = checkedWidths.contains(n)
  private[model] def verified(n: Int, nanos: Double): Unit = checkedWidths(n) = nanos
  private[model] def proposed(k: Int, nanos: Double): Unit =
    proposals(k) = nanos
    measured.set(nanos / k)
  private[model] def sample(session: Transformer#Session)(work: => Long): Double =
    use(DenseDraftCost.sample(session)(work))
  def pays(limit: Int, positions: Int): Boolean =
    val baseline = plain(paired)
    limit > 0 && DenseDraftCost.fitsQuiet(paired, baseline, positions) && perToken(bestWidth(limit)) < baseline
  def estimate(n: Int, actual: Double): Double =
    checkedWidths.get(n).fold(target(n) - target(1) + actual)(_ - paired + actual).max(1)

  /** Measures the draft length with the best estimated time per token, with complete greedy
    * verification passes. If another length is best after that, it is measured too.
    */
  def checkWidths(session: Transformer#Session, limit: Int): Unit =
    val last = limit.min(session.contextSize - 1)
    @scala.annotation.tailrec def check(): Unit =
      val n = bestWidth(last) + 1
      if !checkedWidths.contains(n) then
        val ids = Array.tabulate(n)(_ % session.vocabulary)
        def pass() =
          session.truncate(0)
          val start = System.nanoTime()
          session.evalEachTop(ids, 1, decode = true)
          (System.nanoTime() - start).max(1L)
        checkedWidths(n) = use(DenseDraftCost.sample(session)(pass()))
        check()
    if last > 0 then check()
  private def announce(line: => String): Unit = if announced.compareAndSet(false, true) then Console.err.println(line)
  def quiet(plain: Double, observed: Double): Unit = announce(
    f"Dense draft paused (observed ${observed / 1e6}%.1f ms/token, plain ${plain / 1e6}%.1f ms/token). Probing after ${DenseDraftGate.FirstProbe} positions.")
  def limited(balance: Double, plain: Double): Unit = announce(
    f"Dense draft paused (no verification fits the remaining ${balance.max(0) / 1e6}%.1f ms, plain ${plain / 1e6}%.1f ms/token).")
  def draftNanos: Double = measured.getOrElse(step)
  private lazy val targets = Vector.tabulate(Transformer.MaxLogitRows)(i => verify(i + 1))
  def target(n: Int): Double = targets(n - 1)

  /** Replaces the estimated time of a draft step by a measured one.
    *
    * Of a candidate only the file's header is known. Once the draft model is loaded, this times
    * real steps, including the projection to the vocabulary, and leaves the session empty.
    */
  def measure(session: Transformer#Session, id: Int): Unit =
    measured.set(use(DenseDraftCost.stepTime(session, id)))

  private def use(time: TrialConditions.Result[Double]): Double =
    if !time.keep then rejectTrial()
    time.value

  def yieldAt(k: Int, accept: Double): Double =
    DenseDraftCost.delivered(k)(_ => accept).last

  def best(limit: Int, accept: Double, round: Int => Double): Int =
    val tokens = DenseDraftCost.delivered(limit)(_ => accept)
    (1 to limit).maxBy(k => tokens(k) / round(k))

  def round(k: Int): Double = estimate(k + 1, paired) + proposals.getOrElse(k, draftNanos * k)
  def bestWidth(limit: Int): Int = best(limit, agreement, round)
  def perToken(k: Int): Double = round(k) / yieldAt(k, agreement)

  def threshold(limit: Int): Option[Double] =
    def pays(p: Double) =
      val k = best(limit, p, round)
      yieldAt(k, p) * plain(paired) > round(k)
    @scala.annotation.tailrec def search(lo: Double, hi: Double, remaining: Int): Double =
      if remaining == 0 then hi
      else
        val mid = (lo + hi) / 2
        if pays(mid) then search(lo, mid, remaining - 1) else search(mid, hi, remaining - 1)
    Option.when(limit > 0 && pays(1))(search(0.0, 1.0, remaining = 24))
