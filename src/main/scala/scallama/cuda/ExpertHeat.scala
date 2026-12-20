package scallama.cuda

import scala.collection.mutable

/** One equal-byte pool. The engine thread owns the counts, the rankings and the published
  * slot addresses. A copy in progress belongs to neither ranking.
  */
private[cuda] final class ExpertHeat(count: Int, seed: IndexedSeq[Int], val period: Int, initial: Option[Array[Double]] = None):
  import ExpertHeat.Move
  require(period > 0 && seed.distinct.size == seed.size)
  private val scores = initial.fold(new Array[Double](count))(_.clone())
  require(scores.length == count)
  def counts: Array[Double] = scores.map(_ / window.unit)
  // All scores use this common unit. Doubling it halves every count without rebuilding
  // a 12,000-expert ranking on the token that ends an ageing period.
  private case class Window(unit: Double, misses: Double)
  private var window = Window(1.0, (scores.sum - seed.iterator.map(scores).sum).max(0.0))
  private val vacant = mutable.Queue.empty[Int] // reusable after an interrupted foreground upload
  private val places = Array.fill(count)(-1)
  // Lowest score first. On a tie a lower expert index has priority.
  private val ranked = scores.clone()
  private given Ordering[Int] = Ordering.fromLessThan((a, b) => ranked(a) < ranked(b) || (ranked(a) == ranked(b) && a > b))
  private val resident = mutable.TreeSet.empty[Int]
  private val outside = mutable.TreeSet.from(0 until count)

  seed.zipWithIndex.foreach { (e, slot) =>
    outside -= e
    places(e) = slot
    resident += e
  }

  def residentAt(e: Int): Boolean = places(e) >= 0
  def slot(e: Int): Option[Int] = Option.when(places(e) >= 0)(places(e))

  def observe(e: Int, amount: Double): Unit =
    // Resident keys can only grow between ages. Repair their lower bounds when
    // choosing a victim, so a layer of hits only increments its counters.
    val outsider = places(e) < 0 && outside.remove(e)
    scores(e) += amount * window.unit
    if outsider then
      ranked(e) = scores(e)
      outside += e

  def missed(amount: Double): Unit = window = window.copy(misses = window.misses + amount)

  @scala.annotation.tailrec
  private def coldest(held: Int => Boolean): Option[Int] =
    val next = resident.iterator.find(e => !held(e))
    next match
      case Some(e) if ranked(e) != scores(e) =>
        resident -= e
        ranked(e) = scores(e)
        resident += e
        coldest(held)
      case _ => next

  /** Over the observation window, a pool offered M misses could turn over M / capacity
    * times. Price the candidate's surplus uses over one such lifetime. A uniform pass
    * supplies a finite miss-rate estimate before there is any history.
    */
  def admit(e: Int, uses: Int, uploadCost: Double, priorMisses: Double, canStage: Boolean, held: Int => Boolean)(copy: Int => Unit): Unit =
    // Costs are multiples of one CPU use. If staging fits, it bounds the cost
    // of bypassing the pool now and the value of avoiding a future miss.
    val missCost = if canStage then uploadCost.min(1.0) else 1.0
    val bypass = if canStage then uploadCost.min(uses.toDouble) else uses.toDouble
    def pays(gain: Double): Boolean =
      val netUses = gain / window.unit * seed.size / (priorMisses + window.misses)
      uploadCost < bypass + netUses * missCost
    // On a busy pool even an empty slot would seldom pay. Avoid walking its ranking.
    if !residentAt(e) && pays(scores(e)) && outside.contains(e) then
      val victim = if vacant.nonEmpty then None else coldest(held)
      if vacant.nonEmpty || victim.exists(old => pays(scores(e) - scores(old))) then
        victim.foreach { old =>
          vacant.enqueue(places(old))
          resident -= old
          places(old) = -1
          ranked(old) = scores(old)
          outside += old
        }
        // A failed write can invalidate the old weights. Its slot stays vacant,
        // and the candidate stays outside until a whole upload succeeds.
        copy(vacant.head)
        outside -= e
        places(e) = vacant.dequeue()
        ranked(e) = scores(e)
        resident += e

  def age(): Unit =
    window = Window(window.unit * 2, window.misses / 2)
    if Math.getExponent(window.unit) >= java.lang.Double.MAX_EXPONENT / 2 then
      // Rebase before overflow. Very old unequal scores can now round to the same zero.
      val hot = resident.toArray
      val cold = outside.toArray
      resident.clear()
      outside.clear()
      scallama.loop(scores.length) { i =>
        scores(i) /= window.unit
        ranked(i) = scores(i)
      }
      window = window.copy(unit = 1.0)
      resident ++= hot
      outside ++= cold

  def candidate: Option[Move] = for
    old <- coldest(_ => false)
    fresh <- outside.lastOption
    gain = (scores(fresh) - scores(old)) / window.unit if gain > 0
  yield Move(old, fresh, places(old), gain)

  /** No subsequent layer can read the old address after the copy is issued. */
  def withdraw(move: Move): Unit =
    resident -= move.old
    outside -= move.fresh
    places(move.old) = -1
    ranked(move.old) = scores(move.old)
    outside += move.old

  def publish(move: Move): Unit =
    places(move.fresh) = move.slot
    ranked(move.fresh) = scores(move.fresh)
    resident += move.fresh

  def abandon(move: Move): Unit =
    // A failed transfer may still own its slot, but the expert can compete for another.
    ranked(move.fresh) = scores(move.fresh)
    outside += move.fresh

private[cuda] object ExpertHeat:
  final case class Move(old: Int, fresh: Int, slot: Int, gain: Double)
  def period(experts: Int, used: Int): Int = 4 * Math.ceilDiv(experts, used)
