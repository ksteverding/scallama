package scallama.cuda

import scala.collection.mutable

/** Use counts for one pool of experts that all have the same byte size. The engine thread
  * owns the counts, the rankings and the published expert slot addresses. An expert being
  * copied is in neither ranking.
  */
private[cuda] final class ExpertUses(count: Int, seed: IndexedSeq[Int], val period: Int, initial: Option[Array[Double]] = None):
  import ExpertUses.Move
  require(period > 0 && seed.distinct.size == seed.size)
  private val scores = initial.fold(new Array[Double](count))(_.clone())
  require(scores.length == count)
  def counts: Array[Double] = scores.map(_ / window.unit)
  // All scores use this common unit. Doubling the unit halves every count without
  // rebuilding a 12,000-expert ranking on the token that ends an ageing period.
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

  /** Whether every expert is here. */
  def whole: Boolean = resident.size == count
  /** Counts every change of where an expert is. */
  private var moves = 0L
  def changes: Long = moves
  private def put(e: Int, slot: Int): Unit =
    moves += 1
    places(e) = slot

  /** Expert slots that hold an expert or wait for one. An expert slot used by a copy in progress
    * is not counted.
    */
  private def slots: Int = resident.size + vacant.size

  /** The share of all uses for each expert that is not resident, the most used first. */
  def outsiders: Iterator[Double] =
    val all = scores.sum
    if all > 0 then outside.toArray.reverseIterator.map(scores(_) / all) else Iterator.empty

  def widen(slot: Int): Unit = vacant.enqueue(slot)

  /** Copies experts that are not resident into the vacant expert slots, in `order`, and says how
    * many.
    */
  def fill(order: Seq[Int])(copy: Seq[(Int, Int)] => Unit): Int =
    val fresh = order.iterator.filter(outside.contains).take(vacant.size).toVector
    fresh.grouped(ExpertUses.Filling).foreach { some =>
      copy(some.zip(vacant))
      some.foreach(e => enter(e, vacant.dequeue()))
    }
    fresh.size

  /** Takes the expert slots `gone` away. It considers their experts from most used to least
    * used. An expert that is more used than the least used expert left takes the expert slot of
    * that least used expert (`move` copies from one expert slot to another). In this way the pool
    * keeps its most used experts whichever expert slots go. All of those experts are outside the
    * pool before the first copy: if one copy fails, no expert is found in an expert slot that is
    * gone.
    */
  def retire(gone: Set[Int])(move: (Int, Int) => Unit): Unit =
    vacant.filterInPlace(!gone(_))
    val leaving = resident.iterator.filter(e => gone(places(e))).toVector.sortBy(e => -scores(e)).map(e => e -> places(e))
    leaving.foreach((e, _) => leave(e))
    leaving.foreach { (e, from) =>
      if vacant.isEmpty then coldest(_ => false).filter(scores(_) < scores(e)).foreach(evict)
      vacant.headOption.foreach { to =>
        move(from, to)
        enter(e, vacant.dequeue())
      }
    }

  private def leave(e: Int): Unit =
    resident -= e
    put(e, -1)
    ranked(e) = scores(e)
    outside += e

  private def evict(e: Int): Unit =
    vacant.enqueue(places(e))
    leave(e)

  private def enter(e: Int, slot: Int): Unit =
    outside -= e
    put(e, slot)
    ranked(e) = scores(e)
    resident += e

  def score(e: Int): Double = scores(e)
  def residentAt(e: Int): Boolean = places(e) >= 0
  def slot(e: Int): Option[Int] = Option.when(places(e) >= 0)(places(e))

  def observe(e: Int, amount: Double): Unit =
    // The scores of resident experts can only grow between calls to `age`. Their ordering
    // is repaired when a victim is chosen, so a layer's hits only increment the counters.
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
    * times. Estimate the value of the candidate's extra uses over one such lifetime. A uniform
    * pass supplies a finite miss-rate estimate before there is any history.
    */
  def admit(e: Int, uses: Int, uploadCost: Double, priorMisses: Double, canStage: Boolean, held: Int => Boolean)(copy: Int => Unit): Unit =
    // Costs are measured in units of one CPU use. When staging fits, the upload cost caps
    // both the cost of bypassing the pool now and the value of avoiding a future miss.
    val missCost = if canStage then uploadCost.min(1.0) else 1.0
    val bypass = if canStage then uploadCost.min(uses.toDouble) else uses.toDouble
    def pays(gain: Double): Boolean =
      val netUses = gain / window.unit * slots / (priorMisses + window.misses)
      uploadCost < bypass + netUses * missCost
    // In a busy pool, even an empty expert slot would rarely be worth it. Avoid scanning
    // the ranking.
    if !residentAt(e) && pays(scores(e)) && outside.contains(e) then
      val victim = if vacant.nonEmpty then None else coldest(held)
      if vacant.nonEmpty || victim.exists(old => pays(scores(e) - scores(old))) then
        victim.foreach(evict)
        // A failed write can invalidate the old weights. Its expert slot stays vacant,
        // and the candidate stays outside the pool until a whole upload succeeds.
        copy(vacant.head)
        enter(e, vacant.dequeue())

  /** Takes an expert slot for `e` whatever it is worth, for a pass that brings it to the card
    * in any case. The caller writes it, then says how that went (`filled`, `spoiled`). Returns
    * None where a background copy already brings `e`, or every expert slot is `held`.
    */
  def claim(e: Int, held: Int => Boolean): Option[Int] =
    if !outside.contains(e) then None
    else
      if vacant.isEmpty then coldest(held).foreach(evict)
      Option.when(vacant.nonEmpty) {
        outside -= e
        vacant.dequeue()
      }

  def filled(e: Int, slot: Int): Unit = enter(e, slot)

  /** Gives a claimed expert slot back, if it has not been filled.
    * @param there whether the expert slot is still the pool's: lent memory can be taken back
    *              whether or not it holds an expert
    */
  def spoiled(e: Int, slot: Int, there: Boolean): Unit = if places(e) < 0 && !outside.contains(e) then
    if there then vacant.enqueue(slot)
    ranked(e) = scores(e)
    outside += e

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

  /** The most used expert outside, for a vacant expert slot or else in place of the least used
    * resident. A vacant expert slot takes one that was never used, too: once all experts are
    * here, the device can choose among them by itself.
    */
  def candidate: Option[Move] = for
    fresh <- outside.lastOption
    old = if vacant.nonEmpty then None else coldest(_ => false)
    slot <- vacant.headOption.orElse(old.map(places))
    gain = (scores(fresh) - old.fold(0.0)(scores)) / window.unit if old.isEmpty || gain > 0
  yield Move(old, fresh, slot, gain)

  /** No subsequent layer can read the old address after the copy is issued. */
  def withdraw(move: Move): Unit =
    outside -= move.fresh
    move.old.fold(vacant.dequeue(): Unit)(leave)

  def publish(move: Move): Unit =
    put(move.fresh, move.slot)
    ranked(move.fresh) = scores(move.fresh)
    resident += move.fresh

  def abandon(move: Move): Unit =
    // A failed transfer may still own its expert slot, but the expert can compete for another.
    ranked(move.fresh) = scores(move.fresh)
    outside += move.fresh

private[cuda] object ExpertUses:
  private val Filling = 64 // experts that are brought together at the start
  final case class Move(old: Option[Int], fresh: Int, slot: Int, gain: Double)
  /** Number of passes after which every use counts half as much. It equals the number of passes
    * a router without preferences needs to use every expert once. A conversation returns to the
    * experts of its last few dozen tokens. On recorded choices of Qwen4 (256 experts, 8 used),
    * this period has 10 to 25% fewer misses than a period four times as long.
    */
  def period(experts: Int, used: Int): Int = Math.ceilDiv(experts, used)
