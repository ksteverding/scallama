package scallama.cuda

import scallama.withValue
import scallama.backend.{Closing, LendingBenefit}
import java.util.Arrays
import scala.collection.mutable
import scala.util.control.NoStackTrace

/** Experts held in the memory that conversations and scratch may need later (docs/design.md,
  * "Memory after expert placement"). The workspace lends the memory it does not use as expert
  * slots of the partial pools. It takes any of that memory back as soon as an allocation wants
  * it.
  *
  * @param stop    stops the background copies into the expert slots it is asked about
  * @param copy    copies so many bytes from one expert slot to another, in the order of the card's work
  * @param room    the bytes that may still be lent under a cap on the expert cache
  * @param held    is told by how many bytes the expert slots grew or shrank
  * @param trim    shrinks idle operands that were wider than recent passes needed, back to what
  *                those passes asked for
  * @param whole   whether every expert is on the card: an expert slot that is still empty has no expert
  * @param stage   allocates the stage for a prompt's misses again when so many bytes have stayed
  *                unused
  */
private[cuda] final class ExpertLending(workspace: ExpertWorkspace, tiers: Seq[ExpertLending.Borrower], stop: ((ExpertLending.Borrower, Int) => Boolean) => Unit,
    copy: (DevPtr, DevPtr, Long) => Unit, synchronize: () => Unit, room: () => Long, held: Long => Unit, stage: Long => Unit = _ => (), trim: () => Unit = () => (),
    whole: () => Boolean = () => false):
  import ExpertLending.*
  private var passes = 0L
  workspace.borrowing(leave, whole)

  /** Lends up to `most` bytes, so that each expert size keeps about the same share of its
    * experts on the card.
    */
  def lend(most: Long): Unit =
    val before = lent.bytes
    workspace.lend(most.min(room())) { left =>
      tiers.filter(t => t.bytes <= left && t.slots < t.experts).minByOption(t => t.slots.toDouble / t.experts)
    }(_.bytes)(_.lend(_))
    held(lent.bytes - before)

  def lent: Lent = Lent(tiers.map(_.lentSlots).sum, tiers.map(t => t.lentSlots * t.bytes).sum)

  /** A range changes hands only after the work that read an expert there has ended, as with
    * every range of the workspace. If a step fails, the other steps still run, and no expert
    * slot stays there.
    */
  private def leave(places: Seq[DevPtr]): Unit =
    val gone = tiers.map(t => t -> t.lentAt(places.toSet)).filter((_, slots) => slots.nonEmpty)
    held(-gone.iterator.map((t, slots) => t.bytes * slots.size).sum)
    Closing.inOrder((() => stop((tier, slot) => gone.exists((t, slots) => (t eq tier) && slots(slot)))) +:
      gone.map((t, slots) => () => t.leave(slots)((from, to) => copy(from, to, t.bytes))) :+ synchronize*)

  /** Runs between passes. It lends again what no allocation touched for `Calm` passes. While
    * every expert is on the card, operands keep their size: steps stay launched early, and the
    * next prompt need not widen them again.
    */
  def passed(): Unit =
    passes += 1
    if passes % Calm == 0 then
      gains = None
      val quiet = workspace.calm()
      if !whole() then
        trim()
        stage(quiet.free)
        lend(quiet.unlent.min(workspace.unused.unlent))

  /** What more memory would save a row of a pass, based on how often the experts outside are used:
    * the bytes and nanoseconds of the first of them, of the first two and so on, with the experts
    * that save the most per byte first. It is built anew once every `Calm` passes, when it is
    * asked for.
    */
  private var gains = Option.empty[Gains]
  def worth(bytes: Long, link: Double)(each: => Seq[(Long, Double)]): LendingBenefit =
    val now = gains.getOrElse {
      val best = each.sortBy((size, saved) => -saved / size)
      Gains(best.scanLeft(0L)(_ + _._1).toArray, best.scanLeft(0.0)(_ + _._2).toArray)
    }
    gains = Some(now)
    val at = Arrays.binarySearch(now.bytes, bytes)
    LendingBenefit(now.nanos(if at >= 0 then at else -at - 2), 1 / link)

private[cuda] object ExpertLending:
  /** Expert slots of one size for the experts of some layers, some of which are lent. */
  trait Borrower:
    def bytes: Long
    /** How many experts share the expert slots. */
    def experts: Int
    def slots: Int
    def lentSlots: Int
    def lend(at: DevPtr): Unit
    /** The lent expert slots at `places`. */
    def lentAt(places: Set[DevPtr]): Set[Int]
    /** Gives lent expert slots back. Experts worth keeping move to other expert slots by
      * `move(from, to)`.
      */
    def leave(gone: Set[Int])(move: (DevPtr, DevPtr) => Unit): Unit

  /** Where the lent expert slots of a pool are. The pool has `own` expert slots of its own;
    * lent expert slot numbers continue from those and are never reused.
    */
  final class Slots(own: Int):
    private val places = mutable.Map.empty[Int, DevPtr]
    private val numbers = Iterator.from(own)
    export places.size
    def at(slot: Int): DevPtr = places(slot)
    def has(slot: Int): Boolean = places.contains(slot)
    def add(at: DevPtr): Int =
      val slot = numbers.next()
      places(slot) = at
      slot
    def among(taken: Set[DevPtr]): Set[Int] = places.iterator.collect { case (slot, at) if taken(at) => slot }.toSet
    def remove(gone: Set[Int]): Unit = places --= gone

  private final class Gains(val bytes: Array[Long], val nanos: Array[Double])

  /** Number of passes that memory has to stay unused before experts take it again. A conversation
    * takes its next pages, and a round of drafting takes its operands, well within this number.
    */
  val Calm = 64

  final case class Lent(slots: Int, bytes: Long)

  private val placing = ScopedValue.newInstance[Boolean]()

  /** Experts left their expert slots while a layer held addresses of them. */
  final class Moved extends RuntimeException("experts moved while a layer was given to the card") with NoStackTrace

  /** An address that a layer may hold no longer points to an expert. */
  def stale(): Unit = if placing.isBound then throw Moved()

  /** Runs the products of one layer. The addresses they were given become stale when an operand
    * that grows takes memory from the experts, so the products start again with the memory
    * available. `products` writes its result only after it has asked for all its memory.
    */
  @scala.annotation.tailrec
  def settled(products: => Unit): Unit =
    val moved =
      try
        placing.withValue(true)(products)
        false
      catch case _: Moved => true
    if moved then settled(products)
