package scallama.cuda

import scallama.withValue
import scallama.backend.{Closing, LendingWorth}

/** Experts in the memory that conversations and scratch may need later (docs/design.md, "Memory
  * after expert placement"). The workspace lends what it does not use as slots of the partial
  * pools, and takes any of it back the moment an allocation wants the place.
  *
  * @param stop    ends the background copies into the slots it is asked about
  * @param copy    copies so many bytes from one slot to another, in the order of the card's work
  * @param room    the bytes that may still be lent under a cap on the expert cache
  * @param held    hears by how many bytes the slots grew or shrank
  * @param trim    has operands that were wider than the passes of late need go back to what those need
  * @param whole   whether every expert is on the card: a slot that is still empty has none
  * @param stage   takes the stage of a prompt's misses again where so many bytes stayed unused
  */
private[cuda] final class ExpertLending(workspace: ExpertWorkspace, tiers: Seq[ExpertLending.Borrower], stop: ((ExpertLending.Borrower, Int) => Boolean) => Unit,
    copy: (DevPtr, DevPtr, Long) => Unit, synchronize: () => Unit, room: () => Long, held: Long => Unit, stage: Long => Unit = _ => (), trim: () => Unit = () => (),
    whole: () => Boolean = () => false):
  import ExpertLending.*
  private var passes = 0L
  workspace.borrowing(leave, whole)

  /** Lends up to `most` bytes, each size of expert keeping about the same share of its experts here. */
  def lend(most: Long): Unit =
    val before = lent.bytes
    workspace.lend(most.min(room())) { left =>
      tiers.filter(t => t.bytes <= left && t.slots < t.experts).minByOption(t => t.slots.toDouble / t.experts)
    }(_.bytes)(_.lend(_))
    held(lent.bytes - before)

  def lent: Lent = Lent(tiers.map(_.lentSlots).sum, tiers.map(t => t.lentSlots * t.bytes).sum)

  /** A range is handed on only when the work that read an expert there has ended, as with every
    * range of the workspace. Where a step fails the others still run, and no slot stays there.
    */
  private def leave(places: Seq[DevPtr]): Unit =
    val gone = tiers.map(t => t -> t.lentAt(places.toSet)).filter((_, slots) => slots.nonEmpty)
    held(-gone.iterator.map((t, slots) => t.bytes * slots.size).sum)
    Closing.inOrder((() => stop((tier, slot) => gone.exists((t, slots) => (t eq tier) && slots(slot)))) +:
      gone.map((t, slots) => () => t.leave(slots)((from, to) => copy(from, to, t.bytes))) :+ synchronize*)
    stale()

  /** Between passes. What no allocation touched for `Calm` passes is lent again. While every expert is on the
    * card, operands keep their size: steps stay ahead, and the next prompt need not widen them again.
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

  /** What more memory would save a row of a pass, by the heat of the experts outside: the bytes and
    * nanoseconds of the first of them, of the first two and so on, those first that save most a byte.
    * Made anew once in `Calm` passes, when it is asked for.
    */
  private var gains = Option.empty[Gains]
  def worth(bytes: Long, link: Double)(each: => Seq[(Long, Double)]): LendingWorth =
    val now = gains.getOrElse {
      val best = each.sortBy((size, saved) => -saved / size)
      Gains(best.scanLeft(0L)(_ + _._1).toArray, best.scanLeft(0.0)(_ + _._2).toArray)
    }
    gains = Some(now)
    val at = java.util.Arrays.binarySearch(now.bytes, bytes)
    LendingWorth(now.nanos(if at >= 0 then at else -at - 2), 1 / link)

private[cuda] object ExpertLending:
  /** Slots of one size for the experts of some layers, of which a part is lent. */
  trait Borrower:
    def bytes: Long
    /** How many experts share the slots. */
    def experts: Int
    def slots: Int
    def lentSlots: Int
    def lend(at: DevPtr): Unit
    /** The lent slots at `places`. */
    def lentAt(places: Set[DevPtr]): Set[Int]
    /** Gives lent slots back. Those of their experts worth keeping move elsewhere, by `move(from, to)`. */
    def leave(gone: Set[Int])(move: (DevPtr, DevPtr) => Unit): Unit

  /** Where the lent slots of a pool are, which has `own` slots of its own. Numbers go on from those and never come again. */
  final class Slots(own: Int):
    private val places = scala.collection.mutable.Map.empty[Int, DevPtr]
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

  /** Passes that memory has to stay unused before experts take it again: a conversation takes
    * its next pages, and a round of drafting its operands, well within these.
    */
  val Calm = 64

  final case class Lent(slots: Int, bytes: Long)

  private val placing = ScopedValue.newInstance[Boolean]()

  /** Experts left their slots while a layer held addresses of them. */
  final class Moved extends RuntimeException("experts moved while a layer was given to the card") with scala.util.control.NoStackTrace

  /** An address that a layer may hold is no longer an expert's. */
  def stale(): Unit = if placing.isBound then throw Moved()

  /** Runs the products of one layer. The addresses they were given are stale once an operand
    * that grows takes memory from the experts, so the products then begin again, with the memory
    * there. `products` writes its result only after it has asked for all its memory.
    */
  @scala.annotation.tailrec
  def settled(products: => Unit): Unit =
    val moved =
      try
        placing.withValue(true)(products)
        false
      catch case _: Moved => true
    if moved then settled(products)
