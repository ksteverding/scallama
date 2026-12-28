package scallama.cuda

import scala.collection.mutable
import scallama.Lru
import scallama.backend.Closing

/** Expert slots of one size, filled as they are used, with the experts they hold. The expert
  * used longest ago makes room.
  *
  * @param experts how many experts share the expert slots
  * @param whole   whether there is an expert slot for every one of them: then no expert ever
  *                makes room for another, and an expert stays where it was put
  */
private final class ExpertPool(val bytes: Long, own: Int, val experts: Int, val whole: Boolean, memory: DeviceMemory)(upload: (DevExperts, Int, => DevPtr) => Unit)
    extends ExpertLending.Borrower:
  private val base     = if own > 0 then memory.alloc(bytes * own) else DevPtr.Null
  private val resident = Lru[Long, Int](Long.MaxValue)
  private val vacant   = mutable.Queue.from(0 until own)
  // How many experts of each layer are in the pool, counted only when they stay.
  private val held     = mutable.Map.empty[Int, Int].withDefaultValue(0)
  private val lent     = ExpertLending.Slots(own)

  def slots: Int = own + lent.size
  def lentSlots: Int = lent.size
  private def at(slot: Int): DevPtr = if slot < own then base + slot * bytes else lent.at(slot)

  /** Where the expert is, if it is here. Counts as a use. */
  def find(key: Long): Option[DevPtr] = resident.get(key).map(at)

  def room: Int = vacant.size

  /** Called just before the device write. Even a failed copy may overwrite the victim. */
  private def destination: DevPtr =
    if vacant.isEmpty then vacant.enqueue(resident.removeEldest().get._2)
    at(vacant.head)

  def admit(set: DevExperts, expert: Int): DevPtr =
    upload(set, expert, destination)
    val slot = vacant.dequeue()
    resident.put(set.key(expert), slot)
    if whole then held(set.id) += 1
    at(slot)

  /** Whether every expert of `set` is here and stays. */
  def complete(set: DevExperts): Boolean = whole && held(set.id) == set.count

  def lend(at: DevPtr): Unit = vacant.enqueue(lent.add(at))
  def lentAt(places: Set[DevPtr]): Set[Int] = lent.among(places)

  /** The experts used most recently stay, in the same order of use. Any of them whose expert
    * slot is gone moves to another expert slot.
    */
  def leave(gone: Set[Int])(move: (DevPtr, DevPtr) => Unit): Unit =
    vacant.filterInPlace(!gone(_))
    val all = Iterator.continually(resident.removeEldest()).takeWhile(_.nonEmpty).flatten.toVector
    val (old, kept) = all.splitAt(all.size - (slots - gone.size))
    vacant ++= old.map(_._2).filterNot(gone)
    try Closing.inOrder(kept.map((key, slot) => () =>
      if gone(slot) then
        move(at(slot), at(vacant.head))
        resident.put(key, vacant.dequeue())
      else resident.put(key, slot))*)
    finally lent.remove(gone)
