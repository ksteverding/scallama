package scallama.cuda

import scallama.Sizes.aligned
import scala.annotation.tailrec
import scala.collection.mutable

/** Memory reserved next to a partial expert pool. The engine thread assigns ranges to
  * operands and sequence state. A range is returned only at the usual synchronized
  * release. A gap between live ranges is immediately reusable, including after a
  * rollback. The first 256 bytes keep the owning allocation distinct from every lease.
  *
  * What is not in use is lent to experts (`lend`). A lent range does not block `take`.
  * `take` chooses its range as if nothing were lent, and it asks the borrower to give up
  * any lent range that overlaps the range it takes. So this workspace grants whatever a
  * workspace without experts could grant, and `free` counts what is lent.
  */
private[cuda] final class ExpertWorkspace(base: DevPtr, bytes: Long):
  import ExpertWorkspace.{Alignment, Unused}
  private val end = base.address + bytes
  private val live = mutable.TreeMap(base.address -> Alignment, end -> 0L)
  private val lent = mutable.TreeMap.empty[Long, Long]
  // The borrower that gives up lent ranges that are taken; set once, by the first loan.
  private var borrower = Borrower(_ => (), () => false)
  private final case class Borrower(leave: Seq[DevPtr] => Unit, whole: () => Boolean)
  // The fewest bytes that were unused since `calm` was last called.
  private var lowest = Unused(0L, 0L)

  private def gaps = between(live)
  private def between(held: mutable.TreeMap[Long, Long]) = held.iterator.zip(held.keysIterator.drop(1)).map { case ((at, length), next) =>
    val first = at + length
    (first, next - first)
  }
  def free: Long = gaps.map(_._2).sum

  def take(bytes: Long): DevPtr =
    require(bytes >= 0)
    val size = aligned(bytes.max(1L), Alignment)
    gaps.filter(_._2 >= size).minByOption(_._2).map { (at, _) =>
      val taken = lent.iterator.filter((from, length) => from < at + size && from + length > at).map(_._1).toVector
      if taken.nonEmpty then
        // A failed wait can outlive the expert slots. Keep their ranges lent until a retry
        // finishes the wait, even when there are no more experts to move.
        borrower.leave(taken.map(DevPtr(_)))
        lent --= taken
        ExpertLending.stale()
      live(at) = size
      lowest = lowest.least(unused)
      DevPtr(at)
    }.getOrElse(throw CudaError(s"expert workspace has no range of $size bytes", outOfMemory = true))

  /** Whether experts occupy lent ranges and no expert of the model is away from the card. Then
    * what a conversation needs is better taken elsewhere first.
    */
  def lentWhole: Boolean = lent.nonEmpty && borrower.whole()

  /** Takes `bytes` from unlent space alone, leaving every lent range untouched. */
  def takeUnlent(bytes: Long): DevPtr =
    require(bytes >= 0)
    val size = aligned(bytes.max(1L), Alignment)
    between(live ++ lent).filter(_._2 >= size).minByOption(_._2).map { (at, _) =>
      live(at) = size
      lowest = lowest.least(unused)
      DevPtr(at)
    }.getOrElse(throw CudaError(s"expert workspace has no unlent range of $size bytes", outOfMemory = true))

  def owns(at: DevPtr): Boolean = at.address > base.address && at.address < end && live.contains(at.address)

  def giveBack(at: DevPtr): Unit = live.remove(at.address): Unit

  /** Bytes the engine does not use, and among those, the bytes that nobody holds. */
  def unused: Unused = Unused(free, free - lent.valuesIterator.sum)

  /** What stayed unused all the time since this was last called. */
  def calm(): Unused =
    val stayed = lowest
    lowest = unused
    stayed

  /** Whether one range of `bytes` could be taken now. */
  def holds(bytes: Long): Boolean = gaps.exists(_._2 >= aligned(bytes, Alignment))

  /** Sets who borrows: `leave` hears of ranges that are taken back, and `whole` says
    * whether no expert is away from the card.
    */
  def borrowing(leave: Seq[DevPtr] => Unit, whole: () => Boolean = () => false): Unit = borrower = Borrower(leave, whole)

  /** Lends up to `most` unused bytes from the far end of each gap, because `take` starts at the
    * near end. `next` says who has a use for at most so many bytes, `bytes` says how many bytes
    * that use takes, and `give` tells it where the bytes are before `next` is called again.
    */
  def lend[A](most: Long)(next: Long => Option[A])(bytes: A => Long)(give: (A, DevPtr) => Unit): Unit =
    @tailrec def carve(gaps: List[(Long, Long)], left: Long): Unit = gaps match
      case Nil => ()
      case (from, length) :: rest =>
        val room = length / Alignment * Alignment
        next(left.min(room)) match
          case None => carve(rest, left)
          case Some(use) =>
            val size = aligned(bytes(use), Alignment)
            val at = from + room - size
            lent(at) = size
            give(use, DevPtr(at))
            carve((from, room - size) :: rest, left - size)
    carve(between(live ++ lent).toList.reverse, most)

private[cuda] object ExpertWorkspace:
  /** Keep leases aligned and reserve one unit, so no lease has the address of the owning allocation. */
  inline val Alignment = 256L
  /** `free` counts what is lent, `unlent` does not. */
  final case class Unused(free: Long, unlent: Long):
    def least(other: Unused): Unused = Unused(free.min(other.free), unlent.min(other.unlent))
