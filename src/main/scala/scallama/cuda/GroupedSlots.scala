package scallama.cuda

import scallama.Stretch
import java.util.Arrays

/** Groups products by expert and maps them back to the router's expert slot order for the sum.
  * Slots whose expert is computed on the processor point to one shared row of zeros, which stands
  * after the results of the card.
  */
private[cuda] final class GroupedSlots(chosen: Array[Int], active: Array[Int], used: Int):
  // A counting sort by expert, which keeps the expert slots of one expert in their order.
  // The card waits while a prompt's pass builds these arrays, so the loops avoid boxing.
  private val experts = // one more than the highest expert (exact as a float below 2^24)
    if active.isEmpty then 0 else chosen(active(scallama.argMax(active.length)(i => chosen(active(i)).toFloat))) + 1
  private val starts = new Array[Int](experts + 1)
  scallama.loop(active.length)(i => starts(chosen(active(i)) + 1) += 1)
  scallama.loop(experts)(e => starts(e + 1) += starts(e))
  private val order =
    val next = starts.clone()
    val sorted = new Array[Int](active.length)
    scallama.loop(active.length) { i =>
      val p = active(i)
      sorted(next(chosen(p))) = p
      next(chosen(p)) += 1
    }
    sorted
  val slotRow = new Array[Int](order.length)
  val slotOf = new Array[Int](chosen.length)
  Arrays.fill(slotOf, active.length)
  scallama.loop(order.length) { slot =>
    slotRow(slot) = order(slot) / used
    slotOf(order(slot)) = slot
  }
  val served: IndexedSeq[Stretch[Int]] =
    (0 until experts).filter(e => starts(e + 1) > starts(e)).map(e => Stretch(e, starts(e), starts(e + 1)))

  /** Group descriptors and addresses come before the 32-bit permutation arrays, for alignment.
    * With biases, the addresses are added in both orders, for the activation and for the
    * final weighted sum.
    */
  def descriptors(groups: Seq[GroupedSlots.Group], biased: Boolean): Array[Long] =
    import GroupedSlots.Group
    val places = Group.Words * groups.length
    val routers = places + slotOf.length
    val table = new Array[Long](if biased then routers + slotOf.length else places)
    for (GroupedSlots.Group(base, first, rows), i) <- groups.iterator.zipWithIndex do
      Group.write(table, i, base.address, first, rows)
      if biased then Arrays.fill(table, places + first, places + first + rows, base.address)
    if biased then scallama.loop(slotOf.length)(p => table(routers + p) = table(places + slotOf(p)))
    table

private[cuda] object GroupedSlots:
  /** An expert on the device and the consecutive expert slots it serves. */
  final case class Group(base: DevPtr, first: Int, rows: Int)

  /** Byte offsets in ExpertGroup in expert_group.cuh. The two integers share a word. */
  object Group:
    inline val Base = 0
    inline val First = Base + 8
    inline val Count = First + 4
    inline val Words = (Count + 4) / 8
    inline val Bytes = Words * 8L

    inline def write(table: Array[Long], i: Int, base: Long, first: Int, rows: Int): Unit =
      table(Words * i + Base / 8) = base
      table(Words * i + First / 8) = first.toLong | rows.toLong << ((Count - First) * 8)
