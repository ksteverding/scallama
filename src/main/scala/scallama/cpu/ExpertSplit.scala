package scallama.cpu

import scallama.Sizes
import scallama.backend.{Activation, Routes}
import scallama.backend.CpuBackend.ExpertSet
import java.util.Arrays

/** The router's original slots, partitioned without reweighting either side. */
private[scallama] final class ExpertSplit(val picks: Routes, val rows: Int, isResident: Int => Boolean):
  require(rows > 0 && picks.experts.length % rows == 0 && picks.weights.length == picks.experts.length)
  val used = picks.experts.length / rows
  val (resident, cold) = picks.experts.indices.toArray.partition(i => isResident(picks.experts(i)))
  lazy val distinctCold: Array[Int] = cold.map(picks.experts).distinct

  /** Compare the time to serve weights left outside after admission. Resident products are
    * the same in both choices. Within one decode row, each staged expert serves one slot.
    */
  def onProcessor(bytes: Long, processor: Double, upload: Double, forced: Boolean): Boolean =
    forced || cold.length * bytes.toDouble / processor <= distinctCold.length * bytes.toDouble / upload

  private def batches(kernel: ExpertKernel): Seq[Array[Int]] =
    cold.groupBy(_ / used / kernel.maxRows).toSeq.sortBy(_(0)).map(_(1))

  /** On the card, NemoChonk mixes all slots in routing order. Keep each cold result separate
    * and unweighted, in the order of `cold`, even across workspace boundaries.
    */
  def products(kernel: ExpertKernel, set: ExpertSet, input: Array[Float]): Array[Float] =
    val out = new Array[Float](Math.multiplyExact(cold.length, set.dim))
    val parts = batches(kernel).iterator.flatMap(_.grouped(kernel.maxRows * kernel.maxUsed))
    val _ = parts.foldLeft(0) { (at, slots) =>
      val first = slots.head / used
      val count = slots.last / used - first + 1
      val x = if first == 0 then input else Arrays.copyOfRange(input, first * set.dim, (first + count) * set.dim)
      kernel.products(set, x, count, slots.map(picks.experts), slots.map(_ / used - first), out, at)
      at + slots.length * set.dim
    }
    out

  /** The mix of the cold slots alone, with a row of zeros where a row has none. The rows go
    * to the kernel in groups of up to `maxRows` rows at a time: waking its workers costs about
    * as much as a slot, so the few slots that the rows of a decode pass miss are one job.
    */
  def compute(kernel: ExpertKernel, set: ExpertSet, input: Array[Float], act: Activation): Array[Float] =
    val out = new Array[Float](Sizes.elements(rows, set.dim))
    for slots <- batches(kernel) do
      val first = slots.head / used / kernel.maxRows * kernel.maxRows
      val count = kernel.maxRows.min(rows - first)
      val whole = count == rows
      val x = if whole then input else Arrays.copyOfRange(input, first * set.dim, (first + count) * set.dim)
      val sum = if whole then out else new Array[Float](Sizes.elements(count, set.dim))
      // A direct backend caller may register the weights before it knows the router width.
      for part <- slots.grouped(kernel.maxRows * kernel.maxUsed) do
        kernel.slots(set, x, count, Routes(part.map(picks.experts), part.map(picks.weights)), part.map(_ / used - first), act, sum)
      if !whole then System.arraycopy(sum, 0, out, first * set.dim, sum.length)
    out
