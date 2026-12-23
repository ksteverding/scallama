package scallama.cpu

import scallama.backend.{Activation, Routes}
import scallama.backend.CpuBackend.ExpertSet

/** The router's original slots, partitioned without reweighting either side. */
private[scallama] final class ExpertSplit(val picks: Routes, val rows: Int, isResident: Int => Boolean):
  require(rows > 0 && picks.experts.length % rows == 0 && picks.weights.length == picks.experts.length)
  val used = picks.experts.length / rows
  val (resident, cold) = picks.experts.indices.toArray.partition(i => isResident(picks.experts(i)))
  lazy val distinctCold: Array[Int] = cold.map(picks.experts).distinct

  /** Compare service for weights left outside after admission. Resident products are common to both choices.
    * Within one decode row each staged expert serves one slot.
    */
  def onProcessor(bytes: Long, processor: Double, upload: Double, forced: Boolean): Boolean =
    forced || cold.length * bytes.toDouble / processor <= distinctCold.length * bytes.toDouble / upload

  /** The mix of the cold slots alone, a row of zeros where a row has none. The rows go to the
    * kernel as many at a time as it takes: waking its workers costs about as much as a slot,
    * so the few slots that the rows of a decode pass miss are one job.
    */
  def compute(kernel: ExpertKernel, set: ExpertSet, input: Array[Float], act: Activation): Array[Float] =
    val out = new Array[Float](rows * set.dim)
    for slots <- cold.groupBy(_ / used / kernel.maxRows).toSeq.sortBy(_(0)).map(_(1)) do
      val first = slots.head / used / kernel.maxRows * kernel.maxRows
      val count = kernel.maxRows.min(rows - first)
      val whole = count == rows
      val x = if whole then input else java.util.Arrays.copyOfRange(input, first * set.dim, (first + count) * set.dim)
      val sum = if whole then out else new Array[Float](count * set.dim)
      // A direct backend caller may register the weights before it knows the router width.
      for part <- slots.grouped(kernel.maxRows * kernel.maxUsed) do
        kernel.slots(set, x, count, Routes(part.map(picks.experts), part.map(picks.weights)), part.map(_ / used - first), act, sum)
      if !whole then System.arraycopy(sum, 0, out, first * set.dim, sum.length)
    out
