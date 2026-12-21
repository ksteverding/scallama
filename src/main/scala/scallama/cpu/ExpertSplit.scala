package scallama.cpu

import scallama.backend.{Activation, Routes}
import scallama.backend.CpuBackend.ExpertSet

/** The router's original slots, partitioned without reweighting either side. */
private[scallama] final class ExpertSplit(val picks: Routes, val rows: Int, isResident: Int => Boolean):
  require(rows > 0 && picks.experts.length % rows == 0 && picks.weights.length == picks.experts.length)
  val used = picks.experts.length / rows
  val (resident, cold) = picks.experts.indices.toArray.partition(i => isResident(picks.experts(i)))
  val distinctCold: Array[Int] = cold.map(picks.experts).distinct

  /** Compare service for weights left outside after admission. Resident products are common to both choices.
    * Within one decode row each staged expert serves one slot.
    */
  def onProcessor(bytes: Long, processor: Double, upload: Double, forced: Boolean): Boolean =
    forced || cold.length * bytes.toDouble / processor <= distinctCold.length * bytes.toDouble / upload

  /** A one-row kernel bounds CPU scratch even for a very long prompt. A row can have zero
    * misses, or a different number of misses from its neighbour.
    */
  def compute(kernel: ExpertKernel, set: ExpertSet, input: Array[Float], act: Activation): Array[Float] =
    val out = new Array[Float](rows * set.dim)
    def computeRow(row: Int, slots: Array[Int]): Unit =
      val at = row * set.dim
      val x = if rows == 1 then input else java.util.Arrays.copyOfRange(input, at, at + set.dim)
      val sum = if rows == 1 then out else new Array[Float](set.dim)
      def add(part: Array[Int]): Unit =
        kernel.layer(set, x, 1, Routes(part.map(picks.experts), part.map(picks.weights)), act, sum)
      // A direct backend caller may register the weights before it knows the router width.
      if slots.length <= kernel.maxUsed then add(slots) else slots.grouped(kernel.maxUsed).foreach(add)
      if rows > 1 then System.arraycopy(sum, 0, out, at, set.dim)
    if rows == 1 then
      if cold.nonEmpty then computeRow(0, cold)
    else cold.groupBy(_ / used).foreach(computeRow)
    out
