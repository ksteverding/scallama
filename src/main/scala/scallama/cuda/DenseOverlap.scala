package scallama.cuda

import scallama.Comparison.middleFour

/** Times are in nanoseconds and sizes are in bytes of the original tensor data. After one side
  * finishes its share, the other side runs alone at its isolated rate. Adding the two isolated
  * rates assumes that the RAM is independent.
  */
private[cuda] object DenseOverlap:
  final case class Rates(cpu: Double, link: Double)
  final case class Layer(weights: Long, copy: Long, cardNanos: Double)
  final case class Plan(layers: Vector[Int], nanos: Double)

  /** Check a predicted win with ordinary single-row passes. Discard the first pair as warm-up and
    * alternate the order. Both clocks include the completed logits. After calibration, the fast
    * path reads one cached decision.
    */
  final class Check:
    private val observations = scala.collection.mutable.ArrayBuffer.empty[(Boolean, Long)]
    def complete: Boolean = observations.size == scallama.model.DensePlacement.ProbePasses
    private def samples(mixed: Boolean) = observations.drop(2).collect { case (`mixed`, t) => t }.toVector
    def times: (Long, Long) = middleFour(samples(false)) -> middleFour(samples(true))
    def disturbed: Boolean = Seq(false, true).exists(m => scallama.Comparison.unstable(samples(m).map(_.toDouble)))
    def reset(): Unit =
      observations.clear()
      faster.set(false)
    def reject(): Unit = faster.set(false)
    private val faster = new java.util.concurrent.atomic.AtomicBoolean
    def mixed: Boolean = if complete then faster.get else (observations.size % 4) match
      case 0 | 3 => true
      case _ => false
    def time[A](run: => A): A =
      val start = System.nanoTime()
      val result = run
      record(System.nanoTime() - start)
      result
    def record(ns: Long): Unit = if !complete then
      observations += mixed -> ns
      if complete then faster.set(times._2 < times._1)

  def together(host: Long, copy: Long, solo: Rates, both: Rates): Double =
    val c = both.cpu.min(solo.cpu)
    val u = both.link.min(solo.link)
    val shared = (host / c).min(copy / u)
    shared + (host - c * shared).max(0) / solo.cpu + (copy - u * shared).max(0) / solo.link

  /** Estimate the time of a pass that checks drafted tokens, with the same layers on the processor
    * and the card as in a single-row pass. Each selected layer is copied once for all rows of the pass.
    */
  def fixed(layers: IndexedSeq[Layer], restore: Long, picked: Vector[Int], solo: Rates, both: Rates, crossing: Double): Double =
    val sums = layers.scanLeft(0L)(_ + _.weights)
    val (from, spent) = picked.foldLeft(0 -> 0.0) { case ((start, ns), i) =>
      val layer = layers(i)
      (i + 1) -> (ns + together(sums(i) - sums(start), layer.copy, solo, both) + layer.cardNanos +
        (if i + 1 == layers.size then 0.0 else crossing))
    }
    spent + together(sums.last - sums(from), if picked.isEmpty then 0 else restore, solo, both)

  /** One physical slot in device memory. Each group computes a contiguous run on the processor.
    * It brings the layer after the run into that slot. Reusing the slot through the prefix lets GB
    * cross from the processor to the card without evicting GB of resident layers. The final group
    * restores the layer that was resident in the slot. That copy can hide under the trailing
    * processor layers.
    */
  def choose(layers: IndexedSeq[Layer], restore: Long, solo: Rates, both: Rates,
      crossing: Double, force: Boolean = false): Plan =
    require(layers.nonEmpty && Seq(solo.cpu, solo.link, both.cpu, both.link).forall(r => r.isFinite && r > 0))
    val sums = layers.scanLeft(0L)(_ + _.weights)
    val cpu = Plan(Vector.empty, sums.last / solo.cpu)
    val ends = scala.collection.mutable.ArrayBuffer.empty[Plan]
    for (layer, i) <- layers.zipWithIndex do
      def after(previous: Int) =
        val prior = if previous < 0 then Plan(Vector.empty, 0) else ends(previous)
        val group = together(sums(i) - sums(previous + 1), layer.copy, solo, both)
        // One outbound and one inbound residual for each selected layer, unless it is the last of all.
        Plan(prior.layers :+ i, prior.nanos + group + layer.cardNanos + (if i + 1 == layers.size then 0.0 else crossing))
      ends += (-1 until i).iterator.map(after).minBy(_.nanos)
    val mixed = ends.zipWithIndex.map { (p, i) =>
      p.copy(nanos = p.nanos + together(sums.last - sums(i + 1), restore, solo, both))
    }.minBy(_.nanos)
    if force || mixed.nanos < cpu.nanos then mixed else cpu
