package scallama.cuda

import java.util.concurrent.{CompletableFuture, Executors}
import scala.collection.mutable
import scallama.backend.{Activation, Closing, Routes}
import scallama.cpu.{ExpertArithmetic, ExpertKernel, ExpertSplit, ExpertTrial}

/** A partial pool's CPU workspaces and load measurements. All placement decisions belong
  * to the model thread. Only the CPU products and the bounded copies run on other threads.
  */
private[cuda] final class HybridExperts(driver: Driver, val tiers: Seq[ExpertTier], way: Option[String],
    val staging: Long, probeStage: Option[DevPtr], history: Option[ExpertHistory], again: Boolean) extends AutoCloseable:
  private val byLayer = tiers.flatMap(t => t.layers.map(_ -> t)).toMap
  val layers = byLayer.keys.toSeq.sortBy(_.id)
  private val forceCpu = way.isDefined
  private val forced = way match
    case Some("q8") => Some(ExpertArithmetic.Q8)
    case Some("q8-32") => Some(ExpertArithmetic.Q8Per32)
    case Some("float") => Some(ExpertArithmetic.Float32)
    case _ => None
  private val cpu = Executors.newSingleThreadExecutor(Thread.ofPlatform().daemon().name("expert-dispatch").factory())
  private val workspaces = mutable.Map.empty[DevExperts, ExpertKernel]
  private val rates = mutable.Map.empty[DevExperts, ExpertTrial.Rate]
  private val transfers = mutable.Map.empty[DevExperts, ExpertPromotions.Transfer]
  private val cpuMisses = mutable.Set.empty[ExpertTier]
  private val copies = Option.when(tiers.exists(_.capacity > 0) || staging > 0)(ExpertPromotions(driver, tiers))
  private var decoded = 0L // completed decode passes on the engine thread

  private var dirty = false // only completed passes have counts worth publishing
  private val checkpoint = scallama.Parking.Every(60)

  private def save(): Unit = if dirty then
    tiers.foreach(_.save(decoded))
    dirty = false

  def prepare(wideExperts: Boolean, upload: (DevExperts, Int, DevPtr) => Unit, probed: Long => Unit): String =
    val required = forced.orElse(ExpertTrial.automatic(wideExperts))
    val groups = layers.groupBy(s => (s.count, s.dim, s.hidden, s.used, s.gate.tpe, s.up.tpe, s.onHost.down.tpe, s.onHost.downScale.isDefined, s.fused, s.slotBytes, s.down.tpe))
    groups.values.foreach { same =>
      val set = same.head
      def measure = ExpertTrial.measure(same.map(_.onHost).toIndexedSeq, set.used, required)
      val rate = history.filter(_ => forced.isEmpty).fold(measure)(_.rate(same, again, required)(measure))
      val tier = byLayer(set)
      val to = if tier.capacity > 0 then Some(tier.at(0)) else probeStage
      val timing = for dest <- to; copier <- copies yield copier.measure(same, dest, probed)
      val kernel = rate.workspace(set.onHost, set.used)
      same.foreach { s =>
        workspaces(s) = kernel
        timing.foreach(t => transfers(s) = t)
        rates(s) = rate.copy(bandwidth = s.slotRate(rate.bandwidth))
      }
      ExpertTrial.warmWorkspace(kernel, set.onHost, set.used)
    }
    tiers.foreach { t =>
      t.seed.zipWithIndex.foreach { (id, slot) =>
        val (set, e) = t.members(id)
        upload(set, e, t.at(slot))
      }
    }
    val measured = layers.map { s =>
      val rate = rates(s)
      val link = transfers.get(s).fold("no upload space")(r => f"upload ${r.link}%.1f GB/s, assembled ${r.foreground}%.2f GB/s")
      f"${s.gate.tpe}/${s.up.tpe}/${s.onHost.down.tpe} ${rate.kernel}, ${rate.workers} workers, CPU slot rate ${rate.bandwidth}%.1f GB/s, $link"
    }.distinct.mkString(" / ")
    val seed = if tiers.exists(_.restored) then "saved heat" else "striped seed"
    s"experts: ${tiers.map(_.capacity).sum} of ${layers.map(_.count).sum} on the card, $seed, $measured"

  def address(set: DevExperts, e: Int): Option[DevPtr] = byLayer(set).find(set, e)

  /** Count hits before any admission so the request counters describe how a use was served. */
  def observe(set: DevExperts, experts: Array[Int], n: Int): Int =
    val tier = byLayer(set)
    val offset = tier.key(set, 0)
    val amount = 1.0 / n
    val misses = experts.count { e =>
      val key = offset + e
      tier.heat.observe(key, amount)
      !tier.heat.residentAt(key)
    }
    if misses > 0 then tier.heat.missed(misses * amount)
    misses

  def admit(set: DevExperts, picks: Routes, n: Int)(upload: (Int, DevPtr) => Unit): Unit =
    val tier = byLayer(set)
    if !forceCpu && tier.capacity > 0 then
      val offset = tier.key(set, 0)
      val cost = rates(set).bandwidth / transfers(set).foreground
      def consider(e: Int, uses: Int, held: Int => Boolean): Unit =
        tier.heat.admit(offset + e, uses, cost, tier.priorMisses, staging > 0, held)(slot => upload(e, tier.at(slot)))
      if n == 1 then
        // The router picks distinct IDs in a row.
        val held = (key: Int) => picks.experts.contains(key - offset)
        picks.experts.foreach(e => consider(e, 1, held))
      else
        val uses = picks.experts.groupMapReduce(identity)(_ => 1)(_ + _)
        val held = (key: Int) => uses.contains(key - offset)
        picks.experts.distinct.foreach(e => consider(e, uses(e), held))

  def onProcessor(set: DevExperts, split: ExpertSplit): Boolean = staging == 0 ||
    split.onProcessor(set.slotBytes, rates(set).bandwidth, transfers(set).foreground, forceCpu)

  /** The driver stays on the engine thread. A failing card pass still drains its CPU job
    * before the workspace, the input or the file mapping can be reused or closed.
    */
  def alongside(set: DevExperts, split: ExpertSplit, x: Array[Float], act: Activation)(card: => Unit): Array[Float] =
    cpuMisses += byLayer(set)
    def compute() = split.compute(workspaces(set), set.onHost, x, act)
    if split.resident.isEmpty then compute()
    else
      val result = CompletableFuture.supplyAsync(() => compute(), cpu)
      try card
      finally if !result.isDone then result.join(): Unit
      result.join()

  def beginPass(): Unit = cpuMisses.clear()

  def between(nanos: Long)(account: (Long, Int) => Unit): Unit =
    if nanos > 0 then
      decoded += 1
      tiers.foreach(_.completed(decoded))
    dirty = true
    if history.nonEmpty && checkpoint.due() then save()
    copies.foreach(_.between(if cpuMisses.isEmpty then 0L else nanos, transfers.valuesIterator.map(_.link).min, cpuMisses)(account))

  def close(): Unit = Closing.inOrder(save, cpu.close, () => Closing.all(workspaces.values.toSet), () => copies.foreach(_.close()))
