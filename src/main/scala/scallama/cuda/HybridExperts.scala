package scallama.cuda

import java.util.concurrent.{CompletableFuture, Executors}
import scala.collection.mutable
import scallama.backend.{Activation, Closing, Routes}
import scallama.cpu.{ExpertArithmetic, ExpertKernel, ExpertSplit, ExpertTrial}
import scala.annotation.nowarn

/** The CPU workspaces and load measurements of a partial expert pool. All placement decisions
  * belong to the model thread. Only the CPU products and the bounded copies run on other threads.
  */
private[cuda] final class HybridExperts(driver: Driver, rewriter: DownRewriter, val tiers: Seq[ExpertTier], way: Option[ExpertWay],
    stageBytes: () => Long, probeStage: Option[DevPtr], history: Option[ExpertHistory], tables: DevPtr) extends AutoCloseable:
  import HybridExperts.*
  private val byLayer = tiers.flatMap(t => t.layers.map(_ -> t)).toMap
  val layers = byLayer.keys.toSeq.sortBy(_.id)
  private val forceCpu = way.isDefined
  /** Bytes of the stage for a layer's misses, 0 while there is none; then the processor computes them. */
  def staging: Long = stageBytes()
  /** Whether misses are staged at all where there is room. A forced way leaves them to the
    * processor. So does a pool without a slot or a stage at load, because no way to the card was
    * timed for it.
    */
  def staged: Boolean = !forceCpu && layers.forall(transfers.contains)
  private val forced = way match
    case Some(ExpertWay.Q8) => Some(ExpertArithmetic.Q8)
    case Some(ExpertWay.Q8Per32) => Some(ExpertArithmetic.Q8Per32)
    case Some(ExpertWay.Float) => Some(ExpertArithmetic.Float32)
    case _ => None
  private val cpu = Executors.newSingleThreadExecutor(Thread.ofPlatform().daemon().name("expert-dispatch").factory())
  private val workspaces = mutable.Map.empty[DevExperts, ExpertKernel]
  private val rates = mutable.Map.empty[DevExperts, ExpertTrial.Rate]
  private val transfers = mutable.Map.empty[DevExperts, ExpertPromotions.Transfer]
  private val shares = mutable.Map.empty[DevExperts, MissShares]
  private val cpuMisses = mutable.Set.empty[ExpertTier]
  private val copies = Option.when(tiers.exists(_.capacity > 0) || probeStage.isDefined)(ExpertPromotions(driver, tiers, rewriter))
  private var decoded = 0L // steps of completed decode passes on the engine thread
  private var steps = 1 // steps of text that each sequence of the pass takes

  private var dirty = false // only completed passes have counts worth publishing
  private val checkpoint = scallama.Parking.Every(60)

  private def save(): Unit = if dirty then
    tiers.foreach(_.save(decoded))
    dirty = false

  /** Times the ways of a miss and fills the slots.
    *
    * @param timed what may begin when the trials have ended, while the slots are filled. It would
    *              have disturbed the trials.
    */
  def prepare(wideExperts: Boolean, upload: Seq[ExpertUploads.Item] => Unit, probed: Long => Unit)(timed: => Unit): String =
    val required = forced.orElse(ExpertTrial.automatic(wideExperts))
    val groups = layers.groupBy(s => (s.count, s.dim, s.hidden, s.used, s.onHost.gate.tpe, s.onHost.up.tpe, s.onHost.down.tpe, s.onHost.downScale.isDefined, s.fused, s.ungated, s.slotBytes, s.down.tpe))
    groups.values.foreach { same =>
      val set = same.head
      def measure = ExpertTrial.measure(same.map(_.onHost).toIndexedSeq, set.used, required)
      val rate = history.filter(_ => forced.isEmpty).fold(measure)(_.rate(same, required)(measure))
      val tier = byLayer(set)
      val to = if tier.capacity > 0 then Some(tier.at(0)) else probeStage
      val timing = for dest <- to; copier <- copies yield copier.measure(same, dest, probed)
      val kernel = rate.workspace(set.onHost, set.used)
      same.foreach { s =>
        workspaces(s) = kernel
        timing.foreach(t => transfers(s) = t)
        rates(s) = rate.copy(bandwidth = s.slotRate(rate.bandwidth))
      }
      to.foreach(timeUploads(same, _, upload))
      ExpertTrial.warmWorkspace(kernel, set.onHost, set.used)
    }
    timed
    for t <- tiers; group <- t.seed.zipWithIndex.grouped(64) do upload(group.map { (id, slot) =>
      val (set, e) = t.members(id)
      ExpertUploads.Item(set, e, t.at(slot))
    })
    val measured = layers.map { s =>
      val rate = rates(s)
      val link = transfers.get(s).fold("no upload space")(r => f"upload ${r.link}%.1f GB/s, with gathering ${r.foreground}%.1f GB/s")
      val gate = if s.ungated then "" else s"${s.gate.tpe}/"
      f"$gate${s.onHost.up.tpe}/${s.onHost.down.tpe} ${rate.kernel}, ${rate.workers} workers, CPU slot rate ${rate.bandwidth}%.1f GB/s after ${rate.start / 1000}%.0f µs, $link"
    }.distinct.mkString(" / ")
    val seed = if tiers.exists(_.restored) then "saved heat" else "striped seed"
    s"experts: ${HybridExperts.counted(tiers.map(_.capacity).sum, layers.map(_.count).sum)}, $seed, $measured"

  /** Times uploads on the path that the misses themselves take, to where nothing is kept. From now
    * on, decisions use these times.
    */
  private def timeUploads(same: Seq[DevExperts], dest: DevPtr, upload: Seq[ExpertUploads.Item] => Unit): Unit =
    val set = same.head
    def arrival(experts: Int): Double = ExpertPromotions.median((0 until Arrivals).map { i =>
      val items = (0 until experts).map(k => ExpertUploads.Item(same((i + k) % same.size), (i * experts + k) % set.count, dest))
      items.foreach(item => item.set.load(item.expert))
      val start = System.nanoTime()
      upload(items)
      (System.nanoTime() - start).toDouble / experts
    })
    val (each, alone) = (arrival(Several), arrival(1))
    // One for all layers of a shape: what one of them shows of the host holds for the others.
    val rate  = rates(set)
    val share = MissShares.timed(rate.start, (set.slotBytes / rate.bandwidth - rate.start / set.used).max(0.0), alone, each, Several)
    same.foreach { s =>
      shares(s) = share
      transfers.updateWith(s)(_.map(_.copy(foreground = s.slotBytes / each)))
    }

  /** Runs the same timing between passes, once experts arrive sooner than they did at load (`PinnedExperts`). */
  def timeAgain(stage: DevPtr, upload: Seq[ExpertUploads.Item] => Unit): Unit =
    // The upload stream can overwrite a stage the previous pass still reads.
    driver.synchronize()
    layers.groupBy(s => (s.slotBytes, s.count)).values.foreach(timeUploads(_, stage, upload))

  def address(set: DevExperts, e: Int): Option[DevPtr] = byLayer(set).find(set, e)

  /** The tiers whose experts can be brought to the card: the way there was measured. */
  def lendable: Seq[ExpertTier] = tiers.filter(_.layers.forall(transfers.contains))

  /** The nanoseconds that a use of an expert of `tier` takes when the expert is not here, by
    * the cheaper way it is served.
    */
  private def missNanos(tier: ExpertTier): Double =
    val byWay = tier.layers.map(s => if staging > 0 then rates(s).bandwidth.max(transfers(s).foreground) else rates(s).bandwidth)
    tier.bytes * byWay.size / byWay.sum
  /** For each expert that is not here, its bytes and the nanoseconds a row of a pass would save
    * if the expert were here.
    */
  def savings: Seq[(Long, Double)] = lendable.flatMap { t =>
    val nanos = t.layers.map(_.used).sum * missNanos(t)
    t.heat.outsiders.map(share => t.bytes -> share * nanos)
  }
  /** The link bandwidth to the card, in bytes per nanosecond. */
  def link: Double = transfers.valuesIterator.map(_.link).min

  def leave(gone: (ExpertTier, Int) => Boolean)(account: (Long, Int) => Unit): Unit = copies.foreach(_.leave(gone)(account))

  /** How many of the choices in `experts` name an expert that is not here. */
  def missing(set: DevExperts, experts: Array[Int]): Int =
    val here = resident(byLayer(set), set)
    experts.count(e => !here(e))

  // A table for each layer, with eight bytes per expert, and for each table the pool change it was written for.
  private val tableOf = layers.zip(layers.scanLeft(0L)(_ + 8L * _.count)).map((set, at) => set -> (tables + at)).toMap
  private val written = mutable.Map.empty[DevExperts, Long]

  /** Whether every expert of the model is here, for now. */
  def whole: Boolean = tiers.forall(_.heat.whole)

  /** Where the experts of `set` are, for the device to choose among them, while all experts of its pool are here. */
  def table(set: DevExperts): Option[DevPtr] =
    val tier = byLayer(set)
    Option.when(tier.heat.whole) {
      if !written.get(set).contains(tier.heat.changes) then
        driver.upload(tableOf(set), Array.tabulate(set.count)(e => tier.find(set, e).get.address))
        written(set) = tier.heat.changes
      tableOf(set)
    }

  /** The experts that the layer after `set` lacks, the ones used most first. */
  def next(set: DevExperts): Option[ExpertStage.Next] =
    layers.lift(layers.indexOf(set) + 1).map { after =>
      def lacking(s: DevExperts) =
        val tier = byLayer(s)
        (0 until s.count).filterNot(e => tier.heat.residentAt(tier.key(s, e))).sortBy(e => -tier.heat.score(tier.key(s, e)))
      ExpertStage.Next(after, lacking(after), lacking(set).size)
    }

  /** Counts hits before any admission, so the request counters describe how a use was served. */
  def observe(set: DevExperts, experts: Array[Int], n: Int): Int =
    val tier = byLayer(set)
    val offset = tier.key(set, 0)
    val amount = steps.toDouble / n
    val uses = usesOf(set, experts)
    val misses = scallama.sumOf(uses.length) { e =>
      if uses(e) > 0 then tier.heat.observe(offset + e, uses(e) * amount)
      if tier.heat.residentAt(offset + e) then 0 else uses(e)
    }.toInt
    if misses > 0 then tier.heat.missed(misses * amount)
    misses

  /** How often each expert of the layer is chosen. A prompt's batch chooses thousands of times. */
  private def usesOf(set: DevExperts, experts: Array[Int]): Array[Int] =
    val uses = new Array[Int](set.count)
    scallama.loop(experts.length)(i => uses(experts(i)) += 1)
    uses

  /** Decides who serves the misses of a pass.
    *
    * A batch uses most experts of a layer. It admits the experts that pay for their upload.
    * The others are staged for the pass or computed by the processor, whichever costs less. A few
    * rows miss a few experts, and the link and the processor share them (`MissShares`).
    */
  def divide(set: DevExperts, picks: => Routes, n: Int, misses: Int, batch: Boolean)(upload: (Int, DevPtr) => Unit): Division =
    val tier = byLayer(set)
    if misses == 0 then Division(None, Nil)
    else if batch || !shares.contains(set) || forceCpu || tier.slots == 0 then
      admit(set, picks, n)(upload)
      val split = ExpertSplit(picks, n, resident(tier, set))
      Division(Option.when(split.cold.nonEmpty && onProcessor(set, split))(split), Nil)
    else
      val uses = picks.experts.groupMapReduce(tier.key(set, _))(_ => 1)(_ + _)
      val missing = uses.keysIterator.filterNot(tier.heat.residentAt).toSeq.sortBy(k => (-tier.heat.score(k), k))
      val coming = missing.take(shares(set).uploads(missing.map(uses))).flatMap(k => tier.heat.claim(k, uses.contains).map(Coming(k, _)))
      val here = resident(tier, set)
      coming.foreach(c => here(c.key - tier.key(set, 0)) = true)
      val split = ExpertSplit(picks, n, here)
      Division(Option.when(split.cold.nonEmpty)(split), coming)

  /** The experts that `experts` names, each once. */
  def chosen(set: DevExperts, experts: Array[Int]): IndexedSeq[Int] =
    val uses = usesOf(set, experts)
    uses.indices.filter(uses(_) > 0)

  private def resident(tier: ExpertTier, set: DevExperts): Array[Boolean] =
    val offset = tier.key(set, 0)
    Array.tabulate(set.count)(e => tier.heat.residentAt(offset + e))

  /** Runs the products of a layer that has claimed the slots of `coming`. Where the products fail,
    * the slots not filled yet are given back. This includes a failure where an operand took memory
    * from the experts, maybe one of these slots; then the layer begins again (`ExpertLending.settled`).
    */
  @nowarn("msg=Catching Throwable") // The failure goes on.
  def holding(set: DevExperts, coming: Seq[Coming])(products: => Unit): Unit =
    val tier = byLayer(set)
    try products
    catch case failure: Throwable =>
      coming.foreach(c => tier.heat.spoiled(c.key, c.slot, tier.has(c.slot)))
      throw failure

  /** Brings the experts of a division to their slots. `first` is what the card can begin with.
    * `last` is its products with the experts that came, which is part of what bringing them costs.
    */
  def land(set: DevExperts, coming: Seq[Coming])(first: => Unit, last: => Unit)(upload: Seq[ExpertUploads.Item] => Unit): Unit =
    first
    if coming.nonEmpty then
      val tier = byLayer(set)
      val start = System.nanoTime()
      upload(coming.map(c => ExpertUploads.Item(set, tier.members(c.key)._2, tier.at(c.slot))))
      coming.foreach(c => tier.heat.filled(c.key, c.slot))
      last
      shares(set).link.took(shares(set).onLink(coming.size), System.nanoTime() - start)

  private def admit(set: DevExperts, picks: Routes, n: Int)(upload: (Int, DevPtr) => Unit): Unit =
    val tier = byLayer(set)
    if !forceCpu && tier.slots > 0 then
      val offset = tier.key(set, 0)
      val cost = rates(set).bandwidth / transfers(set).foreground
      def consider(e: Int, uses: Int, held: Int => Boolean): Unit =
        tier.heat.admit(offset + e, uses, cost, tier.priorMisses, staging > 0, held)(slot => upload(e, tier.at(slot)))
      if n == 1 then
        // The router picks distinct IDs in a row.
        val held = (key: Int) => picks.experts.contains(key - offset)
        picks.experts.foreach(e => consider(e, 1, held))
      else
        val uses = usesOf(set, picks.experts)
        val held = (key: Int) => uses.isDefinedAt(key - offset) && uses(key - offset) > 0
        scallama.loop(uses.length)(e => if uses(e) > 0 then consider(e, uses(e), held))

  private def onProcessor(set: DevExperts, split: ExpertSplit): Boolean = staging == 0 ||
    split.onProcessor(set.slotBytes, rates(set).bandwidth, transfers(set).foreground, forceCpu)

  def alongside(set: DevExperts, split: ExpertSplit, x: Array[Float], act: Activation)(card: => Unit): Array[Float] =
    dispatch(set, split)(kernel => split.compute(kernel, set.onHost, x, act))(card)

  /** Raw products in the order of the cold slots. The card then sums all slots in router order. */
  def products(set: DevExperts, split: ExpertSplit, x: Array[Float])(card: => Unit): Array[Float] =
    dispatch(set, split)(kernel => split.products(kernel, set.onHost, x))(card)

  /** The driver stays on the engine thread. A failing card pass still waits for its CPU job to
    * finish before the workspace, the input or the file mapping can be reused or closed. The card
    * pass's failure is the one that is thrown. It may say that the layer begins again
    * (`ExpertLending.settled`).
    */
  private def dispatch(set: DevExperts, split: ExpertSplit)(run: ExpertKernel => Array[Float])(card: => Unit): Array[Float] =
    cpuMisses += byLayer(set)
    def compute() =
      val start = System.nanoTime()
      val mix = run(workspaces(set))
      if split.rows <= workspaces(set).maxRows then
        shares.get(set).foreach(s => s.processor.took(s.onProcessor(split.cold.length), System.nanoTime() - start))
      mix
    if split.resident.isEmpty then compute()
    else
      val result = CompletableFuture.supplyAsync(() => compute(), cpu)
      Closing.inOrder(() => card, () => result.join(): Unit)
      result.join()

  def beginPass(steps: Int): Unit =
    this.steps = steps
    cpuMisses.clear()

  def between(nanos: Long)(account: (Long, Int) => Unit): Unit =
    if nanos > 0 then for _ <- 0 until steps do
      decoded += 1
      // While all of them are here, nobody counts their uses, and the count stays as it is.
      tiers.filterNot(_.heat.whole).foreach(_.completed(decoded))
    dirty = true
    if history.nonEmpty && checkpoint.due() then save()
    copies.foreach(_.between(if cpuMisses.isEmpty then 0L else nanos, link, cpuMisses)(account))

  def close(): Unit = Closing.inOrder(save, cpu.close, () => Closing.all(workspaces.values.toSet), () => copies.foreach(_.close()))

private[cuda] object HybridExperts:
  private def counted(here: Int, all: Int): String = s"$here of $all on the card"

  /** `line`, which `prepare` of `models` wrote, with the experts in lent memory included among
    * the experts it counts.
    */
  def serving(line: String, models: Seq[HybridExperts], l: ExpertLending.Lent): String =
    val lent = f"(${l.bytes / 1e9}%.2f GB) in memory kept for conversations until those need it"
    val (own, all) = (models.map(_.tiers.map(_.capacity).sum).sum, models.map(_.layers.map(_.count).sum).sum)
    if line.contains(counted(own, all)) then line.replace(counted(own, all), s"${counted(own + l.slots, all)}, ${l.slots} of them $lent")
    else s"${line.stripSuffix(".")}. ${l.slots} experts are $lent"

  /** An expert on its way to a slot of its pool. */
  final case class Coming(key: Int, slot: Int)
  /** What the processor computes, and what comes to the card meanwhile. */
  final case class Division(processor: Option[ExpertSplit], coming: Seq[Coming])

  private val Arrivals = 5 // timed uploads
  private val Several = 8  // experts in one upload that stands for a batch's upload
