package scallama.cuda

import scallama.{HeapRestart, VectorModule}
import scallama.backend.HostMemory
import scallama.backend.KvCacheType
import scallama.gguf.GgufFile
import scallama.model.{DenseDraftCost, DenseRequest, ModelConfig}
import scallama.cpu.{DenseLayout, DenseTimes, DenseWeights}
import scala.collection.mutable

/** Computes the cost of the proposer at both legal physical placements before a request
  * owns its KV memory. A saved decision chooses the serving placement before any target weights move.
  */
private[scallama] object DensePartner:
  enum Side:
    case CPU, CUDA

  def candidates(file: GgufFile, forced: Option[Side], targetCap: Option[Float] = None,
      refuseCuda: String => Unit = _ => ()): Set[Side] =
    val draft = ModelConfig.fromGguf(file)
    val refusal =
      if draft.experts.nonEmpty then Some(scallama.LoadParts.RoutedDraft)
      else Option.when(draft.attentionSoftCap != targetCap)(
        "Cannot place the draft on CUDA beside a split target because their attention soft caps differ. Use SCALLAMA_DENSE_DRAFT_DEVICE=cpu.")
    refusal.fold(Side.values.toSet) { why =>
      require(!forced.contains(Side.CUDA), why)
      refuseCuda(why)
      Set(Side.CPU)
    }

  // The temporary backend shares the primary context. Its arena frees the whole small model
  // before the target takes any weight slabs or product workspace. The backend belongs to the
  // proposer alone, so its kernels use the proposer's soft cap, whatever the target's is.
  private[cuda] def draftGroups(file: GgufFile): Option[Set[KernelRows.Added]] =
    Some(DenseEntries.added(file.tensors.values))

  def draftStep(device: Int, exact: Boolean, stable: Boolean, format: KvCacheType, gemmMinBatch: Int)(file: GgufFile, batch: Int): Double =
    val config = ModelConfig.fromGguf(file)
    scala.util.Using.resource(CudaBackend(device, exact, gemmMinBatch, kvCacheType = format, stableBatching = stable, adapting = false,
      scoreCap = config.attentionSoftCap, addedGroups = draftGroups(file))) { probe =>
      val session = scallama.model.Transformer(probe, file, batch).newSession(1)
      try DenseDraftCost.stepTime(session, file.get[Int]("tokenizer.ggml.bos_token_id").getOrElse(0))
      finally session.release()
    }

  final case class Price(single: Double, active: Double, step: Double, width: Int, layout: DenseLayout):
    def said: String = f"${active / 1e6}%.1f ms/token at $width guesses, step ${step / 1e6}%.2f ms, singleton ${single / 1e6}%.1f ms, target layout ${layout.id}"
  private def price(layout: DenseLayout, cost: DenseDraftCost, limit: Int): Price =
    val k = cost.bestWidth(limit)
    Price(cost.paired, cost.perToken(k), cost.draftNanos, k, layout)

  /** Keeps the measured work that all layouts share, and replaces only the quoted target
    * products, the displaced layers and the proposer step for the candidate placement.
    */
  def forecast(curves: Map[DenseLayout, DenseTimes], live: DenseDraftCost, step: Double, limit: Int)
      (target: DenseTimes => Int => Double): (DenseLayout, DenseDraftCost) =
    val costs = curves.map { (layout, times) =>
      val pass = target(times)
      val cost = DenseDraftCost(n => (live.estimate(n, live.paired) + pass(n) - live.target(n)).max(1),
        live.plain(live.paired), step, live.sameFamily)
      layout -> cost
    }
    val best = DenseLayout.drafting(costs, limit)
    best -> costs(best)

  final case class Decision(quotes: Map[Side, Price], plain: Double, positions: Int):
    val winner = Side.values.filter(side => quotes.get(side).exists(p =>
      p.active < plain.min(p.single) && DenseDraftCost.fitsQuiet(p.single, plain, positions))).minByOption(side => quotes(side).active)
    private def prices(reasons: Map[Side, String])(render: Price => String) =
      Side.values.map(side => quotes.get(side).fold(s"$side unavailable (${reasons.getOrElse(side, "outside the memory budget")})")(p => s"$side ${render(p)}")).mkString(", ")
    def declined(reasons: Map[Side, String]): String =
      val paused = Side.values.flatMap(s => quotes.get(s).filter(p => p.active < plain && !DenseDraftCost.fitsQuiet(p.single, plain, positions))
        .map(p => f"$s rises to ${p.single / 1e6}%.1f ms/token when proposals pause"))
      val when = if paused.nonEmpty then " when proposals pause" else ""
      val where = if quotes.size == Side.values.length then "on this machine" else "with the available draft placement"
      val active = prices(reasons)(p => f"${p.active / 1e6}%.1f ms (target layout ${p.layout.id})")
      val baseline = quotes.getOrElse(Side.CPU, quotes(Side.CUDA)).layout.id
      val overrides = Side.values.filter(quotes.contains).map(s => s"SCALLAMA_DENSE_DRAFT_DEVICE=${s.toString.toLowerCase(java.util.Locale.ROOT)}")
      f"plain decoding is faster $where$when. Expected time per delivered token is $active, plain ${plain / 1e6}%.1f ms (target layout $baseline). " +
        paused.map(_ + ". ").mkString + s"Set SCALLAMA_DENSE_DRAFT_REMEASURE=1 to compare again. To force the draft set ${overrides.mkString(" or ")}"
    def said(reasons: Map[Side, String]): String = prices(reasons)(_.said)

  // One atomic record covers every legal device, including when they all lost to plain decoding.
  val RecordBytes = 4 + 8 + 2 * 32
  private val emptyPrice = Price(0, 0, 0, 0, DenseLayout.Float32)
  private def write(record: ExpertHistory.Record, d: Decision): Unit = record.write { out =>
    out.putInt(d.winner.fold(-1)(_.ordinal)).putDouble(d.plain)
    Side.values.foreach { s =>
      val p = d.quotes.getOrElse(s, emptyPrice)
      out.putDouble(p.single).putDouble(p.active).putDouble(p.step).putInt(p.width).putInt(p.layout.ordinal): Unit
    }
  }
  private def read(record: ExpertHistory.Record, limit: Int, positions: Int): Option[Decision] = record.read().flatMap { in =>
    val winner = in.getInt()
    val plain = in.getDouble()
    val prices = Side.values.flatMap { s =>
      val (single, active, step) = (in.getDouble(), in.getDouble(), in.getDouble())
      val (width, layout) = (in.getInt(), in.getInt())
      DenseLayout.values.lift(layout).map(l => s -> Price(single, active, step, width, l))
    }.toMap
    val quotes = prices.filterNot(_._2 == emptyPrice)
    val valid = quotes.values.forall(p => Seq(p.single, p.active, p.step).forall(n => n > 0 && n.isFinite) && p.width >= 1 && p.width <= limit)
    Option.when(plain > 0 && plain.isFinite && prices.size == Side.values.length && valid && quotes.nonEmpty)(
      Decision(quotes, plain, positions)).filter(_.winner.fold(-1)(_.ordinal) == winner)
  }

  private class Visit(cached: => Option[Decision]):
    lazy val saved = cached
    val checked = mutable.Map.empty[Side, Price]
    val layouts = mutable.Map.empty[Side, DenseLayout]
    val changed = mutable.Set.empty[Side]
    val unavailable = mutable.Map.empty[Side, String]
    val outcomes = mutable.Map.empty[Set[Side], Decision]
  private val visiting = LoadScope[mutable.Map[(Int, String), Visit]]()
  def comparing[A](load: => A): A = visiting.during(mutable.Map.empty)(load)
  def remeasure(again: Boolean, setting: Option[String] = sys.env.get("SCALLAMA_DENSE_DRAFT_REMEASURE")): Boolean = again || setting.contains("1")

  final class Choice(legal: Set[Side], record: Option[ExpertHistory.Record], forced: Option[Side], limit: Int, positions: Int,
      again: Boolean, minimum: Int = 0, val rival: Option[Geometry] = None, placementKey: String = "", reasons: Map[Side, String] = Map.empty):
    private def fresh = Visit(Option.unless(again)(record.flatMap(read(_, limit, positions))).flatten)
    // A placement key names memory-dependent geometry (context, prepared) that can change
    // between retries of one load. The comparison must keep its progress across those changes.
    private val visit = visiting.value.fold(fresh)(_.getOrElseUpdate(minimum -> s"$positions/$limit", fresh))
    private def available = legal -- visit.unavailable.keySet
    private val saved = visit.saved.filter(d => visit.unavailable.isEmpty && visit.changed.isEmpty && d.quotes.keySet == legal)
    private def decision = visit.outcomes.get(available).orElse(saved.filter(_ => forced.isEmpty))
    private def decline(d: Decision): Nothing = throw scallama.LoadParts.WithoutPartner(IllegalArgumentException(d.declined(reasons ++ visit.unavailable)))
    private val selected = decision.map(d => d.winner.getOrElse(decline(d))).filter(available)
    val side: Side = forced match
      case Some(s) if available(s) => s
      case Some(s) => throw IllegalArgumentException(s"the requested $s draft placement exceeds its memory budget")
      case None => selected.orElse(Side.values.find(s => available(s) && !visit.checked.contains(s)))
        .orElse(Side.values.find(available)).getOrElse(throw scallama.LoadParts.WithoutPartner(IllegalArgumentException("neither draft placement fits alongside the target. " +
          Side.values.map(s => s"$s unavailable (${(reasons ++ visit.unavailable).getOrElse(s, "outside the memory budget")})").mkString(", "))))

    def measuring: Boolean = forced.isEmpty && decision.isEmpty
    def comparingRival: Boolean = side == Side.CPU && measuring && available(Side.CUDA) && !visit.checked.contains(Side.CUDA)

    def measureRival(step: => Double): Option[Double] =
      require(comparingRival, "the CUDA rival needs an active host proposer comparison")
      try Some(step)
      catch
        case CudaError.Terminal(error) => throw error
        case scala.util.control.NonFatal(error) =>
          visit.unavailable(Side.CUDA) = scallama.Messages.text(error)
          None

    def layout: Option[DenseLayout] = visit.layouts.get(side).orElse(decision.flatMap(_.quotes.get(side)).map(_.layout))
    def useLayout(current: DenseLayout)(best: => DenseLayout): Unit = if !layout.contains(current) then
      val next = best
      // Native allocation can fail after the saved geometry fit. Compute the price of both
      // devices again for this load, and leave the complete comparison on disk intact.
      val stale = layout.nonEmpty
      if stale then
        visit.changed += side
        visit.checked.clear()
        visit.outcomes.clear()
      visit.layouts(side) = next
      if next != current || stale then throw DenseBoundary.Reopen()

    def failed(why: String = "allocation failed during this load"): Unit = if forced.isEmpty && available.size > 1 then
      visit.unavailable(side) = why
      visit.checked.remove(side)
      throw DenseBoundary.Reopen()

    def confirm(layout: DenseLayout, cost: DenseDraftCost, alternate: Option[(DenseLayout, DenseDraftCost)] = None): Unit =
      if forced.isDefined then visit.checked(side) = price(layout, cost, limit)
      else if selected.isEmpty then
        visit.checked(side) = price(layout, cost, limit)
        val known = alternate.map((l, c) => Side.CUDA -> price(l, c, limit)).toMap ++ visit.checked
        if visiting.value.isDefined && !available.subsetOf(known.keySet) then throw DenseBoundary.Reopen()
        val quotes = known.filter((s, _) => available(s))
        val plain = quotes.get(Side.CPU).fold(cost.plain(cost.paired))(_.single)
        val d = Decision(quotes, plain, positions)
        // A predicted CUDA win, or an outright decline, needs completed verification on CUDA's own layout.
        if alternate.nonEmpty && !d.winner.contains(side) then
          throw DenseBoundary.Reopen()
        visit.outcomes(available) = d
        if visit.unavailable.isEmpty && visit.changed.isEmpty && quotes.keySet == legal then record.foreach(write(_, d))
        if d.winner.isEmpty then decline(d)
        if !d.winner.contains(side) then throw DenseBoundary.Reopen()
      for d <- decision.orElse(saved); previous <- d.quotes.get(side) do
        cost.unpaired((cost.paired + d.plain - previous.single).max(1))

    def said: String =
      val prices = decision.fold(visit.checked.get(side).fold("")(p => s"$side ${p.said}"))(_.said(reasons ++ visit.unavailable))
      val why = if forced.isDefined then " (forced)" else if saved.isDefined then " (saved choice)" else ""
      s" Draft on $side$why. $prices."

  /** A saved decline is read with the current geometry before either the target's or the
    * proposer's weights move. Reuse this empty backend only if plain admission chose it too.
    */
  final case class Admission(request: DenseRequest, choice: Option[Choice], leftOut: Option[String])
  def admit(request: DenseRequest, plain: => Boolean)(choose: => Option[Choice]): Admission =
    def targetOnly(why: Option[String]) = Admission(request.unpaired, None, why)
    if request.draft.isEmpty then targetOnly(None) // This includes the fresh backend after a cold decline.
    else
      try Admission(request, choose, None)
      catch case e: scallama.LoadParts.WithoutPartner if request.minimum == 0 && plain =>
        targetOnly(Some(e.getMessage))

  final case class Geometry(host: KvCacheType, batch: Int, split: DenseBudget.Split, context: Int, prepared: Boolean):
    def key = s"$host/$batch/${split.count}/${split.stage}/${split.layerSlabs}/$context/$prepared"

  def apply(r: DenseRequest, arena: DeviceMemory, kernels: Kernels, exact: Boolean, format: KvCacheType, autoKv: Boolean, free: Long,
      stable: Boolean, device: String, again: Boolean, room: DenseBudget.HostRoom): Option[Choice] = r.draft.filter(_ => r.compareProposer).map { file =>
    if r.verificationLimit < 1 then throw scallama.LoadParts.WithoutPartner(IllegalArgumentException("one target position cannot hold a verification pass"))
    val routes = r.route.orElse(Option.when(exact || stable)(false)).fold(Seq(true, false))(Seq(_))
    val formats = DenseBudget.hostFormats(format, autoKv, HeapRestart.restarted)
    val refusals = mutable.Map.empty[Side, String]
    val heapShortages = mutable.ArrayBuffer.empty[(DenseBudget.Split, DenseBudget.HeapShortage)]
    def geometry(r: DenseRequest, side: Side) =
      formats.iterator.map { host =>
        val sizes = DenseBudget.batches(r.batch, r.config.causal, r.imageRows).map(n =>
          DenseSize(r.copy(hostDraft = side == Side.CPU, batch = n), kernels, arena, exact, format, host, room))
        try routes.flatMap { stage =>
          DenseBudget.best(sizes.map(s => s -> s.choose(free, Some(stage)).flatMap { p =>
            val fit = s.hostFit(p)
            fit.left.toOption.collect { case h: DenseBudget.HeapShortage => heapShortages += ((p, h)) }
            fit.map(_ => p).left.map(_.message)
          })).fold(why => { refusals(side) = why; None }, { (s, p) =>
            val positions = r.servingContext(s.context(p, free))
            val rows = s.residualRows(p, positions, free)
            val room = DenseLayout.Room(s.available(p, positions, rows), s.hostNeed(p, positions, rows))
            Some(Geometry(host, s.batch, p, positions, room.fits(DenseWeights.bytes(s.matrices.take(p.count).flatten))))
          })
        }
        catch case _: HeapRestart.Requirement if host != formats.last => Seq.empty
      }.find(_.nonEmpty).getOrElse(Seq.empty)
    val forced = sys.env.get("SCALLAMA_DENSE_DRAFT_DEVICE").map {
      case "cpu" => Side.CPU
      case "cuda" => Side.CUDA
      case other => throw IllegalArgumentException(s"unknown SCALLAMA_DENSE_DRAFT_DEVICE '$other' (cpu or cuda)")
    }
    val devices = candidates(file, forced, r.config.attentionSoftCap, why => refusals(Side.CUDA) = why)
    val geometries = Side.values.map(side => side -> (if devices(side) then geometry(r, side) else Seq.empty)).toMap
    val legal = geometries.collect { case (side, plans) if plans.nonEmpty => side }.toSet
    if legal.isEmpty then
      val placements = heapShortages.toSeq.map((p, h) => DenseBudget.RestartPlacement(p.count, p.stage, h.live) -> h)
      DenseBudget.smallestHeap(placements).foreach { h =>
        HeapRestart.demand(h.live, h.limit, h.hostFree, h.restartMessage, h.message, h.mapped)
      }
    // The record's key names the processor's vector species, a class of the vector module. So
    // the module is asked for before the key is made.
    VectorModule.demand(VectorModule.Place.ProcessorLayers, "this model")
    for side <- forced if r.explicitContext && !legal(side) do
      scallama.DenseLoading.explicit(r.positions, r.slots, least = 2) { n =>
        if n < 2 || geometry(r.copy(positions = n), side).isEmpty then
          throw scallama.DenseLoading.Capacity(IllegalArgumentException(s"the requested $side draft placement exceeds its memory budget"))
      }
    val placements = Side.values.map(s => geometries(s).map(_.key).mkString(",")).mkString("|")
    val record = for a <- r.file.mappedIdentity; b <- file.mappedIdentity yield
      val key = Kept.key("dense-partner-v4", a, b, device, ExpertHistory.processor(HostMemory.cpuQuota),
        Seq(placements, format, exact, stable, r.positions, r.slots, r.sharing, r.automaticContext, r.route, r.forced, r.minimum,
          r.overlap, r.draftLimit, sys.env.get("SCALLAMA_DENSE_LAYOUT")).mkString("|"))
      ExpertHistory.Record(Kept.byDefault, "dense-partner", key, RecordBytes)
    val cuda = geometries(Side.CUDA)
    // A competing staging boundary needs its own completed passes.
    val rival = cuda.minByOption(g => (g.split.count, g.split.stage == 0)).filter(_ => cuda.map(_.split.count).distinct.size == 1)
    Choice(legal, record, forced, r.verificationLimit, if r.automaticContext then r.config.automaticContext else r.positions, remeasure(again), r.minimum, rival, placements, refusals.toMap)
  }

  /** The draft's full KV and scratch live on the JVM heap. Its matrices and vocabulary
    * projection remain mapped. The processor team owns the row scratch.
    */
  final case class Host(file: GgufFile, batch: Int):
    val config = ModelConfig.fromGguf(file)
    private val widths = file.tensors.valuesIterator.filter(_.shape.length == 2).map(_.cols).toVector
    private val widest = widths.max
    private val kv = scallama.model.DeviceNeeds(file, None, config, batch, config.trainedContext, _ * 4L)
    private val experts = file.tensors.valuesIterator.filter(_.shape.length == 3).map(_.elems).sum
    private val decoded = 4L * experts.min(scallama.backend.CpuBackend.DecodedExpertFloats)
    def heap(context: Int): Long = DenseBudget.activations(file, config, batch, 1) + DenseBudget.attentionHeap(config, batch) +
      2 * kv.cache(context.min(config.trainedContext)) + decoded +
      4L * widest * Runtime.getRuntime.availableProcessors() + 4L * config.vocabSize
    def bytes(context: Int): Long = file.byteSize + heap(context)
