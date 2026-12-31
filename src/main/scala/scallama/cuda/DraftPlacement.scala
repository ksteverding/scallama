package scallama.cuda

import scallama.{HeapRestart, LoadParts, Sizes, VectorModule}
import scallama.backend.{CpuBackend, Footprint, HostMemory, TrialConditions}
import scallama.backend.KvCacheType
import scallama.gguf.GgufFile
import scallama.model.{Batches, DenseDraftCost, DenseRequest, DeviceNeeds, ModelConfig, Transformer}
import scallama.cpu.{DenseLayout, DenseTimes, DenseWeights}
import scala.collection.mutable
import scala.util.Using
import scala.util.control.NonFatal

/** Computes the cost of the proposer at both legal physical placements before a request
  * owns its KV memory. A saved decision chooses the serving placement before any target weights move.
  */
private[scallama] object DraftPlacement:
  enum Side:
    case CPU, CUDA

    def proposer: DenseRequest.Proposer = this match
      case CPU => DenseRequest.Proposer.CPU
      case CUDA => DenseRequest.Proposer.CUDA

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

  def draftStep(device: Int, exact: Boolean, stable: Boolean, format: KvCacheType, gemmMinBatch: Int)(file: GgufFile, batch: Int): TrialConditions.Result[Double] =
    val config = ModelConfig.fromGguf(file)
    Using.resource(CudaBackend(device, exact, gemmMinBatch, kvCacheType = format, stableBatching = stable, adapting = false,
      scoreCap = config.attentionSoftCap, addedGroups = draftGroups(file))) { probe =>
      val session = Transformer(probe, file, batch).newSession(1)
      try DenseDraftCost.stepTime(session, file.get[Int]("tokenizer.ggml.bos_token_id").getOrElse(0))
      finally session.release()
    }

  final case class Price(single: Double, active: Double, step: Double, width: Int, layout: DenseLayout):
    def said: String = f"${active / 1e6}%.1f ms/token at $width guesses, step ${step / 1e6}%.2f ms, one row ${single / 1e6}%.1f ms, target layout ${layout.id}"
  private def price(layout: DenseLayout, cost: DenseDraftCost, limit: Int): Price =
    val k = cost.bestWidth(limit)
    Price(cost.paired, cost.perToken(k), cost.draftNanos, k, layout)

  final case class Forecast(layout: DenseLayout, cost: DenseDraftCost)

  /** Keeps the measured work that all layouts share, and replaces only the quoted target
    * products, the displaced layers and the proposer step for the candidate placement.
    */
  def forecast(curves: Map[DenseLayout, DenseTimes], live: DenseDraftCost, step: Double, limit: Int)
      (target: DenseTimes => Int => Double): Forecast =
    val costs = curves.map { (layout, times) =>
      val pass = target(times)
      val cost = DenseDraftCost(n => (live.estimate(n, live.paired) + pass(n) - live.target(n)).max(1),
        live.plain(live.paired), step, live.sameFamily)
      layout -> cost
    }
    val best = DenseLayout.drafting(costs, limit)
    Forecast(best, costs(best))

  final case class Decision(quotes: Map[Side, Price], plain: Double, positions: Int):
    private def pays(p: Price) = p.active < plain.min(p.single) && DenseDraftCost.fitsQuiet(p.single, plain, positions)
    val winner = Side.values.filter(quotes.get(_).exists(pays)).minByOption(quotes(_).active)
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
  def remeasure(setting: Option[String] = sys.env.get("SCALLAMA_DENSE_DRAFT_REMEASURE")): Boolean = setting.contains("1")

  final class Choice(legal: Set[Side], record: Option[ExpertHistory.Record], forced: Option[Side], limit: Int, positions: Int,
      again: Boolean, minimum: Int = 0, val rival: Option[Geometry] = None, reasons: Map[Side, String] = Map.empty):
    private def fresh = Visit(Option.unless(again)(record.flatMap(read(_, limit, positions))).flatten)
    // A placement key names memory-dependent geometry (context, prepared) that can change
    // between retries of one load. The comparison must keep its progress across those changes.
    private val visit = visiting.value.fold(fresh)(_.getOrElseUpdate(minimum -> s"$positions/$limit", fresh))
    private def available = legal -- visit.unavailable.keySet
    private val saved = visit.saved.filter(d => visit.unavailable.isEmpty && visit.changed.isEmpty && d.quotes.keySet == legal)
    private def decision = visit.outcomes.get(available).orElse(saved.filter(_ => forced.isEmpty))
    private def decline(d: Decision): Nothing = throw LoadParts.WithoutPartner(IllegalArgumentException(d.declined(reasons ++ visit.unavailable)))
    private val selected = decision.map(d => d.winner.getOrElse(decline(d))).filter(available)
    val side: Side = forced match
      case Some(s) if available(s) => s
      case Some(s) => throw IllegalArgumentException(s"the requested $s draft placement exceeds its memory budget")
      case None => selected.orElse(Side.values.find(s => available(s) && !visit.checked.contains(s)))
        .orElse(Side.values.find(available)).getOrElse(throw LoadParts.WithoutPartner(IllegalArgumentException("neither draft placement fits alongside the target. " +
          Side.values.map(s => s"$s unavailable (${(reasons ++ visit.unavailable).getOrElse(s, "outside the memory budget")})").mkString(", "))))

    def measuring: Boolean = forced.isEmpty && decision.isEmpty
    def comparingRival: Boolean = side == Side.CPU && measuring && available(Side.CUDA) && !visit.checked.contains(Side.CUDA)

    def rejectTrial(): Unit = visit.changed += side

    def measureRival(step: => TrialConditions.Result[Double]): Option[Double] =
      require(comparingRival, "the CUDA rival needs an active host proposer comparison")
      try
        val time = step
        if !time.keep then rejectTrial()
        Some(time.value)
      catch
        case CudaError.Terminal(error) => throw error
        case NonFatal(error) =>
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

    def confirm(layout: DenseLayout, cost: DenseDraftCost, alternate: Option[Forecast] = None): Unit =
      if forced.isDefined then visit.checked(side) = price(layout, cost, limit)
      else if selected.isEmpty then
        if !cost.reliable || alternate.exists(!_.cost.reliable) then rejectTrial()
        visit.checked(side) = price(layout, cost, limit)
        val known = alternate.map(f => Side.CUDA -> price(f.layout, f.cost, limit)).toMap ++ visit.checked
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
      catch case e: LoadParts.WithoutPartner if request.minimum == 0 && plain =>
        targetOnly(Some(e.getMessage))

  final case class Geometry(host: KvCacheType, batch: Int, split: DenseBudget.Split, context: Int, prepared: Boolean):
    def key = s"$host/$batch/${split.count}/${split.stage}/${split.layerSlabs}/$context/$prepared"

  def apply(r: DenseRequest, plan: DensePlan, memory: DenseBudget.Snapshot): Option[Choice] =
    r.draft.filter(_ => r.compareProposer).map { file =>
      if r.verificationLimit < 1 then throw LoadParts.WithoutPartner(IllegalArgumentException("one target position cannot hold a verification pass"))
      Search(r, plan, memory).choose(file)
    }

  /** The first host format that fits wins. Each device keeps only its last refusal. All
    * shortages of the heap are kept, so a restart can use the smallest heap at the best layer
    * boundary.
    */
  private final class Search(r: DenseRequest, plan: DensePlan, memory: DenseBudget.Snapshot):
    private val routes = plan.routes(r)
    private val formats = plan.hosts
    private val refusals = mutable.Map.empty[Side, String]
    private val shortages = mutable.ArrayBuffer.empty[(DenseBudget.RestartPlacement, DenseBudget.HeapShortage)]

    private def fit(size: DenseSize, stream: Boolean): Either[String, DenseBudget.Split] =
      size.choose(memory.free, Some(stream)).flatMap { split =>
        size.hostFit(split) match
          case Right(_) => Right(split)
          case Left(h: DenseBudget.HeapShortage) =>
            shortages += DenseBudget.RestartPlacement(split.count, split.stage, h.live) -> h
            Left(h.message)
          case Left(reason) => Left(reason.message)
      }

    private def geometry(request: DenseRequest, side: Side): Seq[Geometry] =
      formats.iterator.map { host =>
        val sizes = plan.sizes(request.withProposer(side.proposer), host, memory.host)
        try routes.flatMap { stream =>
          DenseBudget.best(sizes.map(s => s -> fit(s, stream))) match
            case Left(why) =>
              refusals(side) = why
              None
            case Right(DenseBudget.Pick(size, split)) =>
              val positions = request.servingContext(size.context(split, memory.free))
              val rows = size.residualRows(split, positions, memory.free)
              val room = DenseLayout.Room(size.available(split, positions, rows), size.hostNeed(split, positions, rows))
              val prepared = room.fits(DenseWeights.bytes(size.matrices.take(split.count).flatten))
              Some(Geometry(host, size.batch, split, positions, prepared))
        }
        catch case _: HeapRestart.Requirement if host != formats.last => Seq.empty
      }.find(_.nonEmpty).getOrElse(Seq.empty)

    private def record(file: GgufFile, placements: String): Option[ExpertHistory.Record] =
      import plan.{deviceKey, exact, format, stable}
      for a <- r.file.mappedIdentity; b <- file.mappedIdentity yield
        val key = FileStore.key("dense-partner-v4", a, b, deviceKey, ExpertHistory.processor(HostMemory.cpuQuota),
          Seq(placements, format, exact, stable, r.positions, r.slots, r.sharing, r.automaticContext, r.route, r.forced, r.minimum,
            r.overlap, r.draftLimit, sys.env.get("SCALLAMA_DENSE_LAYOUT")).mkString("|"))
        ExpertHistory.Record(FileStore.byDefault, "dense-partner", key, RecordBytes)

    def choose(file: GgufFile): Choice =
      val forced = sys.env.get("SCALLAMA_DENSE_DRAFT_DEVICE").map {
        case "cpu" => Side.CPU
        case "cuda" => Side.CUDA
        case other => throw IllegalArgumentException(s"unknown SCALLAMA_DENSE_DRAFT_DEVICE '$other' (cpu or cuda)")
      }
      if r.slots > 1 then
        val c = ModelConfig.fromGguf(file)
        if c.perLayerInput.nonEmpty || c.remembers || c.trainedContext < 2 then
          throw LoadParts.WithoutPartner(IllegalArgumentException("the shared draft needs rewindable caches and ordinary token inputs"))
      val devices = candidates(file, forced, r.config.attentionSoftCap, why => refusals(Side.CUDA) = why)
      val geometries = Side.values.map(side => side -> (if devices(side) then geometry(r, side) else Seq.empty)).toMap
      val legal = geometries.collect { case (side, plans) if plans.nonEmpty => side }.toSet
      if legal.isEmpty then DenseBudget.smallestHeap(shortages.toSeq).foreach(_.demand())
      // The record's key names the processor's vector species, a class of the vector module. So
      // the module is asked for before the key is made.
      VectorModule.demand(VectorModule.ComputePlace.ProcessorLayers, "this model")
      for side <- forced if r.explicitContext && !legal(side) do
        scallama.DenseLoading.explicit(r.positions, r.slots, least = 2) { n =>
          if n < 2 || geometry(r.copy(positions = n), side).isEmpty then
            throw scallama.DenseLoading.Capacity(IllegalArgumentException(s"the requested $side draft placement exceeds its memory budget"))
        }
      val placements = Side.values.map(s => geometries(s).map(_.key).mkString(",")).mkString("|")
      val saved = record(file, placements)
      val cuda = geometries(Side.CUDA)
      // A competing staging boundary and the passes of several requests need completed
      // measurements on each device.
      val rival = cuda.minByOption(_.split).filter(_ => r.slots == 1 && cuda.map(_.split.count).distinct.size == 1)
      Choice(legal, saved, forced, limit = r.verificationLimit,
        positions = if r.automaticContext then r.config.automaticContext else r.positions,
        again = remeasure(), minimum = r.minimum, rival = rival, reasons = refusals.toMap)

  /** Shared drafting opens a full cache for every slot. Each of the two planes of a
    * cache is allocated separately, including alignment between layers.
    */
  private[cuda] def cache(needs: Footprint, context: Int, slots: Int, page: Long): Long =
    val n = context.min(needs.context)
    if slots == 1 then needs.cache(n) else
      val plane = needs.layers.foldLeft(0L) { (bytes, layer) =>
        Math.addExact(bytes, DenseWorkspace.aligned(Math.multiplyExact(layer.rowBytes, n.min(layer.window).toLong)))
      }
      Math.multiplyExact(2L * slots, Sizes.aligned(plane, page))

  /** The draft's full KV and scratch live on the JVM heap. Its matrices and vocabulary
    * projection remain mapped. The processor team owns the row scratch.
    */
  final case class Host(file: GgufFile, batch: Int, slots: Int = 1):
    val config = ModelConfig.fromGguf(file)
    private val widths = file.tensors.valuesIterator.filter(_.shape.length == 2).map(_.cols).toVector
    private val widest = widths.max
    private val kv = DeviceNeeds(file, None, config, batch, config.trainedContext, _ * 4L)
    private val experts = file.tensors.valuesIterator.filter(_.shape.length == 3).map(_.elems).sum
    private val decoded = 4L * experts.min(CpuBackend.DecodedExpertFloats)
    // A single slot grows alongside its old cache. Shared slots start at the full size.
    private val caches = if slots == 1 then 2 else slots
    private val embeddings = if slots == 1 then 0L else 4L * Batches.residualRows(batch) * config.dim
    def heap(context: Int): Long = DenseBudget.activations(file, config, batch, 1) + DenseBudget.attentionHeap(config, batch) +
      kv.cache(context.min(config.trainedContext), caches) + decoded + embeddings +
      4L * widest * Runtime.getRuntime.availableProcessors() + 4L * slots * config.vocabSize
    def bytes(context: Int): Long = file.byteSize + heap(context)
