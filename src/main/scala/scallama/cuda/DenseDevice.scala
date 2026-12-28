package scallama.cuda

import scallama.median
import scallama.backend.{Closing, CpuBackend, HostMemory, KvCacheType, StablePass}
import scallama.cpu.{DenseLayout, DenseTimes, DenseTrial, DenseWeights}
import scallama.cuda.CudaBackend.DevWeight
import scallama.gguf.{GgufFile, TensorInfo}
import scallama.model.{Batches, DenseDraftCost, DenseLoadTimes, DensePair, DensePlacement, DenseRequest, DenseStage, DenseTiming, Transformer}

import scala.collection.mutable

/** Holds the target model's staging buffer on the card (`slot`) and runs the trials at load time.
  * Layers are uploaded into this buffer one after the other, so nothing decoded from an address
  * in it may be kept. Everything here runs on the engine's CUDA thread.
  */
private[cuda] final class DenseDevice(candidate: DenseRequest, driver: Driver, arena: DeviceMemory, kernels: Kernels, products: Products,
    exact: Boolean, stable: Boolean, format: KvCacheType, autoKv: Boolean, aloneFormat: KvCacheType, deviceKey: String, again: Boolean, plainBackend: Boolean, draftStep: (GgufFile, Int) => Double) extends AutoCloseable:
  private val clock = DenseLoadTimes()
  private val DenseBudget.Snapshot(free, hostRoom) = arena.admitting(DenseBudget.snapshot(driver.reportedMemory, driver.integrated))
  scallama.DenseLoading.planning(candidate)
  private val admission = DensePartner.admit(candidate, plainBackend) {
    DensePartner(candidate, arena, kernels, exact, format, autoKv, free, stable, deviceKey, again, hostRoom)
  }
  private val partner = admission.choice
  private val request = partner.fold(admission.request)(p => candidate.copy(hostDraft = p.side == DensePartner.Side.CPU))
  private val route = request.route.orElse(Option.when(exact || stable)(false))
  private final case class Boundary(size: DenseSize, split: DenseBudget.Split)
  private final case class Selection(size: DenseSize, split: DenseBudget.Split, context: Int, alone: Boundary, contest: Option[DenseBoundary.Choice], serial: Option[Boundary])
  private def plan(host: KvCacheType, request: DenseRequest): Selection =
    val sizes = DenseBudget.batches(request.batch, request.config.causal, request.imageRows).map(n => DenseSize(request.copy(batch = n), kernels, arena, exact, format, host, hostRoom))
    val policies = route.fold(Seq(Some(true), Some(false)))(r => Seq(Some(r)))
    val fits = policies.map(r => sizes.map(s => s -> s.choose(free, r)))
    if fits.flatten.forall(_._2.isLeft) then throw scallama.DenseLoading.Capacity(CudaError(fits.last.last._2.swap.toOption.get))
    val choices = fits.map(group => DenseBudget.best(group.map((s, p) => s -> p.flatMap(split => s.fitsHost(split).map(_ => split)))))
    val legal = choices.flatMap(_.toOption)
    if legal.isEmpty then
      DenseBudget.demandHeap(fits)
      val why = DenseHostShortage(choices.last.swap.toOption.get)
      if request.hostDraft && fits.flatten.exists((s, p) => p.exists(x => s.fitsHost(x, withProposer = false).isRight)) then
        throw scallama.LoadParts.WithoutPartner(IllegalArgumentException(s"The host proposer would displace the target KV. ${why.getMessage}"))
      throw why
    val linked = legal.find(_._2.stage > 0)
    val serial = legal.find(_._2.stage == 0)
    val contest = for (a, x) <- linked; (b, y) <- serial if x.count > y.count && request.overlap.isEmpty yield
      val identity = Seq(x.count, a.batch, y.count, b.batch, format, host, exact, stable, request.positions, request.slots,
        request.draft.flatMap(_.mappedIdentity), request.hostDraft, request.draft.map(_ => request.draftLimit), request.overlap, sys.env.get("SCALLAMA_DENSE_LAYOUT"),
        DenseLayout.Room(a.available(x, request.positions), a.hostNeed(x, request.positions)).fits(DenseWeights.bytes(a.matrices.take(x.count).flatten))).mkString("|")
      DenseBoundary(request.file, identity, deviceKey, again, demand = false)
    val default = linked.filter(_ => request.overlap.contains(true)).getOrElse(legal.minBy((_, p) => (p.count, p.stage == 0)))
    val (size, split) = contest.fold(default)(c => if c.stage then linked.get else serial.get)
    val chosen = Boundary(size, split)
    val alone = if request.draft.isEmpty || request.hostDraft then chosen else
      val unpaired = sizes.map(s => DenseSize(request.copy(draft = None, batch = s.batch), kernels, arena, exact, aloneFormat, host, hostRoom))
      DenseBudget.best(unpaired.map(s => s -> s.choose(free, route))).toOption.map(Boundary.apply).getOrElse(chosen)
    Selection(size, split, request.servingContext(size.context(split, free)), alone, contest, serial.map(Boundary.apply))
  // A larger heap is asked for only once the last format, the packed one, does not fit either.
  private def select(at: DenseRequest): Selection =
    def tryFormats(hosts: Seq[KvCacheType]): Selection =
      try plan(hosts.head, at)
      catch case _: DenseHostShortage | _: scallama.LoadParts.WithoutPartner | _: scallama.HeapRestart.Requirement if hosts.sizeIs > 1 => tryFormats(hosts.tail)
    try tryFormats(DenseBudget.hostFormats(format, autoKv, scallama.HeapRestart.restarted))
    catch
      case e: scallama.LoadParts.WithoutPartner =>
        partner.foreach(_.failed(e.getMessage))
        throw e
      case e: DenseHostShortage if request.hostDraft =>
        partner.foreach(_.failed(e.getMessage))
        throw scallama.LoadParts.WithoutPartner(e)
      case e: DenseHostShortage => throw scallama.DenseLoading.Capacity(e)
  private val Selection(size, split, context, alone, contest, serial) =
    if request.explicitContext then scallama.DenseLoading.explicit(request.positions, request.slots)(n => select(request.copy(positions = n)))
    else select(request)
  DenseBudget.denseSelected(split.count, context)
  private val residualRows = size.residualRows(split, context, free)
  private val requiredHost = size.hostNeed(split, context, residualRows)
  private def available(held: => Long = 0L) = size.available(split, context, residualRows, held)
  private val count = split.count
  private val layers = size.blocks.take(count + 1)
  private val hostWeights = size.matrices.map(_.map(_.data.byteSize()).sum)
  private val bytes = hostWeights.take(count).sum
  private val restore = layers.drop(count).flatten.map(_.data.byteSize()).sum
  private val activations = request.config.attention.toIndexedSeq.map(a => 8L * a.headDim * (request.config.heads + a.kvHeads))
  private val activationBytes = activations.take(count).sum

  private val samples = Seq(0, count / 2, count - 1).distinct.map(size.matrices).toIndexedSeq
  // Compare only the same host format, batch geometry and eligible CPU layouts. Where
  // another boundary was compared, or memory limits the layout, the times have to be measured anew.
  private val rival = for
    p <- partner if p.comparingRival && contest.forall(!_.checking)
    g <- p.rival if g.host == size.hostFormat && g.batch == size.batch && (g.split.stage > 0) == (split.stage > 0)
    if g.prepared == DenseLayout.Room(available(), requiredHost)
      .fits(DenseWeights.bytes(size.matrices.take(count).flatten))
    file <- request.draft if size.hostDraft.exists(_.config.experts.isEmpty)
    ns <- p.measureRival(draftStep(file, g.batch.min(Transformer.DefaultBatch)))
  yield g -> ns
  private val slot = Option.when(split.stage > 0)(arena.alloc(split.stage))
  private def addresses(ts: Seq[TensorInfo], base: DevPtr) =
    val offsets = ts.scanLeft(0L)((at, t) => at + DenseBudget.aligned(t.data.byteSize()))
    ts.lazyZip(offsets).map((t, offset) => t -> (base + offset))
  private val placed = slot.toSeq.flatMap(base => layers.flatMap(ts => addresses(ts, base))).map { (t, ptr) =>
    t -> DevWeight(ptr, t.tpe, t.rows, t.cols, staged = true)
  }.toMap
  private val slabs = Option.when(split.layerSlabs)(size.slabLayers(count + slot.size)).toSeq.flatten.flatMap { ts =>
    addresses(ts, arena.alloc(ts.map(t => DenseBudget.aligned(t.data.byteSize())).sum))
  }.toMap
  private val sampleResident = size.matrices.lift(count).toList.flatten.toSet
  private val residentSample = mutable.LinkedHashMap.empty[TensorInfo, DevWeight]
  def weight(t: TensorInfo)(resident: Option[DevPtr] => DevWeight): DevWeight = placed.getOrElse(t, {
    val uploaded = clock.time("device weights")(resident(slabs.get(t)))
    val w = if size.isOutput(t) then uploaded.copy(rowOnly = true) else uploaded
    if size.isOutput(t) || (slot.isEmpty && sampleResident(t)) then residentSample(t) = w
    w
  })

  // The slot is empty as soon as a copy begins. A failed upload must restore even the previous occupant.
  private val copies = mutable.ArrayBuffer.empty[DenseTransfer]
  private val uploadedLayers = new java.util.concurrent.atomic.LongAdder
  private var occupant = Option.empty[Int]
  private def send(layer: Int): Unit = layers(layer).foreach(t => WeightUpload.write(t, placed(t).ptr, driver))
  private def upload(layer: Int): Unit =
    if !occupant.contains(layer) && layer < layers.size then
      occupant = None
      copies.find(_.has(layer)) match
        case Some(copy) => copy.start(layer)
        case None => send(layer)
      occupant = Some(layer)
      if layer < count then uploadedLayers.increment()

  private def elapsed(run: => Unit): Long =
    driver.synchronize()
    val start = System.nanoTime()
    run
    driver.synchronize()
    (System.nanoTime() - start).max(1L)

  /** Timings of uploads from the mapped file, done as while serving. Page faults fall into the
    * warmup only. The copy of activations between the Java heap and the card is measured in both
    * directions.
    */
  private final case class Joint(plan: DenseOverlap.Plan, solo: DenseOverlap.Rates, both: DenseOverlap.Rates, crossing: Double, attention: IndexedSeq[Double])
  private final case class Rates(upload: Double, transfer: Double, card: DenseTimes, joint: Option[Joint], activation: Double, decode: DenseTimes)

  private lazy val routeRecord = history.filter(_ => request.draft.isEmpty && route.isEmpty && request.overlap.isEmpty)
    .map(_.routes(trial, context, split.layerSlabs, count, Batches.residualRows(size.batch)))
  private lazy val previous = routeRecord.filter(_ => contest.forall(!_.checking)).flatMap(_.read())

  private def overlap(to: DevPtr, card: DenseTimes, crossing: Double, attention: IndexedSeq[Double]): Option[Joint] =
    Option.when(!exact && !stable && !route.contains(false) && !request.overlap.contains(false)) {
      val copy = DenseTransfer(driver, to, layers)
      copies += copy
      def room(indices: Set[Int]) = copyRoom.fits(indices.toSeq.map(copy.sizes).sum - copy.pinned)
      try
        val measured = Option.when(room(Set(0))) {
          copy.keep(Set(0))
          val sample = samples.last
          val input = Array.tabulate(sample.map(_.cols).max)(i => ((i % 31) - 15) / 16f)
          val out = new Array[Float](sample.map(_.rows).max)
          def compute() = sample.foreach(t => host(t, input, 1, out))
          compute()
          val (link, both) = copy.measure(0, sample.map(_.data.byteSize()).sum)(compute())
          val solo = DenseOverlap.Rates(trial.rate.bandwidth, link)
          val costs = hostWeights.take(count).indices.map(i => DenseOverlap.Layer(hostWeights(i), copy.sizes(i), hostWeights(i) * card.one + attention(i)))
          val plan = previous.fold(DenseOverlap.choose(costs, copy.sizes.lift(count).getOrElse(0L), solo, both, crossing, force = true))(
            saved => DenseOverlap.Plan(saved.prefetch, DenseOverlap.fixed(costs, copy.sizes.lift(count).getOrElse(0L), saved.prefetch, solo, both, crossing)))
          val pin = plan.layers.toSet ++ Option.when(plan.layers.nonEmpty && count < layers.size)(count)
          val actual = if room(pin) then plan else DenseOverlap.Plan(Vector.empty, bytes * trial.times.one)
          copy.keep(if actual.layers.nonEmpty then pin else Set.empty)
          Joint(actual, solo, both, crossing, attention)
        }
        measured
      catch case e: CudaError if !e.terminal && e.getMessage.contains("cuMemAllocHost") =>
        copy.keep(Set.empty)
        None
    }.flatten

  private def bridge(x: DevPtr, widths: Seq[(Int, Boolean)]): Double =
    val moves = widths.map((n, down) => new Array[Float](n) -> down)
    def run() = moves.foreach { (a, down) => if down then driver.download(x, a) else driver.upload(x, a, a.length) }
    run()
    Seq.fill(3)(elapsed(run())).median.toDouble

  private def cardTimes(sample: Seq[(TensorInfo, DevWeight)], x: DevPtr, out: DevPtr, decode: Boolean): DenseTimes =
    val bytes = sample.map(_._1.data.byteSize()).sum
    def measure(n: Int) =
      def run() =
        def pass() = sample.foreach((_, w) => products.matmul(x, n, Seq(w -> out)))
        products.pass.during(if decode || n == 1 then StablePass.Decode else StablePass.Prefill)(pass())
      run()
      Seq.fill(3)(elapsed(run())).median.toDouble / bytes
    val widths = (1 to DenseTrial.Batch.min(size.batch)).map(n => n -> measure(n)).toMap
    def cost(n: Int): Double = (n / widths.size) * widths(widths.size) + widths.getOrElse(n % widths.size, 0.0)
    DenseTimes(cost(1), cost(2), cost(DenseTrial.Batch), DenseTrial.Batch, Some(cost(DenseTrial.Burst)), widths)

  private def onResident(sample: Seq[(TensorInfo, DevWeight)]): DenseTimes =
    val n = size.batch.min(DenseTrial.Batch)
    val input = Array.tabulate(n * sample.map(_._1.cols).max)(i => ((i % 31) - 15) / 16f)
    val x = arena.alloc(4L * input.length)
    try
      val out = arena.alloc(4L * n * sample.map(_._1.rows).max)
      try
        driver.upload(x, input, input.length)
        cardTimes(sample, x, out, decode = request.draft.nonEmpty)
      finally arena.release(out)
    finally arena.release(x)
  private lazy val vocabulary = residentSample.iterator.find((t, _) => size.isOutput(t)).map { entry => onResident(Seq(entry)) }
  private lazy val residentCard = if sampleResident.isEmpty then vocabulary else
    val sample = residentSample.toVector.filter((t, _) => sampleResident(t))
    Option.when(sample.nonEmpty)(onResident(sample))
  // Measured only after construction. By then the processor's threads, their own trial and the
  // repacked weights are known.
  private lazy val rates = slot.map { base =>
    val matrices = samples.head
    val cols = matrices.map(_.cols).max
    val rows = matrices.map(_.rows).max
    val batch = DenseTrial.Batch.min(size.batch)
    val c = request.config
    val heads = c.attention.take(count).toIndexedSeq.map(a => c.heads * a.headDim -> (a.kvHeads * a.headDim))
    val bridgeWidth = heads.map((q, k) => q.max(k)).max.max(c.dim)
    val floats = Array.tabulate((batch * cols.max(rows)).max(bridgeWidth))(i => ((i % 31) - 15) / 16f)
    val x = arena.alloc(floats.length * 4L)
    try
      val out = arena.alloc(batch * rows * 4L)
      try
        def first() =
          occupant = None
          send(0)
        first()
        val layerBytes = layers.head.map(_.data.byteSize()).sum
        val link = layerBytes.toDouble / Seq.fill(3)(elapsed(first())).median
        driver.upload(x, floats, floats.length)
        val bridge = Seq.fill(3)(elapsed { driver.download(x, floats); driver.upload(x, floats, floats.length) }).median
        val weights = matrices.map(t => t -> placed(t))
        val times = cardTimes(weights, x, out, decode = false)
        val decode = if request.draft.isDefined then cardTimes(weights, x, out, decode = true) else times
        val small = heads.distinct.map { case shape @ (q, k) =>
          shape -> this.bridge(x, Seq(q -> true, k -> true, k -> true, q -> false))
        }.toMap
        val residual = this.bridge(x, Seq(c.dim -> true, c.dim -> false))
        // The probe overwrites the slot even when no layer is chosen for the plan.
        occupant = None
        val concurrent = overlap(base, times, residual, heads.map(small))
        Rates(link, 8.0 * floats.length / bridge, times, concurrent, heads.map(small).sum, decode)
      finally arena.release(out)
    finally
      arena.release(x)
      upload(count)
  }

  private def streaming(n: Int, r: Rates): Boolean =
    previous.fold(DenseTrial.stream(n, bytes, restore, activationBytes, trial.times, r.card, r.upload, r.transfer, size.batch, r.activation))(_.stream(n))

  private val stage = slot.map { _ =>
    upload(count)
    new DenseStage:
      private def saveRoutes(): Unit = if previous.isEmpty then
        for record <- routeRecord; r <- rates do record.save(overlap, n => n > 1 && streaming(n, r))
      override def calibrate(): Unit =
        calibrateCard()
        if !checking then saveRoutes()
      private lazy val picked = rates.flatMap(_.joint).fold(Vector.empty[Int])(_.plan.layers)
      private lazy val check = Option.when(picked.nonEmpty && request.overlap.isEmpty && previous.isEmpty)(DenseOverlap.Check())
      override def checking = check.exists(!_.complete)
      override def measured = check.filter(_.complete).map(c => if c.mixed then c.times._2 else c.times._1)
      override def overlap: Vector[Int] = if check.forall(_.mixed) then picked else Vector.empty
      override def singleton[A](run: => A): A = check.filterNot(_.complete).fold(run) { trial =>
        val start = System.nanoTime()
        val result = run
        trial.record(System.nanoTime() - start)
        if trial.complete then
          val (cpu, mixed) = trial.times
          if !trial.mixed then copies.foreach(_.keep(Set.empty))
          saveRoutes()
          val winner = if trial.mixed then "using prefetch" else "using the processor prefix"
          Console.err.println(f"Dense singleton check: processor ${cpu / 1e6}%.1f ms, overlap ${mixed / 1e6}%.1f ms, $winner.")
        result
      }
      override def prefetch(layer: Int): Unit = upload(layer)
      def select(layer: Int): Unit = upload(layer)
      override def uploadedLayers = DenseDevice.this.uploadedLayers.sum()
      def prefers(n: Int): Boolean = route.fold(n > 1 && rates.exists(streaming(n, _)))(asked => asked && (n > 1 || exact || stable))
  }

  private def report =
    if trial.prepared then prefix.flatten.filter(t => DenseWeights.eligible(t) && t.data.isMapped).foreach(_.data.unload())
    val link = rates.fold("processor batches only") { r =>
      val cross = (2 to Batches.residualRows(size.batch)).find(streaming(_, r))
      val policy = request.route.fold(cross.fold("CPU at every batch width")(n => s"first streamed batch at $n rows"))(
        on => if on then "batch streaming forced" else "processor batches forced")
      f"upload ${r.upload}%.1f GB/s, card ${1 / r.card.one}%.1f GB/s (one row), ${1 / r.card.many}%.1f GB/s (${r.card.rows} rows), $policy"
    }
    val overlap = rates.flatMap(_.joint).fold("singleton staging unavailable") { j =>
      val picked = stage.toVector.flatMap(_.overlap)
      val chosen = if picked.isEmpty then "using processor prefix" else s"prefetch layers ${picked.mkString(",")}"
      f"pinned upload ${j.solo.link}%.1f GB/s alone, together CPU ${j.both.cpu}%.1f and link ${j.both.link}%.1f GB/s, $chosen"
    }
    val hostKv = if size.hostFormat == KvCacheType.Q8 then "Q8" else "float32"
    val cardKv = if format == KvCacheType.Q8 then "Q8" else if exact then "float32" else "float16"
    val budget = card.fold("") { gpu =>
      f" Serial products per token: processor ${bytes * trial.times.one / 1e6}%.1f ms, resident ${residentTime(split, size.batch, gpu, 1) / 1e6}%.1f ms."
    }
    val gain = if split.extra > 0 then f"An estimated ${split.extra / 1e9}%.2f GB more free on the card would keep every layer resident"
      else if request.forced.nonEmpty then "With the layer override removed the full model fits the estimate"
      else "An all-card load exceeded the estimated temporary workspace"
    f"Dense split uses ${split.weights / 1e9}%.2f GB of weights on the card, $count of ${request.config.layers} layers on the processor, " +
      f"${trial.layout.id} (${loaded.reason}), ${trial.rate.workers} workers, ${trial.chunk} rows per claim, CPU ${trial.rate.bandwidth}%.1f GB/s (one row), " +
      f"${1 / trial.times(DenseTrial.Burst)}%.1f GB/s (${DenseTrial.Burst} rows), ${1 / trial.times.many}%.1f GB/s (${trial.times.rows} rows), $link, KV $hostKv on the host and $cardKv on the card. $gain at ${request.positions} positions and ${request.slots} slot(s). $overlap. " +
      f"Host matrices ${bytes / 1e9}%.3f GB, prepared ${(if trial.prepared then packedBytes else 0L) / 1e9}%.3f GB, pinned host copies ${copies.map(_.pinned).sum / 1e9}%.3f GB, processor mappings needed ${(bytes - replaced) / 1e9}%.3f GB.$budget " +
      size.ledger(split, free, residualRows) + f" Driver granule ${arena.granule}%d bytes, free at ready ${arena.free / 1e9}%.3f GB." + draftLine + loadLine

  private lazy val card = rates.map(_.card).orElse(residentCard)
  private def calibrateCard(): Unit =
    val _ = card
    val _ = vocabulary
    for c <- contest; plain <- serial; gpu <- card do
      c.predict(DenseBoundary.Prices(targetTime(plain.split, plain.size.batch, gpu)(1), targetTime(split, size.batch, gpu)(1)))
  private def residentTime(s: DenseBudget.Split, batch: Int, gpu: DenseTimes, n: Int): Double =
    (s.weights - size.outputBytes) * DenseTrial.work(n, batch, gpu) + size.outputBytes * DenseTrial.work(n, batch, vocabulary.getOrElse(gpu))
  private def targetTime(s: DenseBudget.Split, batch: Int, gpu: DenseTimes, times: DenseTimes = trial.times)(n: Int): Double =
    val hostBytes = hostWeights.take(s.count).sum
    val cpu = hostBytes * DenseTrial.work(n, batch, times)
    val sizes = size.blocks.take(s.count + 1).map(_.map(t => DenseBudget.aligned(t.data.byteSize())).sum)
    val boundary = sizes.lift(s.count).getOrElse(0L)
    val prefix = rates.filter(_ => s.stage > 0 && !route.contains(false)).fold(cpu) { r =>
      if route.contains(true) && (exact || stable) then
        DenseTrial.staged(n, hostBytes, boundary, activations.take(s.count).sum, gpu, r.upload, r.transfer, batch, n * r.activation * s.count / count)
      else r.joint.fold(cpu) { j =>
        val solo = DenseOverlap.Rates(1 / DenseTrial.work(n, batch, times), j.solo.link)
        val both = DenseOverlap.Rates(solo.cpu * j.both.cpu / j.solo.cpu, j.both.link)
        val costs = hostWeights.take(s.count).indices.map { i =>
          DenseOverlap.Layer(hostWeights(i), sizes(i), hostWeights(i) * DenseTrial.work(n, batch, gpu) + n * j.attention.lift(i).getOrElse(j.attention.max))
        }
        if s.count == split.count && s.stage == split.stage && batch == size.batch then
          val mixed = DenseOverlap.fixed(costs, boundary, stage.toVector.flatMap(_.overlap), solo, both, n * j.crossing)
          if n == 1 && stage.exists(_.checking) then mixed.min(cpu) else mixed
        else if n == 1 then DenseOverlap.choose(costs, boundary, solo, both, j.crossing).nanos
        else
          val single = costs.indices.map(i => costs(i).copy(cardNanos = hostWeights(i) * gpu.one + j.attention.lift(i).getOrElse(j.attention.max)))
          val plan = DenseOverlap.choose(single, boundary, j.solo, j.both, j.crossing)
          DenseOverlap.fixed(costs, boundary, plan.layers, solo, both, n * j.crossing)
      }
    }
    prefix + residentTime(s, batch, gpu, n)

  private def sameFamily = request.draft.exists(_.get[String]("general.architecture").contains(request.config.architecture.id))
  private lazy val verifyCard = rates.map(_.decode).orElse(card)
  private lazy val drafting = for gpu <- verifyCard if request.draft.nonEmpty yield
    DenseDraftCost(targetTime(split, size.batch, gpu), targetTime(alone.split, alone.size.batch, gpu)(1), size.draftWeights * gpu.one,
      sameFamily)

  private def price(cost: DenseDraftCost, paired: DenseBudget.Split, plain: DenseBudget.Split, limit: Int): String =
    val moved = paired.count - plain.count
    val line = f"the draft displaces $moved target layers (${(plain.weights - paired.weights) / 1e9}%.2f GB)."
    line + cost.threshold(limit).fold(" Even full acceptance costs more than the unpaired placement.") { p =>
      f" Drafting is estimated to beat the unpaired placement above ${100 * p}%.0f%% conditional acceptance."
    }

  private def draftLine = partner.fold(if request.draft.nonEmpty then " Draft on CUDA." else "")(_.said) + drafting.fold("")(cost => f" Draft step ${cost.draftNanos / 1e6}%.2f ms. With this pair, " + price(cost, split, alone.split, request.draftLimit))

  /** Estimate the cost of a local candidate from its header and the original load budget. This
    * hint does not allocate device weights or pin anything for a draft the user has not named.
    */
  private def hint(file: GgufFile, limit: Int): Option[String] = card.map { gpu =>
    if scallama.model.ModelConfig.fromGguf(file).experts.nonEmpty then scallama.LoadParts.RoutedDraft
    else
      val sizes = DenseBudget.batches(request.batch, request.config.causal, request.imageRows).map(n =>
        DenseSize(request.copy(draft = Some(file), batch = n), kernels, arena, exact, format, size.hostFormat, hostRoom))
      DenseBudget.best(sizes.map(s => s -> s.choose(free, route).flatMap(p => s.fitsHost(p).map(_ => p)))).fold(_ => "the CUDA proposer exceeds the available budget. Load also checks a processor proposer.", (paired, picked) =>
        val cost = DenseDraftCost(targetTime(picked, paired.batch, gpu), targetTime(split, size.batch, gpu)(1), paired.draftWeights * gpu.one)
        s"with the draft on CUDA, ${price(cost, picked, split, limit)} Load compares this with a processor proposer.")
  }

  private val timing = Option.when(sys.env.get("SCALLAMA_DENSE_TIMING").contains("1"))(new DenseTiming(() => driver.synchronize()))
  private val prefix = size.matrices.take(count)
  private val packedBytes = DenseWeights.bytes(prefix.flatten)
  private val layout = DenseLayout.overrideFrom(sys.env.get("SCALLAMA_DENSE_LAYOUT"))
  private val history = DenseHistory(request.file, Seq(count, size.batch, split.stage, request.positions, request.slots, exact, stable,
    size.hostFormat, format, "target").mkString("|"), deviceKey, again)
  // A first choice, from the timings of the layers on the processor alone. The measured times of
  // the draft, of the layers on the card and of the uploads settle it later (`DensePair`).
  private def initialLayout(curves: Map[DenseLayout, DenseTimes]): DenseLayout =
    partner.flatMap(_.layout).filter(curves.contains).getOrElse {
      if request.draft.isEmpty || request.verificationLimit < 1 then DenseLayout.plain(curves) else
        DenseLayout.drafting(curves.map((l, t) => l -> DenseDraftCost(n => bytes * t(n), bytes * t.one, 0, sameFamily)), request.verificationLimit)
    }
  private val loaded =
    val free = available()
    val partnerBytes = size.hostDraft.fold(0L)(_.bytes(context))
    val work = DenseTrial.load(prefix, exact || stable, Some(request.config.ffnDim -> request.config.architecture.activation),
      DenseLayout.Room(free, requiredHost - partnerBytes), layout, history, select = initialLayout)
    if partnerBytes > 0 && work.result.prepared && !DenseLayout.Room(free, requiredHost).fits(packedBytes) then
      work.products.close()
      partner.foreach(_.failed("the host proposer would displace the target’s prepared weights"))
      throw scallama.LoadParts.WithoutPartner(IllegalArgumentException("the host draft would displace the target's measured prepared layout"))
    work
  private val trial = loaded.result
  private val host = loaded.products
  private val replaced = if trial.prepared then prefix.flatten.filter(DenseWeights.eligible).map(_.data.byteSize()).sum else 0L
  private def held = (if trial.prepared then packedBytes else 0L) + copies.map(_.pinned).sum
  private def copyRoom = DenseLayout.Room(available(held), requiredHost - replaced)
  private val afterHost = System.nanoTime()
  private def loadLine =
    val rss = HostMemory.resident.fold("unknown")(b => f"${b / 1e9}%.3f GB")
    contest.fold("")(c => s" Placement ${c.reason}.") + f" Load seconds: prepare ${loaded.prepareNs / 1e9}%.2f, prefault ${loaded.touchNs / 1e9}%.2f, CPU trial/warmup ${loaded.trialNs / 1e9}%.2f, " +
      clock.describe(System.nanoTime() - afterHost) + s". Process RSS $rss."
  private val partners = mutable.ArrayBuffer.empty[CpuBackend]
  private def proposer = size.hostDraft.map { h =>
    clock.time("host draft layout") {
      val key = DenseHistory(h.file, s"host-draft-${h.batch}-$exact-$stable", deviceKey, again)
      val work = DenseTrial.proposer(h.file, h.config, exact || stable, copyRoom, key)
      val backend = CpuBackend(KvCacheType.Native, products = Some(work.products), parallelGateFrom = work.result.activationFrom)
      partners += backend
      backend
    }
  }
  private val cpu = timing.fold(CpuBackend(size.hostFormat, products = Some(host), parallelGateFrom = trial.activationFrom))(_.processor(size.hostFormat, host, trial.activationFrom))
  private def confirm(passes: Seq[Long]): Unit = for c <- contest do
    try c.confirm(passes, stage.flatMap(_.measured))
    catch case retry: DenseBoundary.Reopen =>
      Console.err.println(s"Dense boundary trial: $count processor layers, ${trial.layout.id} (${loaded.reason})." + loadLine)
      throw retry
  private def chooseLayout(cost: DenseDraftCost): Unit = for p <- partner; gpu <- verifyCard do
    p.useLayout(trial.layout)(DensePartner.forecast(loaded.curves, cost, cost.draftNanos, request.verificationLimit)(targetTime(split, size.batch, gpu, _))._1)
  private def confirmDraft(cost: DenseDraftCost): Unit = partner.foreach { p =>
    val alternate = for (g, step) <- rival; gpu <- verifyCard yield
      DensePartner.forecast(loaded.curves, cost, step, request.verificationLimit)(targetTime(g.split, g.batch, gpu, _))
    p.confirm(trial.layout, cost, alternate)
  }
  private def checkPair(model: Transformer, positions: Int): Boolean =
    val route = if stage.exists(_.prefers(2)) then "streamed" else "processor"
    val key = Seq(route, trial.layout.id, trial.rate.workers, trial.chunk, context, split.layerSlabs, request.sharing, stage.toVector.flatMap(_.overlap)).mkString("|")
    def measure = DensePair.measure(model, positions, request.sharing && model.canSharePrefixes)
    val times = history.filter(_ => timing.isEmpty).fold(measure)(_.pair(key)(measure))
    Console.err.println(times.describe(trial.layout.id, route))
    times.separate
  val placement = DensePlacement(count, cpu, stage, report, context, size.batch, drafting, timing, hint, calibrateCard, contest.exists(_.checking), confirm,
    proposer, contest.map(_.atWork), clock, confirmDraft, () => partner.foreach(_.failed()), Option.when(partner.exists(_.measuring))(request.verificationLimit),
    hostRoom = HostMemory.kvRoom(request.imageHeap), declinedDraft = admission.leftOut, chooseLayout = chooseLayout, pairTrial = Option.when(request.slots >= 2 && route.isEmpty && request.config.causal)(checkPair),
    acquire = (n, shared) => size.acquire(split, n, shared), residualRows = residualRows)
  def close(): Unit = Closing.inOrder(() => Closing.all(copies), () => Closing.all(partners), cpu.close)
