package scallama.cuda

import scallama.{DenseLoading, HeapRestart, LoadParts, median}
import scallama.backend.TrialConditions.Result
import scallama.backend.{Closing, CpuBackend, HostMemory, KvCacheType, StablePass, TrialConditions}
import scallama.cpu.{DenseLayout, DenseTimes, DenseTrial, DenseWeights}
import scallama.cuda.CudaBackend.DevWeight
import scallama.gguf.{GgufFile, TensorInfo}
import scallama.model.{Batches, DenseDraftCost, DenseLoadTimes, DensePair, DensePlacement, DenseRequest, DenseStage, DenseTiming, Transformer}

import scala.collection.mutable

/** Holds the target model's staging buffer on the card (`slot`) and runs the trials at load time.
  * Layers are uploaded into this buffer one after the other, so nothing decoded from an address
  * in it may be kept. Everything here runs on the engine's CUDA thread.
  *
  * The names used here:
  *  - The prefix is the run of layers, from the first one on, whose weights stay in host memory.
  *    The layers after it are resident: they stay on the card.
  *  - The stage serves layers of the prefix on the card: their weights are uploaded into `slot`
  *    for the pass that needs them. Without a slot the processor computes the whole prefix.
  *  - A `singleton` is a pass of one row, as in decoding for one request.
  *  - The `boundaryChoice` times complete passes with a stage and without one. The two are loaded one
  *    after the other, and later loads keep the faster one (`DenseBoundary`).
  *  - The `rival` is the draft model on the card, timed while the chosen side for it is still the
  *    processor (`DraftPlacement`).
  */
private[cuda] final class DenseDevice(candidate: DenseRequest, plan: DensePlan, products: Products,
    target: Fits.Target, read: () => TrialConditions, draftStep: (GgufFile, Int) => Result[Double]) extends AutoCloseable:
  import plan.{arena, deviceKey, format}
  import DenseBudget.Pick
  import DensePlan.Selection
  private val driver = plan.kernels.driver
  private val exact = plan.exact
  private val stable = plan.stable
  private val clock = DenseLoadTimes()
  private val memory = arena.admitting(DenseBudget.snapshot(driver.reportedMemory, driver.integrated))
  private val DenseBudget.Snapshot(free, hostRoom) = memory
  DenseLoading.planning(candidate)
  private val admission =
    if candidate.splitPrediction && format == KvCacheType.Q8 then
      DraftPlacement.Admission(candidate.copy(predictionMode = DenseRequest.Prediction.Off), None, Some("the prediction layer needs native KV"))
    else DraftPlacement.admit(candidate, target.reusePlain)(DraftPlacement(candidate, plan, memory))
  private val partner = admission.choice
  private val request = partner.fold(admission.request)(p => candidate.withProposer(p.side.proposer))
  private val route = plan.route(request)
  // A larger heap is asked for only once the last format, the packed one, does not fit either.
  private def select(at: DenseRequest): Selection =
    def tryFormats(hosts: Seq[KvCacheType]): Selection =
      try plan.select(hosts.head, at, memory, target.alone.format)
      catch case _: DenseHostShortage | _: LoadParts.WithoutPartner | _: HeapRestart.Requirement if hosts.sizeIs > 1 => tryFormats(hosts.tail)
    try tryFormats(plan.hosts)
    catch
      case e: LoadParts.WithoutPartner =>
        partner.foreach(_.failed(e.getMessage))
        throw e
      case e: (DenseHostShortage | DenseLoading.Capacity | HeapRestart.Requirement) if request.splitPrediction =>
        throw LoadParts.WithoutPartner(e)
      case e: DenseHostShortage if request.hostDraft =>
        partner.foreach(_.failed(e.getMessage))
        throw LoadParts.WithoutPartner(e)
      case e: DenseHostShortage => throw DenseLoading.Capacity(e)
  private val Selection(Pick(size, split), context, alone, boundaryChoice, serial) =
    if request.explicitContext then DenseLoading.explicit(request.positions, request.slots)(n => select(request.copy(positions = n)))
    else select(request)
  if request.splitPrediction && request.automaticContext && context < alone.size.context(alone.split, free) then
    throw LoadParts.WithoutPartner(IllegalArgumentException("the prediction layer would shorten the target context"))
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
    p <- partner if p.comparingRival && boundaryChoice.forall(!_.checking)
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

  // The clock can settle between uploads and products. Retry only the
  // affected rate and keep its rejection with the other placement inputs.
  private val rejected = mutable.Set.empty[String]
  private def sampleTime(run: => Unit): Long =
    val time = TrialConditions.assessed(read)(Seq.fill(3)(elapsed(run)).median)(_ => false)
    rejected ++= time.reason
    time.value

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
  private lazy val previous = routeRecord.filter(_ => boundaryChoice.forall(!_.checking)).flatMap(_.read())

  private def canOverlap = !exact && !stable && !route.contains(false) && !request.overlap.contains(false)
  private def overlap(to: DevPtr, card: DenseTimes, crossing: Double, attention: IndexedSeq[Double]): Option[Joint] =
    if !canOverlap then None else
      val copy = DenseTransfer(driver, to, layers)
      copies += copy
      def room(indices: Set[Int]) = copyRoom.fits(indices.toSeq.map(copy.sizes).sum - copy.pinned)
      try
        Option.when(room(Set(0))) {
          copy.keep(Set(0))
          val sample = samples.last
          val input = Array.tabulate(sample.map(_.cols).max)(i => ((i % 31) - 15) / 16f)
          val out = new Array[Float](sample.map(_.rows).max)
          def compute() = sample.foreach(t => host(t, input, 1, out))
          compute()
          val transfer = copy.rates(0, sample.map(_.data.byteSize()).sum, read)(compute())
          rejected ++= transfer.reason
          val (link, both) = transfer.value
          val solo = DenseOverlap.Rates(trial.rate.bandwidth, link)
          val costs = hostWeights.take(count).indices.map(i => DenseOverlap.Layer(hostWeights(i), copy.sizes(i), hostWeights(i) * card.one + attention(i)))
          val plan = previous.fold(DenseOverlap.choose(costs, copy.sizes.lift(count).getOrElse(0L), solo, both, crossing, force = true))(
            saved => DenseOverlap.Plan(saved.prefetch, DenseOverlap.fixed(costs, copy.sizes.lift(count).getOrElse(0L), saved.prefetch, solo, both, crossing)))
          val pin = plan.layers.toSet ++ Option.when(plan.layers.nonEmpty && count < layers.size)(count)
          val actual = if room(pin) then plan else DenseOverlap.Plan(Vector.empty, bytes * trial.times.one)
          copy.keep(if actual.layers.nonEmpty then pin else Set.empty)
          Joint(actual, solo, both, crossing, attention)
        }
      catch case e: CudaError if !e.terminal && e.getMessage.contains("cuMemAllocHost") =>
        copy.keep(Set.empty)
        None

  private def bridge(x: DevPtr, widths: Seq[(Int, Boolean)]): Double =
    val moves = widths.map((n, down) => new Array[Float](n) -> down)
    def run() = moves.foreach { (a, down) => if down then driver.download(x, a) else driver.upload(x, a, a.length) }
    run()
    sampleTime(run()).toDouble

  private def cardTimes(sample: Seq[(TensorInfo, DevWeight)], x: DevPtr, out: DevPtr, mode: StablePass): DenseTimes =
    val bytes = sample.map(_._1.data.byteSize()).sum
    def measure(n: Int) =
      def run() =
        def pass() = sample.foreach((_, w) => products.matmul(x, n, Seq(w -> out)))
        products.pass.during(if n == 1 then StablePass.Decode else mode)(pass())
      run()
      sampleTime(run()).toDouble / bytes
    val widths = (1 to DenseTrial.Batch.min(size.batch)).map(n => n -> measure(n)).toMap
    def cost(n: Int): Double = (n / widths.size) * widths(widths.size) + widths.getOrElse(n % widths.size, 0.0)
    DenseTimes(cost(1), cost(2), cost(DenseTrial.Batch), DenseTrial.Batch, Some(cost(DenseTrial.BatchRows)), widths)

  private def onResident(sample: Seq[(TensorInfo, DevWeight)]): DenseTimes =
    val n = size.batch.min(DenseTrial.Batch)
    val input = Array.tabulate(n * sample.map(_._1.cols).max)(i => ((i % 31) - 15) / 16f)
    val x = arena.alloc(4L * input.length)
    try
      val out = arena.alloc(4L * n * sample.map(_._1.rows).max)
      try
        driver.upload(x, input, input.length)
        cardTimes(sample, x, out, if (request.draft.nonEmpty && request.lanes == 1) || request.splitPrediction then StablePass.Decode else StablePass.Prefill)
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
        val link = layerBytes.toDouble / sampleTime(first())
        driver.upload(x, floats, floats.length)
        val bridge = sampleTime { driver.download(x, floats); driver.upload(x, floats, floats.length) }
        val weights = matrices.map(t => t -> placed(t))
        val times = cardTimes(weights, x, out, StablePass.Prefill)
        val decode = if request.draft.isDefined then cardTimes(weights, x, out, StablePass.Decode) else times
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
      override def calibrate(): Unit = calibrateCard()
      private lazy val picked = rates.flatMap(_.joint).fold(Vector.empty[Int])(_.plan.layers)
      private lazy val check = Option.when(picked.nonEmpty && request.overlap.isEmpty && previous.isEmpty)(DenseOverlap.Check())
      override def checking = check.exists(!_.complete)
      override def measured = check.filter(_.complete).map(c => if c.mixed then c.times._2 else c.times._1)
      override def overlap: Vector[Int] = if check.forall(_.mixed) then picked else Vector.empty
      override def singleRow[A](run: => A): A = check.filterNot(_.complete).fold(run)(_.time(run))
      override def restart(): Unit = check.foreach(_.reset())
      override def disturbed: Boolean = check.exists(_.disturbed)
      override def finish(result: Result[?], accepted: Boolean): Unit = for trial <- check if trial.complete do
        if !accepted then trial.reject()
        else if DenseRoutes.finished(check) then
          for record <- routeRecord; r <- rates do record.save(result.map(_ => overlap), n => n > 1 && streaming(n, r))
        if !trial.mixed then copies.foreach(_.keep(Set.empty))
        val (cpu, mixed) = trial.times
        val winner = if trial.mixed then "using prefetch" else "using the processor prefix"
        Console.err.println(f"Dense single-row check: processor ${cpu / 1e6}%.1f ms, overlap ${mixed / 1e6}%.1f ms, $winner.")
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
    val overlap = rates.flatMap(_.joint).fold("single-row staging unavailable") { j =>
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
      f"${1 / trial.times(DenseTrial.BatchRows)}%.1f GB/s (${DenseTrial.BatchRows} rows), ${1 / trial.times.many}%.1f GB/s (${trial.times.rows} rows), $link, KV $hostKv on the host and $cardKv on the card. $gain at ${request.positions} positions and ${request.slots} slot(s). $overlap. " +
      f"Host matrices ${bytes / 1e9}%.3f GB, prepared ${(if trial.prepared then packedBytes else 0L) / 1e9}%.3f GB, pinned host copies ${copies.map(_.pinned).sum / 1e9}%.3f GB, processor mappings needed ${(bytes - replaced) / 1e9}%.3f GB.$budget " +
      size.ledger(split, free, residualRows) + f" Driver granule ${arena.granule}%d bytes, free at ready ${arena.free / 1e9}%.3f GB." + draftLine + loadLine

  private lazy val card = rates.map(_.card).orElse(residentCard)
  private def calibrateCard(): Unit =
    val _ = card
    val _ = vocabulary
    for c <- boundaryChoice; plain <- serial; gpu <- card do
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
  private lazy val drafting = for gpu <- verifyCard if request.draft.nonEmpty || request.splitPrediction yield
    val lanes = request.lanes
    def each(s: DenseBudget.Split, batch: Int)(rows: Int) =
      targetTime(s, batch, gpu)((rows * lanes).min(Transformer.MaxLogitRows)) / lanes
    DenseDraftCost(each(split, size.batch), each(alone.split, alone.size.batch)(1), size.draftWeights * gpu.one,
      request.splitPrediction || sameFamily, lanes)

  private def price(cost: DenseDraftCost, paired: DenseBudget.Split, plain: DenseBudget.Split, limit: Int): String =
    val moved = paired.count - plain.count
    val line = f"the draft displaces $moved target layers (${(plain.weights - paired.weights) / 1e9}%.2f GB)."
    line + cost.threshold(limit).fold(" Even full acceptance costs more than the unpaired placement.") { p =>
      f" Drafting is estimated to beat the unpaired placement above ${100 * p}%.0f%% conditional acceptance."
    }

  private def draftLine = partner.fold(if request.draft.nonEmpty then " Draft on CUDA." else "")(_.said) + drafting.fold("")(cost => f" Draft step ${cost.draftNanos / 1e6}%.2f ms. With this pair, " + price(cost, split, alone.split, request.verificationLimit))

  /** Estimate the cost of a local candidate from its header and the original load budget. This
    * hint does not allocate device weights or pin anything for a draft the user has not named.
    */
  private def hint(file: GgufFile, limit: Int): Option[String] = card.map { gpu =>
    if scallama.model.ModelConfig.fromGguf(file).experts.nonEmpty then LoadParts.RoutedDraft
    else
      val sizes = plan.sizes(request.copy(draft = Some(file)), size.hostFormat, hostRoom)
      plan.best(sizes, free, route) match
        case Left(_) => "the CUDA proposer exceeds the available budget. Load also checks a processor proposer."
        case Right(Pick(paired, picked)) =>
          val cost = DenseDraftCost(targetTime(picked, paired.batch, gpu), targetTime(split, size.batch, gpu)(1), paired.draftWeights * gpu.one)
          s"with the draft on CUDA, ${price(cost, picked, split, limit)} Load compares this with a processor proposer."
  }

  private val timing = Option.when(sys.env.get("SCALLAMA_DENSE_TIMING").contains("1"))(new DenseTiming(() => driver.synchronize()))
  private val prefix = size.matrices.take(count)
  private val packedBytes = DenseWeights.bytes(prefix.flatten)
  private val layout = DenseLayout.overrideFrom(sys.env.get("SCALLAMA_DENSE_LAYOUT"))
  private val history = DenseHistory(request.file, Seq(count, size.batch, split.stage, request.positions, request.slots, exact, stable,
    size.hostFormat, format, "target").mkString("|"), deviceKey)
  // A first choice, from the timings of the layers on the processor alone. The measured times of
  // the draft, of the layers on the card and of the uploads settle it later (`DensePair`).
  private def initialLayout(curves: Map[DenseLayout, DenseTimes]): DenseLayout =
    partner.flatMap(_.layout).filter(curves.contains).getOrElse {
      if request.draft.isEmpty || request.lanes > 1 || request.verificationLimit < 1 then DenseLayout.plain(curves) else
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
      throw LoadParts.WithoutPartner(IllegalArgumentException("the host draft would displace the target's measured prepared layout"))
    work
  private val trial = loaded.result
  private val host = loaded.products
  private val replaced = if trial.prepared then prefix.flatten.filter(DenseWeights.eligible).map(_.data.byteSize()).sum else 0L
  private def held = (if trial.prepared then packedBytes else 0L) + copies.map(_.pinned).sum
  private def copyRoom = DenseLayout.Room(available(held), requiredHost - replaced)
  private val afterHost = System.nanoTime()
  private def loadLine =
    val rss = HostMemory.resident.fold("unknown")(b => f"${b / 1e9}%.3f GB")
    boundaryChoice.fold("")(c => s" Placement ${c.reason}.") + f" Load seconds: prepare ${loaded.prepareNs / 1e9}%.2f, prefault ${loaded.touchNs / 1e9}%.2f, CPU trial/warmup ${loaded.trialNs / 1e9}%.2f, " +
      clock.describe(System.nanoTime() - afterHost) + s". Process RSS $rss."
  private val partners = mutable.ArrayBuffer.empty[CpuBackend]
  private def proposer = size.hostDraft.map { h =>
    clock.time("host draft layout") {
      val key = DenseHistory(h.file, s"host-draft-${h.batch}-$exact-$stable", deviceKey)
      val work = DenseTrial.proposer(h.file, h.config, exact || stable, copyRoom, key)
      if !work.measured.keep then partner.foreach(_.rejectTrial())
      val backend = CpuBackend(KvCacheType.Native, products = Some(work.products), parallelGateFrom = work.result.activationFrom)
      partners += backend
      backend
    }
  }
  private val cpu = timing.fold(CpuBackend(size.hostFormat, products = Some(host), parallelGateFrom = trial.activationFrom))(_.processor(size.hostFormat, host, trial.activationFrom))
  private def confirm(passes: Result[Seq[Long]]): Unit = for c <- boundaryChoice do
    try c.confirm(passes, stage.flatMap(_.measured))
    catch case retry: DenseBoundary.Reopen =>
      Console.err.println(s"Dense boundary trial: $count processor layers, ${trial.layout.id} (${loaded.reason})." + loadLine)
      throw retry
  private def chooseLayout(cost: DenseDraftCost): Unit = for p <- partner; gpu <- verifyCard do
    if !cost.reliable then p.rejectTrial()
    p.useLayout(trial.layout)(if request.lanes > 1 then trial.layout else DraftPlacement.forecast(loaded.curves, cost, cost.draftNanos, request.verificationLimit)(targetTime(split, size.batch, gpu, _)).layout)
  private def confirmDraft(cost: DenseDraftCost): Unit = partner.foreach { p =>
    val alternate = for (g, step) <- rival; gpu <- verifyCard yield
      DraftPlacement.forecast(loaded.curves, cost, step, request.verificationLimit)(targetTime(g.split, g.batch, gpu, _))
    p.confirm(trial.layout, cost, alternate)
  }
  private def checkPair(model: Transformer, positions: Int, inputs: Result[?]): Boolean =
    val route = if stage.exists(_.prefers(2)) then "streamed" else "processor"
    val key = Seq(route, trial.layout.id, trial.rate.workers, trial.chunk, context, split.layerSlabs, request.sharing, stage.toVector.flatMap(_.overlap)).mkString("|")
    def measure = DensePair.measure(model, positions, request.sharing && model.canSharePrefixes)
    val times = history.filter(_ => timing.isEmpty).fold(measure)(_.pair(key, () => model.backend.trialReading, inputs)(measure))
    Console.err.println(times.describe(trial.layout.id, route))
    times.separate
  private def inputs =
    val missing = canOverlap && rates.exists(_.joint.forall(_.plan.layers.isEmpty)) && previous.forall(_.prefetch.nonEmpty)
    if missing || boundaryChoice.exists(!_.reliable) then Result((), Some("no reliable overlap comparison")) else loaded.measured.basedOn(Result((), rejected.headOption))
  val placement =
    val workCheck = boundaryChoice.map(c => (ns: Long) => c.whileServing(ns, reporting = plan.reporting))
    val widths = Option.when(request.splitPrediction || request.lanes > 1 || partner.exists(_.measuring))(request.verificationLimit)
    val trials = DensePlacement.Trials(
      resident = calibrateCard, boundaryCheck = boundaryChoice.exists(_.checking), confirm = confirm, workCheck = workCheck, inputs = inputs,
      pair = Option.when(request.slots >= 2 && route.isEmpty && request.config.causal)(checkPair))
    val draft = DensePlacement.Draft(
      cost = drafting, host = proposer, pricedHint = hint, declinedDraft = admission.leftOut,
      draftShortage = () => partner.foreach(_.failed()), chooseLayout = chooseLayout, checkWidths = widths, decide = confirmDraft)
    DensePlacement(count, cpu, stage, report, context = context, batch = size.batch, residualRows = residualRows,
      hostRoom = HostMemory.kvRoom(request.imageHeap), acquire = (n, shared) => size.acquire(split, n, shared),
      timing = timing, load = clock, trials = trials, partner = draft)

  def close(): Unit = Closing.inOrder(() => Closing.all(copies), () => Closing.all(partners), cpu.close)
