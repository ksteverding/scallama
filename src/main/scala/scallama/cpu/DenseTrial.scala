package scallama.cpu

import scallama.Sizes
import scallama.median
import java.lang.foreign.Arena
import scala.util.Using
import scallama.VectorModule
import scallama.backend.{Activation, TrialConditions}
import scallama.gguf.{GgmlType, GgufFile, TensorInfo}
import scallama.model.{ModelConfig, Transformer}

/** Service times are ns per stored GGUF byte. Two rows usually go through the shared
  * decoder, which differs from the single-row kernel. Beyond the last sample, the marginal cost of another dot
  * against the already decoded row is extrapolated.
  */
private[scallama] final case class DenseTimes(one: Double, two: Double, many: Double, rows: Int, burst: Option[Double] = None, measured: Map[Int, Double] = Map.empty):
  require(rows > 2 && (Seq(one, two, many) ++ burst).forall(t => t.isFinite && t > 0))
  def apply(n: Int): Double = measured.getOrElse(n, {
    val above = measured.keysIterator.filter(_ > n).minOption
    val below = measured.keysIterator.filter(_ < n).maxOption
    (below, above) match
      case (Some(a), Some(b)) => measured(a) + (measured(b) - measured(a)) * (n - a) / (b - a)
      case _ => interpolate(n)
  })
  private def interpolate(n: Int): Double =
    val (lo, start, hi, end) = burst match
      case Some(t) if n <= DenseDots.Rows => (2, two, DenseDots.Rows, t)
      case Some(t) => (DenseDots.Rows, t, rows, many)
      case None => (2, two, rows, many)
    val slope = (end - start) / (hi - lo)
    if n == 1 then one
    else if n <= hi then start + slope * (n - lo)
    else end + slope.max(0.0) * (n - hi)

private[scallama] object DenseTrial:
  val BatchRows = DenseDots.Rows
  val Batch = Transformer.MaxLogitRows

  // Compare worker counts at `DenseProducts.DefaultChunk`, then try the other sizes on the two
  // fastest teams. The sizes are chosen, not measured.
  private inline val SmallChunk = 8
  private inline val LargeChunk = 128
  def acceptsChunk(rows: Int): Boolean = Set(SmallChunk, DenseProducts.DefaultChunk, LargeChunk)(rows)

  final case class Result(layout: DenseLayout, rate: ExpertTrial.Rate, chunk: Int, times: DenseTimes, activationFrom: Int):
    def prepared: Boolean = layout == DenseLayout.Prepared

  /** A record belongs to the exact placement and the layouts the loader could test. A
    * low-memory start or a forced comparison has its own record.
    */
  trait History:
    def read(eligible: Seq[DenseLayout], capacity: Int): Option[Seq[Result]]
    protected def save(eligible: Seq[DenseLayout], results: Seq[Result], capacity: Int): Unit
    /** Saves what was measured undisturbed. Only this can be called from outside. */
    final def keep(eligible: Seq[DenseLayout], measured: TrialConditions.Result[Seq[Result]], capacity: Int): Unit =
      if measured.keep then save(eligible, measured.value, capacity)

  final case class Loaded(measured: TrialConditions.Result[Result], products: DenseProducts, curves: Map[DenseLayout, DenseTimes], reason: String, prepareNs: Long, trialNs: Long, touchNs: Long):
    def result: Result = measured.value
  private type Weights = Map[TensorInfo, TensorInfo]
  private final case class Schedule(layout: DenseLayout, workers: Int, chunk: Int)

  private final class Sample(prefix: IndexedSeq[Seq[TensorInfo]]):
    val layers = prefix.map(DenseLayout.inOrder)
    require(layers.nonEmpty && layers.forall(_.nonEmpty))
    val all = layers.flatten
    val widest = all.map(_.cols).max
    private val x = Array.tabulate(widest * Batch)(i => (Math.sin(i + 1) / Math.sqrt(widest)).toFloat)
    private val out = new Array[Float](Sizes.elements(all.map(_.rows).max, Batch))
    val bytes = all.map(_.data.byteSize()).sum
    // The schedule sweep and width curve each pass over whole layers. Spread their sample
    // over the prefix and keep common and exceptional layer kinds.
    val kinds = layers.toVector.groupBy(_.map(t => (t.tpe.id, t.rows, t.cols))).values.toVector.sortBy(_.head.head.name)
    val short = kinds.map(g => g(g.size / 2)).flatten
    def pass(k: DenseProducts, n: Int, matrices: Seq[TensorInfo]): Double =
      val start = System.nanoTime()
      matrices.foreach(t => k(t, x, n, out))
      (System.nanoTime() - start).max(1L).toDouble
    def width(k: DenseProducts, n: Int)(t: TensorInfo, running: () => Boolean): Double =
      val start = System.nanoTime()
      k.multiply(t, x, n, out, running)
      (System.nanoTime() - start).max(1L).toDouble
    def warm(k: DenseProducts, prepared: Boolean): Unit =
      val start = System.nanoTime()
      // Give HotSpot a chance to compile the four-input dot on one worker
      // before a full team allocates vectors in the interpreter.
      if prepared then
        val matrices = short.filter(t => t.tpe == GgmlType.Q4_K && DenseWeights.eligible(t))
        matrices.minByOption(_.data.byteSize()).foreach { t =>
          pass(k, 4, Seq(t)): Unit
        }
      pass(k, 1, short)
      Iterator.continually(pass(k, 1, short)).dropWhile(_ => System.nanoTime() - start < ExpertTrial.WarmNanos).next(): Unit

    def team(s: Schedule, rows: Weights, repeatable: Boolean, owner: Option[Arena] = None): DenseProducts =
      val prepared = s.layout == DenseLayout.Prepared
      val tile = if repeatable || prepared then Batch else BatchRows
      DenseProducts(widest, s.workers, s.layout.arithmetic, repeatable, DenseProducts.bursts,
        if s.layout == DenseLayout.Q8 then DenseProducts.bursts else Set.empty,
        DenseProducts.Layout(s.chunk, if prepared then rows else Map.empty, if prepared then (2 to Batch).toSet else Set.empty, owner, tile))

  /** A CPU proposer also reads its vocabulary matrix once per step. Its layout and worker
    * team have a record separate from the target prefix's.
    */
  def proposer(file: GgufFile, config: ModelConfig, repeatable: Boolean, room: DenseLayout.Room, history: Option[History]): Loaded =
    val layers = Vector.tabulate(config.layers)(i => file.tensors.valuesIterator.filter(_.name.startsWith(s"blk.$i.")).toVector)
    val output = file.tensorOpt("output.weight").getOrElse(file.tensor("token_embd.weight"))
    load(layers :+ Seq(output), repeatable, Some(config.ffnDim -> config.architecture.activation), room, history = history, proposerOnly = true)

  def load(layers: IndexedSeq[Seq[TensorInfo]], repeatable: Boolean, activation: Option[(Int, Activation)], room: DenseLayout.Room,
      forced: Option[DenseLayout] = None, history: Option[History] = None, proposerOnly: Boolean = false,
      select: Map[DenseLayout, DenseTimes] => DenseLayout = DenseLayout.plain): Loaded =
    // Preparing the prefix's matrices and pricing the draft on the processor is the first work
    // for its vector kernels. A JVM started without them asks for them here, before the reading.
    VectorModule.demand(VectorModule.ComputePlace.ProcessorLayers, "this model")
    val sample = Sample(layers)
    val bytes = DenseWeights.bytes(sample.all)
    val integers = !repeatable && bytes > 0
    require(forced.forall(_ == DenseLayout.Float32) || integers, "integer dense layouts need fast mode and a Q4_K or Q6_K processor matrix")
    val pressure = Option.when(integers && !room.fits(bytes))(room.shortage(bytes))
    def attempt(shortage: Option[String]): Loaded =
      val available = Seq(DenseLayout.Float32) ++ Option.when(integers)(DenseLayout.Q8) ++ Option.when(integers && shortage.isEmpty)(DenseLayout.Prepared)
      val requested = forced.filter(available.contains)
      val choices = requested.fold(available)(Seq(_))
      def pick(results: Seq[Result]) =
        val curves = results.map(r => r.layout -> r.times).toMap
        val chosen = select(curves)
        (results.find(_.layout == chosen).get, curves)
      val capacity = if proposerOnly then 1 else choices.size
      val saved = history.flatMap(_.read(choices, capacity)).map(pick)
      val scope = Arena.ofShared()
      @scala.annotation.nowarn("msg=Catching Throwable") // The live team takes ownership only after its construction succeeds.
      def build(): Loaded = try
        val begin = System.nanoTime()
        val prepare = saved.fold(choices.contains(DenseLayout.Prepared))(_._1.prepared)
        val onlyPrepared = saved.fold(choices == Seq(DenseLayout.Prepared))(_._1.prepared)
        if saved.isEmpty then
          val what = if prepare then "preparing integer rows and prefaulting" else "prefaulting"
          Console.err.println(f"Dense CPU trial: $what ${sample.bytes / 1e9}%.2f GB of processor matrices.")
        val weights = if prepare then DenseWeights.prepare(sample.all, scope, Runtime.getRuntime.availableProcessors(), releaseMapped = onlyPrepared) else Map.empty[TensorInfo, TensorInfo]
        val filled = System.nanoTime()
        sample.all.filterNot(t => onlyPrepared && weights.contains(t)).foreach(t => if t.data.isMapped then t.data.load(): Unit)
        val touched = System.nanoTime()
        val measurement = saved.fold {
          val attempt = TrialConditions.assessed(() => TrialConditions.host) {
            measure(sample, choices, weights, repeatable, activation, proposerOnly)
          }(_ => false)
          history.foreach(_.keep(choices, attempt.map(_(0)), capacity))
          attempt.map((results, why) => pick(results) -> (why + attempt.reason.fold("")(reason => s", unsaved because $reason")))
        }(picked => TrialConditions.Result(picked -> "saved whole-prefix timings"))
        val ((result, curves), outcome) = measurement.value
        val team = sample.team(Schedule(result.layout, result.rate.workers, result.chunk), weights, repeatable, Option.when(result.prepared)(scope))
        try
          if saved.nonEmpty then
            val serial = Schedule(result.layout, 1, result.chunk)
            Using.resource(sample.team(serial, weights, repeatable))(sample.warm(_, result.prepared && !repeatable))
            sample.pass(team, 1, sample.all): Unit
          if result.prepared then weights.keysIterator.foreach(t => if t.data.isMapped then t.data.unload())
          else scope.close()
          val why = (forced.map(l => s"requested ${l.id}").toSeq ++ Seq(outcome) ++ shortage.map(s => s"prepared unavailable ($s)")).mkString(", ")
          Loaded(measurement.map(_ => result), team, curves, why, filled - begin, System.nanoTime() - touched, touched - filled)
        catch case error: Throwable =>
          team.close()
          throw error
      catch case error: Throwable =>
        if scope.scope().isAlive then scope.close()
        throw error
      build()
    try attempt(pressure)
    catch case _: DenseWeights.NoRoom => attempt(Some("native allocation failed"))

  def measure(layers: IndexedSeq[Seq[TensorInfo]], repeatable: Boolean): Result =
    val loaded = load(layers, repeatable, None, DenseLayout.Room(None, 0))
    try loaded.result finally loaded.products.close()

  private def measure(sample: Sample, layouts: Seq[DenseLayout], rows: Weights, repeatable: Boolean,
      activation: Option[(Int, Activation)], proposerOnly: Boolean): (Seq[Result], String) =
    val cpus = Runtime.getRuntime.availableProcessors()
    val workers = (Iterator.iterate(1L)(_ * 2).takeWhile(_ <= cpus).map(_.toInt).toVector ++
      (1 to 4).map(i => Math.ceilDiv(cpus.toLong * i, 4).toInt)).distinct.sorted
    def timed(s: Schedule): Double = Using.resource(sample.team(s, rows, repeatable)) { k =>
      sample.pass(k, 1, sample.short)
      Vector.fill(ExpertTrial.Samples)(sample.pass(k, 1, sample.short)).median
    }
    val schedules = layouts.map { layout =>
      Console.err.println(s"Dense CPU trial: measuring worker counts and row chunks for one input row for ${layout.id}.")
      val base = Schedule(layout, 1, DenseProducts.DefaultChunk)
      Using.resource(sample.team(base, rows, repeatable))(sample.warm(_, layout == DenseLayout.Prepared && !repeatable))
      val workersByTime = workers.map(w => base.copy(workers = w)).map(s => s -> timed(s)).sortBy(_._2)
      workersByTime.take(2).map { candidate =>
        (Seq(candidate) ++ Seq(SmallChunk, LargeChunk).map(c => candidate._1.copy(chunk = c)).map(s => s -> timed(s))).minBy(_._2)._1
      }
    }
    Using.Manager { use =>
      // Two worker counts reach the full-size comparison. A short layer may fit a
      // different cache or rank a P/E-core mix differently from the prefix.
      val finalists = schedules.transpose.flatten
      val teams = finalists.map(s => s -> use(sample.team(s, rows, repeatable))).toMap
      def full(s: Schedule) = sample.pass(teams(s), 1, sample.all) / sample.bytes
      Console.err.println(f"Dense CPU trial: comparing single-row passes over the full ${sample.bytes / 1e9}%.2f GB prefix.")
      finalists.foreach(full)
      val rounds = Vector.tabulate(5) { i =>
        val order = finalists.drop(i % finalists.size) ++ finalists.take(i % finalists.size)
        order.map(s => s -> full(s)).toMap
      }
      def observations(s: Schedule) = rounds.map(_(s))
      val best = schedules.map(group => group.head.layout -> group.minBy(s => observations(s).median)).toMap
      val passes = layouts.map(l => l -> observations(best(l))).toMap
      val singlesByLayout = passes.map((l, samples) => l -> samples.median)
      val candidates = if proposerOnly then Seq(DenseLayout.choose(passes)) else layouts.sortBy(singlesByLayout)
      val sampleRows = DenseWidthTrial(sample.kinds, rows, sample.bytes, best.values.map(s => s.workers * s.chunk).max)
      type Curve = Map[Int, DenseWidthTrial.Time]
      val complete = candidates.foldLeft(Map.empty[DenseLayout, Curve]) { (prior, l) =>
        val one = singlesByLayout(l)
        val canWin = prior.forall { (other, curve) => DenseLayout.tryWidths(one, singlesByLayout(other), curve(BatchRows).cost) }
        if !canWin then
          Console.err.println(s"Dense CPU trial: skipping ${l.id} widths, one row already exceeds the time budget.")
          prior
        else
          val widths = Seq(BatchRows) ++ (2 until BatchRows) ++ Seq(16, Batch)
          val curve = Using.resource(sample.team(best(l), sampleRows.copies, repeatable)) { team =>
            widths.foldLeft(Option(Map.empty[Int, DenseWidthTrial.Time])) { (soFar, n) =>
              soFar.flatMap { times =>
                val limit = prior.valuesIterator.map(_(n).elapsed * DenseWidthTrial.Multiple).minOption.getOrElse(Double.PositiveInfinity)
                Console.err.println(s"Dense CPU trial: measuring ${l.id} at $n rows on sampled projections.")
                sampleRows.measure(limit)(sample.width(team, n)).map(time => times.updated(n, time))
              }
            }
          }
          if curve.isEmpty then Console.err.println(s"Dense CPU trial: stopped ${l.id} at ${DenseWidthTrial.Multiple} times the best completed sample.")
          prior ++ curve.map(l -> _)
      }
      val results = candidates.filter(complete.contains).map { l =>
        val sched = best(l)
        val one = singlesByLayout(l)
        val measured = complete(l).view.mapValues(_.cost).toMap + (1 -> one)
        val times = DenseTimes(one, measured(2), measured(Batch), Batch, Some(measured(BatchRows)), measured)
        val rate = ExpertTrial.Rate(l.arithmetic, sched.workers, 1 / one)
        Result(l, rate, sched.chunk, times, activation.fold(Int.MaxValue)((width, a) => teams(sched).activationFrom(width, a)))
      }
      val singles = layouts.map(l => f"${l.id}=${passes(l).median * sample.bytes / 1e6}%.1f ms/${best(l).workers} workers")
      val bursts = results.map(r => f"${r.layout.id}=${1 / r.times(BatchRows)}%.1f GB/s")
      results -> ("whole-prefix medians " + singles.mkString(", ") + ", eight rows " + bursts.mkString(", "))
    }.get

  def work(rows: Int, batch: Int, times: DenseTimes): Double =
    val tail = rows % batch
    val whole = if rows < batch then 0.0 else (rows / batch) * times(batch)
    whole + (if tail == 0 then 0.0 else times(tail))

  /** The cost of restoring the resident boundary layer and staging the prefix.
    * The projections and the attention result cross the link on the streamed path. Both
    * paths read the same host KV, so its service time cancels.
    */
  def staged(rows: Int, bytes: Long, restore: Long, activations: Long, card: DenseTimes,
      upload: Double, transfer: Double, batch: Int, bridgeNanos: Double): Double =
    val bridge = (rows * activations / transfer).max(Math.ceilDiv(rows, batch) * bridgeNanos)
    (bytes + restore) / upload + bridge + bytes * work(rows, batch, card)

  def stream(rows: Int, bytes: Long, restore: Long, activations: Long, cpu: DenseTimes, card: DenseTimes,
      upload: Double, transfer: Double, batch: Int = Int.MaxValue, bridgeNanos: Double = 0): Boolean =
    staged(rows, bytes, restore, activations, card, upload, transfer, batch, bridgeNanos) < bytes * work(rows, batch, cpu)
