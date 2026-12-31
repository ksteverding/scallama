package scallama.model

import scallama.median
import scallama.backend.{CpuBackend, HostMemory, TrialConditions}
import scallama.backend.TrialConditions.Result
import scallama.gguf.GgufFile

private[scallama] object DensePlacement:
  // Both admission checks use a short context. Reserve one position for each pass of the overlap
  // check (one warmup pair and four measured pairs, DenseOverlap.Check).
  private[scallama] inline val ProbePasses = 10
  // Limits the time spent watching real requests after admission. Chosen, not measured.
  private inline val ServingSamples = 8

  /** A draft can have its own CPU backend. Neither its weights nor its timings are needed
    * until the target has loaded.
    */
  final class Draft(
      cost: => Option[DenseDraftCost] = None,
      host: => Option[CpuBackend] = None,
      val pricedHint: (GgufFile, Int) => Option[String] = (_, _) => None,
      val declinedDraft: Option[String] = None,
      val draftShortage: () => Unit = () => (),
      chooseLayout: DenseDraftCost => Unit = _ => (),
      checkWidths: Option[Int] = None,
      decide: DenseDraftCost => Unit = _ => (),
  ):
    lazy val proposer = host
    lazy val draft = cost
    def confirmRounds(proposer: Proposer[?], context: Int): Unit = draft.foreach { cost =>
      chooseLayout(cost)
      checkWidths.foreach(limit => DenseRounds.check(proposer, cost, context, limit))
      decide(cost)
    }
    def confirmDraft(cost: DenseDraftCost, session: => Transformer#Session): Unit =
      chooseLayout(cost)
      checkWidths.foreach { limit =>
        val probe = session
        try cost.checkWidths(probe, limit) finally probe.release()
      }
      decide(cost)

  /** The resident kernels and the staged layers have different trials. Only a comparison
    * of two placements needs to observe the first passes after load.
    */
  final class Trials(
      resident: () => Unit = () => (),
      boundaryCheck: => Boolean = false,
      inputs: => Result[?] = Result(()),
      confirm: Result[Seq[Long]] => Unit = _ => (),
      val workCheck: Option[Long => Unit] = None,
      val pair: Option[(Transformer, Int, Result[?]) => Boolean] = None,
  ):
    def calibrate(stage: Option[DenseStage], read: () => TrialConditions): Result[Unit] =
      // Pin only once. DenseDevice checks the clock for each rate separately.
      TrialConditions.once(() => read().withoutClocks)(stage.fold(resident())(_.calibrate())).basedOn(inputs)

    def needsProbe(stage: Option[DenseStage]): Boolean = boundaryCheck || stage.exists(_.checking)

    def probe(model: Transformer, positions: Int, stage: Option[DenseStage], draft: => Option[DenseDraftCost],
        basis: Result[Unit]): Result[Seq[Long]] =
      val comparing = stage.exists(_.checking)
      // A boundary or a draft also needs the absolute time of the winner.
      val relative = comparing && !boundaryCheck && draft.isEmpty
      def read() = if relative then model.backend.trialReading.withoutClocks else model.backend.trialReading
      val passes = TrialConditions.assessed(read) {
        stage.foreach(_.restart())
        measure(model, positions)
      }(times => if comparing then stage.exists(_.disturbed)
        else scallama.Comparison.unstable(times.drop(2).map(_.toDouble)))
      val result = passes.basedOn(basis)
      stage.foreach(_.finish(result, accepted = passes.keep))
      confirm(result)
      val decision = result.basedOn(inputs)
      draft.foreach { cost =>
        if cost.lanes == 1 then cost.singleRowTime(stage.flatMap(_.measured).getOrElse(passes.value.drop(2).median))
        if !decision.keep then cost.rejectTrial()
      }
      decision.reason.foreach(why => Console.err.println(s"Dense placement was not saved because $why."))
      decision

    private def measure(model: Transformer, positions: Int): Seq[Long] =
      val probe = model.newSession(positions.min(DensePlacement.ProbePasses))
      try
        (0 until DensePlacement.ProbePasses).map { i =>
          if !model.config.causal || probe.position == probe.contextSize then probe.truncate(0): Unit
          val start = System.nanoTime()
          probe.eval(Array(Input.token(i % probe.vocabulary)))
          System.nanoTime() - start
        }
      finally probe.release()

/** This load decision applies to one mapped target. A draft on the same backend has its own
  * weights and cache geometry.
  */
private[scallama] final class DensePlacement(
    val count: Int, val processor: CpuBackend, val stage: Option[DenseStage], report: => String,
    val context: Int = Int.MaxValue, val batch: Int = Int.MaxValue, val residualRows: Int = 0,
    hostRoom: => Long => Boolean = HostMemory.kvRoom(),
    val acquire: (Int, Boolean) => Unit = (_, _) => (),
    val timing: Option[DenseTiming] = None, val load: DenseLoadTimes = DenseLoadTimes(),
    trials: DensePlacement.Trials = DensePlacement.Trials(),
    partner: DensePlacement.Draft = DensePlacement.Draft(),
    val residentPair: Boolean = false,
):
  export partner.{confirmDraft, confirmRounds, draftShortage, pricedHint, declinedDraft, proposer}
  lazy val draft = partner.draft
  private val workCheck = trials.workCheck
  def readHostRoom: Long => Boolean = hostRoom
  private val observeWork = new java.util.concurrent.atomic.AtomicBoolean
  private val separate = new java.util.concurrent.atomic.AtomicBoolean
  def separatePair: Boolean = separate.get()
  def singleSteps(requests: Int): Boolean = requests == 1 || requests == 2 && separatePair
  private val samples = scala.collection.mutable.ArrayBuffer.empty[Long]
  def singleRow[A](run: => A): A =
    def pass() = stage.fold(run)(_.singleRow(run))
    if !observeWork.get() || workCheck.isEmpty || samples.size >= DensePlacement.ServingSamples then pass() else
      val start = System.nanoTime()
      val result = pass()
      samples += System.nanoTime() - start
      if samples.size == DensePlacement.ServingSamples then workCheck.foreach(_(samples.median))
      result

  /** An admission session has its own KV. This freezes the winning route before the first prompt,
    * then watches the first `ServingSamples` single-row passes of serving at their real positions.
    */
  def calibrate(model: Transformer, positions: Int)(device: => Unit): Unit =
    load.time("CUDA kernels")(device)
    val basis = load.time("products and link")(trials.calibrate(stage, () => model.backend.trialReading)).basedOn(model.backend.trialBasis)
    val placement = if trials.needsProbe(stage) || draft.nonEmpty then
      load.time("completed target passes")(trials.probe(model, positions, stage, draft, basis))
    else basis
    if positions > 1 then trials.pair.foreach(check => load.time("two-request check")(separate.set(check(model, positions, placement))))
    observeWork.set(placement.keep)
  lazy val description: String = report
  require(count > 0)
  def firstCardWeight: Int = if stage.isDefined then 0 else count

/** Elapsed time of load phases, measured on the engine thread. */
private[scallama] final class DenseLoadTimes:
  private val phases = scala.collection.mutable.LinkedHashMap.empty[String, Long]
  def time[A](phase: String)(run: => A): A =
    val start = System.nanoTime()
    try run finally phases(phase) = phases.getOrElse(phase, 0L) + System.nanoTime() - start
  def describe(elapsed: Long): String =
    val rest = (elapsed - phases.values.sum).max(0L)
    (phases.toVector :+ ("other setup" -> rest)).map((phase, ns) => f"$phase ${ns / 1e9}%.2f").mkString(", ")

/** One reusable device block.
  *
  * The first resident layer can occupy the same block between prompts. Every change of occupant
  * comes before the first use of the new occupant.
  */
private[scallama] trait DenseStage:
  def calibrate(): Unit = ()
  def prefers(rows: Int): Boolean
  def select(layer: Int): Unit
  def uploadedLayers: Long = 0L
  def checking: Boolean = false
  def restart(): Unit = ()
  def disturbed: Boolean = false
  def finish(result: Result[?], accepted: Boolean): Unit = ()
  def measured: Option[Long] = None
  def overlap: Vector[Int] = Vector.empty
  def prefetch(layer: Int): Unit = ()
  def singleRow[A](run: => A): A = run

private[scallama] final case class DenseRequest(
    file: GgufFile, config: ModelConfig, batch: Int, positions: Int, slots: Int,
    draft: Option[GgufFile] = None, drafting: DenseRequest.Drafting = DenseRequest.Drafting(),
    context: DenseRequest.Context = DenseRequest.Context.Fixed, sharing: Boolean = false,
    minimum: Int = 0, overrides: DenseRequest.Overrides = DenseRequest.Overrides(),
    media: Boolean = false, image: DenseRequest.Image = DenseRequest.Image(),
    predictionMode: DenseRequest.Prediction = DenseRequest.Prediction.Off,
):
  import DenseRequest.{Context, Prediction, Proposer}
  export overrides.{forced, route, overlap}
  export image.{rows as imageRows, heap as imageHeap}
  export drafting.{limit as draftLimit, aloneNative, compareProposer, plainBackend}
  def prediction: Boolean = predictionMode == Prediction.Layer
  private def splitQwen = config.architecture == Architecture.Qwen35 && config.delta.nonEmpty && config.experts.isEmpty &&
    config.conv.isEmpty && config.indexer.isEmpty && config.streams.isEmpty && config.attention.exists(_.kvHeads > 0)
  def splitPrediction: Boolean = prediction && splitQwen
  def lanes: Int = if predictionMode == Prediction.Draft && draft.nonEmpty then DenseRequest.sharedLanes(slots) else 1
  def hostDraft: Boolean = drafting.proposer == Proposer.CPU
  def unpaired: DenseRequest = copy(draft = None, drafting = drafting.copy(proposer = Proposer.CUDA),
    predictionMode = if predictionMode == Prediction.Draft then Prediction.Off else predictionMode)
  def withProposer(device: Proposer): DenseRequest = copy(drafting = drafting.copy(proposer = device))
  def automaticContext: Boolean = context == Context.Automatic
  def explicitContext: Boolean = context == Context.Explicit
  /** Free bytes vary from one admission to the next. Only an automatic context grows into the spare capacity. */
  def servingContext(capacity: => Int): Int = if automaticContext then capacity else positions
  def attentionRows(context: Int): Int =
    val verify = if splitPrediction then PredictionLayer.Most + 1 else draft.fold(1)(_ => draftLimit.min(Transformer.MaxLogitRows / lanes - 1) + 1)
    slots.max(lanes * verify.min(context)).min(batch)
  def verificationLimit: Int =
    val limit = if splitPrediction then PredictionLayer.Most else DenseRequest.sharedLimit(lanes)
    draftLimit.min(positions - 1).min(limit)
  def retryLayers: Int = if forced.isEmpty && obstacle.isEmpty then config.layers else 0
  def obstacle: Option[String] =
    Seq(
      config.experts.nonEmpty -> "routed layers use the expert placement",
      (config.memory.nonEmpty && (!splitQwen || draft.nonEmpty)) -> "the recurrent checkpoints would have to span both devices",
      (config.attention.exists(_.borrowed.nonEmpty) || config.perLayerInput.nonEmpty) -> "layers borrow another layer's KV or have inputs of their own",
      (config.decision.nonEmpty || config.headLayers > 0) -> "the decision head shares the decoder's state",
      (predictionMode == Prediction.Assistant) -> "the native assistant reads the target KV on the card",
      (predictionMode == Prediction.Block) -> "the DFlash2 draft reads the target's states on the card",
      (predictionMode == Prediction.Draft && draft.isEmpty) -> "the draft model is missing from the split memory plan",
      image.tooLarge(batch) -> s"one image needs $imageRows rows in a batch of $batch",
      media -> "the media encoder needs a separate device memory budget",
    ).collectFirst { case (true, reason) => s"Dense layer splitting is unavailable for this checkpoint because $reason." }

private[scallama] object DenseRequest:
  // Each participating request needs an input row and at least one proposal.
  private def sharedLanes(slots: Int): Int = slots.min(Transformer.MaxLogitRows / 2)
  def sharedLimit(slots: Int): Int = Transformer.MaxLogitRows / sharedLanes(slots) - 1

  enum Context:
    case Automatic, Fixed, Explicit

  enum Route:
    case CPU, Stream

  final case class Overrides(forced: Option[Int] = None, batches: Option[Route] = None, overlap: Option[Boolean] = None):
    // The keys of saved measurements encode the batch route as an optional Boolean.
    def route: Option[Boolean] = batches.map(_ == Route.Stream)
    def effective(exact: Boolean, stable: Boolean): Option[Boolean] = route.orElse(Option.when(exact || stable)(false))

  enum Prediction:
    case Off, Assistant, Block, Draft, Layer

  enum Proposer:
    case CPU, CUDA
    case Compare(reusePlain: Boolean)

  final case class Drafting(proposer: Proposer = Proposer.CUDA, limit: Int = Transformer.MaxLogitRows - 1,
      aloneNative: Option[String] = None):
    def compareProposer: Boolean = proposer match
      case Proposer.Compare(_) => true
      case _ => false
    def plainBackend: Boolean = proposer match
      case Proposer.Compare(reusePlain) => reusePlain
      case _ => false

  final case class Image(rows: Int = 0, heap: Long = 0L):
    def tooLarge(batch: Int): Boolean = rows > batch

  def fromEnvironment(request: DenseRequest): DenseRequest =
    def count(s: String) = s.toIntOption.filter(i => i >= 0 && i <= request.config.layers).getOrElse(
      throw IllegalArgumentException(s"SCALLAMA_DENSE_CPU_LAYERS must be between 0 and ${request.config.layers}"))
    val route = sys.env.get("SCALLAMA_DENSE_BATCH").map {
      case "cpu" => Route.CPU
      case "stream" => Route.Stream
      case other => throw IllegalArgumentException(s"unknown SCALLAMA_DENSE_BATCH '$other' (cpu or stream)")
    }
    val overlap = sys.env.get("SCALLAMA_DENSE_OVERLAP").map {
      case "0" => false
      case "1" => true
      case other => throw IllegalArgumentException(s"unknown SCALLAMA_DENSE_OVERLAP '$other' (0 or 1)")
    }
    val forced = sys.env.get("SCALLAMA_DENSE_CPU_LAYERS").map(count)
    request.copy(overrides = Overrides(forced, route, overlap))
