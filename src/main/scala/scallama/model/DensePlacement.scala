package scallama.model

import scallama.median
import scallama.backend.{CpuBackend, HostMemory}
import scallama.gguf.GgufFile

private[scallama] object DensePlacement:
  // Both admission checks use a short context. Reserve one position for each pass of the overlap
  // check (one warmup pair and three measured pairs, DenseOverlap.Check).
  private[model] inline val ProbePasses = 8
  // Limits the time spent watching real requests after admission. Chosen, not measured.
  private inline val ServingSamples = 8

/** This load decision applies to one mapped target. A draft on the same backend has its own
  * weights and cache geometry.
  */
private[scallama] final class DensePlacement(val count: Int, val processor: CpuBackend, val stage: Option[DenseStage], report: => String,
    val context: Int = Int.MaxValue, val batch: Int = Int.MaxValue, drafting: => Option[DenseDraftCost] = None, val timing: Option[DenseTiming] = None,
    val pricedHint: (GgufFile, Int) => Option[String] = (_, _) => None, residentTrial: () => Unit = () => (), boundaryCheck: => Boolean = false,
    confirm: Seq[Long] => Unit = _ => (), hostProposer: => Option[CpuBackend] = None, workCheck: Option[Long => Unit] = None, val load: DenseLoadTimes = DenseLoadTimes(),
    decideDraft: DenseDraftCost => Unit = _ => (), val draftShortage: () => Unit = () => (), checkDraftWidths: Option[Int] = None, hostRoom: => Long => Boolean = HostMemory.kvRoom(), val declinedDraft: Option[String] = None,
    chooseLayout: DenseDraftCost => Unit = _ => (), pairTrial: Option[(Transformer, Int) => Boolean] = None, val acquire: (Int, Boolean) => Unit = (_, _) => (), val residualRows: Int = 0):
  def readHostRoom: Long => Boolean = hostRoom
  private val serving = new java.util.concurrent.atomic.AtomicBoolean
  private val separate = new java.util.concurrent.atomic.AtomicBoolean
  def separatePair: Boolean = separate.get()
  private val samples = scala.collection.mutable.ArrayBuffer.empty[Long]
  def singleton[A](run: => A): A =
    def pass() = stage.fold(run)(_.singleton(run))
    if !serving.get() || workCheck.isEmpty || samples.size >= DensePlacement.ServingSamples then pass() else
      val start = System.nanoTime()
      val result = pass()
      samples += System.nanoTime() - start
      if samples.size == DensePlacement.ServingSamples then workCheck.foreach(_(samples.median))
      result

  /** An admission session has its own KV. This freezes the winning route before the first prompt,
    * then watches the first single-row serving passes at their real positions.
    */
  def calibrate(model: Transformer, positions: Int)(device: => Unit): Unit =
    load.time("CUDA kernels")(device)
    load.time("products and link")(stage.fold(residentTrial())(_.calibrate()))
    if boundaryCheck || stage.exists(_.checking) || draft.nonEmpty then
      load.time("completed target passes") {
        val probe = model.newSession(positions.min(DensePlacement.ProbePasses))
        try
          val passes = (0 until DensePlacement.ProbePasses).map { i =>
            if !model.config.causal || probe.position == probe.contextSize then probe.truncate(0): Unit
            val start = System.nanoTime()
            probe.eval(Array(Input.token(i % probe.vocabulary)))
            System.nanoTime() - start
          }
          val winner = stage.flatMap(_.measured).getOrElse(passes.drop(2).median)
          draft.foreach(_.singleton(winner))
          confirm(passes)
        finally probe.release()
      }
    if positions > 1 then pairTrial.foreach(check => load.time("two-request check")(separate.set(check(model, positions))))
    serving.set(true)
  def confirmDraft(cost: DenseDraftCost, session: => Transformer#Session): Unit =
    chooseLayout(cost)
    checkDraftWidths.foreach { limit =>
      val probe = session
      try cost.checkWidths(probe, limit) finally probe.release()
    }
    decideDraft(cost)
  lazy val proposer = hostProposer
  lazy val draft = drafting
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
  def measured: Option[Long] = None
  def overlap: Vector[Int] = Vector.empty
  def prefetch(layer: Int): Unit = ()
  def singleton[A](run: => A): A = run

private[scallama] final case class DenseRequest(file: GgufFile, config: ModelConfig, batch: Int, positions: Int, slots: Int,
    draft: Option[GgufFile] = None, media: Boolean = false, forced: Option[Int] = None, route: Option[Boolean] = None, sharing: Boolean = false,
    minimum: Int = 0, assistant: Boolean = false, overlap: Option[Boolean] = None, draftLimit: Int = Transformer.MaxLogitRows - 1, automaticContext: Boolean = false, compareProposer: Boolean = false, hostDraft: Boolean = false, aloneNative: Option[String] = None, plainBackend: Boolean = false, imageRows: Int = 0, explicitContext: Boolean = false, imageHeap: Long = 0L,
    prediction: Boolean = false):
  def unpaired: DenseRequest = copy(draft = None, compareProposer = false, hostDraft = false, plainBackend = false)
  /** Free bytes vary from one admission to the next. Only an automatic context grows into the spare capacity. */
  def servingContext(capacity: => Int): Int = if automaticContext then capacity else positions
  def attentionRows(context: Int): Int =
    val verify = draft.fold(1)(_ => draftLimit.min(Transformer.MaxLogitRows - 1) + 1)
    slots.max(verify.min(context)).min(batch)
  def verificationLimit: Int = draftLimit.min(positions - 1)
  def retryLayers: Int = if forced.isEmpty && obstacle.isEmpty then config.layers else 0
  def obstacle: Option[String] =
    Seq(
      config.experts.nonEmpty -> "routed layers use the expert placement",
      config.memory.nonEmpty -> "the recurrent checkpoints would have to span both devices",
      (config.attention.exists(_.borrowed.nonEmpty) || config.perLayerInput.nonEmpty) -> "layers borrow another layer's KV or have inputs of their own",
      (config.decision.nonEmpty || config.headLayers > 0) -> "the decision head shares the decoder's state",
      assistant -> "the native assistant reads the target KV on the card",
      (imageRows > batch) -> s"one image needs $imageRows rows in a batch of $batch",
      media -> "the media encoder needs a separate device memory budget",
    ).collectFirst { case (true, reason) => s"Dense layer splitting is unavailable for this checkpoint because $reason." }

private[scallama] object DenseRequest:
  def fromEnvironment(request: DenseRequest): DenseRequest =
    def count(s: String) = s.toIntOption.filter(i => i >= 0 && i <= request.config.layers).getOrElse(
      throw IllegalArgumentException(s"SCALLAMA_DENSE_CPU_LAYERS must be between 0 and ${request.config.layers}"))
    val route = sys.env.get("SCALLAMA_DENSE_BATCH").map {
      case "cpu" => false
      case "stream" => true
      case other => throw IllegalArgumentException(s"unknown SCALLAMA_DENSE_BATCH '$other' (cpu or stream)")
    }
    val overlap = sys.env.get("SCALLAMA_DENSE_OVERLAP").map {
      case "0" => false
      case "1" => true
      case other => throw IllegalArgumentException(s"unknown SCALLAMA_DENSE_OVERLAP '$other' (0 or 1)")
    }
    request.copy(overlap = overlap, forced = sys.env.get("SCALLAMA_DENSE_CPU_LAYERS").map(count), route = route)
