package scallama.cuda

import scallama.backend.{Backend, Heads, MeasureMode, TrialConditions}

/** Load trials and the choices that can be compared again while serving. */
private[cuda] trait CudaTuning extends Backend:
  self: CudaBackend =>
  import setup.{attending, expertStore, meter, mixtures, products}

  /** Device identity is common to both loads. Their compiled kernels may differ. */
  private[scallama] def draftDevice: Option[String] = setup.driver.tuningDevice.map(_ =>
    FileStore.key(setup.driver.card.key, setup.blas.map(_.version).toString))
  private[scallama] def draftKernels: String = setup.calibration.source

  // An allocation failure can stop the entire calibration, a disturbance just one shape.
  private val unfinished = scala.collection.mutable.Set.empty[String]
  override private[scallama] def trialBasis = TrialConditions.Result((), unfinished.headOption.map(t => s"missing timings for $t"))
  private def calibrating(what: String)(measure: => Boolean): Unit = if !widthIndependent then
    unfinished += what
    Trials.optional(what, setup.arena.settle, () => trialReading) { if measure then unfinished -= what }
  override def calibrate(groups: Seq[Seq[(Weight, Int)]], measuring: MeasureMode): Unit = calibrating("products") {
    products.calibrate(groups, measuring, expertStore, mixtures)
    products.complete
  }
  override private[scallama] def multipliesAlike(weight: Weight): Boolean = products.multipliesAlike(weight)
  // Q8 calls with several rows use these same FP16 kernels after gathering the visible rows,
  // except where the Q8-K kernel reads the keys as they are (`Attention.usesDirectQ8K`).
  // Direct Q8 calls with a single row do not use this FP16 route table.
  override def calibrateAttention(heads: Seq[Heads], positions: Int, rows: Int): Unit = calibrating("attention") {
    attending.calibrate(heads, positions, rows)
    heads.forall(attending.plan(_).isDefined)
  }

  override private[scallama] def trialReading: TrialConditions = meter.fold(TrialConditions.host)(_.reading)
