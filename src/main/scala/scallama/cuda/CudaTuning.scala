package scallama.cuda

import scallama.backend.{Backend, Heads, Measuring, TrialReading, Tunable}
import scala.util.Try

/** Load trials and the choices that can be compared again while serving. */
private[cuda] trait CudaTuning extends Backend:
  self: CudaBackend =>
  import setup.{attending, driver, expertStore, meter, mixtures, products}

  // An allocation failure can stop the entire calibration, a disturbance just one shape.
  private val unfinished = scala.collection.mutable.Set.empty[String]
  override private[scallama] def trialBasis = TrialReading.Result((), unfinished.headOption.map(t => s"missing timings for $t"))
  private def calibrating(what: String)(measure: => Boolean): Unit = if !widthIndependent then
    unfinished += what
    Trials.optional(what, setup.arena.settle, () => trialReading) { if measure then unfinished -= what }
  override def calibrate(groups: Seq[Seq[(Weight, Int)]], measuring: Measuring): Unit = calibrating("products") {
    products.calibrate(groups, measuring, expertStore, mixtures)
    products.complete
  }
  override private[scallama] def multipliesAlike(weight: Weight): Boolean = products.multipliesAlike(weight)
  // Q8 calls with several rows use these same FP16 kernels after gathering the visible rows,
  // except where the Q8-K kernel reads the keys as they are (`Attention.usesDirectQ8K`).
  // Direct Q8 calls with a single row do not use this FP16 route table.
  override def calibrateAttention(heads: Seq[Heads], positions: Int, rows: Int, measuring: Measuring): Unit = calibrating("attention") {
    attending.calibrate(heads, positions, rows, again = measuring == Measuring.Anew)
    heads.forall(attending.plan(_).isDefined)
  }

  override def tunables: Seq[Tunable] = products.tunables
  override def take(what: String, rows: Int, way: String): Unit = products.take(what, rows, way)
  override private[scallama] def take(choice: Tunable, way: String): Boolean = products.take(choice, way)
  override private[scallama] def take(what: String, rows: Int, way: String, trial: Boolean): Unit = products.take(what, rows, way, trial)
  override def keepTaken(): Unit = products.keepTaken()
  override private[scallama] def trialReading: TrialReading = meter.fold(TrialReading.host)(_.reading)
  override def temperature: Option[Int] = Try(scala.util.Using.resource(Nvml(driver.pciBusId))(_.degrees)).toOption
