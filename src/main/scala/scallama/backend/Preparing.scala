package scallama.backend

/** Hears how a start gets on: the steps that can take long on a device the engine has not
  * seen (kernels compiled, weights loaded, choices measured), each started, advanced and
  * finished. What it does with that (shows it on a terminal, writes it to a log, nothing)
  * is the caller's; the engine and the backends only count.
  *
  * Steps follow each other; one is going on at a time. An advance outside its step (a kernel
  * module compiled when a request first needs it, a choice kept at work) is not part of a
  * start, and a listener passes it over.
  */
trait Preparing:
  def started(step: Preparing.Step, total: Option[Long]): Unit
  def advanced(step: Preparing.Step, by: Long): Unit
  def finished(step: Preparing.Step): Unit

  /** `work` as `step`, of `total` units where that is known in advance: finished also if
    * it fails.
    */
  @scala.annotation.nowarn("msg=Catching Throwable")
  final def during[A](step: Preparing.Step, total: Option[Long] = None)(work: => A): A =
    started(step, total)
    val result = try work
    catch case cause: Throwable =>
      try finished(step)
      catch case error: Throwable => if error ne cause then cause.addSuppressed(error)
      throw cause
    finished(step)
    result

object Preparing:
  /** What library use and tests get: nothing is said. */
  val Silent: Preparing = new Preparing:
    def started(step: Step, total: Option[Long]): Unit = ()
    def advanced(step: Step, by: Long): Unit           = ()
    def finished(step: Step): Unit                     = ()

  /** A step of a start, in what it counts.
    *
    * @param prepares whether what the step makes is kept for the next start (compiled
    *                 kernels, measured choices), so that a start that waits for it is the
    *                 first of several
    */
  enum Step(val label: String, val prepares: Boolean):
    /** Kernel modules compiled (or taken from the kept ones) and translated by the driver for the card. */
    case Kernels extends Step("kernels", prepares = true)
    /** Bytes of weights on the device. */
    case Weights extends Step("weights", prepares = false)
    /** Choices measured on the device and kept. */
    case Trials extends Step("trials", prepares = true)
    /** Encoder blocks submitted on one short input before the first request. */
    case EncoderWarmup extends Step("encoder warm-up", prepares = false)
