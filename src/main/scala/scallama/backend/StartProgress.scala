package scallama.backend

import scala.annotation.nowarn

/** Reports how a start is going. A start has steps that can take long on a device the engine
  * has not seen before: compiled kernels, loaded weights and measured choices. Each step is
  * started, advanced and finished. What to do with these reports (show them on a terminal,
  * write them to a log, or nothing) is up to the caller. The engine and the backends only
  * count.
  *
  * The steps follow one another, and only one is in progress at a time. An advance outside
  * its step is not part of a start, and a listener ignores it. Examples are a kernel module
  * compiled when a request first needs it, and a choice kept while serving.
  */
trait StartProgress:
  def started(step: StartProgress.Step, total: Option[Long]): Unit
  def advanced(step: StartProgress.Step, by: Long): Unit
  def finished(step: StartProgress.Step): Unit

  /** Runs `work` as `step`, with `total` units when that is known in advance. It calls
    * `finished` even if `work` fails.
    */
  @nowarn("msg=Catching Throwable")
  final def during[A](step: StartProgress.Step, total: Option[Long] = None)(work: => A): A =
    started(step, total)
    val result = try work
    catch case cause: Throwable =>
      try finished(step)
      catch case error: Throwable => if error ne cause then cause.addSuppressed(error)
      throw cause
    finished(step)
    result

object StartProgress:
  /** What library use and tests get: it reports nothing. */
  val Silent: StartProgress = new StartProgress:
    def started(step: Step, total: Option[Long]): Unit = ()
    def advanced(step: Step, by: Long): Unit           = ()
    def finished(step: Step): Unit                     = ()

  /** A step of a start, described by what it counts.
    *
    * @param prepares whether what the step produces is kept for the next start (compiled
    *                 kernels, measured choices). If so, only the first of several starts waits
    *                 for it.
    */
  enum Step(val label: String, val prepares: Boolean):
    /** Kernel modules compiled (or taken from the kept modules) and translated by the driver for the card. */
    case Kernels extends Step("kernels", prepares = true)
    /** Bytes of weights on the device. */
    case Weights extends Step("weights", prepares = false)
    /** Choices measured on the device and kept. */
    case Trials extends Step("trials", prepares = true)
    /** Encoder blocks submitted on one short input before the first request. */
    case EncoderWarmup extends Step("encoder warm-up", prepares = false)
