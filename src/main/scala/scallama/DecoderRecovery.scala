package scallama

import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.{AtomicReference, LongAdder}
import java.util.concurrent.locks.ReentrantLock
import scallama.backend.Backend
import scallama.cuda.CudaError

/** A decoder shares its card's primary context with other engines. After a terminal
  * fault, it rejects new device work. Embeddings can replay their complete token
  * sequences on a fresh processor engine without transferring KV state.
  */
private[scallama] final class DecoderRecovery(device: Backend, openProcessor: () => Engine):
  private val failed = AtomicReference(Option.empty[CudaError])
  private val replacement = AtomicReference(Option.empty[Either[Rejection, Engine]])
  private val opening = ReentrantLock()
  private val completed = LongAdder()
  private def fault = failed.get().orElse(CudaError.faultOf(device))
  private def deviceReason = fault.map(e => s"CUDA device unavailable: ${e.getMessage}. Restart the process to use CUDA again.")
  def reason = replacement.get().flatMap(_.left.toOption.collect { case r: Rejection.DeviceFailed => r.message }).orElse(deviceReason)
  def refusal = reason.map(Rejection.DeviceFailed(_))
  /** Records the device error before the scheduler abandons pending embedding replies.
    * A backend can throw a terminal driver error before it has an ordinal to report.
    */
  def observe(error: Throwable): Unit = error match
    case CudaError.Terminal(e) => failed.compareAndSet(None, Some(e)): Unit
    case _ => ()
  def cpuTexts: Long = completed.sum()
  def name: String = replacement.get().flatMap(_.toOption).fold(if fault.isDefined then "unavailable" else device.name)(_.backendName)

  // Only the first caller opens the replacement. Close takes the same lock and sets the
  // replacement to Closed, including when it races a caller replaying an interrupted pass.
  private def processor(): Either[Rejection, Engine] =
    WorkScope.current match
      case None => opening.lockInterruptibly()
      case Some(scope) =>
        if !opening.tryLock(scope.remaining, TimeUnit.NANOSECONDS) then
          scope.stop(CancelReason.WorkTimeout)
          throw WorkScope.Stopped(scope.reason.getOrElse(CancelReason.WorkTimeout))
    try
      WorkScope.check()
      replacement.get().getOrElse {
        val opened = EncoderWorker.attempt(openProcessor()).left.map(e => Rejection.DeviceFailed(s"${reason.get} Processor fallback failed: ${e.getMessage}"))
        replacement.set(Some(opened))
        Console.err.println(opened.fold(_.message, _ => s"${reason.get} Using the processor for embeddings."))
        opened
      }
    finally opening.unlock()

  def embeddings(ids: Seq[Array[Int]], gone: () => Boolean)(body: => Either[Rejection, Seq[Embedding]]): Either[Rejection, Seq[Embedding]] =
    def replay(error: CudaError) =
      failed.compareAndSet(None, Some(error))
      EmbeddingCancellation.during(gone)(EmbeddingCancellation.check())
      processor().flatMap(cpu => EmbeddingRequests.ids(cpu, ids, gone)).map { results =>
        completed.add(results.size.toLong)
        results
      }
    fault match
      case Some(e) => replay(e)
      case None =>
        try body match
          case left @ Left(_) => fault.map(replay).getOrElse(left)
          case right => right
        catch case CudaError.Terminal(e) => replay(e)

  def close(): Unit =
    opening.lock()
    try replacement.getAndSet(Some(Left(Rejection.Closed))).foreach(_.foreach(_.close()))
    finally opening.unlock()
