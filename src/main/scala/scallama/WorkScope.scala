package scallama

import java.io.IOException
import java.util.concurrent.{CancellationException, ExecutionException, FutureTask}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicReference}
import java.util.concurrent.locks.LockSupport

private[scallama] enum CancelReason(val tag: String):
  case OutputBacklog extends CancelReason("output_backlog")
  case WriteFailed extends CancelReason("write_failed")
  case WriteTimeout extends CancelReason("write_timeout")
  case WorkTimeout extends CancelReason("request_timeout")
  case PeerGone extends CancelReason("peer_gone")

/** Cancellation belongs to one exchange. Only the winning transition schedules an interrupt.
  * The interrupt targets the FutureTask, so a late observer cannot interrupt later work.
  * Publishing the reason is enough for an in-flight model pass to retire at its boundary.
  */
private[scallama] final class WorkScope(duration: Long, clock: () => Long):
  private val deadline = clock() + duration
  def remaining: Long = (deadline - clock()).max(0L)
  private val stopped = AtomicReference(Option.empty[(CancelReason, Long)])
  private val handler = AtomicReference(Option.empty[FutureTask[Unit]])
  def reason: Option[CancelReason] =
    if remaining == 0 && stopped.get().isEmpty then stop(CancelReason.WorkTimeout)
    stopped.get().map(_._1)
  def graceRemaining: Long =
    val now = clock()
    val left = stopped.get().fold(deadline - now)(end => (end._2 - now).min(deadline - now))
    (left + WorkScope.GraceNanos).max(0L)
  def cancelled: Boolean = reason.nonEmpty
  def check(): Unit =
    reason.foreach(r => throw WorkScope.Stopped(r))
  def stop(why: CancelReason): Unit =
    if stopped.compareAndSet(None, Some((why, clock()))) then
      handler.get().foreach(task => Thread.startVirtualThread(() => { task.cancel(true); () }))

  private val alarmed = AtomicBoolean()

  /** Arms the alarm that stops this scope at its deadline. The stop interrupts the handler,
    * so a wait inside the scope then needs no timer of its own.
    */
  def expireBy(alarm: ServingTimer.Alarm): () => Unit =
    val cancel = alarm(remaining, () => stop(CancelReason.WorkTimeout))
    alarmed.set(true)
    cancel

  /** Waits for an unpark, an interrupt or the deadline. A timed park of a virtual thread arms
    * and cancels a scheduler timer each time, which a stream writer would pay for every batch;
    * with the scope's own alarm armed, the deadline is that alarm's.
    */
  def park(blocker: AnyRef): Unit =
    if alarmed.get() then LockSupport.park(blocker) else LockSupport.parkNanos(blocker, remaining)

  def run(work: => Unit): Unit =
    val task = FutureTask[Unit](() => { check(); work; check() })
    handler.set(Some(task))
    try
      ScopedValue.where(WorkScope.binding, this).run(() => task.run())
      try task.get() catch
        case e: ExecutionException => check(); throw e.getCause
        case e: CancellationException => check(); throw e
    catch case _: InterruptedException if cancelled => throw WorkScope.Stopped(reason.get)
    finally
      handler.set(None)
      if cancelled then Thread.interrupted(): Unit

private[scallama] object WorkScope:
  val GraceNanos: Long = java.util.concurrent.TimeUnit.MILLISECONDS.toNanos(250)
  final case class Cancelled(why: CancelReason) extends CancellationException(why.tag)
  final case class Stopped(why: CancelReason) extends IOException(why.tag)
  private val binding = ScopedValue.newInstance[WorkScope]()
  def current: Option[WorkScope] = Option.when(binding.isBound)(binding.get())
  def check(): Unit = if binding.isBound then binding.get().check()
