package scallama

import java.io.IOException
import java.util.concurrent.{CancellationException, ExecutionException, FutureTask}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicLong, AtomicReference}
import java.util.concurrent.locks.LockSupport

private[scallama] enum CancelReason(val tag: String):
  case OutputBacklog extends CancelReason("output_backlog")
  case WriteFailed extends CancelReason("write_failed")
  case WriteTimeout extends CancelReason("write_timeout")
  case WorkTimeout extends CancelReason("request_timeout")
  case PeerGone extends CancelReason("peer_gone")

/** Cancellation applies to one exchange. Only the call that changes the scope from running to
  * stopped schedules an interrupt. The interrupt targets the `FutureTask`, so a late observer
  * cannot interrupt later work. Publishing the reason is enough for a model pass that is in
  * flight to end at its boundary.
  *
  * @param duration how long the exchange may go without progress. A request that is being
  *                 worked on has no limit on its age; one that is stuck ends.
  */
private[scallama] final class WorkScope(duration: Long, clock: () => Long):
  // The worker writes it after a pass, the handler and the alarm read it.
  private val progress = AtomicLong(clock())
  private def deadline = progress.get() + duration
  /** Called when the request is admitted to the model, or when a pass for it ends. The deadline
    * starts again from now, unless it has already passed.
    */
  def progressed(): Unit =
    val now = clock()
    if reasonAt(now).isEmpty then progress.set(now)
  // A pass can renew the deadline while this thread reads the clock.
  private def remainingAt(now: Long): Long = (deadline - now).max(0L).min(duration)
  def remaining: Long = remainingAt(clock())
  private val stopped = AtomicReference(Option.empty[(CancelReason, Long)])
  private val handler = AtomicReference(Option.empty[FutureTask[Unit]])
  def reason: Option[CancelReason] = reasonAt(clock())
  private def reasonAt(now: Long): Option[CancelReason] =
    if remainingAt(now) == 0 && stopped.get().isEmpty then stop(CancelReason.WorkTimeout)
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

  /** Arms the alarm that stops this scope at its deadline. The stop interrupts the handler, so
    * a wait inside the scope then needs no timer of its own. Progress does not arm a timer:
    * when an alarm fires and finds that progress was made since it was armed, it arms a new
    * alarm for the time that is left.
    */
  def expireBy(alarm: ServingTimer.Alarm): () => Unit =
    val armed = AtomicReference(Option(() => ()))
    def arm(): Unit =
      val seen = progress.get()
      val cancel = alarm(remaining, () => if progress.get() == seen then stop(CancelReason.WorkTimeout) else arm())
      armed.synchronized {
        armed.get() match
          case None => cancel()
          case Some(before) =>
            before()
            armed.set(Some(cancel))
      }
    arm()
    alarmed.set(true)
    () => armed.synchronized { armed.getAndSet(None).foreach(_()) }

  /** Waits until the thread is unparked, interrupted, or the deadline is reached. A timed park
    * of a virtual thread arms and cancels a scheduler timer each time, and a stream writer
    * would pay for that on every batch. When the scope's own alarm is armed, that alarm
    * enforces the deadline.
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
