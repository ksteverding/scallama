package scallama

import java.util.concurrent.{BlockingQueue, Semaphore, TimeUnit}
import java.util.concurrent.atomic.{AtomicLong, AtomicReference}
import scala.annotation.nowarn

/** The same reservation travels through the inbox and the scheduler's FIFO. The
  * timer can remove the entry from the inbox even while the model thread is inside a
  * blocking pass. Only the worker changes the scheduler's FIFO. An expired entry there
  * holds no request.
  */
private[scallama] final class WorkQueue(limits: ServingLimits, clock: () => Long = System.nanoTime,
    alarm: ServingTimer.Alarm = ServingTimer.schedule):
  private val permits = Semaphore(limits.queuedCommands)
  private val allowance = TimeUnit.SECONDS.toNanos(limits.queueSeconds)
  private val watch = ScopedValue.newInstance[AtomicLong]()

  /** The commands of one watched video wait one after the other and share one allowance.
    * The time that each one waited is taken from the allowance. The time the model works
    * on them does not count as waiting.
    */
  def duringWatch[A](work: => A): A = watch.withValue(AtomicLong(allowance))(work)

  // The lease is withdrawn whatever failed, before the error is passed on.
  @nowarn("msg=Catching Throwable")
  def offer(inbox: BlockingQueue[Command], command: Command): Option[Command] = command match
    case Command.Shutdown | Command.Fault | _: Command.BetweenPasses => Option.when(inbox.offer(command))(command)
    case _ =>
      WorkScope.check()
      val now = clock()
      val shared = Option.when(watch.isBound)(watch.get())
      val wait = shared.fold(allowance)(_.get())
      val remaining = WorkScope.current.fold(Long.MaxValue)(_.remaining)
      val reason = if remaining <= wait then Rejection.RequestTimeout else Rejection.QueueTimeout
      val lease = QueueLease(command, inbox, permits, now + remaining.min(wait), clock, reason, () => shared.foreach(_.addAndGet(now - clock())))
      if !permits.tryAcquire() then None
      else try
        lease.holdOutput()
        if lease.beforeAcquisition.isEmpty then Some(lease.entry)
        else
          val offered = inbox.synchronized { lease.pending.nonEmpty && inbox.offer(lease.entry) }
          if offered then
            lease.arm(alarm)
            Some(lease.entry)
          else
            lease.withdraw()
            None
      catch case error: Throwable =>
        lease.withdraw()
        throw error

/** HTTP subrequests share the listener's queue budget, including retries and work for a
  * secondary encoder. A standalone engine supplies its own budget.
  */
private[scallama] object WorkQueue:
  val listener = ScopedValue.newInstance[WorkQueue]()
  def current(default: => WorkQueue): WorkQueue = if listener.isBound then listener.get() else default

private[scallama] final class QueueLease(command: Command, inbox: BlockingQueue[Command], permits: Semaphore,
    deadline: Long, clock: () => Long, expiry: Rejection = Rejection.QueueTimeout, left: () => Unit = () => ()):
  private val request = AtomicReference(Option(command))
  private val alarm = AtomicReference(Option.empty[() => Unit])
  val entry: Command = Command.Reserved(this)

  def holdOutput(): Unit = pending.foreach(_.holdOutput())

  def pending: Option[Command] = request.get()

  def beforeAcquisition: Option[Command] =
    if clock() - deadline >= 0 then abandon(expiry)
    else if pending.exists(_.cancelled) then abandon(Rejection.Closed)
    pending

  def arm(schedule: ServingTimer.Alarm): Unit =
    val cancel = schedule(deadline - clock(), () => abandon(expiry))
    alarm.set(Some(cancel))
    // Admission or shutdown can win before the timer has been installed.
    if pending.isEmpty then disarm()

  private def disarm(): Unit = alarm.getAndSet(None).foreach(_())

  private def take(removeFromInbox: Boolean): Option[Command] =
    val taken = request.getAndSet(None)
    if taken.nonEmpty then
      if removeFromInbox then inbox.synchronized { inbox.remove(entry): Unit }
      disarm()
      left()
      permits.release()
    taken

  private def releaseOutput(work: Command): Unit =
    work.generating.foreach(_.releaseOutput())
    work.releaseEmbedding()

  def withdraw(): Unit = take(removeFromInbox = true).foreach(releaseOutput)
  def abandon(reason: Rejection): Unit = take(removeFromInbox = true).foreach(discard(_, reason))

  private def discard(work: Command, reason: Rejection): Unit =
    releaseOutput(work)
    work.abandon(reason)

  def activate(): Boolean = take(removeFromInbox = false).exists { work =>
    val expired = clock() - deadline >= 0
    if expired then { discard(work, expiry); false }
    else if work.cancelled then { discard(work, Rejection.Closed); false }
    else { work.progressed(); true }
  }
