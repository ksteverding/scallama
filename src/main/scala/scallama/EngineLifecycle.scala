package scallama

import java.util.concurrent.{BlockingQueue, CompletableFuture}
import java.util.concurrent.atomic.AtomicReference
import scala.annotation.{nowarn, tailrec}
import scala.collection.mutable

/** The engine's readiness, published by the worker or an owner and read by the server.
  * A failure is final: once `Failed`, neither a later start nor a close changes it back.
  */
private[scallama] final class EngineLifecycle(inbox: BlockingQueue[Command], run: () => Unit):
  private final case class Status(state: EngineState, reason: Rejection = Rejection.Closed)
  private val starting = Status(EngineState.Starting)
  private val closed = Status(EngineState.Closed)
  private val current = new AtomicReference(starting)
  val thread: Thread = EngineLifecycle.Worker(run)

  /** A callback can call another engine synchronously. Record the wait before submitting or
    * joining, unless the other worker already waits on this one, directly or indirectly. What
    * to do about a cycle is decided while the workers are still in their waits.
    */
  def awaiting[A](cycle: => A, reply: Option[CompletableFuture[?]] = None)(work: => A): A = Thread.currentThread() match
    case caller: EngineLifecycle.Worker =>
      val waits = EngineLifecycle.waits
      @tailrec def reaches(worker: Thread): Boolean =
        if worker eq caller then true
        else waits.get(worker) match
          // A worker may have its answer but not yet have resumed to remove the wait.
          case Some(wait) if !wait.reply.exists(_.isDone) => reaches(wait.worker)
          case _ => false
      val immediate = waits.synchronized {
        if reaches(thread) then Some(cycle)
        else { waits(caller) = EngineLifecycle.Wait(thread, reply); None }
      }
      immediate.getOrElse {
        try work
        finally waits.synchronized { waits.remove(caller): Unit }
      }
    case _ => work

  def requesting[A](reply: Option[CompletableFuture[?]])(work: => A): A =
    awaiting[A](throw IllegalStateException("a callback cannot make a request that would leave the engine waiting for itself"), reply)(work)

  // A failed start, fatal errors included, stops the worker thread before the error is passed on.
  @nowarn("msg=Catching Throwable")
  def start[A, B](started: CompletableFuture[A])(describe: A => B): B =
    thread.setUncaughtExceptionHandler((worker, error) =>
      if !started.completeExceptionally(error) then worker.getThreadGroup.uncaughtException(worker, error))
    thread.setDaemon(true)
    // A preparation callback on the new worker can call the engine that is loading it.
    // On failure the loader must wait for shutdown to finish, even if the worker has replied.
    requesting(None) {
      thread.start()
      try describe(Futures.awaitRaw(started))
      catch case error: Throwable =>
        shutdown()
        join()
        throw error
    }

  private lazy val wake: Unit = if thread.isAlive then inbox.offer(Command.Shutdown): Unit
  def shutdown(): Unit =
    close(): Unit
    wake

  def join(): Unit =
    @tailrec def waitForExit(interrupted: Boolean): Unit =
      val finished = try { thread.join(); true } catch case _: InterruptedException => false
      if !finished then waitForExit(true)
      else if interrupted then Thread.currentThread().interrupt()
    waitForExit(false)

  def state: EngineState = current.get().state

  def refusal(whenClosed: => Rejection): Option[Rejection] =
    val status = current.get()
    Option.unless(status.state.ready)(if status.reason == Rejection.Closed then whenClosed else status.reason)

  /** The scheduler is built and the engine takes work. */
  def ready(): Unit = current.compareAndSet(starting, Status(EngineState.Ready)): Unit

  /** Teardown can report the same failure again. Keep the first reason callers saw. */
  def failed(reason: Rejection = Rejection.Closed): Unit =
    current.updateAndGet(status => if status.state == EngineState.Failed then status else Status(EngineState.Failed, reason)): Unit

  /** Stop taking work and tell the worker how to settle its remaining commands. */
  def close(): Rejection =
    current.updateAndGet(status => if status.state == EngineState.Failed then status else closed).reason

private object EngineLifecycle:
  private final class Worker(body: () => Unit) extends Thread(() => body(), "scallama-engine")
  // Only workers waiting for another worker have an entry. No wait holds the lock.
  private final case class Wait(worker: Thread, reply: Option[CompletableFuture[?]])
  private val waits = mutable.Map.empty[Thread, Wait]
