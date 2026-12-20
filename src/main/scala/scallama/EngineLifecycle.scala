package scallama

import java.util.concurrent.{BlockingQueue, CompletableFuture}
import java.util.concurrent.atomic.AtomicReference
import scala.annotation.tailrec

/** The engine's readiness, published by the worker or an owner and read by the server.
  * A failure is final: neither a later start nor a close turns `Failed` back.
  */
private[scallama] final class EngineLifecycle(inbox: BlockingQueue[Command], run: () => Unit):
  private final case class Status(state: EngineState, reason: Rejection = Rejection.Closed)
  private val starting = Status(EngineState.Starting)
  private val closed = Status(EngineState.Closed)
  private val current = new AtomicReference(starting)
  val thread = new Thread(() => run(), "scallama-engine")

  @scala.annotation.nowarn("msg=Catching Throwable") // A failed start, fatal errors included, stops the worker thread before the error goes on.
  def start[A, B](started: CompletableFuture[A])(describe: A => B): B =
    thread.setUncaughtExceptionHandler((worker, error) =>
      if !started.completeExceptionally(error) then worker.getThreadGroup.uncaughtException(worker, error))
    thread.setDaemon(true)
    thread.start()
    try describe(Futures.awaitRaw(started))
    catch case error: Throwable =>
      shutdown()
      join()
      throw error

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
