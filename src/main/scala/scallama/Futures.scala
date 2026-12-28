package scallama

import java.util.concurrent.{CompletableFuture, ExecutionException, TimeUnit, TimeoutException}
import scala.annotation.tailrec

/** The value of a future, with a failure rethrown as it was raised. A VM error is a worker
  * failure, not a request error: `await` rethrows it wrapped, so that `NonFatal` handlers
  * answer the caller instead of losing the connection. Loading keeps the raw error so that
  * the command line can name the heap (`awaitRaw`).
  */
private object Futures:
  def await[A](future: CompletableFuture[A]): A =
    try WorkScope.current match
      case None => future.get()
      case Some(scope) => within(scope, future)
    catch case e: ExecutionException => e.getCause match
      case fatal: VirtualMachineError => throw new IllegalStateException(s"the engine worker failed: ${fatal.getMessage}", fatal)
      case cause => throw cause

  /** Progress moves the deadline while the caller waits, so a wait that ran out looks again. */
  @tailrec private def within[A](scope: WorkScope, future: CompletableFuture[A]): A =
    val answer = try Some(future.get(scope.remaining, TimeUnit.NANOSECONDS)) catch case _: TimeoutException => None
    answer match
      case Some(value) => value
      case None =>
        scope.check()
        within(scope, future)

  def awaitRaw[A](future: CompletableFuture[A]): A =
    try future.get()
    catch case e: ExecutionException => throw e.getCause
