package scallama

import java.util.concurrent.{BlockingQueue, CompletableFuture}

/** Owns a submission until the synchronous caller receives its result. The worker owns the
  * queued entry from dequeue until it is abandoned or activated.
  */
private[scallama] final class QueueSubmission(inbox: BlockingQueue[Command], default: => WorkQueue):
  def apply[A](command: Command, reply: CompletableFuture[Either[Rejection, A]],
      refusal: => Option[Rejection], hook: String => Unit): Either[Rejection, A] =
    Preparation.finished()
    WorkScope.check()
    hook("before")
    val queue = WorkQueue.current(default)
    queue.offer(inbox, command) match
      case None => command.abandon(Rejection.Busy); Left(Rejection.Busy)
      case Some(entry) =>
        try
          hook("after")
          refusal.foreach { reason =>
            entry match
              case Command.Reserved(lease) => lease.abandon(reason)
              case _ if inbox.remove(entry) => entry.abandon(reason)
              case _ => ()
          }
          OutputHandover.await(reply)
        finally
          if !reply.isDone then
            // A command without a lease belongs to the worker once dequeued. A caller that leaves first withdraws it.
            entry match
              case _: Command.BetweenPasses => inbox.remove(entry): Unit
              case _ => ()
            reply.cancel(false): Unit
          entry match
            case Command.Reserved(lease) => lease.withdraw()
            case _ => ()
