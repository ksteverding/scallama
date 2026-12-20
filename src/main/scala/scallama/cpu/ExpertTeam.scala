package scallama.cpu

import java.util.function.IntConsumer
import scallama.loop

/** A fixed team for an engine worker. Each dispatch publishes one existing job to every
  * worker. The caller waits even on interruption so its arrays are safe to reuse on exit.
  */
@scala.annotation.nowarn("msg=Catching Throwable") // A worker's failure, fatal ones included, goes to the caller of run; a refused thread start releases the workers started.
private[scallama] final class ExpertTeam(val size: Int) extends AutoCloseable:
  require(size > 0)
  private object Idle extends IntConsumer:
    def accept(id: Int): Unit = ()

  private final class Worker(id: Int):
    private var job: IntConsumer = Idle
    private var stopped = false
    private var failure = Option.empty[Throwable]
    val thread = Thread.ofPlatform().daemon(true).name(s"expert-$id").unstarted(() => work())

    private def work(): Unit = synchronized {
      while !stopped do
        if job eq Idle then
          // Only close retires the worker. Dispatch can still publish to this mailbox.
          try wait()
          catch case _: InterruptedException => ()
        else
          try job.accept(id)
          catch case problem: Throwable => failure = Some(problem)
          finally
            job = Idle
            notifyAll()
    }

    def start(next: IntConsumer): Unit = synchronized {
      require(!stopped, "expert team is closed")
      job = next
      notifyAll()
    }

    def await(): Unit = synchronized {
      var interrupted = false
      while job ne Idle do
        try wait()
        catch case _: InterruptedException => interrupted = true
      if interrupted then Thread.currentThread().interrupt()
    }

    def check(): Unit = synchronized {
      val problem = failure
      failure = None
      problem.foreach(throw _)
    }

    def stop(): Unit = synchronized {
      stopped = true
      notifyAll()
    }

  private val workers = Array.tabulate(size)(Worker(_))

  // Construct every mailbox before starting any thread. If the OS refuses the next
  // platform thread, release the workers it has already started.
  try loop(size)(i => workers(i).thread.start())
  catch
    case failure: Throwable =>
      close()
      throw failure

  // A confined foreign segment belongs to its caller. Shared and heap segments
  // are accessible to every worker if they are accessible to the first.
  def canAccess(data: java.lang.foreign.MemorySegment): Boolean = data.isAccessibleBy(workers(0).thread)

  def run(job: IntConsumer): Unit = synchronized {
    loop(size)(i => workers(i).start(job))
    loop(size)(i => workers(i).await())
    // Clear failures from all workers before allowing another dispatch.
    var first = Option.empty[Throwable]
    loop(size) { i =>
      try workers(i).check()
      catch case e: Throwable =>
        first match
          // Two workers can fail with the same instance; a throwable cannot suppress itself.
          case Some(problem) if problem ne e => problem.addSuppressed(e)
          case Some(_)                       => ()
          case None                          => first = Some(e)
    }
    first.foreach(throw _)
  }

  def close(): Unit = synchronized {
    loop(size)(i => workers(i).stop())
    @scala.annotation.tailrec def join(thread: Thread, interrupted: Boolean = false): Unit =
      val done = try { thread.join(); true } catch case _: InterruptedException => false
      if !done then join(thread, interrupted = true)
      else if interrupted then Thread.currentThread().interrupt()
    workers.foreach(w => join(w.thread))
  }
