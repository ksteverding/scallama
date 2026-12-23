package scallama

import java.util.concurrent.CancellationException

/** The worker owns a pass. Its clients may leave while it is in a kernel.
  * Check at the next pass boundary, including memory-pressure retries. A check that finds
  * them there says that the pass before it has ended, which is progress of their requests.
  */
private[scallama] object EmbeddingCancellation:
  private final case class Clients(gone: () => Boolean, progressed: () => Unit)
  private val current = ScopedValue.newInstance[Clients]()
  def during[A](gone: () => Boolean, progressed: () => Unit = () => ())(work: => A): A = current.withValue(Clients(gone, progressed))(work)
  def check(): Unit =
    if Thread.currentThread().isInterrupted || (current.isBound && current.get().gone()) then throw CancellationException("embedding request cancelled")
    if current.isBound then current.get().progressed()
