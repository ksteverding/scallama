package scallama

import java.util.concurrent.CancellationException

/** The worker owns a pass. Its clients may leave while the worker is in a kernel.
  * Check for that at the next pass boundary, including retries after memory pressure. A
  * check that finds the clients still there records that the preceding pass has ended,
  * which counts as progress for their requests.
  */
private[scallama] object EmbeddingCancellation:
  private final case class Clients(gone: () => Boolean, progressed: () => Unit)
  private val current = ScopedValue.newInstance[Clients]()
  def during[A](gone: () => Boolean, progressed: () => Unit = () => ())(work: => A): A = current.withValue(Clients(gone, progressed))(work)
  def check(): Unit =
    if Thread.currentThread().isInterrupted || (current.isBound && current.get().gone()) then throw CancellationException("embedding request cancelled")
    if current.isBound then current.get().progressed()
