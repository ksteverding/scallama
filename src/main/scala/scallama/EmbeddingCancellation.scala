package scallama

import java.util.concurrent.CancellationException

/** The worker owns a pass. Its clients may leave while it is in a kernel.
  * Check at the next pass boundary, including memory-pressure retries.
  */
private[scallama] object EmbeddingCancellation:
  private val current = ScopedValue.newInstance[() => Boolean]()
  def during[A](gone: () => Boolean)(work: => A): A = current.withValue(gone)(work)
  def check(): Unit = if Thread.currentThread().isInterrupted || (current.isBound && current.get()()) then throw CancellationException("embedding request cancelled")
