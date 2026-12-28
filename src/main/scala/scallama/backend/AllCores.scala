package scallama.backend

import java.util.concurrent.atomic.AtomicReference
import java.util.stream.IntStream
import scala.annotation.nowarn

private[scallama] object AllCores:
  /** Runs `body` for every index below `n`, on all CPU cores. If an index fails, even with a
    * fatal error, the failure is thrown on the calling thread only after every index has run.
    * A plain parallel stream lets the caller continue while the other threads still write.
    */
  @nowarn("msg=Catching Throwable")
  def each(n: Int)(body: Int => Unit): Unit =
    val failure = new AtomicReference[None.type | Throwable](None)
    IntStream.range(0, n).parallel().forEach { i =>
      try body(i)
      catch case e: Throwable => failure.compareAndSet(None, e): Unit
    }
    failure.get() match
      case error: Throwable => throw error
      case None             => ()
