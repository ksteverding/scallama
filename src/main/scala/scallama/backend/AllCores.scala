package scallama.backend

import java.util.concurrent.atomic.AtomicReference
import java.util.stream.IntStream

private[scallama] object AllCores:
  /** Runs `body` for every index below `n`, on all cores. A failure, fatal ones included, is
    * thrown on the calling thread once every index has run: a parallel stream alone lets the
    * caller go while the others still write.
    */
  @scala.annotation.nowarn("msg=Catching Throwable")
  def each(n: Int)(body: Int => Unit): Unit =
    val failure = new AtomicReference[None.type | Throwable](None)
    IntStream.range(0, n).parallel().forEach { i =>
      try body(i)
      catch case e: Throwable => failure.compareAndSet(None, e): Unit
    }
    failure.get() match
      case error: Throwable => throw error
      case None             => ()
