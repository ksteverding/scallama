package scallama.cuda

import scallama.backend.KvCacheType
import java.util.concurrent.atomic.AtomicLong
import scala.collection.mutable

/** Times operations to completion on one driver. A pass reports differences from its
  * starting counts, so it excludes trials at load and earlier passes.
  */
private[cuda] final class OperationProfile:
  val prompts: Boolean = sys.env.get("SCALLAMA_PROFILE").contains("passes")
  private type Samples = Seq[(String, (Long, Long))]
  private val totals = mutable.LinkedHashMap.empty[String, (Long, Long)]
  private val measured = AtomicLong()

  def time[A](name: String)(op: => A): A =
    // A timed operation (expert upload) can itself launch a timed kernel.
    val before = measured.get()
    val start = System.nanoTime()
    val result = op
    val elapsed = System.nanoTime() - start - (measured.get() - before)
    measured.addAndGet(elapsed)
    val (calls, nanos) = totals.getOrElse(name, (0L, 0L))
    totals(name) = (calls + 1, nanos + elapsed)
    result

  private def pass[A](run: => A)(write: (Long, Samples) => Unit): A =
    val before = totals.toMap
    val start = System.nanoTime()
    val result = run
    val wall = System.nanoTime() - start
    val samples = totals.iterator.flatMap { (kernel, now) =>
      val previous = before.getOrElse(kernel, (0L, 0L))
      Option.when(now._1 > previous._1)(kernel -> (now._1 - previous._1, now._2 - previous._2))
    }.toVector
    write(wall, samples)
    result

  def prompt(position: => Int, reserved: => Int, format: KvCacheType)(run: => Unit): Unit =
    val first = position
    pass(run) { (wall, samples) =>
      val rows = position - first
      if rows > 0 then
        val outside = wall - samples.map(_._2._2).sum
        Console.err.println(s"Prompt profile at $first for $rows rows in $wall ns, $outside ns outside operations, $reserved positions, $format KV")
        printProfile(samples)
        Console.err.println("End prompt profile")
    }

  def encoder[A](rows: Int)(run: => A): A =
    pass(run) { (_, samples) =>
      Console.err.println(s"Encoder profile for $rows rows")
      printProfile(samples)
    }

  def report(): Unit = printProfile(totals.toSeq)

  private def printProfile(samples: Samples): Unit =
    val total = samples.map(_._2._2).sum.max(1L)
    samples.sortBy(-_._2._2).foreach { case (kernel, (calls, nanos)) =>
      Console.err.println(f"  $kernel%-14s $calls%8d calls ${nanos / 1e6}%9.1f ms ${100.0 * nanos / total}%5.1f%% ${nanos / 1e3 / calls}%8.1f us/call")
    }
