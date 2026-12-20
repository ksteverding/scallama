package scallama.cuda

import scallama.withValue
import scala.collection.mutable
import scallama.EncoderTiming

/** Count launches at submission, without synchronizing or reading a clock per kernel. */
private[cuda] object EncoderCounters:
  private val current = ScopedValue.newInstance[mutable.Map[String, Int]]()

  inline def submitted(inline name: String): Unit =
    if current.isBound then
      val counts = current.get()
      counts.update(name, counts.getOrElse(name, 0) + 1)

  inline def pass[A](rows: Int)(inline work: A): A =
    if EncoderTiming.enabled then record(rows)(work) else work

  def counting[A](counts: mutable.Map[String, Int])(work: => A): A =
    current.withValue(counts)(work)

  private def record[A](rows: Int)(work: => A): A =
    val counts = mutable.LinkedHashMap.empty[String, Int]
    try counting(counts)(work)
    finally Console.err.println(s"encoder pass rows=$rows calls=${counts.iterator.map((name, n) => s"$name=$n").mkString(" ")}")
