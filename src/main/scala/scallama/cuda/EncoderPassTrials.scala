package scallama.cuda

import scallama.withValue
import scallama.backend.TrialConditions
import scala.collection.mutable

/** For one worker and passes with one text of one exact length. Change one matrix shape (or attention
  * geometry) at a time. Every sample is an actual request that ends in a readback.
  */
private[cuda] final class EncoderPassTrials(choices: Seq[EncoderPassTrials.Choice], now: () => Long = System.nanoTime,
    read: () => TrialConditions = () => TrialConditions()):
  private final class Attempt(val choice: EncoderPassTrials.Choice, val repeated: Boolean = false):
    lazy val start = read().withoutClocks
    val times = mutable.ArrayBuffer.empty[Long]

  private val pending = mutable.Queue.from(choices.filter(_.ways.size > 1).map(Attempt(_)))

  def run[A](pass: => A): A = pending.headOption match
    case None => pass
    case Some(attempt) =>
      val first = attempt.start
      val choice = attempt.choice
      val times = attempt.times
      val count = choice.ways.size
      // Reverse each sweep to balance a warming JVM and card. The first pair warms every route.
      def index(i: Int) = if i / count % 2 == 0 then i % count else count - 1 - i % count
      val way = choice.ways(index(times.size))
      choice.take(way)
      val start = now()
      val result = try pass catch
        case scala.util.control.NonFatal(e) =>
          choice.take(choice.ways.head)
          pending.dequeue()
          throw e
      times += now() - start
      if times.size == count * 8 then
        val samples = choice.ways.indices.map(k => (count * 2 until times.size).collect { case i if index(i) == k => times(i) }.sorted)
        val disturbed = first.disturbance(read()).nonEmpty || samples.exists(s => s(4) > 1.5 * s(1))
        val winner = if disturbed then 0 else choice.ways.indices.minBy { k =>
          val s = samples(k)
          s(2) + (s(3) - s(2)) / 2
        }
        choice.take(choice.ways(winner))
        pending.dequeue()
        if disturbed && !attempt.repeated then pending.prepend(Attempt(choice, repeated = true)): Unit
        else if disturbed then Console.err.println(s"Skipped timing ${choice.label} after two attempts. The load choice stays and no result was saved.")
        else Console.err.println(s"encoder complete passes: ${choice.label} chose ${choice.ways(winner)}")
      result

private[cuda] object EncoderPassTrials:
  final case class Choice(label: String, ways: IndexedSeq[String], take: String => Unit)

  /** A pass with several texts can have the same number of rows as a pass with one text. Only the
    * pass with one text owns the choices made from its timings.
    */
  final class Routes[S, R]:
    private val plans = mutable.Map.empty[Int, mutable.Map[S, R]]
    private val current = ScopedValue.newInstance[mutable.Map[S, R]]()
    def during[A](n: Int)(pass: => A): A =
      current.withValue(plans.getOrElseUpdate(n, mutable.Map.empty))(pass)
    def choose(shape: S, route: Option[R]): Unit = route match
      case Some(r) => current.get()(shape) = r
      case None => current.get().remove(shape): Unit
    def get(shape: S): Option[R] = if current.isBound then current.get().get(shape) else None
