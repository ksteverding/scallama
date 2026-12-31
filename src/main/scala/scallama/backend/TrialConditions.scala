package scallama.backend

import java.nio.file.{Files, Path}
import scala.util.Try

/** Read outside the timed interval. Waiting on the CPU run queue excludes time
  * spent asleep waiting for the device. Missing counters leave the timings to decide.
  */
private[scallama] final case class TrialConditions(
    other: Boolean = false, sm: Option[Int] = None, memory: Option[Int] = None,
    processors: Int = 2, waiting: Option[Long] = None, at: Long = 0L,
):
  // A clock step can spoil an absolute cost. A comparison run equally often in both
  // orders shares the drift between the alternatives and checks their repeated times.
  def withoutClocks: TrialConditions = copy(sm = None, memory = None)

  def disturbance(end: TrialConditions): Option[String] =
    def moved(a: Option[Int], b: Option[Int]) = a.zip(b).exists(_ != _)
    if other || end.other then Some("another compute process on the card")
    else if moved(sm, end.sm) || moved(memory, end.memory) then Some("the device clock changed")
    else if processors != end.processors then Some("the number of processors changed")
    else if waiting.zip(end.waiting).exists((a, b) => b - a > (end.at - at) / 10) then Some("the timing thread waited for a processor")
    else None

private[scallama] object TrialConditions:
  private val stats = Path.of("/proc/thread-self/schedstat")

  def host: TrialConditions =
    val waiting = Try(Files.readString(stats).split("\\s+")(1).toLong).toOption
    TrialConditions(processors = Runtime.getRuntime.availableProcessors(), waiting = waiting, at = System.nanoTime())

  final class Disturbed(reason: String) extends RuntimeException(reason)

  /** A rejected measurement and any decisions based on it apply to this load only. */
  final case class Result[+A](value: A, reason: Option[String] = None):
    def keep: Boolean = reason.isEmpty
    def map[B](f: A => B): Result[B] = Result(f(value), reason)
    def basedOn(input: Result[?]): Result[A] = copy(reason = reason.orElse(input.reason))

  def once[A](read: () => TrialConditions)(measure: => A): Result[A] =
    val start = read()
    Result(measure, start.disturbance(read()))

  /** Repeat the whole comparison, keeping the same order of launches. */
  def assessed[A](read: () => TrialConditions)(measure: => A)(noisy: A => Boolean): Result[A] =
    def attempt() =
      val result = once(read)(measure)
      if result.keep && noisy(result.value) then result.copy(reason = Some("the repeated timings varied too much"))
      else result
    val first = attempt()
    if first.keep then first else attempt()

  def checked[A](read: () => TrialConditions)(measure: => A)(noisy: A => Boolean): A =
    val result = assessed(read)(measure)(noisy)
    result.reason.foreach(why => throw Disturbed(why))
    result.value
