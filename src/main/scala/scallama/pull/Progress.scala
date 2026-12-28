package scallama.pull

import scallama.StartReport
import java.util.Locale
import java.util.concurrent.atomic.AtomicReference

/** Reports how far a download has got. */
trait Progress:
  /** The files to fetch have `total` bytes together. */
  def begin(total: Long): Unit

  /** This many bytes were already here from an earlier try. */
  def kept(bytes: Long): Unit

  /** This many bytes have arrived. */
  def advance(bytes: Long): Unit

  /** This many bytes of what was kept have to be fetched again. */
  def lost(bytes: Long): Unit

  /** The download has ended, whether it completed or not. */
  def end(): Unit

object Progress:
  val Silent: Progress = new Progress:
    def begin(total: Long): Unit   = ()
    def kept(bytes: Long): Unit    = ()
    def advance(bytes: Long): Unit = ()
    def lost(bytes: Long): Unit    = ()
    def end(): Unit                = ()

/** Shows progress as a line with bytes, percent and megabytes a second. A terminal sees one
  * line that is rewritten in place. Anything else gets a line at intervals. Both get a last
  * line.
  *
  * The download's thread and the thread that ends the line on an interrupt go through one
  * lock.
  */
final class ProgressLine(write: String => Unit, terminal: Boolean, clock: () => Long = () => System.nanoTime()) extends Progress:
  // How far the download is and the line drawn for it, replaced under the lock at every step.
  private val meter = AtomicReference(Meter(terminal))

  def begin(total: Long): Unit   = step(_.begun(total, _))
  def kept(bytes: Long): Unit    = step(_.moved(bytes, 0L, _))
  def advance(bytes: Long): Unit = step(_.moved(0L, bytes, _))
  def lost(bytes: Long): Unit    = step(_.moved(-bytes, 0L, _))
  def end(): Unit                = step(_.ended(_))

  private def step(next: (Meter, Long) => (Meter, String)): Unit = synchronized {
    val (meter, text) = next(this.meter.get, clock())
    this.meter.set(meter)
    if text.nonEmpty then write(text)
  }

/** How far a download is, and the text that each step adds to what was written.
  *
  * @param done    the bytes that are here, whether kept from before or arrived
  * @param arrived the bytes that arrived in this run, which the speed is based on
  * @param since   when the download began, in nanoseconds
  * @param shown   when a line was last written, in nanoseconds
  * @param line    the line that a terminal shows in place
  */
private final case class Meter(terminal: Boolean, total: Long = 0L, done: Long = 0L, arrived: Long = 0L, since: Long = 0L, shown: Long = 0L, line: String = "", going: Boolean = false):
  /** The time between lines: a terminal's line is rewritten often, and a file's lines are few. */
  private def every: Long = if terminal then 100_000_000L else 10_000_000_000L

  def begun(total: Long, now: Long): (Meter, String) = (copy(total = total, since = now, shown = now, going = total > 0), "")

  def moved(kept: Long, fetched: Long, now: Long): (Meter, String) =
    val next = copy(done = done + kept + fetched, arrived = arrived + fetched)
    if !going || now - shown < every then (next, "")
    else if terminal then (next.copy(shown = now, line = next.text(now)), "\r" + next.padded(next.text(now)))
    else (next.copy(shown = now), next.text(now) + "\n")

  /** The last line, which reports the final state when the download ends. */
  def ended(now: Long): (Meter, String) =
    if !going then (this, "")
    else (copy(going = false, line = ""), if terminal then "\r" + padded(text(now)) + "\n" else text(now) + "\n")

  def text(now: Long): String =
    val seconds = (now - since) / 1e9
    val speed   = if seconds > 0 then arrived / 1e6 / seconds else 0.0
    "  %s of %s (%d%%), %.1f MB/s".formatLocal(Locale.ROOT, StartReport.bytes(done), StartReport.bytes(total), if total > 0 then done * 100 / total else 100L, speed)

  /** `drawn`, padded with spaces to cover what remains of a longer line written before it. */
  private def padded(drawn: String): String = drawn + " " * Math.max(0, line.length - drawn.length)
