package scallama

import scallama.backend.Preparing
import scallama.backend.Preparing.Step
import java.lang.foreign.{FunctionDescriptor, Linker}
import java.lang.foreign.ValueLayout.JAVA_INT
import java.util.Locale
import java.util.concurrent.{Executors, TimeUnit}
import java.util.concurrent.atomic.AtomicReference

/** What a start that takes long says while it goes on, on the error stream, so that standard
  * output keeps only what a command answers. A step is shown once it has taken
  * `StartReport.Threshold`. The encoder warm-up always reports its elapsed milliseconds
  * and layer count. The line that a first start is the one that
  * prepares the device comes before the first step shown that makes what is kept.
  *
  * A terminal sees each step on one line, redrawn in place with a bar where the total is
  * known; anything else gets plain lines, one when a step has gone on for the threshold and
  * one when it ends. No colours are used, and a dumb terminal gets plain lines.
  *
  * A ticker redraws while a step is silent (the driver says nothing while it translates a
  * module), until the report is closed. Events from the engine's threads and the ticker go
  * through one lock, in order.
  */
final class StartReport private[scallama] (initial: StartReport.Board, write: String => Unit, clock: () => Long, tickMillis: Long)
    extends Preparing, AutoCloseable:
  import StartReport.*

  // What is shown and going on, replaced under the lock at every event.
  private val board  = AtomicReference(initial)
  private val ticker = Executors.newSingleThreadScheduledExecutor(Thread.ofPlatform().daemon().name("scallama-start").factory())
  ticker.scheduleAtFixedRate(() => on(Event.Tick), tickMillis, tickMillis, TimeUnit.MILLISECONDS): Unit

  def started(step: Step, total: Option[Long]): Unit = on(Event.Started(step, total))
  def advanced(step: Step, by: Long): Unit           = on(Event.Advanced(step, by))
  def finished(step: Step): Unit                     = on(Event.Finished(step))

  /** Stops the ticker, ends a line still drawn, and passes over whatever comes after. */
  def close(): Unit =
    ticker.shutdownNow(): Unit
    ticker.awaitTermination(1, TimeUnit.SECONDS): Unit
    on(Event.Closed)

  private def on(event: Event): Unit = synchronized {
    val (next, text) = board.get.on(event, clock())
    board.set(next)
    if text.nonEmpty then write(text)
  }

object StartReport:
  /** The owner's words for a start that makes what later starts take from the disk. */
  val Header = "Preparing scallama for this GPU so future sessions start faster"

  /** How long a step goes on before it is shown, in nanoseconds. */
  val Threshold: Long = 2_000_000_000L

  /** For a terminal, the bar is redrawn this often; elsewhere it is how soon a step that
    * passed the threshold gets its line.
    */
  private val TickMillis = 250L

  private val BarWidth = 10

  /** A report on the error stream, drawn in place if that is a terminal. */
  def onErrorStream(): StartReport =
    StartReport(Board(terminal = errorIsTerminal), text => { Console.err.print(text); Console.err.flush() }, () => System.nanoTime(), TickMillis)

  /** Whether the error stream is a terminal that takes a carriage return: `isatty(2)`, as
    * `Console.isTerminal` says it of the input and output (where the C library cannot be
    * reached), unless the terminal is a dumb one.
    */
  private[scallama] def errorIsTerminal: Boolean =
    !sys.env.get("TERM").contains("dumb") && isatty(2).getOrElse(Option(System.console()).exists(_.isTerminal))

  /** What the C library's `isatty` says of a file descriptor; nothing where the library or
    * the JVM's native linker is not to be had (a `LinkageError`, which `Try` lets through).
    */
  private def isatty(descriptor: Int): Option[Boolean] =
    try
      val linker = Linker.nativeLinker()
      val handle = linker.downcallHandle(linker.defaultLookup().find("isatty").orElseThrow(), FunctionDescriptor.of(JAVA_INT, JAVA_INT))
      Some((handle.invokeExact(descriptor): Int) == 1)
    catch case _: Exception | _: LinkageError => None

  enum Event:
    case Started(step: Step, total: Option[Long])
    case Advanced(step: Step, by: Long)
    case Finished(step: Step)
    case Tick
    case Closed

  /** The step going on: since when (nanoseconds of the clock), of how many units where that
    * is known, how many are done, and whether it is shown.
    */
  final case class Going(step: Step, total: Option[Long], done: Long, since: Long, shown: Boolean):
    def seconds(now: Long): Long = (now - since) / 1_000_000_000L

    /** What is done, in the step's units. */
    def count: String = step match
      case Step.Weights => bytes(done)
      case Step.Trials  => total.fold(s"$done measured")(all => s"$done of $all")
      case Step.Kernels => total.fold(s"$done modules")(all => s"$done of $all")
      case Step.EncoderWarmup => total.fold(s"$done layers")(all => s"$done of $all layers")

    private def label: String = "  %-9s ".formatLocal(Locale.ROOT, step.label)

    /** The line a terminal shows, with a bar where the total is known. */
    def drawn(now: Long): String =
      val bar = total.filter(_ > 0).fold("") { all =>
        val filled = Math.clamp(done * BarWidth / all, 0L, BarWidth.toLong).toInt
        "[" + "#" * filled + "-" * (BarWidth - filled) + "]  "
      }
      s"$label$bar$count   ${seconds(now)} s"

    /** The plain line when the step has gone on for the threshold, and the one when it ends. */
    def goingOn(now: Long): String = s"$label$count so far, ${seconds(now)} s"
    def ended(now: Long): String   = s"$label$count in ${seconds(now)} s"

  /** What is shown and what is going on; `on` is the next board and the text to write.
    *
    * @param headed whether the header was written
    * @param line   the line a terminal shows in place, empty where none is
    */
  final case class Board(terminal: Boolean, threshold: Long = Threshold, going: Option[Going] = None, headed: Boolean = false, line: String = "", closed: Boolean = false):
    def on(event: Event, now: Long): (Board, String) =
      if closed then (this, "")
      else
        event match
          case Event.Started(step, total) =>
            val (ended, text) = end(now)
            (ended.copy(going = Some(Going(step, total, 0L, now, shown = false))), text)
          case Event.Advanced(step, by) => going.filter(_.step == step).fold((this, ""))(g => show(g.copy(done = g.done + by), now))
          case Event.Finished(step)     => if going.exists(_.step == step) then end(now) else (this, "")
          case Event.Tick               => going.fold((this, ""))(show(_, now))
          case Event.Closed =>
            val (ended, text) = end(now)
            (ended.copy(closed = true), text)

    /** The header, if a step shown for the first time makes what is kept and it was not written yet. */
    private def header(g: Going): (Boolean, String) =
      if g.step.prepares && !headed then (true, Header + "\n") else (headed, "")

    /** `g` as it stands now: shown once it passes the threshold, redrawn on a terminal. */
    private def show(g: Going, now: Long): (Board, String) =
      if g.shown then
        if !terminal then (copy(going = Some(g)), "")
        else
          val drawn = g.drawn(now)
          if drawn == line then (copy(going = Some(g)), "") else (copy(going = Some(g), line = drawn), "\r" + padded(drawn))
      else if now - g.since >= threshold then
        val (wrote, head) = header(g)
        val on            = g.copy(shown = true)
        if terminal then (copy(going = Some(on), headed = wrote, line = on.drawn(now)), head + on.drawn(now))
        else (copy(going = Some(on), headed = wrote), head + on.goingOn(now) + "\n")
      else (copy(going = Some(g)), "")

    /** The step going on, ended: its last line if it was shown or took the threshold after all. */
    private def end(now: Long): (Board, String) = going match
      case Some(g) if g.step == Step.EncoderWarmup =>
        val summary = s"  encoder warm-up  ${g.count} submitted on one short input in ${(now - g.since) / 1_000_000} ms wall time (${scallama.model.TextEncoder.WarmupMillis} ms layer submission budget)"
        (copy(going = None, line = ""), (if terminal && g.shown then "\r" + padded(summary) else summary) + "\n")
      case Some(g) if g.shown =>
        val text =
          if !terminal then g.ended(now) + "\n"
          else if g.drawn(now) == line then "\n"
          else "\r" + padded(g.drawn(now)) + "\n"
        (copy(going = None, line = ""), text)
      case Some(g) if now - g.since >= threshold =>
        val (wrote, head) = header(g)
        (copy(going = None, headed = wrote), head + (if terminal then g.drawn(now) else g.ended(now)) + "\n")
      case _ => (copy(going = None), "")

    /** `drawn`, with spaces over what is left of a longer line before it. */
    private def padded(drawn: String): String = drawn + " " * Math.max(0, line.length - drawn.length)

  /** A number of bytes as a person reads it. */
  def bytes(n: Long): String =
    if n >= 1_000_000_000L then "%.1f GB".formatLocal(Locale.ROOT, n / 1e9)
    else if n >= 1_000_000L then "%.0f MB".formatLocal(Locale.ROOT, n / 1e6)
    else "%.0f kB".formatLocal(Locale.ROOT, n / 1e3)
