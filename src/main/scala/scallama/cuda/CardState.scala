package scallama.cuda

import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.{AtomicBoolean, AtomicLong, AtomicReference}
import scala.annotation.tailrec
import scala.util.Try

/** Why the card's clock is at its current speed while the card works, as the driver
  * reports it: not lowered, lowered by its power limit, or lowered for heat. The fastest
  * choice for a few requests can differ among the three (`Adaptive`), so the engine keeps
  * a choice for each state.
  */
private enum CardState:
  case NotThrottled, ByPower, ByHeat

  /** How one would describe the state of the card in words. */
  def said: String = this match
    case NotThrottled => "not throttled"
    case ByPower      => "throttled by its power limit"
    case ByHeat       => "throttled by heat"

  /** As it is kept between runs. */
  def written: String = this match
    case NotThrottled => "not throttled"
    case ByPower      => "throttled by power"
    case ByHeat       => "throttled by heat"

private object CardState:
  import NvmlCadence.WholeShare

  // One flag per physical device for the life of the JVM, across closes and concurrent loads.
  private val devices = ConcurrentHashMap[String, AtomicBoolean]()
  def throttleOn(pciBusId: String): AtomicBoolean = devices.computeIfAbsent(pciBusId, _ => AtomicBoolean(false))

  /** A state and how long the card has worked in it, in nanoseconds, since that state began. */
  final case class Seen(state: CardState, since: Long, interruptions: Long = 0)

  /** The readings of the last `Window` of work and what they say.
    *
    * A reading counts only while the card works. An interval between two looks counts if
    * passes filled most of it, as in `PowerLimit`. The state is the reason present in at
    * least half of the readings of the last ten seconds of work: heat before the power
    * limit (a card throttled for heat is mostly at its power limit too), and not throttled
    * where neither was. Nothing is said before a second of work. On an RTX A4000 while
    * serving, this rule changed the state once in ten minutes, from power to heat 74 to
    * 85 s into continuous work. Windows of a second changed it four times. After that, the
    * reasons were in none or all of the readings in every minute.
    *
    * @param masks the clock's event reasons of the readings that counted, the latest last
    * @param state what they said at the last reading, if enough to say anything
    * @param interruptions gaps in telemetry, including those between two scheduler passes
    * @param since nanoseconds of work since that state began
    */
  final case class Readings(masks: Vector[Long] = Vector.empty, state: Option[CardState] = None, since: Long = 0, interruptions: Long = 0):
    /** Adds an interval of `took` nanoseconds, of which passes filled `busy`, and the
      * readings taken during it. The interval counts only if passes filled most of
      * it (`WholeShare`).
      */
    def after(took: Long, busy: Long, read: Seq[Long]): Readings =
      if read.isEmpty then
        if masks.isEmpty then this else Readings(interruptions = interruptions + 1)
      else if busy < took * WholeShare then this
      else
        val kept = (masks ++ read).takeRight(Window)
        val now  = stateOf(kept)
        if now == state then copy(masks = kept, since = since + took) else copy(masks = kept, state = now, since = 0)

    def seen: Option[Seen] = state.map(Seen(_, since, interruptions))

  /** What a run of readings says, if there are enough of them. */
  def stateOf(masks: Seq[Long]): Option[CardState] =
    Option.when(masks.sizeIs >= PowerLimit.EnoughReadings) {
      def share(bits: Long) = masks.count(m => (m & bits) != 0) >= masks.size * PowerLimit.ThrottledShare
      if share(PowerLimit.Heat) then ByHeat else if share(PowerLimit.PowerCap) then ByPower else NotThrottled
    }

  /** The readings of ten seconds of work, at ten a second. */
  val Window = 100

/** Asks the driver why the card's clock is at its current speed, ten times a second, and
  * keeps what the readings taken while the card worked say (`CardState.Readings`). Every
  * pass of the engine tells it that the card works (`pass`). Where the driver does not
  * report the clock's reasons, nothing is ever seen.
  *
  * @param pciBusId where the device sits on the bus, by which the management library finds it
  */
private final class CardWatch(pciBusId: String) extends AutoCloseable:
  import NvmlCadence.{Interval, Pause, PerStretch}

  // The total time during which passes followed each other closely, the time of the last
  // pass, and what the readings say. The pass calls write the first two; the watcher writes
  // the last.
  private val atWork   = AtomicLong(0)
  private val lastPass = AtomicLong(System.nanoTime() - Pause)
  private val readings = AtomicReference(CardState.Readings())
  private val silent   = AtomicBoolean(false)

  private val watcher: Thread =
    // (The watcher is told to end by an interrupt.)
    val thread = new Thread(() => try Try(watch()).fold(_ => silent.set(true), identity) catch case _: InterruptedException => (), "scallama-card-state")
    thread.setDaemon(true)
    thread.start()
    thread

  /** A pass has ended. It updates two atomic values, because this is called for every pass. */
  def pass(): Unit =
    val now   = System.nanoTime()
    val since = now - lastPass.getAndSet(now)
    if since < Pause then atWork.addAndGet(since): Unit

  /** The state of the card while serving and how long it has held that state, once there is one. */
  def seen: Option[CardState.Seen] = if silent.get then None else readings.get.seen

  /** Whether the driver reports none of the clock's reasons, so that nothing is ever seen. */
  def mute: Boolean = silent.get

  private def watch(): Unit =
    val driver = Nvml(pciBusId)
    @tailrec def go(busy: Long): Unit =
      val began = System.nanoTime()
      val start = driver.other
      val read  = Seq.fill(PerStretch) { Thread.sleep(Interval / PerStretch / 1_000_000); driver.reasons }.flatten
      val now   = atWork.get
      val valid = if start || driver.other then Nil else read
      readings.updateAndGet(_.after(System.nanoTime() - began, now - busy, valid)): Unit
      go(now)
    try if driver.reasons.isEmpty then silent.set(true) else go(atWork.get)
    finally driver.close()

  def close(): Unit = watcher.interrupt()

/** How often NVML is asked about the clock by the power-limit and card-state watchers. */
private object NvmlCadence:
  /** Passes no further apart than this are taken to follow each other: a quarter of a
    * second. A step of thirty-two requests on a large model takes a tenth of a second.
    */
  val Pause = 250_000_000L

  /** A work interval is half a second. Whether passes filled it is decided from its ends.
    * The driver's count is read at those ends. A reading is a call of 0.8 ms into the
    * driver, which is why it has a thread of its own and not a place between two tokens.
    * The clock's reasons are read `PerStretch` times through the interval, every tenth of
    * a second. A reason reading is a call of 0.03 ms (an RTX A4000, driver 580).
    */
  val Interval = 500_000_000L

  /** How often the clock's reasons are read in one interval. */
  val PerStretch = 5

  /** An interval between two looks counts as work if passes filled this much of it. */
  val WholeShare = 0.9
