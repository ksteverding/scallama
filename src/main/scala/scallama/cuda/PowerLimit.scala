package scallama.cuda

import java.lang.foreign.{Arena, MemorySegment}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_INT, JAVA_LONG}
import java.lang.invoke.MethodHandle
import java.util.concurrent.atomic.{AtomicBoolean, AtomicLong, AtomicReference}
import scala.annotation.tailrec
import scala.util.Try

/** Whether the card is throttled by its power limit while serving: the limit lowers its
  * clock.
  *
  * A card at its power limit lowers its clock until it draws no more than the limit. It
  * lowers the clock further for a kernel that draws more. The clock that one kernel shape
  * leaves the card at is the clock for everything else in the pass. The measurement at load
  * is a short test, and the card runs at its full clock during it. On such a card, the short
  * test ranks kernel shapes by the time they take. Serving ranks them by the power they
  * draw. Three times the short test's choice was wrong for whole passes on an RTX A4000
  * throttled at 140 W (`RowSharing`). A card that is not throttled works as it does in the
  * short test. An RTX 4090 draws 170 to 440 W of its 450 W while generating, and its clock
  * stays where it is. The presets that were right for the A4000 cost it a third of its speed
  * with four requests together.
  *
  * The load is too short to show whether the power limit slows the card. So a thread watches
  * while the steps of one request follow each other: ten times a second it asks the driver
  * what limits the clock. The driver reports what limits the clock as NVML's clock event
  * reasons, the "SW power cap" of `nvidia-smi`. After ten readings in such work (a second), the card counts
  * as throttled if the power limit was the reason in half of them or more. The work of every
  * period of one request in a process adds up to that count. Some drivers have no reasons to
  * report. For them, the engine counts the time for which the limit throttled the clock
  * (NVML's violation status). That count is the second source and takes three seconds. The
  * count stood still on a Tesla T4 that sat at its 70 W. It moved late on a card whose host
  * had lowered its limit, which is why it is not the first source. Where the driver gives
  * neither, the card keeps its load-time state.
  *
  * Only one request counts towards the stored power result. Several requests together draw
  * different power under the sets compared while serving. One unseeded request can also draw
  * less after it switches to the capped choice. Only readings taken entirely under the wide
  * choice can establish that the next start should run free.
  *
  * A stored power result sets the load profile. Heat seen in single-request work is kept
  * separately and starts the next unseeded single request capped. Once the power limit or
  * heat calls for the capped single-request choice, it stays capped for that process, even
  * if the card then cools. The stored power result belongs to the model as well as to the
  * card. Whether a card is throttled can depend on what it runs. An RTX 4090 whose host had
  * lowered its limit to 300 W was throttled with one request on qwen3:14b and not on
  * llama3.2:1b or gemma3:4b. A result stored for the card alone made each model's next start
  * follow whichever model ran last. Until a card has been seen while serving with a model,
  * it is taken as not throttled with that model. Then everything is measured, which is
  * wrong by a sixteenth on a card that is throttled and right on the others.
  *
  * @param pciBusId where the device sits on the bus, by which the management library
  *                  finds it
  * @param kept     where what was seen is kept between runs, if anywhere: the store for
  *                 this card and this model
  * @param said     what to take in place of what was seen, for a comparison: nothing is
  *                 looked at then
  */
private final class PowerLimit(pciBusId: String, kept: Option[Remembered], said: Option[Boolean]) extends AutoCloseable:
  import PowerLimit.*
  import NvmlCadence.{Interval, Pause, PerStretch}

  private val before: Option[Boolean] = kept.flatMap(_(What)).flatMap(read)

  /** What the model load assumes about the card. */
  val throttled: Boolean = said.orElse(before).getOrElse(false)

  // The watcher writes these fields and a report reads them. They hold the last
  // interruption, the work so far, the last restricted pass, the last pass, what the
  // watcher has seen so far and concluded, whether heat was seen later, and whether the
  // driver said nothing.
  private val lastOther = AtomicLong(System.nanoTime() - Pause)
  private val atWork   = AtomicLong(0)
  private val lastRestricted = AtomicLong(System.nanoTime() - Pause)
  private val lastPass = AtomicLong(System.nanoTime() - Pause)
  private val sofar    = AtomicReference(Watched())
  private val seen     = AtomicReference(Option.empty[Seen])
  private val laterHeat = AtomicBoolean(false)
  private val silent   = AtomicBoolean(false)

  private val watcher: Option[Thread] = Option.when(said.isEmpty) {
    // The watcher is stopped by an interrupt when nothing was concluded.
    val thread = new Thread(() => try Try(watch()).fold(_ => (), _ => ()) catch case _: InterruptedException => (), "scallama-power-limit")
    thread.setDaemon(true)
    thread.start()
    thread
  }

  /** A decode step of one request begins. */
  def pass(restricted: => Boolean = false): Unit =
    if watcher.exists(_.isAlive) then
      val now = System.nanoTime()
      if restricted then lastRestricted.set(now)
      val previous = lastPass.getAndSet(now)
      val since = now - previous
      if previous >= lastOther.get && since < Pause then atWork.addAndGet(since): Unit

  /** A prompt or several requests broke the sequence of one-request steps. */
  def interrupted(): Unit =
    if watcher.exists(_.isAlive) then lastOther.set(System.nanoTime())

  /** Asks the driver in half-second intervals. An interval counts only if passes filled most
    * of it. A driver that gives reasons is still asked after the first result, until heat
    * slows the card. A driver that only counts the throttled time is asked until there is
    * a result that may be stored.
    */
  private def watch(): Unit =
    val driver = Nvml(pciBusId)
    // What the driver says of each interval, one after the other: the reasons read during
    // the interval, or how far the count moved from its start to its end. Taking one waits
    // for the interval.
    def stretches: Option[Iterator[Said]] =
      if driver.reasons.isDefined then
        Some(Iterator.continually(Said.Reasons(Seq.fill(PerStretch) { Thread.sleep(Interval / PerStretch / 1_000_000); driver.reasons }.flatten)))
      else
        driver.nanoseconds.map { first =>
          Iterator.single(Option(first)).concat(Iterator.continually { Thread.sleep(Interval / 1_000_000); driver.nanoseconds })
            .sliding(2).map { ends =>
              (ends.head, ends.last) match
                case (Some(start), Some(end)) if end >= start => Said.Throttled(end - start)
                case _ => Said.Reasons(Nil)
            }
        }
    @tailrec def go(said: Iterator[Said], busy: Long): Unit =
      val began   = System.nanoTime()
      val start   = driver.other
      val told    = said.next()
      // Power limiting can itself change the clock. Discard other clients' work.
      val shared  = start || driver.other
      val nowBusy = atWork.get
      if observe(began, System.nanoTime() - began, if shared then 0L else nowBusy - busy, told) then go(said, nowBusy)
    try stretches.fold(silent.set(true))(go(_, atWork.get))
    finally driver.close()

  /** One interval from the driver. A step already in flight at its first reading can count
    * towards it. A first second while the card is still cool gives an initial result. The
    * watcher keeps sampling clock reasons during one-request steps, because heat can slow
    * the card minutes later.
    */
  def observe(began: Long, elapsed: Long, busy: Long, told: Said): Boolean =
    val singletonBusy = if lastOther.get >= began then 0L else busy
    val next = sofar.get.after(elapsed, singletonBusy, told, restricted = lastRestricted.get >= began - Pause)
    next.seen match
      case None =>
        sofar.set(next)
        true
      case Some(found) =>
        val previous = seen.get
        val power = previous.forall(found.supersedes)
        if previous.nonEmpty && found.hot then laterHeat.set(true)
        if found.throttled || found.hot then CardState.throttleOn(pciBusId).set(true)
        found.keep(kept, power)
        if power then seen.set(Some(found))
        sofar.set(Watched())
        !found.hot && (next.taken > 0 || !found.mayKeep)

  /** What is taken, and why, in a line. */
  def described: String =
    val how = (said, before) match
      case (Some(_), _)                   => "as asked for"
      case (_, Some(_))                   => "as seen with this model in an earlier run"
      case _ if watcher.exists(_.isAlive) => "no readings under load yet"
      case _                              => "the driver does not say"
    s"power limit: assuming ${if throttled then "throttled" else "not throttled"} under load ($how)" +
      (if throttled then ": the capped profile uses at most two warps on a weight row, and tiles from four rows on" else "")

  /** What was seen of the card under load in this process, for a report. */
  def afterWork: Seq[String] = seen.get match
    case Some(found) =>
      val verb = if found.throttled then "throttled" else "did not throttle"
      val next = if !found.mayKeep then "the restricted one-row choice was in use, so the saved result is unchanged"
        else if found.throttled == throttled then "as was taken"
        else if kept.exists(!_.persist) then "the observation is for this run only"
        else if kept.isEmpty then "no result is saved for the next start"
        else "the next start chooses for such a card, and its figures are the ones that count"
      Seq(s"power limit: it $verb the card under load (${found.told}): $next") ++
        Option.when(laterHeat.get)("one request was throttled by heat after the first power observation")
    case None if silent.get =>
      Seq("power limit: the driver says neither why the card's clock is where it is nor for how long its limit throttled it")
    case None if watcher.exists(_.isAlive) && sofar.get.worked > 0 =>
      val so = sofar.get
      Seq(f"power limit: ${so.worked / 1e9}%.1f s of work on one request, not enough to say whether its limit throttles the card${so.sofar}")
    case None if before.isEmpty && watcher.exists(_.isAlive) =>
      Seq(s"power limit: too little time serving one request to detect throttling ($EnoughReadings readings, a second)")
    case None => Seq.empty

  def close(): Unit = watcher.foreach { thread =>
    thread.interrupt()
    thread.join()
  }

private object PowerLimit:
  import NvmlCadence.WholeShare

  // Keep the power and heat keys, store name and saved values byte for byte compatible.
  val What = "power limit"
  private val HeatVerdict = "singleton thermal slowdown"
  def wasHot(kept: Option[Remembered]): Boolean = kept.flatMap(_(HeatVerdict)).contains("seen")

  /** What the engine saw of the card `device` under load with `model` (its tensors as
    * text) is kept in `kept`. Every card and model gets a store of its own. A model that is
    * not known gets none. The card is its name, its UUID and the driver's version
    * (`CudaBackend`): two cards with the same name are cooled by their hosts, not by their
    * type. A power limit that is not the card's own (`setLimit`) makes another store. At
    * 110 W an RTX A4000 kept the set that had won four requests at its 140 W and lost 21% of
    * them to the rules (96.1 against 122.3 tokens a second, 15 December 2026).
    */
  def store(kept: Kept, device: String, model: Option[String], setLimit: Option[Int] = None, reporting: Boolean = false): Option[Remembered] =
    model.map(tensors => Remembered(kept, s"at work|$device|$tensors${setLimit.fold("")(watts => s"|limit of $watts W")}", persist = !reporting))

  /** The non-default limit in watts, for the model's power record. */
  def setLimit(driver: Driver): Option[Int] =
    for (enforced, own) <- driver.limits._1.zip(driver.limits._2) if enforced != own yield (enforced + 500) / 1000

  // These words are kept between runs. They stay as they are: if they changed, every
  // stored result would be lost at the next start.
  private val Throttled = "holds the clock at work"
  private val Free      = "does not hold the clock at work"

  /** What a stored line says, if it is one. */
  def read(written: String): Option[Boolean] = written match
    case Throttled => Some(true)
    case Free      => Some(false)
    case _         => None

  /** The bit in NVML's clock event reasons that says the power limit throttles the clock.
    * Its name is `nvmlClocksEventReasonSwPowerCap`, and before that
    * `nvmlClocksThrottleReasonSwPowerCap`: the same bit under both names. It covers only the
    * limit the card is set to. A power brake from outside (0x80) is not this bit.
    */
  val PowerCap = 0x4L

  /** The bits that say heat throttles the clock: the driver's thermal slowdown (0x20) and
    * the hardware's (0x40). They are recorded next to the power limit, and never counted
    * for it.
    */
  val Heat = 0x20L | 0x40L

  /** What the driver said during one interval of work. */
  enum Said:
    /** The clock's event reasons, read in turn during the interval: one bit mask each. */
    case Reasons(masks: Seq[Long])
    /** For how long the power limit throttled the clock in the interval, by the driver's count, in nanoseconds. */
    case Throttled(nanoseconds: Long)

  /** What a conclusion rests on. */
  enum Evidence:
    /** So many readings of the clock's reasons. In so many of them the power limit was the
      * reason, and in so many heat was the reason.
      */
    case Readings(taken: Int, capped: Int, hot: Int)
    /** The seconds the driver counted as throttled. */
    case Count(capped: Double)

  /** The conclusion: whether the limit throttled the clock, over how many seconds of work,
    * and on what evidence.
    */
  final case class Seen(throttled: Boolean, worked: Double, by: Evidence, restricted: Boolean = false):
    def hot: Boolean = by match
      case Evidence.Readings(all, _, heat) => heat >= all * ThrottledShare
      case Evidence.Count(_)               => false

    def mayKeep: Boolean = throttled || !restricted

    /** Work under the wide choice can settle a reading that said free under the restricted
      * choice. Throttling settles the power result for this run.
      */
    def supersedes(previous: Seen): Boolean =
      !previous.throttled && (throttled || (!previous.mayKeep && mayKeep))

    def keep(kept: Option[Remembered], power: Boolean = true): Unit =
      for store <- kept do
        val heat = by match
          case Evidence.Readings(_, _, _) if hot => Some("seen")
          case Evidence.Readings(_, _, _) if !restricted && wasHot(kept) => Some("clear")
          case _ => None
        val verdicts = Option.when(power && mayKeep)(What -> written).toSeq ++ heat.map(HeatVerdict -> _)
        val changed = verdicts.filterNot((key, value) => store(key).contains(value))
        if changed.nonEmpty then store.updateAll(changed)

    /** As it is kept between runs. */
    def written: String = if throttled then Throttled else Free

    /** What it rests on, in words. */
    def told: String = by match
      case Evidence.Readings(taken, capped, hot) =>
        val heat = if hot == 0 then "heat in none" else s"heat in $hot"
        f"the reason of its clock in $capped of $taken readings over $worked%.1f s, $heat"
      case Evidence.Count(capped) => f"for $capped%.1f of $worked%.1f s, by the driver's count"

  /** The work seen so far, in nanoseconds, and what the driver said of it: readings of the
    * clock's reasons, how many of them showed the power limit throttling the clock, how
    * many showed heat, and the time the driver counted as throttled.
    */
  final case class Watched(worked: Long = 0, taken: Int = 0, capped: Int = 0, hot: Int = 0, throttledFor: Long = 0, restrictedChoice: Boolean = false, unread: Long = 0):
    /** Adds an interval of `took` between two readings, of which passes filled `busy`, with
      * what the driver said of it. The interval counts only if passes filled most of it.
      */
    def after(took: Long, busy: Long, said: Said, restricted: Boolean = false): Watched =
      if busy < took * WholeShare then this
      else
        said match
          case Said.Reasons(masks) if masks.isEmpty => copy(worked = worked + took, unread = unread + took)
          case Said.Reasons(masks) =>
            copy(worked + took, taken + masks.size, capped + masks.count(m => (m & PowerCap) != 0), hot + masks.count(m => (m & Heat) != 0), restrictedChoice = restrictedChoice || restricted)
          case Said.Throttled(nanoseconds) => copy(worked = worked + took, throttledFor = throttledFor + Math.clamp(nanoseconds, 0L, took), restrictedChoice = restrictedChoice || restricted)

    /** Nanoseconds of the work for which the driver gave an answer. */
    private def observed = worked - unread
    private def evidence: Option[Evidence] =
      if taken > 0 then Some(Evidence.Readings(taken, capped, hot))
      else Option.when(observed > 0)(Evidence.Count(throttledFor / 1e9))

    /** The conclusion, once there is enough evidence: ten readings, or three seconds by the
      * count where there are no readings.
      */
    def seen: Option[Seen] = evidence.collect {
      case by @ Evidence.Readings(all, capped, _) if all >= EnoughReadings =>
        Seen(capped >= all * ThrottledShare, observed / 1e9, by, restrictedChoice)
      case by @ Evidence.Count(_) if observed >= Enough =>
        Seen(throttledFor >= observed * ThrottledShare, observed / 1e9, by, restrictedChoice)
    }

    /** What was said so far, for a report before there is enough. */
    def sofar: String = evidence match
      case Some(Evidence.Readings(all, capped, _)) => s" (so far its power limit in $capped of $all readings, of the $EnoughReadings it takes)"
      case Some(Evidence.Count(capped)) => f" (so far throttled for $capped%.1f s by the driver's count, of ${Enough / 1e9}%.0f s of work it takes)"
      case None => " (no clock readings were available)"

  /** The readings it takes to say what a card is: ten, which is two intervals of work, a
    * second. The share of readings that show the power limit sits near none or near all.
    * The A4000 was at the limit in 127 of 127 `nvidia-smi` samples, a Tesla T4 in 811 of
    * 815, an RTX 2060 in 1,450 of 1,497, a GTX 1650 in 28 of 30 of the engine's own
    * readings, and an RTX 4090 in none of 684. The one share in between was an RTX 4090
    * under a lowered limit with qwen3:14b, at 83 to 90%. Ten readings at 83% fall below
    * half (4 or fewer) with a chance of three in a thousand if they were independent. They
    * are not independent: they come a tenth of a second apart. But a free observation can
    * revise a stored result only under the wide choice. Thirty readings, the three seconds
    * of the earlier rule, were more than `bench` gives one request on a fast card (a second
    * on an RTX 4090 with llama3.2:1b), so a first `bench` there concluded nothing.
    */
  val EnoughReadings = 10

  /** The work needed to say what a card is by the driver's count, where there are no
    * readings: three seconds. The count moves late.
    */
  val Enough = 3_000_000_000L

  /** Heat or the power limit counts if it explains at least this share of the readings.
    * The same share applies to throttled time when the driver reports time instead.
    * The shares seen under load sit near none or near all, as `EnoughReadings` records.
    * Half is the share farthest from both.
    */
  val ThrottledShare = 0.5

/** The device as its driver sees it (NVML): what limits its clock, the time for which the
  * power limit has throttled its clock below what was asked of it (the driver counts this from
  * the moment it was loaded), and its temperature. A driver may have the first two or not. The
  * library must be there and know the device.
  */
private final class Nvml(pciBusId: String) extends AutoCloseable:
  private val arena = Arena.ofShared()

  private object api extends Bindings(Libraries.load(arena, "libnvidia-ml.so.1", "libnvidia-ml.so")):
    val init: MethodHandle     = fn("nvmlInit_v2")
    lazy val processes = Try(fn("nvmlDeviceGetComputeRunningProcesses_v3", ADDRESS, ADDRESS, ADDRESS)).toOption
    lazy val clock = Try(fn("nvmlDeviceGetClockInfo", ADDRESS, JAVA_INT, ADDRESS)).toOption
    val shutdown: MethodHandle = fn("nvmlShutdown")
    val byBus: MethodHandle    = fn("nvmlDeviceGetHandleByPciBusId_v2", ADDRESS, ADDRESS)
    val heat: MethodHandle     = fn("nvmlDeviceGetTemperature", ADDRESS, JAVA_INT, ADDRESS)
    val violation: Option[MethodHandle] = Try(fn("nvmlDeviceGetViolationStatus", ADDRESS, JAVA_INT, ADDRESS)).toOption
    val enforced = Try(fn("nvmlDeviceGetEnforcedPowerLimit", ADDRESS, ADDRESS)).toOption
    val defaultLimit = Try(fn("nvmlDeviceGetPowerManagementDefaultLimit", ADDRESS, ADDRESS)).toOption
    /** The newer name first: the older is deprecated from NVML 13 on and may go. */
    val reasons: Option[MethodHandle] =
      Seq("nvmlDeviceGetCurrentClocksEventReasons", "nvmlDeviceGetCurrentClocksThrottleReasons").view.flatMap(name => Try(fn(name, ADDRESS, ADDRESS)).toOption).headOption

  private def must(what: String, rc: Int): Unit = if rc != 0 then throw CudaError(s"$what failed with NVML error $rc")

  /** `body`, a step of opening the library; where it fails, what was opened before is given back. */
  private def opening[A](undo: => Unit)(body: => A): A =
    try body
    catch
      case scala.util.control.NonFatal(e) =>
        undo
        throw e

  opening(arena.close())(must("nvmlInit", api.init.invokeExact(): Int))

  private val device: MemorySegment = opening(close()) {
    val slot = arena.allocate(ADDRESS)
    must("nvmlDeviceGetHandleByPciBusId", api.byBus.invokeExact(arena.allocateFrom(pciBusId), slot): Int)
    slot.get(ADDRESS, 0)
  }

  // Two numbers of 64 bits: when the count was taken, and the count.
  private val status = arena.allocate(JAVA_LONG, 2)

  /** The count, in nanoseconds, if the driver keeps one for this device. */
  def nanoseconds: Option[Long] = api.violation.flatMap { call =>
    Option.when((call.invokeExact(device, Nvml.PowerPolicy, status): Int) == 0)(status.getAtIndex(JAVA_LONG, 1))
  }

  private val mask = arena.allocate(JAVA_LONG)

  /** The clock's event reasons now, a bit mask, if the driver says them for this device. */
  def reasons: Option[Long] = api.reasons.flatMap { call =>
    Option.when((call.invokeExact(device, mask): Int) == 0)(mask.get(JAVA_LONG, 0))
  }

  /** Enforced and default limits in mW. Either query can fail independently. */
  def limits: (Option[Int], Option[Int]) =
    val milliwatts = arena.allocate(JAVA_INT)
    def read(query: Option[MethodHandle]) = query.flatMap { call =>
      Option.when((call.invokeExact(device, milliwatts): Int) == 0)(milliwatts.get(JAVA_INT, 0))
    }
    read(api.enforced) -> read(api.defaultLimit)

  private val degreesRead = arena.allocate(JAVA_INT)

  /** The temperature of the graphics processor, in degrees Celsius. */
  def degrees: Int =
    must("nvmlDeviceGetTemperature", api.heat.invokeExact(device, Nvml.GpuSensor, degreesRead): Int)
    degreesRead.get(JAVA_INT, 0)

  private lazy val frequency = arena.allocate(JAVA_INT)
  private def mhz(domain: Int): Option[Int] = api.clock.flatMap { call =>
    Option.when((call.invokeExact(device, domain, frequency): Int) == 0)(frequency.get(JAVA_INT, 0)).filter(_ > 0)
  }

  /** CUDA has already opened this process's context. Count contexts without
    * comparing host PIDs to PIDs in a container. Two entries suffice as evidence.
    */
  def other: Boolean = synchronized {
    api.processes.exists { call =>
      count.set(JAVA_INT, 0, capacity)
      val rc = call.invokeExact(device, count, entries): Int
      rc == Nvml.InsufficientSize || (rc == 0 && count.get(JAVA_INT, 0) > 1)
    }
  }

  def reading: scallama.backend.TrialReading = synchronized {
    scallama.backend.TrialReading.host.copy(other = other, sm = mhz(Nvml.Sm), memory = mhz(Nvml.Memory))
  }

  private val capacity = 64
  private val stride = 24L
  private lazy val count = arena.allocate(JAVA_INT)
  private lazy val entries = arena.allocate(capacity * stride, 8)

  /** Split admission tests need a counter independent of the desktop and other clients.
    * `nvmlProcessInfo_t` has a 32-bit pid, padding, a 64-bit byte count, and two 32-bit
    * instance IDs. A full table, an unknown count or an invisible PID leaves the check to
    * the card-wide free memory reading.
    */
  def processBytes: Option[Long] = synchronized(processMemory)
  private def processMemory: Option[Long] = api.processes.flatMap { call =>
    count.set(JAVA_INT, 0, capacity)
    val status = call.invokeExact(device, count, entries): Int
    if status != 0 then None
    else
      val pid = ProcessHandle.current().pid()
      (0 until count.get(JAVA_INT, 0)).find(i => entries.get(JAVA_INT, i * stride).toLong == pid)
        .map(i => entries.get(JAVA_LONG, i * stride + 8)).filter(_ > 0L)
  }

  def close(): Unit =
    val _ = api.shutdown.invokeExact(): Int
    arena.close()

private object Nvml:
  private val InsufficientSize = 7
  private val Sm = 1
  private val Memory = 2

  def meter(driver: Driver): Option[Nvml] =
    if driver.integrated then None else Try(Nvml(driver.pciBusId)).toOption

  /** Of the policies that can throttle a clock, the one that is the power limit. */
  private val PowerPolicy = 0

  /** Of the temperature sensors, the one on the graphics processor. */
  private val GpuSensor = 0
