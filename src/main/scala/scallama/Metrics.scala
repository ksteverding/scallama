package scallama

import java.util.concurrent.atomic.{AtomicLongArray, LongAdder}
import scallama.backend.MemoryUse

/** Counts observations in fixed buckets, as Prometheus histograms do, and keeps the most recent
  * ones to report percentiles. One thread may record while other threads read.
  *
  * @param bounds upper bounds of the buckets, in ascending order; values above the last are counted too
  */
final class Histogram(val bounds: IArray[Double], recentSize: Int = 1024):
  private val buckets = new AtomicLongArray(bounds.length + 1)
  private val total   = new LongAdder
  private val sumBits = new java.util.concurrent.atomic.DoubleAdder
  private val recent  = new Array[Double](recentSize)
  private var written = 0L

  def record(value: Double): Unit =
    val at = bounds.indexWhere(value <= _)
    val _  = buckets.incrementAndGet(if at < 0 then bounds.length else at)
    total.increment()
    sumBits.add(value)
    synchronized {
      recent((written % recentSize).toInt) = value
      written += 1
    }

  def count: Long = total.sum()
  def sum: Double = sumBits.sum()

  /** Observations at or below each bound, cumulative, ending with the total. */
  def cumulative: IndexedSeq[Long] =
    (0 to bounds.length).scanLeft(0L)((acc, i) => acc + buckets.get(i)).tail

  /** The given quantiles (0 to 1) of the most recent observations; empty if there are none. */
  def quantiles(qs: Double*): Seq[Double] =
    val sample = synchronized(recent.take(Math.min(written, recentSize).toInt)).sorted
    if sample.isEmpty then Nil else qs.map(q => sample(Math.min(sample.length - 1, (q * sample.length).toInt)))

object Histogram:
  /** Buckets for durations in seconds, from 5 ms to 2 minutes. */
  val Seconds: IArray[Double] = IArray(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)

  /** Buckets for generation speed in tokens per second. */
  val TokensPerSecond: IArray[Double] = IArray(1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500)

/** What the scheduler holds at one moment. The device memory reading may come from an
  * earlier pass in the last 100 ms, while the other counters advance.
  */
final case class Occupancy(
    active: Int = 0,
    waiting: Int = 0,
    slots: Int = 0,
    slotsCreated: Int = 0,
    cachedPositions: Long = 0,
    cachePositions: Long = 0,
    cacheBytes: Long = 0,
    deviceMemory: Option[MemoryUse] = None,
    expertCache: Option[scallama.backend.ExpertCacheUse] = None,
    @scala.annotation.unroll pagedAttention: scallama.backend.PagedAttentionUse = scallama.backend.PagedAttentionUse(),
    @scala.annotation.unroll parked: ParkedUse = ParkedUse(),
    /** Host memory of idle sequences that gave their caches to experts. */
    @scala.annotation.unroll stowedBytes: Long = 0,
)

/** Running figures of one engine: counters since start, latency histograms, a sliding window
  * for current throughput, and the scheduler's occupancy. The engine thread writes them and
  * any thread may read them.
  */
final class Metrics:
  val startedNanos: Long = System.nanoTime()

  // Requests by outcome.
  val stopped  = new LongAdder // ended by the model or a stop string
  val limited  = new LongAdder // ended by the token limit or a full context
  val failed   = new LongAdder // ended by an error, including clients that went away
  val rejected = new LongAdder // refused before any work, for example a prompt longer than the context

  // Tokens.
  val promptTokens     = new LongAdder
  val cachedTokens     = new LongAdder // prompt tokens that were found in a slot's cache
  val completionTokens = new LongAdder
  val verifyPasses     = new LongAdder
  val draftNanos       = new LongAdder
  val verifyNanos      = new LongAdder
  val draftedTokens    = new LongAdder
  val acceptedDrafts   = new LongAdder

  // The scheduler has one drafter for its lifetime. On a lookup engine, these are the
  // same completed-request counters, including a terminal token accepted inside a draft.
  @volatile private var lookup = false
  private[scallama] def enableLookup(): Unit = lookup = true
  private lazy val noProposals = new LongAdder
  private lazy val noAcceptances = new LongAdder
  def lookupDraftedTokens: LongAdder = if lookup then draftedTokens else noProposals
  def lookupAcceptedDrafts: LongAdder = if lookup then acceptedDrafts else noAcceptances

  private[scallama] def recordDrafts(stats: model.SpeculativeGenerator.Stats): Unit =
    draftedTokens.add(stats.drafted)
    acceptedDrafts.add(stats.accepted)
    verifyPasses.add(stats.verifyPasses)
    verifyNanos.add(stats.verifyNanos)
    draftNanos.add(stats.draftNanos)

  // Forward passes.
  val passes     = new LongAdder
  val passRows   = new LongAdder // tokens evaluated, over all sequences of a pass
  val passSeqs   = new LongAdder // sequences advanced
  val passNanos  = new LongAdder

  /** A pass has ended: `sequences` sequences with `rows` rows in all, in `nanos`. The four
    * counters are updated together after the pass, the number of passes last. So a reader sees
    * the time of every pass it counts.
    */
  def passed(sequences: Int, rows: Int, nanos: Long): Unit =
    passNanos.add(nanos)
    passRows.add(rows)
    passSeqs.add(sequences)
    passes.increment()

  // Per request, in seconds unless said otherwise.
  val queueWait       = Histogram(Histogram.Seconds)         // arrival to admission into a slot
  val promptEval      = Histogram(Histogram.Seconds)         // admission to the end of the prompt
  val firstToken      = Histogram(Histogram.Seconds)         // arrival to the first generated token
  val duration        = Histogram(Histogram.Seconds)         // arrival to completion
  val generationSpeed = Histogram(Histogram.TokensPerSecond) // tokens per second of one request while generating

  @volatile var occupancy: Occupancy = Occupancy()

  // Only the scheduler samples the driver. Publish the new memory reading with that change
  // when a slot starts or finishes, or when KV grows.
  private var sampledAt = startedNanos
  private[scallama] def sampleMemory(active: Int, cacheBytes: Long, now: Long)(read: => Option[MemoryUse]): Option[MemoryUse] =
    val last = occupancy
    if active == 0 || active != last.active || cacheBytes != last.cacheBytes || now - sampledAt >= 100_000_000L then
      sampledAt = now
      read
    else last.deviceMemory

  // Tokens generated per second of wall time, for the last WindowSeconds seconds.
  private val window      = new Array[Long](Metrics.WindowSeconds)
  private val windowStamp = new Array[Long](Metrics.WindowSeconds)

  def tokenGenerated(): Unit =
    completionTokens.increment()
    val second = System.nanoTime() / 1_000_000_000L
    val at     = (second % Metrics.WindowSeconds).toInt
    window.synchronized {
      if windowStamp(at) != second then
        windowStamp(at) = second
        window(at) = 0
      window(at) += 1
    }

  /** Tokens generated per second over the last `seconds` seconds, up to the window size. The
    * second in progress is not counted.
    */
  def recentTokensPerSecond(seconds: Int = Metrics.WindowSeconds - 1): Double =
    val now  = System.nanoTime() / 1_000_000_000L
    val span = Math.clamp(seconds, 1, Metrics.WindowSeconds - 1)
    val sum = window.synchronized {
      (1 to span).iterator.map { back =>
        val second = now - back
        val at     = (second % Metrics.WindowSeconds).toInt
        if windowStamp(at) == second then window(at) else 0L
      }.sum
    }
    sum.toDouble / span

  def uptimeSeconds: Double = (System.nanoTime() - startedNanos) / 1e9

  /** Share of prompt tokens served from a cache, since start. */
  def cacheHitRatio: Double =
    val all = promptTokens.sum()
    if all == 0 then 0 else cachedTokens.sum().toDouble / all

object Metrics:
  val WindowSeconds = 61
