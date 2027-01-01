package scallama.cuda

import java.util.concurrent.atomic.AtomicReference
import scallama.backend.TrialConditions

/** What load-time measurements share: an input to multiply, a timer, and what a trial
  * needs to be like real work. The card stays busy, and its weights are read from memory.
  *
  * @param remembered where what was found about the card is kept between runs
  */
private final class Trials(driver: Driver, kernels: Kernels, remembered: Option[MeasureStore]):
  import Trials.*

  /** A batch of `rows` rows of width `cols` to multiply, to be freed by the caller. Its
    * numbers have the size activations have; what they are does not change how long a
    * product takes.
    */
  def input(rows: Int, cols: Int, alloc: Long => DevPtr): DevPtr =
    val x      = alloc(rows.toLong * cols * 4)
    val values = Array.tabulate(Values)(i => ((i * 2654435761L >>> 8) % 2001 - 1000) / 500f)
    for at <- 0L until rows.toLong * cols by Values do driver.upload(x.floats(at), values, Math.min(Values.toLong, rows.toLong * cols - at).toInt)
    x

  val timer = Timer(driver.synchronize)
  export timer.{compare, seconds, warm}

  /** Half a MiB of weights per multiprocessor (24 MiB on an RTX A4000).
    * A trial of a tile for a few rows can combine several of these ranges in one launch.
    */
  val trialBytes: Long = Stretch * driver.multiprocessors

  /** How many products of a matrix of `bytes` a trial run queues. It queues as many as fill
    * one range of `trialBytes` bytes, and at most eight.
    */
  def products(bytes: Long): Int = Math.clamp(trialBytes / Math.max(bytes, 1L), 1L, MostProducts).toInt

  private def optional(alloc: Long => DevPtr, bytes: Long): Option[DevPtr] =
    CudaError.unlessShort(alloc(bytes))

  /** A size in bytes beyond what the card's cache holds: the smallest of the sizes in
    * `Stretches` that is read no faster a second time than the first. It is found once for
    * a card and kept. An RTX 4090 reads 64 MB again at twice the speed and 96 MB at the
    * same speed, so the value is 96 MB there (its cache is 72 MB). An RTX A4000, with
    * 4 MB of cache, has the smallest size. If memory runs short or the probe is disturbed,
    * use the largest size for this load only.
    */
  private val cache = CacheProbe {
    remembered.flatMap(_(CacheKept)).flatMap(_.toLongOption).filter(Stretches.contains).getOrElse {
      val most = Stretches.last
      if driver.memory.free < 4 * most then most
      else driver.temporary { alloc =>
        val measured = for
          here  <- optional(alloc, most)
          other <- optional(alloc, most)
          sums  <- optional(alloc, ReadBlocks * 4L)
        yield
          Seq(here, other).foreach(driver.zero(_, most))
          def read(at: DevPtr, bytes: Long): Double =
            val start = System.nanoTime()
            kernels.readWords.launch(ReadBlocks, 1, ReadThreads)(at, sums, bytes / 4)
            driver.synchronize()
            (System.nanoTime() - start) / 1e9
          warm { val _ = read(other, most) }
          // The best of a few readings: something else is read first, then the range twice.
          def again(bytes: Long): Double =
            val ratios = checked {
              Vector.fill(Runs) {
                val _ = read(other, most)
                val first = read(here, bytes)
                read(here, bytes) / first
              }.sorted
            }(r => r.head <= 0 || r(Runs / 2) > 1.5 * r.head)
            ratios.head
          val found = Stretches.find(again(_) > StillThere).getOrElse(most)
          remembered.foreach(_(CacheKept) = found.toString)
          found
        measured.getOrElse(most)
      }
    }
  }
  export cache.beyondCache

  /** What was found about the cache, in a line. */
  def described: String =
    remembered.flatMap(_(CacheKept)).flatMap(_.toLongOption).filter(Stretches.contains).fold("cache: not measured") { bytes =>
      s"cache: holds less than ${bytes >> 20} MB (a second read of that much data is no faster)"
    }

  /** Where to write between two runs so that what the last one read is no longer in the
    * card's cache. The caller frees the buffer. There is nowhere to write if the weights
    * the runs take in turn, `inTurn` bytes of them, are more than the cache holds anyway,
    * or if the device has no memory to spare.
    */
  def elsewhere(inTurn: Long, alloc: Long => DevPtr): Option[DevPtr] =
    if inTurn < beyondCache && driver.memory.free > 4 * beyondCache then optional(alloc, beyondCache) else None

  /** Writes there. */
  def away(elsewhere: Option[DevPtr]): Unit = elsewhere.foreach(driver.zero(_, beyondCache))

private object Trials:
  /** Which of so many ways counts as the fastest. The tests deal this out on a card that has no speed of its own: nothing
    * is run to be timed there, nothing that was found is kept, and a test that fails takes the same ways again.
    */
  val dealt: AtomicReference[Option[Int => Int]] = AtomicReference(None)
  private val Dealt = 1e-4

  final class CacheProbe(measure: => Long):
    lazy val beyondCache: Long = dealt.get.fold(accepted("the L2 cache")(measure))(deal => Some(Stretches(deal(Stretches.size)))).getOrElse(Stretches.last)

  /** Runs a load-time measurement. A measurement that finds no memory for its operands
    * leaves its question unmeasured: the routes that need no measurement still serve,
    * nothing from it is kept, and a later start with more room measures. A measurement is
    * only for speed, so it never makes the model free its memory. On a first start of
    * phi4 on a card with 0.3 GB left next to its weights, a trial of products took so much that
    * a layer went to the CPU and the context shrank. A later start does not run that trial.
    *
    * @param settle gives back the memory the trial's operands grew to hold
    */
  def optional(what: String, settle: () => Unit, read: () => TrialConditions = () => TrialConditions())(trial: => Unit): Unit =
    try watching(what, read, settle)(trial)
    catch case error: CudaError if scallama.backend.MemoryFault.allocationFailed(error) =>
      settle()
      Console.err.println(s"The card has no memory to spare for timing $what: the engine serves without that measurement. ${error.getMessage}")

  private val observer = LoadScope[() => TrialConditions]()

  def watching(what: String, read: () => TrialConditions, settle: () => Unit = () => ())(trial: => Unit): Unit =
    if accepted(what)(observer.during(read)(trial)).isEmpty then settle()

  def accepted[A](what: String)(trial: => A): Option[A] =
    try Some(trial)
    catch case error: TrialConditions.Disturbed if scallama.backend.MemoryFault.canRecover(error) =>
      Console.err.println(s"Skipped timing $what after two attempts because ${error.getMessage}. Defaults are not saved.")
      None

  private def checked[A](body: => A)(noisy: A => Boolean): A =
    observer.value.fold(body)(read => TrialConditions.checked(read)(body)(noisy))

  /** The same for times that are only compared with each other, so the clock may move. */
  private def relative[A](body: => A)(noisy: A => Boolean): A =
    observer.value.fold(body)(read => TrialConditions.checked(() => read().withoutClocks)(body)(noisy))

  /** The median time of a run and its median absolute deviation, both in seconds. */
  final case class Timing[A](way: A, seconds: Double, scatter: Double = 0.0)

  /** Keep the first way that no other beats by more than their combined deviations.
    * Comparing against the smallest upper bound keeps a noisy third way from hiding
    * a clear lead. To displace a preferred way a challenger must clear both margins
    * itself. Apply the preferences in order, first the usual block, for example,
    * then fewer heads if that block beat the usual one.
    */
  def preferred[A](times: Seq[Timing[A]], priority: Seq[A] = Nil, margin: Double = 0.0): Timing[A] =
    val eligible = priority.foldLeft(times) { (remaining, way) =>
      remaining.find(_.way == way).fold(remaining) { prior =>
        val ahead = remaining.filter(t => t.seconds * (1 + margin) < prior.seconds && t.seconds + t.scatter < prior.seconds - prior.scatter)
        if ahead.isEmpty then Seq(prior) else ahead
      }
    }
    val upper = eligible.map(t => t.seconds + t.scatter).min
    eligible.find(t => t.seconds - t.scatter <= upper).getOrElse(eligible.head)

  object Timer:
    /** By the machine's clock, or as the ways are dealt out. A test that brings a clock is timed by that in any case. */
    def apply(synchronize: () => Unit): Timer = new Timer(synchronize, () => System.nanoTime, dealt.get)
    def apply(synchronize: () => Unit, now: () => Long): Timer = new Timer(synchronize, now, None)

  final class Timer(synchronize: () => Unit, now: () => Long, deal: => Option[Int => Int]):
    private def elapsed(run: => Unit, before: => Unit): Double =
      before
      synchronize()
      val start = now()
      run
      synchronize()
      (now() - start) / 1e9

    /** Prime each way once. Reverse every other round so each way has the same mean
      * and median position in time. With four runs the median drops the fastest and slowest.
      * Select the launch outside the clock, including for its untimed first run.
      */
    def compare[A](ways: Seq[A], before: A => Unit, select: A => Unit = (_: A) => (), runs: Int = Runs)(run: A => Unit): Vector[Timing[A]] =
      deal match
        case None => relative(roundsOf(ways, before, select, runs)(run))(_.exists(t => t.seconds <= 0 || t.scatter > t.seconds / 5))
        case Some(pick) =>
          val first = pick(ways.size)
          ways.toVector.zipWithIndex.map((way, i) => Timing(way, if i == first then Dealt else 2 * Dealt))

    private def roundsOf[A](ways: Seq[A], before: A => Unit, select: A => Unit, runs: Int)(run: A => Unit): Vector[Timing[A]] =
      require(runs > 0 && runs % 2 == 0)
      val order = ways.toVector
      order.foreach { way =>
        select(way)
        run(way)
        synchronize()
      }
      val rounds = Vector.tabulate(runs) { i =>
        val reverse = i % 2 == 1
        val times = (if reverse then order.reverse else order).map { way =>
          select(way)
          elapsed(run(way), before(way))
        }
        if reverse then times.reverse else times
      }
      def middle(xs: Vector[Double]): Double =
        val sorted = xs.sorted
        (sorted((runs - 1) / 2) + sorted(runs / 2)) / 2
      order.zip(rounds.transpose).map { (way, samples) =>
        val center = middle(samples)
        Timing(way, center, middle(samples.map(t => math.abs(t - center))))
      }

    /** Seconds `run` takes on the device: the best of a few runs after one that is not
      * counted. A run that was held up says nothing about what it ran. `before` is done
      * before each run and is not counted.
      *
      * @param compared whether the time is only compared with those of other ways timed
      *                 right beside it. The clock may then move, as it does all the time on
      *                 a card at its power limit.
      */
    def seconds(run: => Unit, before: => Unit = (), runs: Int = Runs, compared: Boolean = false): Double =
      def measure =
        run
        synchronize()
        Vector.fill(runs)(elapsed(run, before)).sorted
      def noisy(times: Vector[Double]) = times.head <= 0 || times(runs / 2) > 1.5 * times.head
      deal.fold((if compared then relative(measure)(noisy) else checked(measure)(noisy)).head)(pick => Dealt * (1 + pick(Runs)))

    /** Has the device do `run` again and again for a moment before a series of trials.
      * It keeps two effects that are not how the card works from being timed. After a
      * pause of a tenth of a second, a card reads its memory more slowly for the first ten
      * or twenty milliseconds (an RTX 4090 at 500 GB/s, then at 630 GB/s). The JVM also
      * runs a launch path slowly until it has run it some thousands of times. A product of
      * a small matrix takes the card less time than such a launch takes the host, so the
      * routes of a 0.6B model were then told apart by the host's time, and its plan
      * changed from one start to the next. (With 8 ms for each route it still did, two
      * starts in three.)
      */
    def warm(run: => Unit): Unit =
      val until = now() + (if deal.isEmpty then Warming else 0L)
      @scala.annotation.tailrec def go(): Unit =
        run
        synchronize()
        if now() < until then go()
      go()

    /** Attention can spend the whole warm-up time initializing one of its ways on its first launch. */
    def warmAttention(run: => Unit): Unit =
      run
      synchronize()
      warm(run)

  private val Runs   = 4
  private val Values = 1 << 16

  /** The sizes, in bytes, of a range of memory that is read twice in a row to find how much
    * the card's cache holds: 8 MB to 256 MB. Each size is half as much again, or a third
    * more, than the one before. (Below 8 MB a reading is too short to tell.)
    */
  private val Stretches: Seq[Long] = Seq(8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256).map(_.toLong << 20)

  /** A range is still in the cache if the second reading takes less than this share of the
    * time of the first. (On an RTX 4090: 0.3 to 0.7 of it up to 72 MB, 0.9 and more from
    * 80 MB on.)
    */
  private val StillThere = 0.8

  /** The blocks and threads of the kernel that reads, and the key under which the size is kept. */
  private val ReadBlocks  = 2048
  private val ReadThreads = 256
  private val CacheKept   = "more than the cache holds"

  private val Stretch      = 512L << 10
  private val MostProducts = 8L

  /** How long the device is kept busy before a series of trials: 30 ms, in nanoseconds. */
  private val Warming = 30_000_000L
