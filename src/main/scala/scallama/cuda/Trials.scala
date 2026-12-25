package scallama.cuda

/** What the measurements at load share: something to multiply, a clock, and what it takes
  * for a trial to be like work: the card busy, and its weights read from memory.
  *
  * @param remembered where what was found out about the card is kept between runs
  */
private final class Trials(driver: Driver, kernels: Kernels, remembered: Option[Remembered]):
  import Trials.*

  /** A batch of `rows` rows of width `cols` to multiply, to be freed by the caller: numbers
    * of the size activations have; what they are does not change how long a product takes.
    */
  def input(rows: Int, cols: Int, alloc: Long => DevPtr): DevPtr =
    val x      = alloc(rows.toLong * cols * 4)
    val values = Array.tabulate(Values)(i => ((i * 2654435761L >>> 8) % 2001 - 1000) / 500f)
    for at <- 0L until rows.toLong * cols by Values do driver.upload(x.floats(at), values, Math.min(Values.toLong, rows.toLong * cols - at).toInt)
    x

  private val timer = Timer(driver.synchronize)
  export timer.{seconds, warm}

  /** Half a MiB of weights per multiprocessor (24 MiB on an RTX A4000).
    * A few-row tile trial can combine several stretches in one launch.
    */
  val stretch: Long = Stretch * driver.multiprocessors

  /** How many products of a matrix of `bytes` a run of a trial queues: as many as make a
    * stretch, eight at most.
    */
  def products(bytes: Long): Int = Math.clamp(stretch / Math.max(bytes, 1L), 1L, MostProducts).toInt

  private def optional(alloc: Long => DevPtr, bytes: Long): Option[DevPtr] =
    try Some(alloc(bytes))
    catch case e: CudaError if e.outOfMemory => None

  /** More than the card's cache holds, in bytes: the smallest of the sizes in `Stretches`
    * that is read no faster a second time than the first. Found once for a card and
    * kept: an RTX 4090 reads 64 MB again at twice the speed and 96 MB at the same, so it
    * is 96 MB there (its cache is 72); an RTX A4000, with 4 MB, has the smallest size.
    * Where there is no memory to find out with, it is taken as the largest.
    */
  lazy val beyondCache: Long =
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
          // The best of a few readings: something else read first, then the stretch twice.
          def again(bytes: Long): Double = (0 until Runs).map { _ =>
            val _     = read(other, most)
            val first = read(here, bytes)
            read(here, bytes) / first
          }.min
          val found = Stretches.find(again(_) > StillThere).getOrElse(most)
          remembered.foreach(_(CacheKept) = found.toString)
          found
        measured.getOrElse(most)
      }
    }

  /** What was found about the cache, in a line. */
  def described: String = s"cache: holds less than ${beyondCache >> 20} MB (a stretch of that size is read no faster a second time)"

  /** Where to write between two runs so that what the last one read is no longer in the
    * card's cache, to be freed by the caller: nowhere if the weights that take turns in
    * the runs, `inTurn` bytes of them, are more than the cache holds anyway, or if the
    * device has no memory to spare.
    */
  def elsewhere(inTurn: Long, alloc: Long => DevPtr): Option[DevPtr] =
    if inTurn < beyondCache && driver.memory.free > 4 * beyondCache then optional(alloc, beyondCache) else None

  /** Writes there. */
  def away(elsewhere: Option[DevPtr]): Unit = elsewhere.foreach(driver.zero(_, beyondCache))

private object Trials:
  /** Runs a measurement of a load. One that finds no memory for its operands leaves its question
    * unmeasured: the routes that need no measurement serve, nothing of it is kept, and a start
    * with more room measures. A measurement is for speed, so it never makes the model give
    * way: a first start of phi4 on a card with 0.3 GB left beside its weights lost a layer to the
    * processor, and its context, to a trial of products that a later start does not run.
    *
    * @param settle gives back what the trial's operands grew to
    */
  def optional(what: String, settle: () => Unit)(trial: => Unit): Unit =
    try trial
    catch case error: CudaError if error.outOfMemory && !error.terminal =>
      settle()
      Console.err.println(s"The card has no memory to spare for timing $what: the engine serves without that measurement. ${error.getMessage}")

  final class Timer(synchronize: () => Unit, now: () => Long = System.nanoTime):
    /** Seconds `run` takes on the device: the best of a few runs after one that is not
      * counted, for a run that was held up says nothing about what it ran. `before` is done
      * ahead of each run and not counted.
      */
    def seconds(run: => Unit, before: => Unit = (), runs: Int = Runs): Double =
      run
      synchronize()
      (0 until runs).map { _ =>
        before
        synchronize()
        val start = now()
        run
        synchronize()
        (now() - start) / 1e9
      }.min

    /** Has the device do `run` again and again for a moment before a series of trials, for
      * two things that are not how the card works and would be timed otherwise. After a
      * pause of a tenth of a second a card reads its memory more slowly for the first ten or
      * twenty milliseconds (an RTX 4090 at 500 GB/s, then at 630). And the JVM runs a way of
      * launching slowly until it has run it some thousands of times, while a product of a
      * small matrix takes the card less time than such a launch takes the host: the routes
      * of a 0.6B model were then told apart by the host's time, and its plan changed from
      * one start to the next. (With 8 ms for each route it still did, two starts in three.)
      */
    def warm(run: => Unit): Unit =
      val until = now() + Warming
      @scala.annotation.tailrec def go(): Unit =
        run
        synchronize()
        if now() < until then go()
      go()

    /** Attention can spend the whole interval initializing a way on its first launch. */
    def warmAttention(run: => Unit): Unit =
      run
      synchronize()
      warm(run)

  private val Runs   = 4
  private val Values = 1 << 16

  /** The sizes of a stretch of memory that are read twice in a row to find how much the
    * card's cache holds, in bytes: 8 MB to 256 MB, each half as much again or a third more
    * than the one before. (Below 8 MB a reading is too short to tell.)
    */
  private val Stretches: Seq[Long] = Seq(8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256).map(_.toLong << 20)

  /** A stretch is still in the cache if the second reading takes less than this much of
    * the first. (On an RTX 4090: 0.3 to 0.7 of it up to 72 MB, 0.9 and more from 80 MB on.)
    */
  private val StillThere = 0.8

  /** The blocks and threads of the kernel that reads, and under what the size is kept. */
  private val ReadBlocks  = 2048
  private val ReadThreads = 256
  private val CacheKept   = "more than the cache holds"

  private val Stretch      = 512L << 10
  private val MostProducts = 8L

  /** How long the device is kept busy before a series of trials: 30 ms, in nanoseconds. */
  private val Warming = 30_000_000L
