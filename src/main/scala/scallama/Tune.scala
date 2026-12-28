package scallama

import scallama.backend.{Measuring, TrialReading, Tunable}
import java.util.concurrent.{CountDownLatch, Executors, TimeUnit}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger}
import scala.annotation.tailrec
import scala.util.{Try, Using}

/** Compares the kernel variants that were chosen at load while the model generates, and keeps the faster ones.
  *
  * At load a backend picks among several ways to compute the same thing (variants) by a short
  * measurement. For products of a few rows, the main cost of several requests together, that
  * measurement can be wrong: a card at its power limit lowers its clock for work that draws more
  * power, so the fastest variant in a short test need not be the fastest in real use. Presets
  * taken from one such card were up to 7% slower than its best on that card itself.
  *
  * Here as many requests generate together as the choice is for. One timed run of a few seconds
  * follows the other without a pause, each with another variant, and the variant that makes the
  * most tokens is kept. That takes minutes where the measurement at load takes a second, so the
  * user asks for it (`scallama tune`), once for a model on a device. The result is saved with the
  * measurements made at load and used from the next start on. `tune` is the only command that
  * changes saved choices: it also repeats every measurement of the load (`Measuring.Anew`), where
  * `scallama bench` only reports.
  *
  * Nothing is counted before clock and temperature have settled under load (`warm`), because a
  * card behaves differently in its first seconds: with llama3.2:1b on an RTX A4000, four warps for
  * a row were 2% faster for two requests in the first half minute and 8% slower after it.
  *
  * One choice is tested at a time: one weight format and width, for one number of requests. A new
  * variant has to beat the current one twice, by at least `Margin` and by more than two
  * neighbouring runs of the current one have differed for that many requests. On an RTX A4000
  * those differed by up to 16% with two requests and 2.7% with three on qwen3:0.6b, where a margin of 1%
  * accepted variants that were not faster, and by 1.4% at most on llama3.2:1b. The largest
  * difference seen so far counts for all later choices with the same number of requests: that the
  * runs of one choice happen to agree says nothing about the next. A run that could not be
  * counted is repeated once, and a variant without a count is never chosen.
  *
  * Choices for up to eight requests are tested with the model loaded with eight slots. Those for
  * more are tested in a second load with as many slots as requests: there one launch of the
  * kernels for a few rows no longer covers the batch, and the choice is the route of the whole
  * batch (sixteen requests on qwen3:0.6b on an RTX A4000 were 5.8% slower than with the best route
  * forced). The second load uses what the first one measured and changed. If the slots do not fit
  * in memory, `tune` says so and stops there.
  */
object Tune:
  /** `tune` compares kernel variants on a GPU. The CPU backend has none, so it refuses before
    * loading a model.
    */
  val CpuRefusal = "Tune compares CUDA kernels while serving requests. Use --backend cuda (the default) or run bench for a CPU report."

  /** Loads `model`, compares its choices under load and reports the result: first those for up to
    * `Slots` requests together, then those for each number in `More`, in a new load of the model
    * with as many slots, where they fit.
    */
  def run(model: String, options: EngineOptions, say: String => Unit = println): Unit =
    if options.device == Device.Cpu then throw UsageError(CpuRefusal)
    if options.draftModel.isDefined then throw UsageError(Messages.tuneDraft)
    if options.assistantModel.isDefined then throw UsageError(Messages.tuneAssistant)
    val forcedRows = Seq("SCALLAMA_ROW_WARPS", "SCALLAMA_ROW_TILES").exists(name => sys.env.get(name).flatMap(_.toIntOption).isDefined)
    if forcedRows || sys.env.get("SCALLAMA_POWER_LIMIT").exists(_.nonEmpty) then
      throw UsageError("Unset SCALLAMA_POWER_LIMIT, SCALLAMA_ROW_WARPS and SCALLAMA_ROW_TILES before tuning. The saved choices apply to ordinary CUDA starts.")
    val (tried, changed) = tryLoads { (slots, fewer, stopped) =>
      def load(): Engine =
        Engine.load(model, options.copy(measuring = if fewer == 0 then Measuring.Anew else Measuring.AsKept, parallel = slots, contextSize = Math.min(options.contextSize, Context), adapting = false))
      def counted(engine: Engine): (Int, Int) =
        Using.resource(engine) { opened =>
          if fewer == 0 then Messages.sharingSaid(opened).foreach(say)
          withSlots(opened, fewer, say, stopped)
        }
      // The first load is the model's own; one with more slots may not fit beside it.
      if fewer == 0 then counted(load())
      else
        Try(load()).fold(
          failed =>
            skipped(failed, slots, fewer).foreach(say)
            (0, 0),
          counted,
        )
    }
    say("")
    say(summary(tried, changed))

  private[scallama] def summary(tried: Int, changed: Int): String =
    if tried == 0 then "No tuning comparisons completed."
    else if changed == 0 then "No alternative was faster than the current choice."
    else s"$changed of $tried choices changed. They are kept for this device and taken from the next start on."

  private[scallama] def tryLoads(attempt: (Int, Int, AtomicBoolean) => (Int, Int)): (Int, Int) =
    val stopped = AtomicBoolean(false)
    val loads = (Slots +: More).zip(0 +: Slots +: More)
    loads.iterator.takeWhile(_ => !stopped.get).foldLeft((0, 0)) { case ((tried, changed), (slots, fewer)) =>
      val (of, taken) = attempt(slots, fewer, stopped)
      (tried + of, changed + taken)
    }

  /** The message for a load with more slots that failed: the reason, and the launcher's variable
    * if the vector module was the reason. Nothing is retried after this, so the message has to
    * name what the user can do.
    */
  private[scallama] def skipped(failed: Throwable, slots: Int, fewer: Int): Seq[String] =
    val why = s"With $slots slots the model could not be loaded here (${failed.getMessage}), so nothing was tried for more than $fewer requests together."
    failed match
      case _: VectorModule.Requirement =>
        Seq("", why, s"Start it again with SCALLAMA_VECTOR=1 to load the slots for more than $fewer requests together with the JVM's vector module.")
      case _ => Seq("", why)

  /** Compares the choices of a loaded engine for more than `fewer` requests together, up to its
    * number of slots, and keeps the faster variants. Returns how many choices were tested and how many
    * changed.
    */
  private def withSlots(engine: Engine, fewer: Int, say: String => Unit, stopped: AtomicBoolean): (Int, Int) =
    val choices = engine.tunables.filter(choice => choice.rows > fewer && choice.rows <= engine.parallel && choice.ways.sizeIs > 1)
    if fewer == 0 then say(s"${engine.modelName} on ${engine.backendName}")
    else
      say("")
      say(s"Loaded again with ${engine.parallel} slots, for more than $fewer requests together.")
    engine.denseSaid.foreach(say)
    engine.expertsSaid.foreach(say)
    if choices.isEmpty then (0, 0)
    else
      val stretches = choices.map(_.ways.size * 2 + 2).sum
      say(f"${choices.size} choices to compare while serving requests, about ${Math.ceil(stretches * (Settling + Counting) / 60e3)}%.0f minutes of continuous load after warm-up.")
      val most = choices.map(_.rows).max
      tryGroups(choices, warm(engine, most, say), stopped)((rows, of) => forRequests(engine, rows, of, say, () => stopped.set(true)))

  private[scallama] def tryGroups(choices: Seq[Tunable], ready: Boolean, stopped: AtomicBoolean)(attempt: (Int, Seq[Tunable]) => (Int, Int)): (Int, Int) =
    if !ready then
      stopped.set(true)
      (0, 0)
    else
      // Do not flush a rejected trial along with the winner of a later group.
      val groups = choices.groupBy(_.rows).toSeq.sortBy(_(0)).map((rows, of) => if stopped.get then (0, 0) else attempt(rows, of))
      (groups.map(_._1).sum, groups.map(_._2).sum)

  /** Lets `rows` requests generate with the current variants until the card has settled under load
    * (`settled`), and reports how long that took and how rate and temperature changed.
    *
    * Both have to be steady. The rate alone is not enough: a card that will throttle from heat is as
    * fast as a cool one until it reaches the temperature limit of the driver (llama3.2:1b on an RTX A4000
    * from 60 °C: no slower in the first half minute, a fifth slower after two). The temperature alone
    * is not enough either: the A4000 kept lowering its clock for two minutes after its temperature
    * had settled. A card that neither throttles nor heats up is ready after `2 * Window` runs.
    */
  private def warm(engine: Engine, rows: Int, say: String => Unit): Boolean =
    Using.resource(Work(engine, rows)) { work =>
      val began = System.nanoTime()
      // If the first runs cannot be counted, the requests do not all generate together here.
      @tailrec def on(seen: Vector[Stretch]): Vector[Stretch] =
        if seen.sizeIs >= MostWarming || settled(seen) || apart(seen) then seen else on(seen :+ Stretch(work.rate(), engine.temperature))
      val seen    = on(Vector.empty)
      val seconds = (System.nanoTime() - began) / 1e9
      val rates   = seen.flatMap(_.rate)
      val heat    = (seen.flatMap(_.degrees).headOption, seen.flatMap(_.degrees).lastOption) match
        case (Some(first), Some(last)) => s", the card from $first to $last °C"
        case _                         => ""
      say("")
      (rates.headOption, rates.lastOption) match
        case (Some(first), Some(last)) =>
          val went = f"$rows requests together made $first%.1f tokens a second at first and $last%.1f at the end (${(last / first - 1) * 100}%+.1f%%)$heat"
          if settled(seen) then say(f"The card stabilized after $seconds%.0f s: $went.")
          else say(f"The card had not settled after $seconds%.0f s ($went); no choices will be saved.")
        case _ => say(s"$rows requests could not be counted together during warm-up.")
      settled(seen)
    }

  /** Whether none of the first warm-up runs could be counted. Then the requests do not all
    * generate together, and warming up with them is pointless.
    */
  private[scallama] def apart(seen: Vector[Stretch]): Boolean = seen.sizeIs >= Uncounted && seen.forall(_.rate.isEmpty)

  /** One timed warm-up run: its tokens a second, if it could be counted, and the temperature after
    * it, if the device reports one.
    */
  private[scallama] final case class Stretch(rate: Option[Double], degrees: Option[Int])

  /** Whether the card has settled under load: the mean rate of the last `Window` runs is within
    * `Margin` of the `Window` runs before them, and their mean temperature, where the device reports it,
    * is less than a degree higher. Two runs in a row are not enough: on an RTX A4000 the rate fell
    * by a fifth over two minutes after the temperature had settled, half a percent from one run to the next,
    * with pauses of half a minute in which the clock did not change.
    */
  private[scallama] def settled(seen: Vector[Stretch]): Boolean =
    seen.sizeIs >= 2 * Window && {
      val (before, last) = seen.takeRight(2 * Window).splitAt(Window)
      def mean(of: Vector[Double]): Option[Double] = Option.when(of.nonEmpty)(of.sum / of.size)
      val rates = for was <- mean(before.flatMap(_.rate)); is <- mean(last.flatMap(_.rate)) yield Math.abs(is / was - 1) <= Margin
      val heat  = for was <- mean(before.flatMap(_.degrees).map(_.toDouble)); is <- mean(last.flatMap(_.degrees).map(_.toDouble)) yield is - was < 1
      rates.contains(true) && heat.forall(identity)
    }

  /** Compares the choices for `rows` requests together, one after the other, and reports what was
    * faster. Returns the numbers of choices tested and changed.
    */
  private def forRequests(engine: Engine, rows: Int, choices: Seq[Tunable], say: String => Unit, stop: () => Unit): (Int, Int) =
    Using.resource(Work(engine, rows)) { work =>
      trials(rows, choices, say, () => engine.trialReading, stop)(work.rate, engine.take, engine.keepTaken)
    }

  private[scallama] def trials(rows: Int, choices: Seq[Tunable], say: String => Unit,
                               read: () => TrialReading = () => TrialReading(), stop: () => Unit = () => ())(
      rate: () => Option[Double], take: (String, Int, String, Boolean) => Unit, keep: () => Unit,
  ): (Int, Int) = scala.util.boundary:
    // A run that could not be counted is repeated once; after that there is no figure.
    def counted(): Option[Double] = rate().orElse(rate())
    def rateWith(choice: Tunable, way: String): Option[Double] =
      take(choice.what, rows, way, true)
      counted()
    /** Compares each of `ways` with the current variant. Every variant runs between two runs of
      * the current one and is divided by their mean (or by the one that could be counted),
      * because even a settled card drifts by more than some variants differ.
      */
    def gains(choice: Tunable, ways: Seq[String], earlier: Option[Double]): Tried =
      TrialReading.checked(read)(series(choice, ways)) { t =>
        t.stood.size != ways.size + 1 || Comparison.unstable(t.stood) ||
          t.gains.exists((_, g) => g.isEmpty || Comparison.unstable(earlier.toSeq ++ g))
      }
    def series(choice: Tunable, ways: Seq[String]): Tried =
      val opening = rateWith(choice, choice.chosen)
      val (_, seen, stood) = ways.foldLeft((opening, Vector.empty[(String, Option[Double])], opening.toVector)) { case ((before, seen, stood), way) =>
        val made   = rateWith(choice, way)
        val after  = rateWith(choice, choice.chosen)
        val stands = Seq(before, after).flatten
        (after, seen :+ (way -> made.filter(_ => stands.nonEmpty).map(_ / (stands.sum / stands.size))), stood ++ after)
      }
      Tried(seen, stood)
    def percent(ratio: Double): String = f"${ratio * 100}%.1f%%"
    def gain(ratio: Double): String    = f"${(ratio - 1) * 100}%+.1f%%"
    say("")
    say(s"$rows requests together:")
    if counted().isEmpty then
      say("  they do not generate together here (too little memory for as many slots), so nothing was tried")
      (0, 0)
    else
      // The counted runs of the current variants for this many requests, one group for each test of a choice.
      val (_, taken) = keptInTurn(choices.zipWithIndex, (Vector.empty[Seq[Double]], Vector.empty[Tunable]), keep) { case ((runs, taken), (choice, index)) =>
        def attempt(ways: Seq[String], earlier: Option[Double] = None) =
          try gains(choice, ways, earlier)
          catch case e: TrialReading.Disturbed =>
            say(s"Stopped tuning $rows requests after two attempts because ${e.getMessage}. The last trial was not saved.")
            stop()
            scala.util.boundary.break(index -> taken.size)
        val tried = attempt(choice.ways.filter(_ != choice.chosen))
        val first = threshold(runs :+ tried.stood)
        // A variant that was faster is tested again: one run is not enough to say so.
        val best   = tried.gains.collect { case (way, Some(gain)) => (way, gain) }.maxByOption(_(1)).filter(_(1) > 1 + first)
        val again  = best.map((way, gain) => attempt(Seq(way), Some(gain)))
        val seen   = runs :+ tried.stood :++ again.map(_.stood)
        val second = threshold(seen)
        val reread = again.map(_.gains.head(1))
        val faster = for (way, _) <- best; ratio <- reread.flatten if ratio > 1 + second yield way
        faster.foreach(way => take(choice.what, rows, way, false))
        // Report every tested variant, or a user could not tell one that lost from one that was not tested.
        val said = tried.gains.map((way, ratio) => ratio.fold(s"$way not counted")(ratio => s"$way ${gain(ratio)}"))
        say(s"  ${choice.what}, beside ${choice.chosen} (its stretches ${percent(scatter(tried.stood))} apart at most, margin ${percent(first)}): " + said.mkString(", "))
        for (way, _) <- best; ratio <- reread do
          say(s"    $way ${if faster.isDefined then "is taken" else "is not taken"} (${ratio.fold("not counted")(gain)} the second time, margin ${percent(second)})")
        (seen, taken ++ faster.map(_ => choice))
      }
      if taken.isEmpty then say("  no alternative was faster than the current choice")
      (choices.size, taken.size)

  /** Tests `choices` in turn, starting with the state `from`, and saves after each of them: if the
    * user or a failure stops `tune` part way, the results up to there are kept.
    */
  private[scallama] def keptInTurn[C, S](choices: Seq[C], from: S, keep: () => Unit)(attempt: (S, C) => S): S =
    choices.foldLeft(from) { (state, choice) =>
      val next = attempt(state, choice)
      keep()
      next
    }

  /** The result of testing one choice: the speed of each variant relative to the current one, or nothing
    * where it could not be counted, and the rates of the current variant's runs, in order.
    */
  private final case class Tried(gains: Seq[(String, Option[Double])], stood: Seq[Double])

  /** How much neighbouring runs of the current variant differed, and the margin a new variant has to
    * beat. The engine's own comparison while it serves (`cuda.Comparing`) uses the same rule.
    */
  export Comparison.{scatter, threshold}

  /** The engine's totals over its passes: their number, the sequences and rows in them, and the
    * nanoseconds they took.
    */
  private final case class Counted(passes: Long, seqs: Long, rows: Long, nanos: Long):
    def -(other: Counted): Counted = Counted(passes - other.passes, seqs - other.seqs, rows - other.rows, nanos - other.nanos)
    def +(other: Counted): Counted = Counted(passes + other.passes, seqs + other.seqs, rows + other.rows, nanos + other.nanos)

    /** For the difference of two totals: whether every pass had one row of each of `requests`
      * sequences, so that all of them generated the whole time. (A round cut off before its first
      * pass counts as whole; the run as a whole needs at least one pass.)
      */
    def whole(requests: Int): Boolean = seqs == requests * passes && rows == seqs

  /** `rows` requests that generate together, one timed run after the other.
    *
    * A run consists of rounds of new requests with short prompts, so that all runs are alike: requests
    * that simply continued would be further into their context, and slower, with every run. A round
    * ends when its requests are half way through their context. If one reached the end it would
    * stop and leave fewer requests, and how soon that happens depends on the card (qwen3:0.6b makes
    * 1,000 tokens a request in three seconds on an RTX A4000). Rounds follow each other
    * without a pause, so that a card at its power limit stays there.
    */
  private final class Work(engine: Engine, rows: Int) extends AutoCloseable:
    private val seeds = AtomicInteger(0)
    private val pool  = Executors.newFixedThreadPool(rows)
    private object Over extends RuntimeException("the round is over")

    /** The most passes counted in a round. Each makes one token for every request. */
    private val lap = engine.contextSize / 2

    private def counted: Counted =
      val m = engine.metrics
      Counted(m.passes.sum(), m.passSeqs.sum(), m.passRows.sum(), m.passNanos.sum())

    /** Total tokens a second while all requests generate: waits `Settling` for the variant set last to
      * take effect, then counts for `Counting`. It uses the passes and the time they took, which is exact;
      * counting tokens over a few seconds would be off by about one for every request. Nothing if not all
      * requests generated the whole time.
      */
    def rate(): Option[Double] =
      val settled = System.nanoTime() + Settling * 1_000_000L
      @tailrec def settle(): Unit = if System.nanoTime() < settled then { round(settled - System.nanoTime()): Unit; settle() }
      // Adds up rounds until `Counting` has passed. One round that is not whole makes the result useless.
      @tailrec def count(sum: Counted, left: Long): Option[Counted] =
        if left <= 0 then Some(sum)
        else
          round(left) match
            case Some((made, took)) => count(sum + made, left - took)
            case None               => None
      settle()
      count(Counted(0, 0, 0, 0), Counting * 1_000_000L).filter(_.passes > 0).map(sum => sum.seqs / (sum.nanos / 1e9))

    /** One round. It is counted once all of its requests have begun to generate, for `window`
      * nanoseconds or `lap` passes, whichever comes first. Returns the totals and the nanoseconds that
      * took, if all requests generated the whole time.
      */
    private def round(window: Long): Option[(Counted, Long)] =
      val over  = AtomicBoolean(false)
      val begun = CountDownLatch(rows)
      val asked = Seq.fill(rows)(pool.submit[Unit] { () =>
        val first = AtomicBoolean(true)
        // The exception ends the request when the round is over. Any other failure shows in the count.
        Try(engine.complete(Bench.request(Bench.PromptWords, 50_000 + seeds.incrementAndGet(), Int.MaxValue)) { _ =>
          if first.getAndSet(false) then begun.countDown()
          if over.get then throw Over
        }): Unit
      })
      val all   = begun.await(Beginning, TimeUnit.MILLISECONDS)
      val from  = counted
      val start = System.nanoTime()
      @tailrec def until(): Unit =
        if all && System.nanoTime() - start < window && engine.metrics.passes.sum() - from.passes < lap then
          Thread.sleep(1)
          until()
      until()
      val made = counted - from
      val took = System.nanoTime() - start
      over.set(true)
      asked.foreach(_.get())
      Option.when(all && made.whole(rows))((made, took))

    def close(): Unit = pool.shutdown()

  /** Slots of the first load: as many requests as one launch of the kernels for a few rows can
    * take.
    */
  private[scallama] val Slots = model.CheckStates.Rows

  /** Numbers of requests above `Slots` for which the model is loaded again with as many slots. For
    * sixteen the route of the batch is compared: one launch of the tiles for a few rows, two of eight
    * rows, the tensor cores for batches, or cuBLAS.
    */
  private val More = Seq(16)

  /** After so many warm-up runs without a count, the requests are taken not to generate together. */
  private val Uncounted = 2

  /** The longest context a model is loaded with. A round needs half of it (`Work.lap`), and the memory the slots do
    * not take is left for the weights.
    */
  private[scallama] inline val Context = 1024

  /** Milliseconds from sending the requests until counting begins, and milliseconds of counting. In the
    * first the prompts are read, the engine submits passes to the device in advance again, and a card at
    * its power limit settles its clock.
    */
  private val Settling = 1000L
  private val Counting = 2000L

  /** Milliseconds in which all requests of a round must have begun to generate; otherwise they are
    * taken not to generate together here.
    */
  private val Beginning = 10_000L

  /** How close two groups of runs must be for a settled card: the margin of the comparison (`Comparison.Margin`). */
  private val Margin = Comparison.Margin

  /** Runs in one of the two groups that are compared to see whether the card has settled, and the most
    * warm-up runs it gets: five minutes.
    */
  private[scallama] val Window = 5
  private val MostWarming = 100
