package scallama

import scallama.backend.{Measuring, Tunable}
import java.util.concurrent.{CountDownLatch, Executors, TimeUnit}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger}
import scala.annotation.tailrec
import scala.util.{Try, Using}

/** Tries at work what the backend chose at load, and keeps what is faster.
  *
  * A backend chooses among its ways to compute by a short measurement when a model is
  * loaded. For the products of a few rows, which are what several requests together
  * cost, that measurement can be wrong: a card throttled by its power limit lowers its
  * clock for what draws more, so the fastest way in a burst need not be the fastest in a
  * pass, and presets taken from one such card were up to 7% behind on that card itself
  * (`docs/performance.md`). What a burst cannot see is seen here. As many requests
  * generate together as a choice is for, one stretch of a few seconds after the other
  * without a pause, each stretch with another way, and the tokens of each are counted
  * while all of them generate; the way that makes the most is kept. That takes minutes
  * where the measurement at load takes a second, so it is something a user asks for
  * (`scallama tune`), once for a model on a device; what it finds is kept with what is
  * measured at load and taken from the next start on. It is the one command that changes
  * what is kept: it also measures everything at load anew (`Measuring.Anew`), where
  * `scallama bench` only reports.
  *
  * Nothing is counted before the card is at work (`warm`): a card that has worked for
  * seconds ranks the ways as a cooled one does, and those that are tried first would be
  * judged by it (llama3.2:1b on an RTX A4000: two requests 2% faster with four warps on a
  * row in the first half minute, 8% slower at work). One choice at a time is tried, the others standing as they are: the
  * matrices of one format and width, for one number of requests. A way is taken if it made
  * more than what stands by more than two neighbouring stretches of what stands have
  * differed for as many requests, and by at least `Margin`, twice: on qwen3:0.6b on an RTX
  * A4000 they differed by up to 16% with two requests and 2.7% with three, and a margin of
  * 1% took what was not faster; on llama3.2:1b by 1.4% at most. The largest difference so
  * far stands for the rest of a number of requests: the stretches of one choice that
  * happen to agree say nothing of those of the next. A stretch
  * that could not be counted is taken again once, and a way that has no count is never
  * taken.
  *
  * The choices for up to eight requests are tried in a load of the model with eight slots.
  * Those for more, where the batch of the requests is no longer what one launch of the
  * kernels for a few rows takes and the route of the batch is the choice (sixteen requests
  * on qwen3:0.6b on an RTX A4000 were 5.8% behind the best route forced), are tried in a
  * load with as many slots as requests, after the first: it takes what the first measured
  * and changed. A model whose slots do not fit beside it is said to be so and left there.
  */
object Tune:
  /** `tune` measures a backend's choices at work on a GPU; the CPU backend has none, so
    * it refuses before loading a model.
    */
  val CpuRefusal = "Tune measures a backend's choices at work, and the CPU backend has none to try. Run it on a GPU with --backend cuda (the default), or use bench to report."

  /** Loads `model`, tries its choices at work and says what it did: those for up to
    * `Slots` requests together, then those for each of `More` in a load of the model with
    * as many slots, where they fit.
    */
  def run(model: String, options: EngineOptions, say: String => Unit = println): Unit =
    if options.device == Device.Cpu then throw UsageError(CpuRefusal)
    if options.draftModel.isDefined then throw UsageError(Messages.tuneDraft)
    if options.assistantModel.isDefined then throw UsageError(Messages.tuneAssistant)
    val forcedRows = Seq("SCALLAMA_ROW_WARPS", "SCALLAMA_ROW_TILES").exists(name => sys.env.get(name).flatMap(_.toIntOption).isDefined)
    if forcedRows || sys.env.get("SCALLAMA_POWER_LIMIT").exists(_.nonEmpty) then
      throw UsageError("Unset SCALLAMA_POWER_LIMIT, SCALLAMA_ROW_WARPS and SCALLAMA_ROW_TILES before tuning. The saved choices apply to ordinary CUDA starts.")
    val loads = (Slots +: More).zip(0 +: Slots +: More)
    val (tried, changed) = loads.foldLeft((0, 0)) { case ((tried, changed), (slots, fewer)) =>
      def load(): Engine =
        Engine.load(model, options.copy(measuring = if fewer == 0 then Measuring.Anew else Measuring.AsKept, parallel = slots, contextSize = Math.min(options.contextSize, Context), adapting = false))
      def counted(engine: Engine): (Int, Int) =
        val (of, taken) = Using.resource(engine) { opened =>
          if fewer == 0 then Messages.sharingSaid(opened).foreach(say)
          withSlots(opened, fewer, say)
        }
        (tried + of, changed + taken)
      // The first load is the model's own; one with more slots may not fit beside it.
      if fewer == 0 then counted(load())
      else
        Try(load()).fold(
          failed =>
            skipped(failed, slots, fewer).foreach(say)
            (tried, changed),
          counted,
        )
    }
    say("")
    say(
      if tried == 0 then "Nothing that was chosen for this model on this device can be tried at work."
      else if changed == 0 then "Nothing was faster at work than what was chosen."
      else s"$changed of $tried choices changed. They are kept for this device and taken from the next start on.",
    )

  /** What a load with more slots says when it could not be tried: why, and where the vector
    * module was the reason, the launcher's variable. This catch has no retry to follow it, so
    * it must name what the user can do instead.
    */
  private[scallama] def skipped(failed: Throwable, slots: Int, fewer: Int): Seq[String] =
    val why = s"With $slots slots the model could not be loaded here (${failed.getMessage}), so nothing was tried for more than $fewer requests together."
    failed match
      case _: VectorModule.Requirement =>
        Seq("", why, s"Start it again with SCALLAMA_VECTOR=1 to load the slots for more than $fewer requests together with the JVM's vector module.")
      case _ => Seq("", why)

  /** Tries the choices of a loaded engine for more than `fewer` requests together, up to as
    * many as it has slots, and keeps what was faster: how many were tried, and how many of
    * them changed.
    */
  private def withSlots(engine: Engine, fewer: Int, say: String => Unit): (Int, Int) =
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
      say(f"${choices.size} choices to try at work, about ${Math.ceil(stretches * (Settling + Counting) / 60e3)}%.0f minutes once the card is at work, in which it works without a pause.")
      val most = choices.map(_.rows).max
      if !warm(engine, most, say) then
        say(s"  so they do not generate together here (too little memory for as many slots), and nothing was tried for them")
        (0, 0)
      else
        tryGroups(choices)((rows, of) => forRequests(engine, rows, of, say))

  private[scallama] def tryGroups(choices: Seq[Tunable])(attempt: (Int, Seq[Tunable]) => (Int, Int)): (Int, Int) =
    val groups = choices.groupBy(_.rows).toSeq.sortBy(_(0)).map((rows, of) => attempt(rows, of))
    (groups.map(_._1).sum, groups.map(_._2).sum)

  /** Has `rows` requests generate with what stands until the card is at work, and says how
    * long that took and how the rate and the temperature went. The card is at work when
    * both have stopped moving (`settled`). The rate alone is not enough: a card that its
    * heat will throttle makes as much as a cool one until it reaches the temperature the driver
    * holds it at (llama3.2:1b on an RTX A4000 from 60 °C: no less in the first half
    * minute, a fifth less after two). The temperature alone is not enough either: the
    * A4000 went on lowering its clock for two minutes after its temperature had settled. A
    * card that nothing throttles and that does not heat is there at once and pays `2 * Window`
    * stretches.
    */
  private def warm(engine: Engine, rows: Int, say: String => Unit): Boolean =
    Using.resource(Work(engine, rows)) { work =>
      val began = System.nanoTime()
      // Requests that are not counted in the first stretches do not generate together here.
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
          if settled(seen) then say(f"The card was at work after $seconds%.0f s: $went.")
          else say(f"The card had not settled after $seconds%.0f s ($went); the choices are tried on it as it is.")
        case _ => say(s"$rows requests could not be counted together while the card was brought to work.")
      rates.nonEmpty
    }

  /** Whether the first stretches of the warming have all not been counted: then the
    * requests do not all generate together, and the card is not brought to work with them.
    */
  private[scallama] def apart(seen: Vector[Stretch]): Boolean = seen.sizeIs >= Uncounted && seen.forall(_.rate.isEmpty)

  /** A stretch of the warming: what it made, if it could be counted, and the temperature
    * after it, if the device says it.
    */
  private[scallama] final case class Stretch(rate: Option[Double], degrees: Option[Int])

  /** Whether the card is at work: the mean rate of the last `Window` stretches is within
    * `Margin` of that of the `Window` before them, and their mean temperature, where the
    * device says it, is less than a degree above. Two stretches in a row are not enough: on
    * an RTX A4000 the rate fell by a fifth over two minutes after the temperature had
    * settled, half a percent from one stretch to the next, with pauses of half a minute in
    * which the clock stood.
    */
  private[scallama] def settled(seen: Vector[Stretch]): Boolean =
    seen.sizeIs >= 2 * Window && {
      val (before, last) = seen.takeRight(2 * Window).splitAt(Window)
      def mean(of: Vector[Double]): Option[Double] = Option.when(of.nonEmpty)(of.sum / of.size)
      val rates = for was <- mean(before.flatMap(_.rate)); is <- mean(last.flatMap(_.rate)) yield Math.abs(is / was - 1) <= Margin
      val heat  = for was <- mean(before.flatMap(_.degrees).map(_.toDouble)); is <- mean(last.flatMap(_.degrees).map(_.toDouble)) yield is - was < 1
      rates.contains(true) && heat.forall(identity)
    }

  /** Tries the choices for `rows` requests together, one after the other, and says what
    * was faster. Returns the numbers of choices tried and changed.
    */
  private def forRequests(engine: Engine, rows: Int, choices: Seq[Tunable], say: String => Unit): (Int, Int) =
    Using.resource(Work(engine, rows)) { work =>
      trials(rows, choices, say)(work.rate, engine.take, engine.keepTaken)
    }

  private[scallama] def trials(rows: Int, choices: Seq[Tunable], say: String => Unit)(
      rate: () => Option[Double], take: (String, Int, String, Boolean) => Unit, keep: () => Unit,
  ): (Int, Int) =
    // A stretch that could not be counted is taken again once; then there is no figure.
    def counted(): Option[Double] = rate().orElse(rate())
    def rateWith(choice: Tunable, way: String): Option[Double] =
      take(choice.what, rows, way, true)
      counted()
    /** Each of `ways` against what stands. Every way is counted between two stretches of
      * what stands and held against their mean (or the one of them that was counted): the
      * card is at work, but it still drifts by more than some ways differ by.
      */
    def gains(choice: Tunable, ways: Seq[String]): Tried =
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
      // The runs of what stands that were counted for these requests, one for each time a choice was tried.
      val (_, taken) = keptInTurn(choices, (Vector.empty[Seq[Double]], Vector.empty[Tunable]), keep) { case ((runs, taken), choice) =>
        val tried = gains(choice, choice.ways.filter(_ != choice.chosen))
        val first = threshold(runs :+ tried.stood)
        // And once more, if it was faster: one stretch is not enough to say so.
        val best   = tried.gains.collect { case (way, Some(gain)) => (way, gain) }.maxByOption(_(1)).filter(_(1) > 1 + first)
        val again  = best.map((way, _) => gains(choice, Seq(way)))
        val seen   = runs :+ tried.stood :++ again.map(_.stood)
        val second = threshold(seen)
        val reread = again.map(_.gains.head(1))
        val faster = for (way, _) <- best; ratio <- reread.flatten if ratio > 1 + second yield way
        faster.foreach(way => take(choice.what, rows, way, false))
        // Everything that was tried is said, beside what stands: what was not tried cannot be told from what lost.
        val said = tried.gains.map((way, ratio) => ratio.fold(s"$way not counted")(ratio => s"$way ${gain(ratio)}"))
        say(s"  ${choice.what}, beside ${choice.chosen} (its stretches ${percent(scatter(tried.stood))} apart at most, margin ${percent(first)}): " + said.mkString(", "))
        for (way, _) <- best; ratio <- reread do
          say(s"    $way ${if faster.isDefined then "is taken" else "is not taken"} (${ratio.fold("not counted")(gain)} the second time, margin ${percent(second)})")
        (seen, taken ++ faster.map(_ => choice))
      }
      if taken.isEmpty then say("  nothing that was tried was faster than what stands")
      (choices.size, taken.size)

  /** Tries `choices` in turn from `from`, and keeps what was taken after each of them: a tune
    * stopped part way, by the user or by a failure, has kept what it found up to there. (Until
    * 26 November 2026 it was kept once, after all the choices of a load: a tune of sixteen
    * minutes stopped at minute fourteen kept nothing.)
    */
  private[scallama] def keptInTurn[C, S](choices: Seq[C], from: S, keep: () => Unit)(attempt: (S, C) => S): S =
    choices.foldLeft(from) { (state, choice) =>
      val next = attempt(state, choice)
      keep()
      next
    }

  /** What was tried for a choice: what each way made of what stands, or nothing where that
    * could not be counted, and what the stretches of what stands made, in turn.
    */
  private final case class Tried(gains: Seq[(String, Option[Double])], stood: Seq[Double])

  /** How far apart neighbouring stretches of what stands were, and the margin a way has to
    * beat after runs of them: the rule the engine's own comparison at work keeps as well.
    */
  export Comparison.{scatter, threshold}

  /** What the engine has counted of its passes: how many, the sequences and the rows they
    * took, and the nanoseconds they took.
    */
  private final case class Counted(passes: Long, seqs: Long, rows: Long, nanos: Long):
    def -(other: Counted): Counted = Counted(passes - other.passes, seqs - other.seqs, rows - other.rows, nanos - other.nanos)
    def +(other: Counted): Counted = Counted(passes + other.passes, seqs + other.seqs, rows + other.rows, nanos + other.nanos)

    /** Whether, as a difference, every pass took one row of each of `requests` sequences:
      * all of them generated all that time. (A round that the end of its stretch left no
      * pass is whole; the stretch needs some.)
      */
    def whole(requests: Int): Boolean = seqs == requests * passes && rows == seqs

  /** `rows` requests generating together, a stretch at a time. A stretch is rounds of new
    * requests after short prompts, so that one is like the other: a request that went on
    * would be further into its context with every stretch, and slower for that. A round
    * ends when its requests are half way through their context, and the next begins: one
    * request that reached the end would end and leave the others fewer, and how many tokens
    * a stretch makes is the card's doing (qwen3:0.6b makes 1,000 a request in three seconds
    * on an RTX A4000). The rounds follow each other without a pause, so that a card at its
    * power limit stays there.
    */
  private final class Work(engine: Engine, rows: Int) extends AutoCloseable:
    private val seeds = AtomicInteger(0)
    private val pool  = Executors.newFixedThreadPool(rows)
    private object Over extends RuntimeException("the round is over")

    /** The passes a round is counted for at most: each of them a token of every request. */
    private val lap = engine.contextSize / 2

    private def counted: Counted =
      val m = engine.metrics
      Counted(m.passes.sum(), m.passSeqs.sum(), m.passRows.sum(), m.passNanos.sum())

    /** Tokens a second in total, counted while all of the requests generate: after
      * `Settling`, in which what was taken last settles, for `Counting`. They are counted
      * by the passes and the time those took, which is exact where a count of tokens over a
      * few seconds is a token more or less for every request. Nothing if not all of them
      * generated all that time.
      */
    def rate(): Option[Double] =
      val settled = System.nanoTime() + Settling * 1_000_000L
      @tailrec def settle(): Unit = if System.nanoTime() < settled then { round(settled - System.nanoTime()): Unit; settle() }
      // The rounds that are counted, until `Counting` has been: a round that was not whole leaves nothing.
      @tailrec def count(sum: Counted, left: Long): Option[Counted] =
        if left <= 0 then Some(sum)
        else
          round(left) match
            case Some((made, took)) => count(sum + made, left - took)
            case None               => None
      settle()
      count(Counted(0, 0, 0, 0), Counting * 1_000_000L).filter(_.passes > 0).map(sum => sum.seqs / (sum.nanos / 1e9))

    /** One round, counted from when all of its requests have begun to generate for
      * `window` nanoseconds or `lap` passes, whichever comes first: what was counted and
      * the nanoseconds that took, if all of them generated all that time.
      */
    private def round(window: Long): Option[(Counted, Long)] =
      val over  = AtomicBoolean(false)
      val begun = CountDownLatch(rows)
      val asked = Seq.fill(rows)(pool.submit[Unit] { () =>
        val first = AtomicBoolean(true)
        // A request ends because the round is over, and nothing else matters here.
        Try(engine.complete(Bench.request(24, 50_000 + seeds.incrementAndGet(), Int.MaxValue)) { _ =>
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

  /** The slots a model is loaded with, unless more are asked for: as many requests as
    * the products of a few rows take in one launch of their row-wise kernels.
    */
  private val Slots = 8

  /** The numbers of requests together beyond `Slots` that the model is loaded again for,
    * with as many slots: sixteen, whose batch has its route tried at work (one launch of the
    * tiles for a few rows, two of eight rows, the tensor cores for batches or cuBLAS).
    */
  private val More = Seq(16)

  /** The stretches of the warming that, all of them not counted, say that the requests do
    * not generate together.
    */
  private val Uncounted = 2

  /** The context a model is loaded with at most: a round needs half of it (`Work.lap`), and
    * what the slots do not take is left for the weights.
    */
  private val Context = 1024

  /** From asking the requests, the milliseconds until tokens are counted: the prompts are
    * read, the device is given its passes ahead again, and a card at its power limit has
    * settled its clock. And the milliseconds they are counted for.
    */
  private val Settling = 1000L
  private val Counting = 2000L

  /** The milliseconds within which the requests of a round have all begun to generate, or
    * they do not generate together here.
    */
  private val Beginning = 10_000L

  /** How close two windows of stretches are when the card is at work: the margin of the
    * comparison (`Comparison.Margin`).
    */
  private val Margin = Comparison.Margin

  /** The stretches of a window in which the card is seen to be at work, and the most
    * stretches it is given to get there: five minutes.
    */
  private[scallama] val Window = 5
  private val MostWarming = 100
