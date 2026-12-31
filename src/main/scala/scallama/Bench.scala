package scallama

import scallama.backend.{EarlyLaunches, MeasureMode}
import scallama.sampling.SamplingParams
import java.util.concurrent.Executors
import scala.util.{Random, Using}

/** The figures of one model on one device: what the backend measured when it chose how to
  * compute, and how fast the model reads prompts and generates text. One command and one
  * page, so that a new device can be judged without knowing where to look.
  */
object Bench:
  private val Words = "river engine forest star valley bridge market window garden signal history method copper harbor winter letter".split(' ')

  // Start generation with a short prompt. The length is chosen, not measured.
  private inline val PromptWords = 24

  final case class Workload(tokens: Int = 200, requests: Seq[Int] = Seq(2, 4, 8, 16, 32), runs: Int = 2)

  private[scallama] final case class Rates(low: Double, high: Double, median: Double):
    def scatter: String =
      val spread = if high > 0 then 100 * (high - low) / high else 0.0
      f"low $low%.2f high $high%.2f spread $spread%.3f%% median $median%.2f"

  private[scallama] def rates(samples: Seq[Double]): Rates =
    // Keep the same two decimals that the individual run lines show, including how a tie at
    // half a hundredth is rounded.
    val sorted = samples.map(rate => math.round(rate * 100)).sorted
    val middle = sorted((sorted.size - 1) / 2) + sorted(sorted.size / 2)
    Rates(sorted.head / 100.0, sorted.last / 100.0, ((middle + 1) / 2) / 100.0)

  /** Use a distinct seed at the start so requests do not reuse a long common prefix. */
  private def text(words: Int, seed: Int): String =
    val random = new Random(seed)
    s"Notes $seed: " + Seq.fill(words)(Words(random.nextInt(Words.length))).mkString(" ")

  /** A request for `tokens` tokens after a text of about `words`. The text shares no
    * beginning with an earlier request when `seed` is different. The request goes on past
    * the point where the model would end: a request that ended would leave fewer requests
    * generating together, which would be another figure.
    */
  def request(words: Int, seed: Int, tokens: Int): CompletionRequest =
    CompletionRequest(Prompt.Raw(text(words, seed)), SamplingParams.Greedy, tokens, pastEnd = true)

  /** Loads `model` and prints the report. The backend times every choice it could make,
    * leaving saved routes alone. A separate draft comparison follows the report.
    */
  def run(model: String, options: EngineOptions, say: String => Unit = println, workload: Workload = Workload(), compareAsFits: Boolean = false): Unit =
    val (last, standalone) = Using.resource(Engine.load(model, options.copy(measuring = MeasureMode.ForReport))) { engine =>
      def complete(request: CompletionRequest): CompletionResult =
        engine.complete(request)().fold(r => throw IllegalStateException(r.message), identity)

      // A word can take several tokens. Check the prompt's actual token count against the slot
      // before the timer starts, shortening only the input. Every generation still measures
      // the requested count.
      lazy val extensionNotice = say(s"Some requests run past the ${engine.slotContext}-token slot. Their timings include making room for new tokens.")
      def fits(r: CompletionRequest): Boolean =
        val tokens = engine.promptLength(r.prompt).fold(e => throw IllegalStateException(e.message), identity)
        if tokens.toLong + r.maxTokens <= engine.slotContext then true
        else if engine.beyondContext then
          extensionNotice
          true
        else false
      def fitting(words: Int, seed: Int, tokens: Int): CompletionRequest =
        Iterator.iterate(words)(_ / 2).takeWhile(_ > 0).map(request(_, seed, tokens)).find(fits).getOrElse {
          throw IllegalArgumentException(s"The benchmark prompt and $tokens generated tokens cannot fit in ${engine.slotContext} positions. Reduce --tokens or increase --context.")
        }
      def generation(seed: Int) = fitting(PromptWords, seed, workload.tokens)
      def generate(input: CompletionRequest): CompletionResult =
        val result = complete(input)
        require(result.completionTokens == workload.tokens,
          s"requested ${workload.tokens} tokens but generated ${result.completionTokens}. Choose a context large enough for the prompt and answer.")
        result

      say(s"${engine.modelName} on ${engine.backendName}")
      say(s"Model weights: ${engine.weightBytes} bytes")
      engine.backendDescription.foreach(say)
      engine.denseSaid.foreach(say)
      engine.expertsSaid.foreach(say)
      Messages.sharingSaid(engine).foreach(say)

      say("")
      say("Reading a prompt (each length twice, with different text):")
      complete(fitting(64, 0, 1)) // the first pass of a process is slower
      val reading = for
        words <- Seq(16, 64, 256, 1024) if words + 16 < engine.slotContext
        pair = (1 to 2).map(i => request(words, 100 * words + i, 1))
        if pair.forall(fits)
      yield
        val runs = pair.map(complete)
        val rate = rates(runs.map(r => r.promptTokens / r.promptMillis * 1000))
        say(f"  ${runs.head.promptTokens}%5d tokens: " + runs.map(r => f"${r.promptMillis}%7.1f ms").mkString("  ") + f"   ${rate.high}%7.0f tokens/s  ${rate.scatter}")
        rate

      say("")
      say(s"Generating ${workload.tokens} tokens:")
      val warm = generate(generation(7001)).tokensPerSecond
      say(f"  run 1: $warm%7.1f tokens/s  (the first run of a process includes warming up)")
      val second = generate(generation(7002)).tokensPerSecond
      say(f"  run 2: $second%7.1f tokens/s")
      val third = generate(generation(7003)).tokensPerSecond
      val steady = rates(Seq(second, third))
      say(f"  run 3: $third%7.1f tokens/s  kept ${steady.median}%.1f  ${steady.scatter}")

      say("")
      say(s"Generating for several requests at once, ${workload.tokens} tokens each:")
      val together = for count <- workload.requests.filter(_ <= engine.parallel) yield
        Using.resource(Executors.newFixedThreadPool(count)) { pool =>
          val runs = (0 until workload.runs).map { run =>
            val firstSeed = 9000 + (run * engine.parallel + count) * engine.parallel
            val inputs = (1 to count).map(i => generation(firstSeed + i))
            val started = System.nanoTime()
            val results = inputs.map(input => pool.submit(() => generate(input))).map(_.get())
            results.map(_.completionTokens.toLong).sum / ((System.nanoTime() - started) / 1e9)
          }
          for (sample, index) <- runs.zipWithIndex do
            val shown = math.round(sample * 100) / 100.0
            say(f"    $count requests run ${index + 1}: $shown%.2f tokens/s")
          val rate = rates(runs)
          say(f"  $count requests: ${rate.high}%7.1f tokens/s in total  ${rate.scatter}")
          count -> rate
        }

      say("")
      engine.backendAfterWork.foreach(say)
      engine.metrics.occupancy.expertCache.filter(_.splitUses > 0).foreach { u =>
        say(f"Expert routing served ${u.residentUses} resident uses (${100 * u.hitRatio}%.1f%%), ${u.cpuUses} CPU and ${u.streamedUses} by foreground upload (${u.admitted} experts admitted). Decode served ${u.decodeResident}/${u.decodeUses} on the card. Background uploads completed ${u.promotedBytes} bytes.")
      }
      earlyPassesLine(engine.backendEarlyPasses).foreach(say)
      // The answer last of all and in one line, so that it is not lost above the tables.
      say("")
      engine.assistantLeftOut.foreach(why => say(s"No draft comparison. $why"))
      draftsSaid(engine).foreach(say)
      (summary(reading, steady, together), engine.assistantMode == EngineLoader.DraftMode.Standalone.label)
    }
    if standalone && options.device != Device.Cpu then
      options.draftModel.foreach(name => DraftBench.run(model, name, options.copy(contextAsFits = compareAsFits), say))
    say(last)

  /** What the generation figures include besides plain decoding, which only a user adds: a
    * draft model or an assistant that was named, or prompt lookup forced by its variable.
    */
  private def draftsSaid(engine: Engine): Option[String] =
    val from =
      if engine.promptLookup then Some("prompt lookup, which SCALLAMA_LOOKUP=1 forces")
      else Option.when(engine.speculating)("the draft model or assistant that was named")
    from.map(source => s"Generation was timed with drafts, not as plain decoding: ${engine.metrics.acceptedDrafts.sum()} of ${engine.metrics.completionTokens.sum()} tokens came from $source. Bench text repeats itself, so other text can gain less, and runs differ with the drafts that were right.")

  /** The summary line: the kept figures and the spread of the runs behind each. */
  private[scallama] def summary(reading: Seq[Rates], single: Rates, together: Seq[(Int, Rates)]): String =
    val widest = together.maxByOption(_._1)
    val fastest = reading.maxByOption(_.median)
    val figures = Seq(f"one request ${single.median}%.1f tokens/s") ++
      widest.map((count, rate) => f"$count requests ${rate.median}%.1f tokens/s in total") ++
      fastest.map(r => f"prompts read at up to ${r.median}%.0f tokens/s")
    val scatter = Seq(single.scatter) ++ widest.map(_._2.scatter) ++ fastest.map(_.scatter)
    "In short: " + figures.mkString(", ") + "  (" + scatter.mkString("; ") + ")"

  /** One line on the passes that were launched early, before the host reached them, and how many
    * of those had to be run again. None where the backend does not count them.
    */
  private[scallama] def earlyPassesLine(passes: Option[EarlyLaunches]): Option[String] =
    passes.map(seen => s"Passes launched ahead of the host: ${seen.launched} launched ahead, ${seen.repeated} had to be run again")
