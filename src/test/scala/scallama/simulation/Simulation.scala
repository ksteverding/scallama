package scallama.simulation

import scallama.backend.{KvCacheType, MemoryFault}
import scallama.cuda.DealtTrials
import scallama.*
import scallama.gguf.{Dequant, GgufFile}
import scallama.properties.Draw
import scallama.sampling.{JsonGrammar, SamplingParams}
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.Path
import java.util.concurrent.{Executors, TimeUnit}
import java.util.concurrent.atomic.LongAdder
import scala.concurrent.{Await, ExecutionContext, Future}
import scala.concurrent.duration.Duration
import scala.util.{Failure, Success, Try, Using}
import scala.util.chaining.*

/** What one client does in one turn.
  * @param leaves the client goes away after so many pieces of the answer
  */
private[scallama] final case class Turn(text: String, tokens: Int, stop: Seq[String], pastEnd: Boolean, logProbs: Option[Int],
    json: Boolean, leaves: Option[Int], salt: String):
  def request(prompt: String): CompletionRequest =
    CompletionRequest(Prompt.Raw(prompt), SamplingParams.Greedy, maxTokens = tokens, stop = stop, pastEnd = pastEnd,
      grammar = Option.when(json)(Turn.Schema), cacheSalt = salt, logProbs = logProbs.filterNot(_ => json))

private[scallama] object Turn:
  val Schema: JsonGrammar = JsonGrammar.compile(ujson.Obj("type" -> "array", "items" -> ujson.Obj("type" -> "integer"))).fold(e => throw AssertionError(e), identity)

/** What is wrong with the card in a case: it has only so many bytes, or refuses `refused` allocations
  * after it has made `spared` more once the engine serves.
  */
private[scallama] final case class Shortage(bytes: Option[Long], spared: Long, refused: Long)

/** One drawn case: how the engine is set up, and what its clients do. A client's next turn goes on
  * from the text that the turns before gave, as a chat does.
  */
private[scallama] final case class Scenario(options: EngineOptions, clients: Vector[Vector[Turn]], shortage: Option[Shortage], card: SoftCard.Kind, trials: Int):
  def shown: String =
    val o = options
    s"parallel ${o.parallel}, sharing ${o.prefixSharing}, KV ${o.kvCacheType}, exact ${o.exact}, stable ${o.stableBatching}, lookup ${o.promptLookup}, " +
      s"assistant ${o.assistantAsComes}, parked ${o.parkedBytes}, $shortage, card $card\n" +
      clients.zipWithIndex.map((turns, i) => s"  client $i:\n" + turns.map(t => s"    $t").mkString("\n")).mkString("\n")

private[scallama] object Scenario:
  /** The cases to draw instead of those of every build: `SCALLAMA_SIMULATE=FROM-TO`. */
  val chosen: Option[Range] = sys.env.get("SCALLAMA_SIMULATE").flatMap(_.split("-") match
    case Array(from, to) => from.toIntOption.zip(to.toIntOption).map((a, b) => a to b)
    case _               => None)

  /** The options of the engine that no scenario changes, each with its reason. Every other option is drawn (`SimulationSuite`). */
  val Fixed: Map[String, String] = Map(
    "device" -> "each test names it", "contextSize" -> "the family has it", "gpu" -> "the software card is one card",
    "draftModel" -> "a family of its own brings one", "assistantModel" -> "no small model has such a file",
    "draftMinConfidence" -> "random models are never sure", "assistantMinConfidence" -> "random models are never sure",
    "chooseSplitDraftWidth" -> "concerns speed alone", "chooseSplitDraftConfidence" -> "concerns speed alone",
    "projector" -> "the requests are text", "imageTokens" -> "the requests are text", "imageMinTokens" -> "the requests are text",
    "ngramTable" -> "the small qwen4 has its table in the file", "measuring" -> "bench alone sets it", "preparing" -> "shows progress alone",
    "contextAsFits" -> "SmallestCardSuite", "pastContext" -> "such an answer is by design not that of the whole text",
  )

  private val Letters = "abcdefghijklmnopqrstuvwxy "
  private def words(draw: Draw, most: Int): String =
    // Texts that repeat themselves are what drafts from the text are made of.
    val some = String.valueOf(Array.fill(draw.between(1, 12))(Letters(draw.below(Letters.length))))
    if draw.chance(40) then (some * 40).take(draw.between(1, most)) else String.valueOf(Array.fill(draw.nearSeam(1, most, Seq(16, 32, 64)))(Letters(draw.below(Letters.length))))

  def of(number: Int, device: Device, family: Family): Scenario =
    val draw = Draw(number * 7919L + family.name.hashCode)
    val parallel = draw.pick(Seq(1, 1, 2, 3, 4))
    // A draft model beside its target is refused by name in exact mode, and with stable batching.
    val exact = draw.chance(if family.packed then 50 else 15) && !family.cardOnly
    val options = EngineOptions(device = device, contextSize = family.context, parallel = parallel,
      prefixSharing = draw.pick(Seq(None, Some(true), Some(false))), promptLookup = draw.chance(60), assistantAsComes = draw.chance(60),
      parkedBytes = draw.pick(Seq(None, Some(0L), Some(64L << 20))), stableBatching = draw.chance(20) && !family.cardOnly, adapting = draw.chance(30),
      exact = exact, stableHistory = draw.chance(15),
      // An exact engine takes no cache of eight bits.
      kvCacheType = draw.pick(KvCacheType.values.toSeq.filterNot((exact || family.nativeOnly && device == Device.Cuda) && _ == KvCacheType.Q8)), pagesOut = draw.pick(Seq(None, None, Some(true), Some(false))), draftLength = draw.between(1, 8))
    // Prompts begin alike in many conversations, which is what shared prefixes are for.
    val opening = words(draw, 90)
    val clients = Vector.fill(draw.between(1, 5)) {
      val salt = draw.pick(Seq("", "", "", "own"))
      Vector.tabulate(draw.between(1, 4)) { turn =>
        val text = if turn == 0 && draw.chance(60) then opening + words(draw, 20) else words(draw, 40)
        Turn(text, draw.nearSeam(1, 40, Seq(1, 16)), if draw.chance(20) then Seq(String.valueOf(Letters(draw.below(26)))) else Nil,
          pastEnd = draw.chance(70), logProbs = Option.when(draw.chance(35))(draw.between(0, 5)), json = draw.chance(10) && family.brackets,
          leaves = Option.when(draw.chance(15))(draw.between(1, 12)), salt)
      }
    }
    val shortage = Option.when(device == Device.Cuda && SoftCard.present && draw.chance(50))(
      // These models start on 11 to 20 MiB; with little more, a part of them stays on the processor.
      if draw.chance(50) then Shortage(Some(draw.between(8, 60).toLong << 20), 0, 0) else Shortage(None, draw.below(120), draw.between(1, 3)))
    // Every kind of card has its turn.
    Scenario(options, clients, shortage, SoftCard.Kind.fromOrdinal((number - 1) % SoftCard.Kind.values.length), number)

  /** The scenario with the family's drafter. In every other case nothing may keep it from drafting; the engine
    * itself drafts only where its clock says that this pays, which small models hardly ever do.
    */
  def drafting(drawn: Scenario, number: Int, family: Family, small: Option[String]): Scenario =
    // Made-up models are never as sure of a token as the default asks for.
    val sure = drawn.options.copy(draftModel = small, draftMinConfidence = 0, assistantMinConfidence = 0)
    val always = sure.copy(adapting = false, assistantAsComes = true, promptLookup = false, exact = false, stableBatching = false)
    val options = if number % 2 == 0 then sure
      else if family.assisted then always.copy(parallel = 1, prefixSharing = Some(false), kvCacheType = KvCacheType.Native)
      else always
    drawn.copy(options = options)

/** What a request came to: its text and why it ended, or by what name it was refused. */
private[scallama] enum Outcome:
  case Answered(text: String, finish: FinishReason, tokens: Int, sampled: Seq[(Int, Double)])
  case Refused(name: String)
  case Left

/** Serves a scenario with an engine as it was drawn, all clients at the same time, and compares every
  * answer with that of an engine that has one slot and nothing that saves work: whatever is
  * shared, parked, drafted, batched, cancelled or left behind by the request before, an answer is
  * the one the model gives to the text alone.
  */
private[scallama] object Simulation:
  private object Gone extends RuntimeException("the client went away", null, false, false)

  /** The scores of the same words may differ by this. Where they differ by more, a rounding has to move them as far. */
  private val Apart = 0.02
  /** Two scores this close may change places with the shape of a pass (logarithms of probabilities). */
  private val NearTie = 0.02

  private def ask(engine: Engine, request: CompletionRequest, leaves: Option[Int]): Outcome =
    val sampled = Seq.newBuilder[(Int, Double)]
    var pieces = 0
    Try(engine.complete(request)({ _ => pieces += 1; if leaves.contains(pieces) then throw Gone }, some => sampled ++= some.map(t => t.token -> t.logProb))) match
      case Success(Right(result))   => Outcome.Answered(result.text, result.finish, result.completionTokens, sampled.result())
      case Success(scala.util.Left(rejection)) => Outcome.Refused(rejection.productPrefix)
      case Failure(Gone)            => Outcome.Left
      // A pass that finds no memory ends its request with the driver's words (`SchedulerPool.reserved`).
      case Failure(error) if MemoryFault.allocationFailed(error) => Outcome.Refused("OutOfMemory")
      case Failure(error)           => throw error

  /** The answers of the plain engine, with how sure it was of each token. `kv` is how it keeps its keys and values. */
  final class Reference(path: Path, context: Int, kv: KvCacheType = KvCacheType.Native) extends AutoCloseable:
    private def load(path: Path): Engine = Engine.load(path.toString, plain(Device.Cpu, context).copy(kvCacheType = kv))
    private val engine = load(path)
    /** The same with a cache of eight bits, which changes what a model says; None for a model that does not take one. */
    private lazy val packed: Option[Reference] = Try(Reference(path, context, KvCacheType.Q8)).toOption
    def of(kept: KvCacheType): Option[Reference] = if kept == KvCacheType.Q8 then packed.tap(sibling = _) else Some(this)
    private var sibling = Option.empty[Reference]
    private val seen = LongAdder()
    /** Notes how many tokens the engines that were compared with this one have drafted. */
    def drafted(tokens: Long): Unit = seen.add(tokens)
    def drafts: Long = seen.sum + sibling.fold(0L)(_.drafts)
    private var asked = 0
    def apply(request: CompletionRequest): Outcome =
      asked += 1
      ask(engine, request.copy(cacheSalt = s"reference $asked", logProbs = None), None)

    /** The log probabilities of the tokens of the model's own answer. */
    def scores(request: CompletionRequest): Seq[Double] = scored(engine, request).map(_.logProb)
    private def scored(engine: Engine, request: CompletionRequest) =
      asked += 1
      engine.complete(request.copy(cacheSalt = s"reference $asked", stop = Nil, logProbs = request.logProbs.orElse(Some(0)), grammar = None))().toOption.fold(Nil)(_.logProbs)

    /** How far the best score was ahead of the next where the model's own answer leaves the text of `other`. */
    def margin(request: CompletionRequest, other: String): Option[Double] =
      asked += 1
      // Where one of the two ends and the other goes on, the token that ends it is the one to look at, so this answer goes past it.
      val on = request.copy(cacheSalt = s"reference $asked", logProbs = Some(2), grammar = None, stop = Nil, pastEnd = true)
      val scored = engine.complete(on)().toOption.fold(Nil)(_.logProbs)
      // A character can be cut between two tokens: what is not whole yet is left out of the comparison.
      val shown = scored.scanLeft(Array.emptyByteArray)(_ ++ _.bytes).tail.map(bytes => String(bytes, UTF_8).reverse.dropWhile(_ == '\ufffd').reverse)
      val leaves = shown.indexWhere(!other.startsWith(_))
      scored.slice(if leaves < 0 then scored.size - 1 else leaves - 1, if leaves < 0 then scored.size else leaves + 1)
        .collect { case t if t.top.size > 1 => t.top(0).logProb - t.top(1).logProb }.minOption

    /** The same model with every weight off by a rounding of a half or by none. Where two experts are chosen by a hair, or two
      * tokens, such a model goes another way, and so may a card, whose sums round differently. The kernels of packed weights
      * round what they are multiplied with to eight bits of the largest value of a row, which is up to some hundredths of the
      * others, so packed weights are off by that.
      */
    private var made = Seq.empty[Engine]
    private lazy val loosely = rounded(1f / 32f)
    /** An engine that was asked to be exact multiplies packed weights with what there is. */
    private lazy val closely = rounded(1f / 2048f)
    private def rounded(packed: Float): Seq[Engine] = Using.resource(GgufFile.open(path)) { file =>
      val metadata = file.metadata.toSeq.map((key, value) => key -> MadeUpGguf.meta(value))
      (1 to 8).map { seed =>
        val draw = Draw(seed)
        val moved = file.tensors.values.toSeq.map { t =>
          val step = if t.tpe.blockElems == 1 then 1f / 2048f else packed
          val values = new Array[Float](Math.toIntExact(t.elems))
          for row <- 0 until values.length / t.cols do Dequant.row(t, row, values, row * t.cols)
          MadeUpGguf.Tensor(t.name, t.shape.toSeq, f32 = values.map(_ * (1f + (draw.below(3) - 1) * step)).toIndexedSeq)
        }
        MadeUpGguf.withFile(metadata, moved)(file => load(file.path))
      }.tap(made ++= _)
    }

    /** Whether a rounding takes the model along `other` where its own answer, `text`, leaves it. */
    def hair(request: CompletionRequest, text: String, other: String, exact: Boolean): Boolean =
      def along(answer: String) = answer.zip(other).takeWhile(_ == _).size
      (if exact then closely else loosely).exists(ask(_, request.copy(cacheSalt = s"reference $asked", logProbs = None), None) match
        case Outcome.Answered(moved, _, _, _) => along(moved) > along(text)
        case _                                => false)

    /** How far a rounding moves the scores of the model's own answer, up to where it takes another word. */
    def shaken(request: CompletionRequest, exact: Boolean): Double =
      val own = scored(engine, request)
      (if exact then closely else loosely).map(scored(_, request)).flatMap(_.zip(own).takeWhile((a, b) => a.token == b.token).map((a, b) => (a.logProb - b.logProb).abs)).maxOption.getOrElse(0.0)

    def close(): Unit =
      engine.close()
      sibling.foreach(_.close())
      made.foreach(_.close())

  /** The first answer that is not the model's, in words; None where all are. */
  def run(path: Path, scenario: Scenario, native: Reference): Option[String] = native.of(scenario.options.kvCacheType) match
    case Some(reference) => serveAll(path, scenario, reference)
    // What the processor does not take the card has to refuse too, before it serves.
    case None => Try(onCard(scenario)(Engine.load(path.toString, scenario.options))) match
      case Failure(e: (IllegalArgumentException | UnsupportedOperationException)) => None
      case Failure(e)      => Some(s"a packed cache that the model does not take ends in $e")
      case Success(engine) =>
        engine.close()
        Some("the engine starts with a packed cache that the processor refuses for this model")

  private def serveAll(path: Path, scenario: Scenario, reference: Reference): Option[String] =
    val pool = Executors.newFixedThreadPool(scenario.clients.size)
    given ExecutionContext = ExecutionContext.fromExecutor(pool)
    try
      // What every client will send is known from the reference before the engine under test starts.
      val plans = scenario.clients.map(_.scanLeft(("", Option.empty[(Turn, CompletionRequest, Outcome)])) { case ((before, _), turn) =>
        val request = turn.request(before + turn.text)
        val answer = reference(request)
        val after = answer match
          case Outcome.Answered(text, _, _, _) => before + turn.text + text
          case _                               => before
        (after, Some((turn, request, answer)))
      }.flatMap(_._2))
      val before = if SoftCard.present then SoftCard.held else 0L
      val result = onCard(scenario)(serve(path, scenario, plans, reference))
      result.orElse(Option.when(SoftCard.present && SoftCard.held > before)(s"${SoftCard.held - before} blocks, streams or events of the card were not given back"))
    finally
      pool.shutdownNow()
      pool.awaitTermination(10, TimeUnit.SECONDS): Unit

  private def onCard[A](scenario: Scenario)(run: => A): A =
    if !SoftCard.present then run
    else DealtTrials.during(scenario.trials)(SoftCard.as(scenario.card)(scenario.shortage.flatMap(_.bytes).fold(run)(SoftCard.of(_)(run))))

  private type Plan = Vector[(Turn, CompletionRequest, Outcome)]

  /** A card that is too small for the model at all is refused with a word about memory. */
  private def tooSmall(e: Throwable): Boolean = Iterator.iterate(e)(_.getCause).takeWhile(_ != null).exists {
    case fault: MemoryFault => fault.outOfMemory
    case other => Option(other.getMessage).exists(said => Seq("memory", "does not fit", "needs room").exists(said.contains))
  }

  private def serve(path: Path, scenario: Scenario, plans: Vector[Plan], reference: Reference)(using ExecutionContext): Option[String] =
    Try(Engine.load(path.toString, scenario.options)) match
      case Failure(e) if scenario.shortage.exists(_.bytes.isDefined) && tooSmall(e) => None
      case loaded => Using.resource(loaded.get) { engine =>
        def turns =
          val all = Future.sequence(plans.map(plan => Future(plan.map((turn, request, expected) => (request, turn, expected, ask(engine, request, turn.leaves))))))
          Await.result(all, Duration(if SoftCard.present then 30 else 4, "min"))
        val served = scenario.shortage.filter(_.refused > 0).fold(turns)(s => SoftCard.refusing(s.spared, s.refused)(turns))
        // A copy from the text itself is no work of the drafter.
        if !scenario.options.promptLookup then reference.drafted(engine.metrics.draftedTokens.sum())
        val wrong = served.iterator.zipWithIndex.flatMap((turns, client) => turns.iterator.zipWithIndex.flatMap { case ((request, turn, expected, got), at) =>
          differs(reference, request, expected, got, scenario.shortage.isDefined, scenario.options.exact).map(why =>
            s"client $client, turn $at: $why\n  alone on ${scenario.options.device}: ${alone(path, scenario.options, request)}\n  prompt ${request.prompt}\n  $turn")
        }).nextOption()
        wrong.orElse(Option.when(!engine.state.ready)(s"the engine is no longer ready: ${engine.state}")).orElse {
          // Whatever happened before, the next request is answered as ever.
          val request = CompletionRequest(Prompt.Raw("and after all this"), SamplingParams.Greedy, maxTokens = 12, pastEnd = true)
          differs(reference, request, reference(request), ask(engine, request, None), scenario.shortage.exists(_.bytes.isDefined), scenario.options.exact).map(why => s"after all the clients: $why")
        }
      }

  /** What the same request gets from a new engine of its own: the same wrong answer speaks of a kernel, the right one of what requests share. */
  private def alone(path: Path, options: EngineOptions, request: CompletionRequest): Outcome =
    Using.resource(Engine.load(path.toString, plain(options.device, options.contextSize).copy(exact = options.exact, kvCacheType = options.kvCacheType)))(ask(_, request, None))

  private def plain(device: Device, context: Int): EngineOptions = EngineOptions(device = device, contextSize = context, parallel = 1,
    prefixSharing = Some(false), promptLookup = false, assistantAsComes = false, parkedBytes = Some(0L))

  private def differs(reference: Reference, request: CompletionRequest, expected: Outcome, got: Outcome, short: Boolean, exact: Boolean): Option[String] = (expected, got) match
    case (_, Outcome.Left) => None
    // A card without room may turn a request away by name; it may not answer it wrongly.
    case (_, Outcome.Refused("OutOfMemory" | "NoCapacity")) if short => None
    case (Outcome.Refused(a), Outcome.Refused(b)) if a == b => None
    // An engine may refuse by name what it does not do beside what it was set up with.
    case (_, Outcome.Refused("Unsupported")) if request.logProbs.nonEmpty => None
    case (Outcome.Answered(text, finish, tokens, _), Outcome.Answered(other, end, count, scores)) =>
      if text == other && finish == end && tokens == count then
        scores.find((_, p) => p.isNaN || p > 1e-6).map(s => s"a log probability of ${s._2}").orElse {
          val apart = scores.zip(if scores.isEmpty then Nil else reference.scores(request)).map((mine, own) => (mine._2 - own).abs).maxOption.getOrElse(0.0)
          Option.when(apart > Apart && apart > 2 * reference.shaken(request, exact))(f"the right text, with log probabilities that are $apart%.3f off")
        }
      else
        val margin = reference.margin(request, other)
        // Both of two scores move with a rounding.
        def near = margin.exists(m => m < NearTie || m < 2 * reference.shaken(request, exact))
        Option.when(!near && !reference.hair(request, text, other, exact))(
          s"'$other' ($end, $count tokens) and not '$text' ($finish, $tokens tokens); margin there ${margin.getOrElse("unknown")}")
    case _ => Some(s"$got and not $expected")
