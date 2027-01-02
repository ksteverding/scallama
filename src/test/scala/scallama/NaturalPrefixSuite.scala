package scallama

import scallama.Fixtures.ok
import scallama.cuda.CudaBackend
import scallama.backend.CpuBackend
import scallama.model.{DenseRequest, DeviceNeeds, Input, ModelConfig, SlidingWindowFixture, Transformer}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import scala.concurrent.duration.*
import scala.util.Using

class NaturalPrefixSuite extends CardSuite:
  // The staged-split test calibrates and serves five turns; on a 2012 Xeon it took about a minute.
  override val cardLimit = 5.minutes

  test("one fast slot retains complete prefill passes when a long sibling changes its tail") {
    check(stable = false, common = 71, kept = 64)
  }

  test("one stable slot reuses complete blocks of a short sibling") {
    check(stable = true, common = 23, kept = 16)
  }

  test("one fast slot replays a short sibling from its original shape when a seed is supplied") {
    check(stable = false, common = 23, kept = 0, seed = Some(2321L))
  }

  // The rule is the scheduler's, so that the processor can show it with a made-up model.
  for (seed, kept) <- Seq(None -> 23, Some(2321L) -> 0) do test(s"a short sibling goes on behind what the slot holds of it unless it has a seed (seed = $seed)") {
    SlidingWindowFixture.modelFile(7, everywhere = true, assistant = true) { file =>
      val model     = Transformer(CpuBackend(), file, maxBatch = 32)
      val tokenizer = Tokenizer.fromGguf(file)
      val prefix    = SlidingWindowFixture.tokens(23, 3)
      val metrics   = Metrics()
      val inbox     = new LinkedBlockingQueue[Command]
      val jobs = Seq(1, 2).map(last => Job(CompletionRequest(Prompt.Raw("fixture"), SamplingParams.Greedy.copy(seed = seed), 2, pastEnd = true),
        Encoded(Input.tokens(prefix :+ last :+ 3), Nil), _ => (), metrics, tokenizer))
      jobs.last.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
      jobs.foreach(job => inbox.add(Command.Generate(job)))
      Scheduler(model, None, None, None, None, EngineOptions(contextSize = 64, parallel = 1), false, metrics, Set.empty, inbox).run()
      assertEquals(jobs.map(_.result.join().ok.cachedTokens), Seq(0, kept))
    }
  }

  test("one fast slot reads only what is new where a prompt goes on from all the slot holds") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda)
    Using.resource(CudaBackend()) { gpu =>
      val file = Fixtures.quantized.get
      val tokenizer = Tokenizer.fromGguf(file)
      val model = Transformer(gpu, file, maxBatch = 8, longPasses = Some(true))
      val ordinary = tokenizer.encode("A clerk recorded one red ticket and two blue tickets. ")
      val first = Array.tabulate(3 * model.maxPass + 5)(i => ordinary(i % ordinary.length))
      // One token is sampled and not read: the slot holds the first prompt and no more.
      val next = first ++ ordinary.take(9)
      val metrics = Metrics()
      val inbox = new LinkedBlockingQueue[Command]
      def job(tokens: Array[Int], most: Int) =
        Job(CompletionRequest(Prompt.Raw("fixture"), SamplingParams.Greedy, most, pastEnd = true), Encoded(Input.tokens(tokens), Nil), _ => (), metrics, tokenizer)
      val (opening, goingOn) = (job(first, 1), job(next, 2))
      goingOn.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
      Seq(opening, goingOn).foreach(j => inbox.add(Command.Generate(j)))
      Scheduler(model, None, None, None, None, EngineOptions(contextSize = 8 * model.maxPass, parallel = 1), false, metrics, Set.empty, inbox).run()
      assertEquals(Seq(opening, goingOn).map(_.result.join().ok.cachedTokens), Seq(0, first.length))
    }
  }

  test("a seeded second turn on a staged split reuses every complete pass of its first prompt") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda)
    val file = Fixtures.quantized.get
    val config = ModelConfig.fromGguf(file)
    val batch = 16
    val context = 192
    val split = DenseRequest(file, config, batch, context, 1,
      overrides = DenseRequest.Overrides(forced = Some(2), batches = Some(DenseRequest.Route.Stream), overlap = Some(true)))
    val need = DeviceNeeds(file, None, config, batch, context, _ * 2L)
    Using.resource(CudaBackend(footprint = Some(need), dense = Some(split))) { gpu =>
      val model = Transformer(gpu, file, maxBatch = batch)
      model.calibrate(1, context)
      val tokenizer = Tokenizer.fromGguf(file)
      val tokens = tokenizer.encode("A clerk recorded one red ticket and two blue tickets. " * 20)
      val first = 2 * model.maxPass + 13
      assertEquals(model.promptRows(first), first)
      val metrics = Metrics()
      val inbox = new LinkedBlockingQueue[Command]
      def turn(rows: Int, salt: String = "") =
        val request = CompletionRequest(Prompt.Raw("fixture"), SamplingParams(seed = Some(2321L)), 3,
          pastEnd = true, cacheSalt = salt, logProbs = Some(2))
        Job(request, Encoded(Input.tokens(tokens.take(rows)), Nil), _ => (), metrics, tokenizer)
      val singleton = 2 * model.maxPass + 1
      val jobs = Seq(turn(first), turn(first + 10), turn(singleton), turn(first + 10, "cold"), turn(singleton, "cold singleton"))
      jobs.last.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
      jobs.foreach(j => inbox.add(Command.Generate(j)))
      Scheduler(model, None, None, None, None, EngineOptions(contextSize = context, parallel = 1), false, metrics, Set.empty, inbox).run()
      val answers = jobs.map(_.result.join().ok)
      assertEquals(answers.map(_.cachedTokens), Seq(0, 2 * model.maxPass, 2 * model.maxPass, 0, 0))
      def predictions(answer: CompletionResult) =
        answer.logProbs.map(p => (p.token, p.logProb, p.top.map(a => a.token -> a.logProb)))
      assertEquals(predictions(answers(1)), predictions(answers(3)))
      assertEquals(predictions(answers(2)), predictions(answers(4)))
    }
  }

  private def check(stable: Boolean, common: Int, kept: Int, seed: Option[Long] = None): Unit =
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda)
    Using.resource(CudaBackend()) { gpu =>
      val file = Fixtures.quantized.get
      val tokenizer = Tokenizer.fromGguf(file)
      val model = Transformer(gpu, file, maxBatch = 8, longPasses = Some(true))
      val stride = model.maxPass
      val ordinary = tokenizer.encode("A clerk recorded one red ticket and two blue tickets. ")
      val prefix = Array.tabulate(common)(i => ordinary(i % ordinary.length))
      val a = prefix ++ Array(ordinary.head, ordinary.last)
      val b = prefix ++ Array(ordinary(1), ordinary.last)
      assertNotEquals(a(prefix.length), b(prefix.length))
      val metrics = Metrics()
      val inbox = new LinkedBlockingQueue[Command]
      val options = EngineOptions(contextSize = 4 * stride, parallel = 1, stableBatching = stable)
      def job(tokens: Array[Int]) =
        Job(CompletionRequest(Prompt.Raw("fixture"), SamplingParams.Greedy.copy(seed = seed), 4, pastEnd = true), Encoded(Input.tokens(tokens), Nil), _ => (), metrics, tokenizer)
      val cold = job(a)
      val sibling = job(b)
      val original = job(a)
      val repeated = job(a)
      val afterQuery = job(a)
      val queried = new CompletableFuture[Either[Rejection, Unit]]
      repeated.result.whenComplete((_, _) => {
        inbox.put(Command.BetweenPasses(() => (), queried))
        inbox.put(Command.Generate(afterQuery))
      }): Unit
      afterQuery.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
      Seq(cold, sibling, original, repeated).foreach(j => inbox.add(Command.Generate(j)))
      Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox).run()
      val answers = Seq(cold, sibling, original, repeated, afterQuery).map(_.result.join().ok)
      assertEquals(answers.map(_.cachedTokens), Seq(0, kept, kept, a.length, a.length))
      assertEquals(answers(2).text, answers.head.text)
      assertEquals(answers(3).text, answers.head.text)
      queried.join().ok
    }
