package scallama.model

import scallama.*
import scallama.Fixtures.ok
import scallama.backend.{CpuBackend, KvLayout}
import scallama.cuda.CudaBackend
import scallama.sampling.{Sampler, SamplingParams}
import scallama.tokenizer.{Tokenizer, Utf8Assembler}
import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import scala.util.Using

class PromptOutputSuite extends munit.FunSuite:
  test("an exact-context row is reused only when it can serve the next sample") {
    SlidingWindowFixture.modelFile(45, everywhere = true, assistant = true, trained = 128) { file =>
      val model     = Transformer(CpuBackend(), file, maxBatch = 64)
      val tokenizer = Tokenizer.fromGguf(file)
      val prompt    = Encoded(Input.tokens(SlidingWindowFixture.tokens(64, 0)), Nil)
      val metrics   = Metrics()
      val inbox     = new LinkedBlockingQueue[Command]
      val options   = EngineOptions(device = Device.Cpu, contextSize = 64, pastContext = true, pagesOut = Some(false))
      def job(sampling: SamplingParams, maxTokens: Int, logProbs: Option[Int] = None): Job =
        Job(CompletionRequest(Prompt.Raw("x"), sampling, maxTokens, pastEnd = true, logProbs = logProbs), prompt, _ => (), metrics, tokenizer)
      val prime = job(SamplingParams.Greedy, 0)
      val next  = job(SamplingParams(temperature = 0.8f, topK = 20, topP = 1f, seed = Some(7)), 1, logProbs = Some(2))
      inbox.put(Command.Generate(prime))
      inbox.put(Command.Generate(next))
      next.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
      Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox).run()
      assertEquals(prime.result.join().ok.completionTokens, 0)
      val done = next.result.join().ok
      assertEquals(done.completionTokens, 1)
      assert(done.logProbs.nonEmpty, s"no log probabilities after the saved top-one row: $done")
    }
  }

  test("each slot owns only the required scores after a mixed-width pass") {
    val h = SessionHistory(KvLayout.dense(32, Seq(1)))
    h.append(Input.tokens(Array(4, 2)))
    val raw = Array(0f, 4f, 2f, 7f, 1f, 3f)
    val top = Top.of(raw, 4)
    h.saveOutput(top, 2, raw.length)
    top.indices(0) = 5
    top.values(0) = -1f
    def checkTop(): Unit = h.outputAt(2, 2) match
      case Some(t: Top) =>
        assertEquals(t.indices.toList, List(3, 1))
        assertEquals(t.values.toList, List(7f, 4f))
      case _ => fail("missing owned top two")
    checkTop()
    h.saveOutput(raw, 2, raw.length)
    checkTop()
    assert(h.outputAt(2, 3).isEmpty && h.outputAt(1, 2).isEmpty)
    h.saveOutput(raw, raw.length, raw.length)
    raw(3) = -2f
    h.outputAt(2, raw.length) match
      case Some(scores: Array[Float]) => assertEquals(scores(3), 7f)
      case _ => fail("missing owned vocabulary row")
  }

  test("rewinding and re-appending the same IDs cannot resurrect lost scores") {
    val h = SessionHistory(KvLayout.windowed(32, Vector(1), Vector(3))(_ => 4))
    def append(n: Int): Unit = h.append(Input.tokens(Array.fill(n)(1)))
    def save(): Unit = { h.saveOutput(Top(Array(0), Array(1f)), 1, 2); () }
    append(5)
    save()
    append(4) // capacity six, so five is now the oldest resumable position
    h.truncate(h.reachable(5))
    assert(h.outputAt(5, 1).isDefined)
    append(5)
    assertEquals(h.reachable(5), 0)
    assert(h.outputAt(5, 1).isEmpty)
    h.truncate(0)
    append(5)
    save()
    h.truncate(4)
    append(1)
    assert(h.outputAt(5, 1).isEmpty)
  }

  test("exact repeats draw from the current sampler and count only real passes") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda)
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val file = Fixtures.quantized.get
      val model = Transformer(gpu, file, maxBatch = 32)
      val tokenizer = Tokenizer.fromGguf(file)
      val text = "The capital of France is"
      val inputs = Input.tokens(tokenizer.encode(text))
      val reference = model.newSession(64).eval(inputs)
      val end = argMax(reference) // exercise immediate EOS independently of the checkpoint's vocabulary
      val metrics = Metrics()
      val inbox = new LinkedBlockingQueue[Command]
      val scheduler = Scheduler(model, None, None, None, None, EngineOptions(contextSize = 64, exact = true),
        sharing = false, metrics, Set(end), inbox)
      def job(sampling: SamplingParams, cap: Int, past: Boolean = true): Job =
        Job(CompletionRequest(Prompt.Raw(text), sampling, cap, pastEnd = past), Encoded(inputs, Nil), _ => (), metrics, tokenizer)
      val greedy = SamplingParams.Greedy
      val wide = SamplingParams(topK = 0, seed = Some(5))
      val narrow = SamplingParams(temperature = 8f, topK = 4, topP = 1f, seed = Some(83))
      val jobs = Seq(job(greedy, 0), job(greedy, 3, past = false), job(greedy, 1), job(wide, 0),
        job(wide, 3), job(wide, 3), job(narrow, 1))
      jobs.foreach(j => inbox.add(Command.Generate(j)))
      jobs.last.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
      scheduler.run()
      val replies = jobs.map(_.result.join().ok)
      val n = inputs.length
      assertEquals(replies.map(_.cachedTokens), Seq(0, n, n, n, n - 1, n, n))
      assertEquals(replies.map(_.completionTokens), Seq(0, 0, 1, 0, 3, 3, 1))
      assertEquals(replies(1).finish, FinishReason.Stop)
      assertEquals(replies(4).text, replies(5).text)
      val expected = Sampler(narrow).sample(reference)
      assertEquals(replies.last.text, Utf8Assembler().feed(tokenizer.bytes(expected)))
      assertEquals(metrics.passes.sum(), 6L) // cold prefill, final-row fallback, four decode passes
      assertEquals(metrics.passRows.sum(), n.toLong + 5)
      assertEquals(metrics.promptTokens.sum(), n.toLong * jobs.size)
      assertEquals(metrics.cachedTokens.sum(), replies.map(_.cachedTokens.toLong).sum)
      assertEquals(metrics.firstToken.count, 4L)
      assertEquals(metrics.completionTokens.sum(), 8L)

      // The first lane changes tuning between two prefill chunks of the second lane.
      val short = job(greedy, 1)
      val split = Job(short.request, Encoded(inputs, Nil), _ => (), metrics, tokenizer, rests = Seq(1))
      val again = job(greedy, 1)
      val changed = new CompletableFuture[Either[Rejection, Unit]]
      short.result.whenComplete((_, _) => inbox.put(Command.Aside(() => (), changed, changesTuning = true))): Unit
      split.result.whenComplete((_, _) => inbox.put(Command.Generate(again))): Unit
      again.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
      Seq(short, split).foreach(j => inbox.put(Command.Generate(j)))
      Scheduler(model, None, None, None, None, EngineOptions(contextSize = 64, parallel = 2, exact = true),
        sharing = false, metrics, Set(end), inbox).run()
      changed.join().ok
      assertEquals(split.result.join().ok.cachedTokens, 0)
      assertEquals(again.result.join().ok.cachedTokens, n - 1)
    }
  }

  test("public tuning choices evict saved scores only after a change or a failed mutation") {
    SlidingWindowFixture.modelFile(51, everywhere = true, assistant = true) { file =>
      val chosen = new java.util.concurrent.atomic.AtomicReference("A")
      val backend = new CpuBackend():
        override def tunables = Seq(scallama.backend.Tunable("rows", 2, Seq("A", "B", "ignored", "partial"), chosen.get()))
        override def take(what: String, rows: Int, way: String): Unit =
          require(what == "rows" && rows == 2 && tunables.head.ways.contains(way))
          if way != "ignored" then chosen.set(way)
          if way == "partial" then throw IllegalStateException("partially applied")
      val options = EngineOptions(device = Device.Cpu, contextSize = 64)
      Using.resource(new Engine("tuning", file, _ => None, None, options, Some(() => backend))) { engine =>
        val request = CompletionRequest(Prompt.Raw("abcd"), SamplingParams.Greedy, maxTokens = 1, pastEnd = true)
        def repeat = engine.complete(request)().ok
        val n = repeat.promptTokens
        for (what, rows, way) <- Seq(("unknown", 2, "B"), ("rows", 3, "B"), ("rows", 2, "invalid"), ("rows", 2, "A"), ("rows", 2, "ignored")) do
          engine.take(what, rows, way)
          assertEquals(repeat.cachedTokens, n)
        for way <- Seq("B", "A") do
          engine.take("rows", 2, way)
          assertEquals(chosen.get(), way)
          assertEquals(repeat.cachedTokens, n - 1)
          engine.take("rows", 2, way)
          assertEquals(repeat.cachedTokens, n)
        intercept[IllegalStateException](engine.take("rows", 2, "partial"))
        assertEquals(repeat.cachedTokens, n - 1)
      }
    }
  }
