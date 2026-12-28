package scallama

import Fixtures.testJvm
import java.nio.charset.StandardCharsets.UTF_8
import scallama.backend.CpuBackend
import scallama.model.{Input, ModelStore, Reading, SlidingWindowFixture, SourceId, Transformer}
import scallama.sampling.SamplingParams
import scallama.server.MetricsReport
import scallama.tokenizer.Tokenizer
import scallama.vision.{Image, ImageEncoder, PreparedImage}
import java.util.concurrent.TimeUnit
import scala.util.Using

class EngineStartupSuite extends munit.FunSuite:
  test("the startup line and stats describe the same cache layout and choice") {
    SlidingWindowFixture.modelFile(42, everywhere = true, assistant = true) { file =>
      val server = EngineOptions(device = Device.Cpu, parallel = 4)
      val cases = Seq(
        (server, true, "auto", Nil, "The engine chose shared KV pages."),
        (server.copy(stableBatching = true), false, "auto", Seq("stable batching"), "The engine keeps the ordinary cache: stable batching."),
        (server.copy(pastContext = true), false, "auto", Seq("continuation past the slot context"), "The engine keeps the ordinary cache: continuation past the slot context."),
        (server.copy(parallel = 1), false, "auto", Seq("one slot"), ""), // one slot: said in /stats, not at the start
        (server.copy(prefixSharing = Some(false)), false, "off", Nil, "Shared KV pages are off (--prefix-sharing off)."),
        (server.copy(prefixSharing = Some(true)), true, "on", Nil, "Shared KV pages are on (--prefix-sharing on)."),
      )
      for (options, active, mode, reasons, line) <- cases do
        Using.resource(Engine.load(file.path.toString, options)) { engine =>
          val slots = MetricsReport.json(engine)("slots")
          assertEquals(slots("prefix_sharing").bool, active)
          assertEquals(slots("prefix_sharing_mode").str, mode)
          assertEquals(slots("prefix_sharing_unmet").arr.toSeq.map(_.str), reasons)
          assertEquals(Messages.sharingSaid(engine), Seq(line).filter(_.nonEmpty))
        }
    }
  }

  test("stable batching can keep the ordinary cache even when the CPU schedule stays ordinary") {
    SlidingWindowFixture.modelFile(7, everywhere = true, assistant = true) { file =>
      val child = testJvm("scallama.Main", "generate", "--model", file.path.toString, "--backend", "cpu",
        "--parallel", "4", "--stable-batching", "--prompt", "abc", "--max-tokens", "1").start()
      try
        assert(child.waitFor(20, TimeUnit.SECONDS))
        val output = new String(child.getInputStream.readAllBytes(), UTF_8)
        assertEquals(child.exitValue(), 0, output)
        assert(output.contains("Stable batching is unavailable with the CPU backend."), output)
        assert(output.contains("The engine keeps the ordinary cache: stable batching."), output)
        assert(!output.contains("runs as it does without it"), output)
      finally if child.isAlive then child.destroyForcibly().waitFor(): Unit
    }
  }

  test("the paged tuning trial says why it uses pages before measuring") {
    SlidingWindowFixture.modelFile(7, everywhere = true, assistant = true) { file =>
      Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu, parallel = 2, prefixSharing = Some(true)))) { engine =>
        val lines = scala.collection.mutable.ArrayBuffer.empty[String]
        val error = intercept[IllegalArgumentException](engine.tunePaged(engine.contextSize + 1, line => { lines += line; () }))
        assertEquals(Messages.text(error), "requested history exceeds the model context")
        assertEquals(lines.toList, List("This tuning trial uses shared KV pages."))
      }
    }
  }

  test("stats report both the CPU and shared-page reasons that stable batching is unavailable") {
    val model = ModelStore.resolve("qwen3:0.6b").toOption
    assume(model.isDefined, "no local Qwen3 model")
    val options = EngineOptions(device = Device.Cpu, contextSize = 128, prefixSharing = Some(true), stableBatching = true)
    Using.resource(Engine.load(model.get.toString, options)) { engine =>
      val slots = MetricsReport.json(engine)("slots")
      assert(slots("prefix_sharing").bool)
      assertEquals(slots("stable_batching_unmet").arr.toSeq.map(_.str), Seq("the CPU backend", "shared KV pages"))
    }
  }

  test("paged tuning gives the model's reason for refusing shared pages") {
    val model = ModelStore.resolve("gemma3:1b").toOption
    assume(model.isDefined, "no local Gemma 3 model")
    val options = EngineOptions(device = Device.Cpu, contextSize = 128, prefixSharing = Some(true))
    Using.resource(Engine.load(model.get.toString, options)) { engine =>
      val refused = intercept[IllegalArgumentException](engine.tunePaged(128, _ => fail("refused tuning must stop before measuring")))
      assertEquals(Messages.text(refused), "--prefix-sharing does not apply with a finite attention window.")
    }
  }

  test("a CPU model that exhausts the worker heap releases the loading caller") {
    val model = ModelStore.resolve("qwen3:0.6b").toOption
    assume(model.isDefined, "no local Qwen3 model")
    // Run out of heap in a child JVM so the test runner and the other suites can carry on.
    val child = testJvm("scallama.Main", "generate", "--backend", "cpu", "--model", model.get.toString,
      "--prompt", "Hello").start()
    try
      assert(child.waitFor(25, TimeUnit.SECONDS), "the engine loader was still waiting after the worker exited")
      val output = new String(child.getInputStream.readAllBytes(), UTF_8)
      // The command says what to do about it in a line, and has no trace of the JVM's.
      assert(child.exitValue() != 0 && output.contains("the Java heap is full") && output.contains("SCALLAMA_HEAP") && !output.contains("Exception in thread"), output)
    finally
      if child.isAlive then { child.destroyForcibly().waitFor(); () }
  }

  test("the public CPU engine verifies and accepts a draft with SCALLAMA_LOOKUP=1") {
    SlidingWindowFixture.modelFile(91, assistant = true, constantOutput = true) { file =>
      // Off by the override, on by it, and on by the engine's choice for this dense model.
      for (setting, enabled) <- Seq(Some("0") -> false, Some("1") -> true, None -> true) do
        val builder = testJvm("scallama.LookupEngineProbe", file.path.toString, enabled.toString)
        setting.fold(builder.environment().remove("SCALLAMA_LOOKUP"): Unit)(builder.environment().put("SCALLAMA_LOOKUP", _): Unit)
        val child = builder.start()
        try
          assert(child.waitFor(25, TimeUnit.SECONDS), "the lookup completion did not finish")
          assertEquals(child.exitValue(), 0, new String(child.getInputStream.readAllBytes(), UTF_8))
        finally if child.isAlive then child.destroyForcibly().waitFor(): Unit
    }
  }


  test("an image short of device memory refuses only its request and a retry can encode it") {
    SlidingWindowFixture.modelFile(43, everywhere = true, assistant = true) { file =>
      Using.resource(CpuBackend()) { backend =>
        val model     = Transformer(backend, file, maxBatch = 8)
        val tokenizer = Tokenizer.fromGguf(file)
        val metrics   = Metrics()
        val inbox     = new java.util.concurrent.LinkedBlockingQueue[Command]
        val attempts  = new java.util.concurrent.atomic.AtomicInteger
        val eyes: ImageEncoder = _ =>
          if attempts.incrementAndGet() <= 2 then throw cuda.CudaError("image buffer", outOfMemory = true)
          new Array[Float](model.config.inputWidth)
        val source = SourceId(1, Reading.InOrder)
        val image = PreparedImage(Image(1, 1, Array[Byte](0, 0, 0)), 1, 1, "injected")
        val prompt = Encoded(Array(Input.token(1), Input.row(source, 0)), Seq(source -> Prepared.Picture(image, 0)))
        def ask() = Job(CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, 1, pastEnd = true), prompt, _ => (), metrics, tokenizer)
        val first = ask()
        val probe = new java.util.concurrent.CompletableFuture[Either[Rejection, Seq[(Int, Double)]]]
        val retry = ask()
        inbox.put(Command.Generate(first))
        inbox.put(Command.Probe(prompt, 1, probe))
        inbox.put(Command.Generate(retry))
        retry.result.orTimeout(10, TimeUnit.SECONDS).whenComplete((_, _) => inbox.put(Command.Shutdown))
        Scheduler(model, None, Some(eyes), None, None,
          EngineOptions(device = Device.Cpu, contextSize = 64), sharing = false, metrics, Set.empty, inbox).run()
        val reason = Rejection.OutOfMemory("image buffer")
        assertEquals(first.result.join(), Left(reason))
        assertEquals(probe.join(), Left(reason))
        assert(retry.result.join().isRight)
        assertEquals(attempts.get(), 3)
      }
    }
  }

  test("a media shortage cannot mask a terminal device fault, including one found during cleanup") {
    val source = SourceId(1, Reading.InOrder)
    val sound = Prepared.Sound(audio.PreparedAudio(Array(0.1f), 1, "sound"), 0, 1)
    def read(error: cuda.CudaError) =
      val rows = SourceRows(None, Some((_, _, _) => throw error))
      rows.of(Seq(source -> sound), Array(Input.row(source, 0)), cancelled = false)
    val short = cuda.CudaError("sound buffer", outOfMemory = true)
    val refused = intercept[SourceRows.DeviceShortage](read(short))
    assertEquals(refused.reason, Rejection.OutOfMemory("sound buffer"))
    val fault = cuda.CudaError("device lost", outOfMemory = true, terminal = true)
    assert(intercept[cuda.CudaError](read(fault)) eq fault)
    short.addSuppressed(fault)
    assert(intercept[cuda.CudaError](read(short)) eq short)
  }

  test("a media allocation that also failed to release memory is a request failure") {
    val error = cuda.CudaError("sound buffer", outOfMemory = true)
    error.addSuppressed(IllegalStateException("release"))
    val rows = SourceRows(None, Some((_, _, _) => throw error))
    val source = SourceId(1, Reading.InOrder)
    val sound = Prepared.Sound(audio.PreparedAudio(Array(0.1f), 1, "sound"), 0, 1)
    assert(intercept[cuda.CudaError](rows.of(Seq(source -> sound), Array(Input.row(source, 0)), cancelled = false)) eq error)
  }

  test("a JVM allocation failure during encoding cannot hide a lost context") {
    val heap = OutOfMemoryError("sound buffer")
    heap.addSuppressed(cuda.CudaError("lost context", terminal = true))
    val rows = SourceRows(None, Some((_, _, _) => throw heap))
    val source = SourceId(1, Reading.InOrder)
    val sound = Prepared.Sound(audio.PreparedAudio(Array(0.1f), 1, "sound"), 0, 1)
    try
      rows.of(Seq(source -> sound), Array(Input.row(source, 0)), cancelled = false)
      fail("encoding succeeded")
    catch case error: OutOfMemoryError => assert(error eq heap)
  }

  test("an image OOM fails its command and the same slot serves the next text") {
    SlidingWindowFixture.modelFile(43, everywhere = true, assistant = true) { file =>
      val model     = Transformer(CpuBackend(), file, maxBatch = 8)
      val tokenizer = Tokenizer.fromGguf(file)
      val metrics   = Metrics()
      val inbox     = new java.util.concurrent.LinkedBlockingQueue[Command]
      val failing = new ImageEncoder:
        def encode(image: PreparedImage): Array[Float] = throw new OutOfMemoryError("injected while encoding")
      val source  = SourceId(1, Reading.InOrder)
      val picture = PreparedImage(Image(1, 1, Array[Byte](0, 0, 0)), 1, 1, "injected")
      val inputs  = Array(Input.row(source, 0))
      val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, 1, pastEnd = true)
      val job     = Job(request, Encoded(inputs, Seq(source -> Prepared.Picture(picture, 0))), _ => (), metrics, tokenizer)
      val scheduler = Scheduler(model, None, Some(failing), None, None,
        EngineOptions(device = Device.Cpu, contextSize = 64), sharing = false, metrics, Set.empty, inbox)
      inbox.put(Command.Generate(job))
      val text = Job(request, Encoded(Array(Input.token(1)), Nil), _ => (), metrics, tokenizer)
      text.result.orTimeout(5, TimeUnit.SECONDS).whenComplete((_, _) => inbox.put(Command.Shutdown))
      inbox.put(Command.Generate(text))
      try scheduler.run()
      catch case error: OutOfMemoryError => fail("image admission stopped the scheduler", error)
      assert(job.result.isCompletedExceptionally)
      assertEquals(intercept[java.util.concurrent.CompletionException](job.result.join()).getCause.getMessage, "injected while encoding")
      assert(text.result.join().isRight)
    }
  }

object LookupEngineProbe:
  def main(args: Array[String]): Unit =
    import Fixtures.ok
    val enabled = args(1).toBoolean
    val count = if enabled then 1 else 0
    Using.resource(Engine.load(args(0), EngineOptions(device = Device.Cpu, contextSize = 64))) { engine =>
      require(engine.promptLookup == enabled)
      val request = CompletionRequest(Prompt.Raw("aaaa"), SamplingParams.Greedy, 2, pastEnd = true)
      val done = engine.complete(request)().ok
      require(done.text == "aa" && done.acceptedDraftTokens == count)
      require(engine.metrics.verifyPasses.sum() == count)
      val tokens = MetricsReport.json(engine)("tokens")
      require(tokens.obj.get("lookup_accepted").map(_.num) == Option.when(enabled)(1.0))
      val scrape = MetricsReport.prometheus(engine)
      require(scrape.contains("scallama_lookup_draft_tokens_accepted_total 1") == enabled)
      require(scrape.contains("Excludes prompt lookup.") == enabled)
      if enabled then checkScrapes(engine)
    }

  private def checkScrapes(engine: Engine): Unit =
    val started = new java.util.concurrent.CountDownLatch(1)
    val updating = Thread.startVirtualThread { () =>
      started.countDown()
      while !Thread.currentThread().isInterrupted do
        engine.metrics.draftedTokens.increment()
        engine.metrics.acceptedDrafts.increment()
    }
    try
      started.await()
      for _ <- 0 until 20 do
        val samples = MetricsReport.prometheus(engine).linesIterator.collect {
          case s"scallama_${name} ${value}" => name -> value
        }.toMap
        for name <- Seq("draft_tokens_total", "draft_tokens_accepted_total") do
          require(samples(s"lookup_$name") == samples(name), s"inconsistent $name in one scrape")
    finally
      updating.interrupt()
      updating.join()
