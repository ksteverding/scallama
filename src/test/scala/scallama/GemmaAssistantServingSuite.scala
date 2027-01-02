package scallama

import scallama.Fixtures.ok
import scallama.cuda.CudaBackend
import scallama.gguf.GgufFile
import scallama.model.{Assisting, GemmaAssistantConfig, Input, ModelStore, Sources, Transformer}
import scallama.sampling.{JsonGrammar, SamplingParams}
import scallama.tokenizer.{Media, Message, Role, Tokenizer}
import java.util.concurrent.{CountDownLatch, FutureTask, TimeUnit}
import scala.concurrent.{Await, Future}
import scala.concurrent.ExecutionContext.Implicits.global
import scala.concurrent.duration.Duration
import scala.util.Using

class GemmaAssistantServingSuite extends CardSuite:
  // The default 30 s are too short on slow cards: 31 to 52 s on a GTX TITAN X (11 Dec).
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")
  private val model = "gemma4:e2b"
  private val context = 48
  private val shortAnswer = Prompt.Chat(Seq(Message(Role.User, "What is 2+2? Reply with the digit only.")))
  private val count = Prompt.Raw("1, 2, 3, 4,")
  private val greedy = SamplingParams.Greedy

  private def closeDuringGeneration(engine: Engine): Unit =
    val streaming = new CountDownLatch(1)
    val release = new CountDownLatch(1)
    val request = CompletionRequest(count, greedy, maxTokens = 24, pastEnd = true)
    val reply = new FutureTask[Either[Rejection, CompletionResult]](() => engine.complete(request) { _ =>
      streaming.countDown()
      assertWaited(release.await(10, TimeUnit.SECONDS), "stream callback timed out waiting for close")
    })
    val closed = new FutureTask[Unit](() => engine.close())
    val closer = Thread.ofPlatform().daemon(true).unstarted(closed)
    Thread.startVirtualThread(reply)
    try
      assertWaited(streaming.await(10, TimeUnit.SECONDS), "native completion never streamed its first piece")
      closer.start()
      // Engine.close sets the closed flag before joining the worker paused in the callback.
      val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
      while closer.getState != Thread.State.WAITING && closer.isAlive && System.nanoTime() < deadline do Thread.sleep(1)
      assertEquals(closer.getState, Thread.State.WAITING)
    finally
      release.countDown()
      if closer.getState == Thread.State.NEW then closer.start()
      closed.get(10, TimeUnit.SECONDS)
    assertEquals(reply.get(5, TimeUnit.SECONDS), Left(Rejection.Closed))

  test("the published E2B assistant serves exact target completions and respects target-only requests") {
    assume(ModelStore.resolve(model).isRight && ModelStore.assistant(model).isRight, s"requires the local $model pair")
    assume(Fixtures.hasCuda, "requires CUDA")

    def exercise(assistant: Option[String]) =
      val options = EngineOptions(contextSize = context, exact = true, draftLength = 3, assistantModel = assistant)
      val engine = Engine.load(model, options)
      var checkShutdown = false
      try
        assertEquals(engine.assistantMode, assistant.fold("none")(_ => "gemma4-assistant"))
        def complete(request: CompletionRequest): CompletionResult =
          val streamed = new StringBuilder
          val result = engine.complete(request)(piece => { streamed.append(piece.text); () }).ok
          assertEquals(streamed.result(), result.text)
          result

        val eos = complete(CompletionRequest(shortAnswer, greedy, maxTokens = 12))
        assertEquals(eos.finish, FinishReason.Stop)
        val past = complete(CompletionRequest(shortAnswer, greedy, eos.completionTokens + 2, pastEnd = true))
        assertEquals(past.finish, FinishReason.Length)
        assertEquals(past.completionTokens, eos.completionTokens + 2)
        assert(past.text.startsWith(eos.text))
        val sequence = complete(CompletionRequest(count, greedy, maxTokens = 8, pastEnd = true))

        // Each marker encodes to one token. Leave two positions for a final short verifier batch.
        val nearlyFull = Prompt.Raw("<turn|>" * (context - engine.tokenizer.bos.size - 2))
        val boundary = complete(CompletionRequest(nearlyFull, greedy, maxTokens = 9, pastEnd = true))
        assertEquals((boundary.promptTokens, boundary.completionTokens, boundary.finish), (context - 2, 2, FinishReason.Context))

        val grammar = JsonGrammar.compile(ujson.Obj("type" -> "string", "enum" -> ujson.Arr("ok"))).ok
        val json = Prompt.Chat(Seq(Message(Role.User, "Reply with exactly the JSON string \"ok\", including the quotes.")))
        val structured = complete(CompletionRequest(json, greedy, maxTokens = 16, grammar = Some(grammar)))
        val diagnostic = s"${engine.assistantMode} finish=${structured.finish} tokens=${structured.completionTokens} text=${ujson.Str(structured.text).render()}"
        assert(structured.finish == FinishReason.Stop && structured.text.trim.nonEmpty, diagnostic)
        assertEquals(scala.util.Try(ujson.read(structured.text).str).toOption, Some("ok"), diagnostic)
        assertEquals((structured.draftedTokens, structured.acceptedDraftTokens), (0, 0))

        val requests = Seq(eos, past, sequence, boundary, structured)
        val drafts = requests.map(_.draftedTokens).sum
        val accepted = requests.map(_.acceptedDraftTokens).sum
        // A probe goes directly to the target, also after native generation on this same slot.
        val probe = engine.nextTokenLogProbs(count, 5).ok
        assertEquals(probe.size, 5)
        assertEquals(engine.metrics.draftedTokens.sum(), drafts.toLong)
        assertEquals(engine.metrics.acceptedDrafts.sum(), accepted.toLong)
        if assistant.isDefined then
          assert(accepted > 0 && accepted <= drafts, s"$accepted accepted of $drafts")
          assert(engine.metrics.verifyPasses.sum() > 0)
        // Without its assistant the target drafts from the request's own text, as dense models do.
        else if engine.promptLookup then assert(accepted <= drafts, s"$accepted accepted of $drafts")
        else assertEquals((drafts, accepted, engine.metrics.verifyPasses.sum()), (0, 0, 0L))
        checkShutdown = assistant.isDefined
        (requests.map(r => (r.text, r.promptTokens, r.completionTokens, r.finish)), probe)
      finally
        if checkShutdown then closeDuringGeneration(engine) else engine.close()

    // Load the engines successively so a consumer GPU only holds one target at a time.
    val reference = exercise(None)
    assertEquals(exercise(Some("auto")), reference)
  }

  test("the E2B assistant leaves a seeded greedy request to plain CUDA steps in one slot") {
    assume(ModelStore.resolve(model).isRight && ModelStore.assistant(model).isRight, s"requires the local $model pair")
    assume(Fixtures.hasCuda, "requires CUDA")
    val options = EngineOptions(device = Device.Cuda, contextSize = context, parallel = 1, assistantModel = Some("auto"))
    Using.resource(Engine.load(model, options)) { engine =>
      assertEquals(engine.assistantMode, "gemma4-assistant")
      val request = CompletionRequest(count, greedy, maxTokens = 8, pastEnd = true)
      val seeded = engine.complete(request.copy(sampling = greedy.copy(seed = Some(7))))().ok
      assertEquals(seeded.completionTokens, request.maxTokens)
      assertEquals(seeded.draftedTokens, 0)
      assert(engine.complete(request)().ok.draftedTokens > 0)
    }
  }

  test("refused shared pages allow the automatic E2B assistant on a multi-slot server") {
    assume(ModelStore.resolve(model).isRight && ModelStore.assistant(model).isRight, s"requires the local $model pair")
    assume(Fixtures.hasCuda, "requires CUDA")
    val options = EngineOptions(contextSize = context, parallel = 4, prefixSharing = Some(true), assistantAsComes = true)
    Using.resource(Engine.load(model, options)) { engine =>
      assert(!engine.prefixSharing)
      assert(engine.prefixSharingUnmet.contains("a finite attention window"))
      assert(Speculation.takesPaired(options, together = true, engine.config, hasMedia = true))
      // Small cards can select Q8 or lack the space for this optional decoder.
      val admission = engine.assistantLeftOut
      assume(!admission.exists(reason => reason.contains("8-bit KV") || reason.contains("free device memory") ||
        reason.contains("does not fit in GPU memory")), admission.toString)
      assertEquals(admission, None)
      assertEquals(engine.assistantMode, "gemma4-assistant")
      assert(engine.draftsAsComes)
    }
  }

  test("the assistant drafts for several requests together, each with the text of the target alone") {
    assume(ModelStore.resolve(model).isRight && ModelStore.assistant(model).isRight, s"requires the local $model pair")
    assume(Fixtures.hasCuda, "requires CUDA")
    val context = 64
    val prompts = Seq(shortAnswer, count, Prompt.Raw("The capital of France is"), Prompt.Chat(Seq(Message(Role.User, "Name three colours."))), Prompt.Raw("a b c d e f g h"))
    val texts   = prompts.map(prompt => CompletionRequest(prompt, greedy, maxTokens = 14, pastEnd = prompt != shortAnswer))
    val probed  = CompletionRequest(count, greedy, maxTokens = 6, pastEnd = true, logProbs = Some(2))
    val grammar = JsonGrammar.compile(ujson.Obj("type" -> "string", "enum" -> ujson.Arr("ok"))).ok
    val json    = CompletionRequest(Prompt.Chat(Seq(Message(Role.User, "Reply with exactly the JSON string \"ok\", including the quotes."))), greedy, maxTokens = 16, grammar = Some(grammar))
    def shown(r: CompletionResult) = (r.text, r.promptTokens, r.completionTokens, r.finish, r.logProbs.map(_.token))

    def exercise(assistant: Option[String], parallel: Int) =
      val engine = Engine.load(model, EngineOptions(contextSize = context, exact = true, draftLength = 3, assistantModel = assistant, parallel = parallel))
      try
        assertEquals(engine.assistantMode, assistant.fold("none")(_ => "gemma4-assistant"))
        def together(requests: Seq[CompletionRequest]) = requests.map(r => Future(engine.complete(r)().ok)).map(Await.result(_, Duration(5, "min")))
        // One by one, then all at once beside a request that is not drafted for, then again
        // in slots that hold the first round, and last a prompt that leaves room for two tokens.
        val alone   = texts.map(r => engine.complete(r)().ok)
        val mixed   = together(texts ++ Seq(probed, json))
        val again   = together(texts.reverse).reverse
        val nearlyFull = Prompt.Raw("<turn|>" * (context - engine.tokenizer.bos.size - 2))
        val boundary = together(Seq(CompletionRequest(nearlyFull, greedy, maxTokens = 9, pastEnd = true), texts.head))
        assertEquals((boundary.head.promptTokens, boundary.head.completionTokens, boundary.head.finish), (context - 2, 2, FinishReason.Context))
        val all = alone ++ mixed ++ again ++ boundary
        assertEquals(engine.metrics.draftedTokens.sum(), all.map(_.draftedTokens.toLong).sum)
        assertEquals(engine.metrics.acceptedDrafts.sum(), all.map(_.acceptedDraftTokens.toLong).sum)
        if assistant.isDefined then
          // Long plain answers by themselves had tokens drafted for them. (A round of a length is
          // timed twice before a longer one is tried, for every number of requests anew, so
          // among requests that come and go in a few passes some answers go without.)
          // Which of them is a matter of timings, so of the card: an RTX 4090 left one of 14
          // tokens without, where every one was drafted for on the cards before it.
          val long = alone.filter(_.completionTokens > 8)
          assert(long.exists(_.draftedTokens > 0), long.map(r => s"${r.text}: ${r.acceptedDraftTokens} of ${r.draftedTokens}").mkString("; "))
          assert(long.forall(r => r.acceptedDraftTokens <= r.draftedTokens))
          for round <- Seq(mixed.take(texts.length), again) do assert(round.forall(r => r.acceptedDraftTokens <= r.draftedTokens))
          assert(all.map(_.acceptedDraftTokens).sum > 0 && engine.metrics.verifyPasses.sum() > 0)
          // Probabilities and a grammar are the target's own steps, beside the drafted ones.
          assertEquals(mixed.drop(texts.length).map(r => (r.draftedTokens, r.acceptedDraftTokens)), Seq((0, 0), (0, 0)))
        else if engine.promptLookup then assert(all.forall(r => r.acceptedDraftTokens <= r.draftedTokens))
        else assertEquals((all.map(_.draftedTokens).sum, engine.metrics.verifyPasses.sum()), (0, 0L))
        assertEquals(mixed(texts.length).logProbs.length, 6)
        (alone.map(shown), mixed.map(shown), again.map(shown), boundary.map(shown))
      finally engine.close()

    // Exact inference gives a sequence the same text whatever else its passes hold.
    val reference = exercise(None, parallel = 1)
    assertEquals(reference(0), reference(1).take(texts.length))
    assertEquals(exercise(Some("auto"), parallel = 8), reference)
  }

  test("the assistant drafts behind an image too, with the text of the target alone") {
    assume(ModelStore.resolve(model).isRight && ModelStore.assistant(model).isRight, s"requires the local $model pair")
    assume(Fixtures.hasCuda, "requires CUDA")
    def about(colour: Int, words: String) =
      val disc = Media.Image(VisionSuite.disc(300, colour, background = 0))
      CompletionRequest(Prompt.Chat(Seq(Message(Role.User, Message.MediaMark + words, media = Seq(disc)))), greedy, maxTokens = 40)
    val requests = Seq(about(0x00c000, "Describe this picture in two sentences."), about(0xd00000, "What colour is the disc? Answer in a sentence."))
    def answers(assistant: Option[String]) =
      Using.resource(Engine.load(model, EngineOptions(contextSize = 1024, exact = true, draftLength = 3, assistantModel = assistant, parallel = 2, promptLookup = false))) { engine =>
        // The second picture is read in the passes that check drafts for the first request.
        val results = requests.map(request => Future(engine.complete(request)().ok)).map(Await.result(_, Duration(5, "min")))
        if assistant.isDefined then assert(results.map(_.acceptedDraftTokens).sum > 0, results.map(r => s"${r.text}: ${r.draftedTokens}").mkString("; "))
        results.map(r => (r.text, r.completionTokens, r.finish))
      }
    assertEquals(answers(Some("auto")), answers(None))
  }

  for stable <- Seq(false, true) do
    test(s"shared CUDA drafting with greedy requests (stable batching = $stable)") {
      val target = ModelStore.resolve(model)
      val assistant = ModelStore.assistant(model)
      assume(target.isRight && assistant.isRight, s"requires the local $model pair")
      assume(Fixtures.hasCuda, "requires CUDA")
      Using.resources(GgufFile.open(target.ok), GgufFile.open(assistant.ok), CudaBackend()) { (file, small, gpu) =>
        val lm = Transformer(gpu, file, maxBatch = 16)
        val pair = GemmaAssistantConfig.fromGguf(small, file)
        val assisting = Assisting[lm.type](lm, small, pair, 4)
        val options = EngineOptions(parallel = 5, draftLength = 1, assistantModel = Some("auto"), stableBatching = stable)
        val prompt = Encoded(Array(Input.token(1)), Nil)
        val tokenizer = Tokenizer.fromGguf(file)
        val sampled = CompletionRequest(count, SamplingParams(seed = Some(7)), maxTokens = 16)
        val greedyRequest = sampled.copy(sampling = greedy)
        def job(request: CompletionRequest) = Job(request, prompt, _ => (), Metrics(), tokenizer)
        def prepare(jobs: Vector[Job]): Drafting[lm.type] =
          val ahead = Drafting[lm.type](assisting, options, Set.empty)
          val sessions = jobs.map(_ => lm.newSession(context))
          jobs.foreach(_.pending = prompt.inputs)
          for _ <- 0 to DraftLength.Trials do
            val rows = lm.evalTogetherTop(sessions.zip(jobs.map(_.pending)), Sources.none, 1)
            for i <- jobs.indices do
              jobs(i).pending = Array(Input.token(rows(i).indices(0)))
              ahead.seed(jobs(i), sessions(i), i)
            ahead.propose(jobs, jobs.size, steps = true, dense = false)
          ahead

        val jobs = Vector.fill(4)(job(sampled))
        val ahead = prepare(jobs)
        assertEquals(ahead.fit(jobs, 28), 4)
        val neighbor = job(greedyRequest.copy(logProbs = Some(1)))
        // Four ordinary steps plus four proposals fit below nine. Admission would make nine.
        assertEquals(ahead.fit(jobs :+ neighbor, 27), if stable then 0 else 4)
        assertEquals(jobs.map(j => ahead.proposed(j).length), Vector.fill(4)(if stable then 0 else 1))

        val mixed = Vector.fill(3)(job(sampled)) :+ job(greedyRequest)
        val together = prepare(mixed)
        assertEquals(mixed.map(j => together.proposed(j).length), Vector.fill(4)(if stable then 0 else 1))
      }
    }
