package scallama

import scallama.Fixtures.ok
import scallama.backend.{Backend, CpuBackend, KvCacheType, MemoryUse}
import scallama.cuda.CudaBackend
import scallama.gguf.GgufFile
import scallama.model.{DenseDraftCost, DensePlacement, DenseRequest, DeviceNeeds, ModelConfig, SlidingWindowFixture}
import scallama.sampling.SamplingParams
import java.util.concurrent.{CountDownLatch, Executors, TimeUnit}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger}
import scala.concurrent.{Await, Future}
import scala.concurrent.ExecutionContext.Implicits.global
import scala.concurrent.duration.Duration
import scala.util.{Random, Using}

/** A small model named with `--draft`, in an engine with several slots. */
class DraftServingSuite extends CardSuite:
  import SlidingWindowFixture.{modelFile, vocab}

  private val plain    = EngineOptions(contextSize = 400, parallel = 4)
  // Made-up models are never as sure of a token as the default asks for.
  private val drafting = plain.copy(draftModel = Some("a small model"), draftMinConfidence = 0)

  private def words(length: Int, seed: Int): String =
    val random = Random(seed)
    Seq.fill(length)(('a' + random.nextInt(vocab)).toChar).mkString

  private def ask(text: String, tokens: Int = 60) = CompletionRequest(Prompt.Raw(text), SamplingParams.Greedy, tokens, pastEnd = true)

  private def serving[A](target: GgufFile, small: GgufFile, options: EngineOptions, backend: => Backend = CpuBackend())(run: Engine => A): A =
    def draft = Option.when(options.draftModel.nonEmpty)(GgufFile.open(small.path))
    Using.resource(Engine("made up", GgufFile.open(target.path), _ => draft, None, options, Some(() => backend)))(run)

  private def together(engine: Engine, requests: Seq[CompletionRequest]): Seq[CompletionResult] =
    requests.map(request => Future(engine.complete(request)().ok)).map(Await.result(_, Duration(1, "min")))

  private def models[A](run: (GgufFile, GgufFile) => A): Unit =
    modelFile(33, everywhere = true, trained = 512, assistant = true) { target =>
      modelFile(55, everywhere = true, trained = 512, assistant = true)(small => run(target, small): Unit)
    }

  /** Runs a test on the processor and on a card, there with the arithmetic that no pass width changes. */
  private def everywhere(name: String)(run: (() => Backend) => Unit): Unit =
    test(name)(run(() => CpuBackend()))
    test(s"$name, on the card") {
      assume(Fixtures.hasCuda, "no CUDA device")
      run(() => CudaBackend(exact = true))
    }

  everywhere("requests that share passes get the answers they get without a draft") { backend =>
    models { (target, other) =>
      val requests = Seq(3, 150, 40, 7).map(length => ask(words(length, seed = length)))
      for (small, name) <- Seq(target -> "the model itself", other -> "another model"); count <- Seq(1, 2, 4) do
        val asked  = requests.take(count)
        val texts  = serving(target, small, plain, backend())(together(_, asked)).map(_.text)
        val drafts = serving(target, small, drafting, backend()) { engine =>
          assertEquals((engine.assistantMode, engine.prefixSharing), ("standalone", false))
          together(engine, asked)
        }
        assertEquals(drafts.map(_.text), texts, s"$count requests, drafted by $name")
        val (drafted, kept) = (drafts.map(_.draftedTokens).sum, drafts.map(_.acceptedDraftTokens).sum)
        assert(drafted > 0, s"$count requests, drafted by $name")
        // The model agrees with itself on every token.
        if small eq target then assertEquals(kept, drafted) else assert(kept < drafted, s"$kept of $drafted")
    }
  }

  everywhere("a conversation goes on in its slot, beside requests that are not drafted for") { backend =>
    models { (target, small) =>
      def turns(options: EngineOptions) = serving(target, small, options, backend()) { engine =>
        val first = words(50, seed = 1)
        val beside = Future(engine.complete(ask(words(20, seed = 2), 200).copy(logProbs = Some(2)))().ok)
        val answer = engine.complete(ask(first))().ok
        val next = engine.complete(ask(first + answer.text + words(9, seed = 3)))().ok
        assert(next.cachedTokens > 100, next.cachedTokens)
        Seq(answer, next, Await.result(beside, Duration(1, "min")))
      }
      val drafted = turns(drafting)
      assertEquals(drafted.map(_.text), turns(plain).map(_.text))
      assert(drafted.init.forall(_.draftedTokens > 0) && drafted.last.draftedTokens == 0, drafted.map(_.draftedTokens))
    }
  }

  test("a caller that goes away leaves the others their drafts") {
    models { (target, small) =>
      val request = ask(words(30, seed = 4))
      val alone = serving(target, small, plain)(_.complete(request)().ok.text)
      serving(target, small, drafting) { engine =>
        for _ <- 1 to 3 do
          val other = Future(engine.complete(request)().ok)
          intercept[IllegalStateException](engine.complete(ask(words(12, seed = 5)))(text => if text.text.nonEmpty then throw IllegalStateException("gone")))
          val answer = Await.result(other, Duration(1, "min"))
          assertEquals(answer.text, alone)
          assert(answer.draftedTokens > 0)
      }
    }
  }

  test("the slots leave room for what the draft model reads") {
    modelFile(33, everywhere = true, trained = 65536, assistant = true) { target =>
      modelFile(55, everywhere = true, trained = 65536, assistant = true) { small =>
        val free  = 160L << 20
        val bytes = 5 * 2 * SlidingWindowFixture.headDim * 4L // of a position in either model
        def pretended = new CpuBackend():
          override def deviceMemory = Some(MemoryUse(free, 1L << 30))
        val context = serving(target, small, drafting.copy(contextAsFits = true), pretended)(_.slotContext)
        assertEquals(context, SlotFit.longest(65536, drafting.parallel, SlotFit.room(free))((positions, slots) => slots * 2 * bytes * positions))
      }
    }
  }

  test("a split target can share a draft that its memory plan includes") {
    models { (target, small) =>
      val config = ModelConfig.fromGguf(target)
      for slots <- Seq(1, 4) do
        val decoder = LoadParts.Decoder(Some(small), target, drafting.copy(parallel = slots), config)
        assertEquals(decoder.standalone.isDefined, slots == 1)
        val request = DenseRequest(target, config, 64, plain.contextSize, slots, draft = Some(small),
          predictionMode = decoder.onCard(sharing = false, withPartner = true))
        assertEquals(request.obstacle, None)
        if slots > 1 then assert(request.copy(draft = None).obstacle.isDefined)
    }
  }

  private val splitOptions = drafting.copy(device = Device.Cpu, exact = true, contextSize = 64, parallel = 2,
    draftLength = 1, promptLookup = false, prefixSharing = Some(false))

  // Where the arithmetic follows the width of a pass, two requests are checked together only if their plain steps run apart.
  for separate <- Seq(false, true); follows <- Seq(false, true) do test(
    s"a split target checks greedy and seeded requests with the measured processor draft (separate pair = $separate, arithmetic follows the width = $follows)") {
    val together = separate || !follows
    modelFile(23, everywhere = true, assistant = true, family = "llama") { file =>
      val requests = Seq(ask("b", 24), ask("c", 24).copy(sampling = SamplingParams(1f, 4, 1f, Some(7L))))
      def answer(result: CompletionResult) = (result.sampled, result.completionTokens, result.finish)
      val expected = serving(file, file, splitOptions.copy(draftModel = None)) { engine =>
        requests.map(r => answer(engine.complete(r)().ok))
      }
      val queued = CountDownLatch(requests.length)
      val confirmed = new AtomicBoolean
      val proposed = new AtomicBoolean
      val checked = new AtomicBoolean
      val proposer = new CpuBackend():
        override def top(x: Buf, n: Int, width: Int, k: Int): IndexedSeq[Top] =
          if n == requests.length then proposed.set(true)
          super.top(x, n, width, k)
      val cost = DenseDraftCost(_ => 1e9, 1e9, 0, lanes = 2)
      val partner = DensePlacement.Draft(cost = Some(cost), host = Some(proposer), checkWidths = Some(1),
        decide = measured => confirmed.set((measured eq cost) && measured.draftNanos > 0 && measured.paired != measured.target(1)))
      val trials = DensePlacement.Trials(pair = Some((_, _, _) => separate))
      val split = DensePlacement(2, CpuBackend(), None, "split", partner = partner, trials = trials)
      val target = GgufFile.open(file.path)
      val card = new CpuBackend():
        override private[scallama] def densePlacement(f: GgufFile) = Option.when(f eq target)(split)
        override private[scallama] def widthIndependent = !follows
        override def passed(sequences: Int, rows: Int, nanos: Long): Unit =
          // Hold the first pass until both requests are queued. Each prompt is a single token.
          require(queued.await(30, TimeUnit.SECONDS), "requests did not reach the queue")
          if sequences == requests.length && rows > sequences then checked.set(true)
      Using.resource(Engine("split", target, _ => Some(GgufFile.open(file.path)), None, splitOptions, Some(() => card))) { engine =>
        assertEquals(engine.assistantMode, "standalone")
        assertEquals(split.separatePair, separate)
        assert(confirmed.get(), "the split did not price and confirm its proposer")
        engine.submitHook.set { case "after" => queued.countDown(); case _ => () }
        val actual = Using.resource(Executors.newVirtualThreadPerTaskExecutor()) { pool =>
          val replies = requests.map(r => pool.submit(() => engine.complete(r)().ok))
          replies.map(_.get(30, TimeUnit.SECONDS))
        }
        assertEquals(actual.map(answer), expected)
        assertEquals(checked.get(), together)
        if together then
          assert(actual.forall(_.draftedTokens > 0))
          assertEquals(actual.head.acceptedDraftTokens, actual.head.draftedTokens)
          assert(proposed.get() && engine.metrics.verifyPasses.sum() > 0)
      }
    }
  }

  test("a measured or saved decline loads the plain split without reopening the shared draft") {
    models { (file, small) =>
      val request = ask("abcd", 12)
      val expected = serving(file, small, splitOptions.copy(draftModel = None))(_.complete(request)().ok.text)
      for saved <- Seq(false, true) do
        val target = GgufFile.open(file.path)
        val draft = GgufFile.open(small.path)
        val attempts = new AtomicInteger
        def open() =
          val paired = attempts.incrementAndGet() == 1 && !saved
          val partner = DensePlacement.Draft(cost = Option.when(paired)(DenseDraftCost(_ => 100, 100, 1)),
            host = Option.when(paired)(CpuBackend()), declinedDraft = Option.when(saved)("measured decline"),
            decide = _ => throw LoadParts.WithoutPartner(IllegalArgumentException("measured decline")))
          val split = DensePlacement(2, CpuBackend(), None, "split", partner = partner)
          new CpuBackend():
            override private[scallama] def densePlacement(f: GgufFile) =
              require(f eq target, "the declined draft was loaded on the target backend")
              Some(split)
        Using.resource(Engine("split", target, _ => Some(draft), None, splitOptions, Some(() => open()))) { engine =>
          assertEquals(attempts.get(), if saved then 1 else 2)
          assertEquals(engine.assistantMode, "none")
          assertEquals(engine.assistantLeftOut, Some("measured decline"))
          assert(!draft.tensor("output.weight").data.scope().isAlive)
          val result = engine.complete(request)().ok
          assertEquals((result.text, result.draftedTokens), (expected, 0))
        }
    }
  }

  test("a separate draft for a single split request leaves the draws of a seeded answer to the target") {
    models { (file, small) =>
      // Where the engine tries a draft, and how often, depends on the times it measures: an answer can have one draft, and that one right.
      val requests = (40 +: Seq.fill(8)(3)).zipWithIndex.map((tokens, i) => ask("abcdef", tokens).copy(sampling = SamplingParams(1f, 4, 1f, Some(7L + i))))
      val options = splitOptions.copy(parallel = 1, draftLength = 3)
      def run(draft: Boolean) = requests.map { request =>
        val partner = DensePlacement.Draft(cost = Option.when(draft)(DenseDraftCost(_ => 1e9, 1e9, 0)),
          host = Option.when(draft)(CpuBackend()))
        val split = DensePlacement(2, CpuBackend(), None, "split", partner = partner)
        val card = new CpuBackend():
          override private[scallama] def densePlacement(f: GgufFile) = Some(split)
        serving(file, small, if draft then options else options.copy(draftModel = None), card)(_.complete(request)().ok)
      }
      val plain = run(false)
      val drafted = run(true)
      assert(drafted.exists(r => r.draftedTokens > r.acceptedDraftTokens), drafted.map(r => (r.draftedTokens, r.acceptedDraftTokens)))
      assertEquals(drafted.map(_.sampled), plain.map(_.sampled))
    }
  }

  test("a split CUDA target checks two requests in a shared pass with the results of plain steps") {
    assume(Fixtures.hasCuda, "no CUDA device")
    modelFile(23, everywhere = true, assistant = true, family = "llama") { file =>
      val requests = Seq(ask("b", 24), ask("c", 24).copy(sampling = SamplingParams(1f, 4, 1f, Some(7L))))
      def run(enabled: Boolean) =
        val options = splitOptions.copy(device = Device.Cuda, draftModel = Option.when(enabled)("draft"))
        val target = GgufFile.open(file.path)
        val small = Option.when(enabled)(GgufFile.open(file.path))
        val config = ModelConfig.fromGguf(target)
        val needs = DeviceNeeds(target, None, config, 32, 64, _ * 4L)
        val mode = if enabled then DenseRequest.Prediction.Draft else DenseRequest.Prediction.Off
        val request = DenseRequest(target, config, 32, 64, 2, small, DenseRequest.Drafting(limit = 1),
          overrides = DenseRequest.Overrides(forced = Some(2)), predictionMode = mode)
        def open() = CudaBackend(exact = true, kvCacheType = KvCacheType.Native, footprint = Some(needs), dense = Some(request))
        Using.resource(Engine("split", target, _ => small, None, options, Some(() => open()))) { engine =>
          val replies = together(engine, requests)
          assert(engine.denseSaid.nonEmpty)
          assertEquals(replies.forall(_.draftedTokens > 0), enabled)
          replies.map(_.sampled)
        }
      assertEquals(run(true), run(false))
    }
  }
