package scallama

import scallama.Fixtures.ok
import scallama.backend.{CheckingCpu, CpuBackend, MemoryUse, StreamSize}
import scallama.gguf.{GgmlType, GgufFile}
import scallama.model.{CheckStates, LightningPredictionFiles}
import scallama.sampling.SamplingParams
import scala.concurrent.{Await, Future}
import scala.concurrent.ExecutionContext.Implicits.global
import scala.concurrent.duration.Duration
import scala.util.{Try, Using}

/** The prediction layer of a dense Qwen3.5 and of Lightning in an engine: who is drafted for, and that no answer changes by it. */
class PredictionServingSuite extends CardSuite:
  // The first test also compiles the kernels and times them, where no run before has kept them.
  override val cardLimit = Duration(5, "min")
  private val options = EngineOptions(device = Device.Cuda, contextSize = 256, assistantAsComes = true)
  private def ask(text: String, tokens: Int = 60) = CompletionRequest(Prompt.Raw(text), SamplingParams.Greedy, maxTokens = tokens, pastEnd = true)

  /** With so many layers a pass is long beside one of the prediction layer, and drafting pays. */
  private def model[A](run: GgufFile => A): A =
    assume(!SoftCard.present, SoftCard.Reason)
    PredictionFixture.file(64)(run)

  private def served[A](file: GgufFile, options: EngineOptions)(run: Engine => A): A = Using.resource(Engine.load(file.path.toString, options))(run)
  private def off(options: EngineOptions) = options.copy(assistantAsComes = false, promptLookup = false)
  private def shown(r: CompletionResult) = (r.sampled, r.text, r.finish, r.completionTokens)

  for slots <- Seq(1, 4) do
    test(s"a request alone among $slots slots has the text of the target alone, a part of it drafted") {
      assume(Fixtures.hasCuda, "no CUDA device")
      model { file =>
        val turns = Seq("abcdef", "abcdefghij", "lime and pear", "a", "banana banana banana", "the quick brown fox") // the second goes on from the first
        def answers(options: EngineOptions) = served(file, options.copy(parallel = slots)) { engine =>
          // The first rounds of a process also time its compiler, and can keep the layer at rest for a hundred more.
          val early = (1 to 4).map(i => engine.complete(ask(s"early $i", 200))().ok)
          val streamed = new StringBuilder
          val plain = turns.map(text => engine.complete(ask(text))(piece => { streamed.append(piece.text); () }).ok)
          assertEquals(streamed.result(), plain.map(_.text).mkString)
          val short = (1 to 5).map(n => engine.complete(ask("short", n))().ok)
          // A stop string from the middle of an answer, one that two tokens spell, and the letter that ends a turn.
          val whole = plain.head.text
          val stopped = for at <- Seq(9, 20, 33); width <- 1 to 2 yield engine.complete(ask(turns.head).copy(stop = Seq(whole.substring(at, at + width))))().ok
          val ended = engine.complete(ask("ended").copy(pastEnd = false, maxTokens = 200))().ok
          val full = engine.complete(ask("x" * 200, 200))().ok
          assertEquals((full.finish, full.promptTokens + full.completionTokens), (FinishReason.Context, 256))
          val all = early ++ plain ++ short ++ stopped ++ Seq(ended, full)
          assertEquals(engine.metrics.draftedTokens.sum(), all.map(_.draftedTokens.toLong).sum)
          assertEquals(engine.metrics.acceptedDrafts.sum(), all.map(_.acceptedDraftTokens.toLong).sum)
          (engine.assistantMode, engine.draftsAsComes, all)
        }
        val (mode, chosen, drafted) = answers(options)
        val (without, _, plain) = answers(off(options))
        assertEquals((mode, chosen, without), ("qwen35-nextn", true, "none"))
        assertEquals(drafted.map(shown), plain.map(shown))
        assertEquals(plain.map(_.draftedTokens).sum, 0)
        val (proposed, kept) = (drafted.map(_.draftedTokens).sum, drafted.map(_.acceptedDraftTokens).sum)
        assert(kept > 100 && kept < proposed, s"$kept of $proposed")
      }
    }

  test("the layer rests while requests share the passes and drafts again for the one that is left") {
    assume(Fixtures.hasCuda, "no CUDA device")
    model { file =>
      val long = ask("the long one", 200)
      def answers(options: EngineOptions) = served(file, options.copy(parallel = 4)) { engine =>
        val started = new java.util.concurrent.CountDownLatch(20)
        val first = Future(engine.complete(long)(_ => started.countDown()).ok)
        started.await()
        val others = Seq("one", "two").map(text => Future(engine.complete(ask(text, 20))().ok))
        (Await.result(first, Duration(1, "min")), others.map(Await.result(_, Duration(1, "min"))))
      }
      val (first, others) = answers(options)
      val (plain, beside) = answers(off(options))
      assertEquals(shown(first), shown(plain))
      assertEquals(others.map(shown), beside.map(shown))
      assertEquals(others.map(_.draftedTokens), Seq(0, 0))
      assert(first.acceptedDraftTokens > 0, first.draftedTokens)
    }
  }

  test("an answer with a seed is the one of the target alone, and one with probabilities takes its steps") {
    assume(Fixtures.hasCuda, "no CUDA device")
    model { file =>
      def answers(options: EngineOptions) = served(file, options.copy(parallel = 2)) { engine =>
        val probed = engine.complete(ask("pear").copy(logProbs = Some(2)))().ok
        assertEquals((probed.logProbs.length, probed.draftedTokens), (60, 0))
        for seed <- 1 to 12 yield
          val sampling = if seed == 1 then SamplingParams.Greedy else SamplingParams(temperature = 0.3f * seed, topK = if seed == 2 then 0 else 4 * seed, topP = 0.9f)
          engine.complete(ask("lime", 100).copy(sampling = sampling.copy(seed = Some(seed.toLong))))().ok
      }
      val (drafted, plain) = (answers(options), answers(off(options)))
      assertEquals(drafted.map(shown), plain.map(shown))
      assert(drafted.forall(_.draftedTokens > 0) && drafted.map(_.acceptedDraftTokens).sum > 30, drafted.map(r => s"${r.acceptedDraftTokens} of ${r.draftedTokens}"))
    }
  }

  test("sampled answers have the distribution of the target alone") {
    assume(Fixtures.hasCuda, "no CUDA device")
    model { file =>
      val runs = 1200
      val sampling = SamplingParams(temperature = 2f, topK = 3, topP = 1f)
      def counts(options: EngineOptions) = served(file, options.copy(parallel = 1)) { engine =>
        val warm = (1 to 5).map(i => engine.complete(ask(s"warm $i"))().ok)
        // Without a seed a proposal is a draw of the layer's, and the check makes up for the difference.
        val answers = (1 to runs).map(_ => engine.complete(ask("abcdefgh", 4).copy(sampling = sampling))().ok)
        (answers.groupMapReduce(_.text)(_ => 1)(_ + _), warm.map(_.draftedTokens).sum, answers.map(_.draftedTokens).sum, answers.map(_.acceptedDraftTokens).sum)
      }
      val (drafted, _, proposed, kept) = counts(options)
      val (plain, _, none, _) = counts(off(options))
      assertEquals(none, 0)
      assert(proposed > runs / 2 && kept > runs / 8 && kept < proposed, s"$kept of $proposed")
      // Two samples of one distribution: each answer seen often enough adds a square of about one.
      val often = (drafted.keySet ++ plain.keySet).toSeq.map(key => (drafted.getOrElse(key, 0), plain.getOrElse(key, 0))).filter(_ + _ >= 20)
      val chi = often.map((a, b) => (a - b).toDouble * (a - b) / (a + b)).sum
      assert(often.size > 20 && chi < often.size + 5 * math.sqrt(2.0 * often.size), s"$chi over ${often.size} answers")
    }
  }

  for (slots, large) <- Seq(1 -> 3f, 4 -> 8f) do
    test(s"Lightning's layer drafts for a request alone among $slots slots by itself, and no answer changes by it") {
      LightningPredictionFiles.guessing(large) { file =>
        val sampled = SamplingParams(temperature = 0.9f, topK = 20, topP = 0.9f, seed = Some(7L))
        def roomy() = new CheckingCpu(pause = 1):
          override private[scallama] def residentKvRoom(reserved: Long, first: Long, state: Seq[Long]) = Some(1L << 30)
        def answers(options: EngineOptions) =
          val chosen = options.copy(parallel = slots)
          Using.resource(Engine("letters", GgufFile.open(file.path), _ => None, None, chosen, Some(() => roomy()))) { engine =>
            // The second goes on from the first.
            val asked = Seq("abcdef", "abcdefghij", "lime and pear", "banana banana banana").map(ask(_)) :+ ask("lime").copy(sampling = sampled)
            (engine.assistantMode, Support.unusedPrediction(engine), asked.map(engine.complete(_)().ok))
          }
        val (mode, unused, drafted) = answers(off(options).copy(assistantAsComes = true))
        assertEquals(answers(off(options).copy(assistantModel = Some("auto")))._1, mode)
        val (without, notice, plain) = answers(off(options))
        assertEquals((mode, unused), ("lightning-nextn", None))
        assertEquals((without, notice), ("none", Some("MTP layer not used")))
        assertEquals(drafted.map(shown), plain.map(shown))
        assertEquals(plain.map(_.draftedTokens).sum, 0)
        val (proposed, kept) = (drafted.map(_.draftedTokens).sum, drafted.map(_.acceptedDraftTokens).sum)
        // How many are drafted depends on the times that the engine measures (`DraftLengthSuite`).
        assert(kept > 0 && kept < proposed, s"$kept of $proposed")
      }
    }

  test("beside the layer an answer that repeats its text takes copies of it, and stays the same") {
    LightningPredictionFiles.guessing(3f) { file =>
      def answers(options: EngineOptions) =
        val widest = new java.util.concurrent.atomic.AtomicInteger
        def roomy() = new CheckingCpu(pause = 1):
          override private[scallama] def residentKvRoom(reserved: Long, first: Long, state: Seq[Long]) = Some(1L << 30)
          override def top(x: Buf, n: Int, width: Int, k: Int): IndexedSeq[Top] =
            widest.accumulateAndGet(n, _.max(_)): Unit
            super.top(x, n, width, k)
        Using.resource(Engine("letters", GgufFile.open(file.path), _ => None, None, options.copy(parallel = 1), Some(() => roomy()))) { engine =>
          val asked = Seq("banana banana banana", "abcdef", "lime and pear") // of these the toy model writes in circles
          val sampled = SamplingParams(temperature = 0.9f, topK = 20, topP = 0.9f, seed = Some(7L))
          val all = asked.map(text => engine.complete(ask(text, 160))().ok) :+ engine.complete(ask("lime", 160).copy(sampling = sampled))().ok
          (all.map(shown), widest.get)
        }
      val (beside, copied) = answers(off(options).copy(assistantAsComes = true, promptLookup = true))
      val (layer, guessed) = answers(off(options).copy(assistantAsComes = true))
      val (plain, none)    = answers(off(options))
      assertEquals(beside, plain)
      assertEquals(layer, plain)
      // A check of the layer's proposals has three rows at most, so more must be of copies.
      assertEquals((none, guessed, copied), (1, 3, CheckStates.Rows))
    }
  }

  test("the engine takes the layer by itself where it fits, and says why where it does not") {
    PredictionFixture.file(4) { file =>
      def load(options: EngineOptions, free: Option[Long]): (String, Option[String], Boolean) =
        def open() = new CheckingCpu():
          override def deviceMemory = free.map(MemoryUse(_, 1L << 30))
        Using.resource(Engine("letters", GgufFile.open(file.path), _ => None, None, options, Some(() => open()))) { engine =>
          assertEquals(engine.complete(ask("abc", 5))().ok.completionTokens, 5)
          (engine.assistantMode, engine.assistantLeftOut, engine.draftsAsComes)
        }
      val short = Some("too little free device memory for the decoder")
      assertEquals(load(options, Some(1L << 30)), ("qwen35-nextn", None, true))
      assertEquals(load(options.copy(parallel = 4), Some(1L << 30)), ("qwen35-nextn", None, true))
      assertEquals(load(options, Some(1L << 20)), ("none", short, false))
      assertEquals(load(off(options), Some(1L << 30)), ("none", None, false))
      assertEquals(load(options.copy(exact = true), Some(1L << 30)), ("none", None, false))
      val asked = off(options).copy(assistantModel = Some("auto"))
      assertEquals(load(asked, Some(1L << 30)), ("qwen35-nextn", None, false))
      assert(intercept[IllegalArgumentException](load(asked, Some(1L << 20))).getMessage.contains("too little free device memory"))
      assert(intercept[IllegalArgumentException](load(asked.copy(exact = true), Some(1L << 30))).getMessage.contains("exact"))
    }
  }

  test("the card has the kernels of the layer's formats wherever the engine may load it") {
    // Without them it would hold such a matrix as float32, in up to eight times the bytes of the file.
    PredictionFixture.file(4) { file =>
      def predicts(options: EngineOptions) = LoadParts.Decoder(None, file, options, scallama.model.ModelConfig.fromGguf(file)).predicts(sharing = false)
      assert(predicts(options))
      assert(predicts(off(options).copy(assistantModel = Some("auto"))))
      assert(!predicts(off(options)))
      assert(!predicts(options.copy(exact = true)))
    }
  }

  for format <- Seq(GgmlType.IQ4_NL, GgmlType.NVFP4) do
    test(s"a layer that alone is stored as $format drafts and leaves the text as it is") {
      assume(Fixtures.hasCuda, "no CUDA device")
      PredictionFixture.file(64, down = format) { file =>
        def answers(options: EngineOptions) = served(file, options)(engine => (engine.assistantMode, SoftCard.spread(3, Seq("pear", "banana", "the quick")).map(text => engine.complete(ask(text, 100))().ok)))
        val ((mode, drafted), (_, plain)) = (answers(options), answers(off(options)))
        assertEquals(mode, "qwen35-nextn")
        assertEquals(drafted.map(shown), plain.map(shown))
        assert(drafted.map(_.draftedTokens).sum > 0)
      }
    }

  test("a layer the engine does not read is left out") {
    // Its shape is that of the target's full attention, of which this target has none.
    PredictionFixture.file(4, full = 8) { file =>
      def open() = new CheckingCpu():
        override def deviceMemory = Some(MemoryUse(1L << 30, 1L << 30))
      Using.resource(Engine("letters", GgufFile.open(file.path), _ => None, None, options, Some(() => open()))) { engine =>
        assertEquals((engine.assistantMode, engine.assistantLeftOut), ("none", Some("the engine does not read a prediction layer of this kind")))
        assertEquals(engine.complete(ask("abc", 5))().ok.completionTokens, 5)
      }
    }
  }

  test("a layer that does not load is left out, and the model runs as without it") {
    PredictionFixture.file(4) { file =>
      val opens = new java.util.concurrent.atomic.AtomicInteger
      def open() =
        opens.incrementAndGet()
        new CpuBackend:
          override def deviceMemory = Some(MemoryUse(1L << 30, 1L << 30))
          override def weight(t: scallama.gguf.TensorInfo): Weight =
            if t.name.contains(".nextn.") then throw cuda.CudaError("the layer", outOfMemory = true)
            super.weight(t)
      Using.resource(Engine("letters", GgufFile.open(file.path), _ => None, None, options, Some(() => open()))) { engine =>
        assertEquals(engine.assistantMode, "none")
        assert(engine.assistantLeftOut.exists(_.contains("prediction layer")), engine.assistantLeftOut)
        assertEquals(engine.complete(ask("abc", 5))().ok.completionTokens, 5)
        assertEquals(opens.get, 2)
      }
    }
  }

  test("the longest prompt is as long as without the layer, which gives its memory back for it") {
    assume(Fixtures.hasCuda, "no CUDA device")
    // The software card takes minutes for a thousand tokens.
    val (context, long) = if SoftCard.present then (2048, 1000) else (16384, 8000)
    PredictionFixture.file(64, trained = context) { file =>
      def tokens(n: Int) = CompletionRequest(Prompt.Raw("a" * n), SamplingParams.Greedy, maxTokens = 20, pastEnd = true)
      val short = ask("the quick brown fox", 40)
      final case class Seen(loaded: Long, long: Long, results: Seq[Try[CompletionResult]], mode: String)
      /** What an engine answers and has on the card, where it has `limit` bytes of it from the first answer on. */
      def seen(options: EngineOptions, limit: Option[Long] = None): Seen =
        val budget = cuda.DeviceBudget()
        Using.resource(Engine("letters", GgufFile.open(file.path), _ => None, None, options.copy(contextSize = context, parallel = 1), Some(() => budget.open()))) { engine =>
          assertEquals(engine.assistantLeftOut, None)
          // A prompt the cache cannot hold is refused, and a pass that finds no memory fails.
          def answer(request: CompletionRequest) = Try(engine.complete(request)().ok)
          val first = answer(short)
          val loaded = budget.used
          limit.foreach(bytes => budget.leave(bytes - loaded))
          val rest = Seq(tokens(long), short).map(answer)
          Seen(loaded, budget.used, first +: rest, engine.assistantMode)
        }
      // What a pass takes beside the cache differs from card to card, and so does what it takes for a moment.
      // So the limit is found: from what the long prompt leaves on the card without the layer, in parts of what the
      // layer takes, to the first that is enough without it.
      val (plain, free) = (seen(off(options)), seen(options))
      val answers = plain.results.map(r => shown(r.get))
      assertEquals(free.results.map(r => shown(r.get)), answers)
      assert(free.mode == "qwen35-nextn" && free.results.last.get.draftedTokens > 0, free.mode)
      val layer = free.loaded - plain.loaded
      assert(layer > 0, layer)
      val limit = Iterator.from(0).map(plain.long + _ * layer / 4).find(bytes => seen(off(options), Some(bytes)).results.forall(_.isSuccess)).get
      // On an RTX 5080 an engine that gave the layer back needs 1 to 2 MB more than one that never had it (178 MB in all).
      // So it may have a little more than the limit, but less than the layer takes.
      val allowed = limit + layer * 3 / 4
      val drafted = seen(options, Some(allowed))
      assertEquals(drafted.results.map(r => shown(r.get)), answers, (limit, plain.long, layer))
      assert(drafted.results.head.get.draftedTokens > 0)
      if allowed < plain.long + layer then assertEquals((drafted.mode, drafted.results.last.get.draftedTokens), ("none", 0))
    }
  }

  test("a request alone is drafted for with a seed too, where the arithmetic follows the width of a pass") {
    PredictionFixture.file(4) { file =>
      def open() = new CheckingCpu():
        override def deviceMemory = Some(MemoryUse(1L << 30, 1L << 30))
        override private[scallama] def widthIndependent: Boolean = false
      Using.resource(Engine("letters", GgufFile.open(file.path), _ => None, None, options.copy(contextSize = 1024), Some(() => open()))) { engine =>
        assertEquals(engine.assistantMode, "qwen35-nextn")
        val request = ask("pear", 200)
        val seeded = engine.complete(request.copy(sampling = request.sampling.copy(seed = Some(1L))))().ok
        assert(seeded.draftedTokens > 0)
      }
    }
  }

  test("an answer goes on without the layer where that finds no memory while it computes") {
    PredictionFixture.file(4) { file =>
      def answer(text: String, failing: Boolean) =
        val serving = new java.util.concurrent.atomic.AtomicBoolean
        val calls = new java.util.concurrent.atomic.AtomicInteger
        def open() = new CheckingCpu():
          override def deviceMemory = Some(MemoryUse(1L << 30, 1L << 30))
          override private[scallama] def pairStreams(x: Buf, streams: Buf, embedding: Weight, hidden: Weight, first: Int, n: Int, size: StreamSize, eps: Float, out: Buf): Unit =
            super.pairStreams(x, streams, embedding, hidden, first, n, size, eps, out)
            if serving.get then
              calls.incrementAndGet(): Unit
              throw cuda.CudaError("the layer's rows", outOfMemory = true)
        val chosen = (if failing then options else off(options)).copy(contextSize = 1024)
        Using.resource(Engine("letters", GgufFile.open(file.path), _ => None, None, chosen, Some(() => open()))) { engine =>
          assertEquals(engine.assistantMode, if failing then "qwen35-nextn" else "none")
          serving.set(true)
          val answers = Seq(text, "again").map(t => engine.complete(ask(t, 30))().ok)
          // It fails once and is not asked again.
          assertEquals(calls.get, if failing then 1 else 0)
          assertEquals(engine.assistantMode, "none", "the status names a layer whose memory is given back")
          answers.map(shown)
        }
      // In the first burst, and before it: as many rows as the layer takes at once wait in the prompt.
      for text <- Seq("pear", "lime " * 120) do assertEquals(answer(text, failing = true), answer(text, failing = false))
    }
  }
