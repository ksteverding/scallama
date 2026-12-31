package scallama.model

import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import java.util.concurrent.atomic.AtomicInteger
import scala.collection.mutable
import scala.util.{Try, Using}
import scallama.*
import scallama.Fixtures.ok
import scallama.backend.{CpuBackend, KvCacheType, KvLayout, Span, StablePass}
import scallama.cuda.{CudaError, DraftPlacement}
import scallama.cuda.DraftPlacement.Side
import scallama.gguf.GgufFile
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer

class DenseLifecycleSuite extends munit.FunSuite:
  import SlidingWindowFixture.{modelFile, tokens}
  private def card(split: DensePlacement, format: KvCacheType = KvCacheType.Native): CpuBackend = new CpuBackend(format):
    override private[scallama] def densePlacement(file: GgufFile) = Some(split)

  private def generate(model: Transformer, tokenizer: Tokenizer, count: Int, stable: Boolean = false) =
    val metrics = Metrics()
    val inbox = new LinkedBlockingQueue[Command]
    val jobs = (1 to count).map { i =>
      val prompt = Encoded(Input.tokens(tokens(8, i)), Nil)
      Job(CompletionRequest(Prompt.Raw("fixture"), SamplingParams.Greedy, 4, pastEnd = true), prompt, _ => (), metrics, tokenizer)
    }
    CompletableFuture.allOf(jobs.map(_.result)*).whenComplete((_, _) => inbox.put(Command.Shutdown))
    jobs.foreach(j => inbox.add(Command.Generate(j)))
    Scheduler(model, None, None, None, None, EngineOptions(contextSize = 32, parallel = count, stableBatching = stable),
      false, metrics, Set.empty, inbox).run()
    jobs.map(_.result.join().ok.text)

  test("stable simultaneous split decodes keep the scheduler's arithmetic in every product") {
    modelFile(13, everywhere = true, assistant = true) { file =>
      val tokenizer = Tokenizer.fromGguf(file)
      val modes = mutable.ArrayBuffer.empty[(Int, StablePass)]
      val split = DensePlacement(2, CpuBackend(), None, "stable")
      val gpu = new CpuBackend():
        private var pass = StablePass.Prefill
        override private[scallama] def densePlacement(f: GgufFile) = Some(split)
        override private[scallama] def stablePass[A](mode: StablePass)(body: => A): A =
          val previous = pass
          pass = mode
          try body finally pass = previous
        override def matmul(x: Buf, n: Int)(products: (Weight, Buf)*): Unit =
          modes += n -> pass
          super.matmul(x, n)(products*)
      val model = Transformer(gpu, file, 8)
      val solo = generate(model, tokenizer, 1, stable = true).head
      modes.clear()
      assertEquals(generate(model, tokenizer, 2, stable = true).head, solo)
      val together = modes.collect { case (2, pass) => pass }
      assert(together.nonEmpty && together.forall(_ == StablePass.Decode), clues(together))
    }
  }

  test("two decoding slots follow their completed pass prices and keep both greedy answers") {
    modelFile(13, everywhere = true, assistant = true) { file =>
      val tokenizer = Tokenizer.fromGguf(file)
      def serve(batch: Long) =
        val passes = mutable.ArrayBuffer.empty[(Int, Int)]
        var ticks = 0L
        val split = DensePlacement(2, CpuBackend(), None, "split", trials = DensePlacement.Trials(pair = Some { (model, positions, _) =>
          val times = DensePair.measure(model, positions, paged = false, () => ticks)
          assertEquals(times, DensePair.Times(batch, 200))
          times.separate
        }))
        val gpu = new CpuBackend():
          override private[scallama] def densePlacement(f: GgufFile) = Some(split)
          override def top(x: Buf, n: Int, width: Int, k: Int): IndexedSeq[Top] =
            ticks += (if n == 2 then batch else 100)
            super.top(x, n, width, k)
          override def passed(sequences: Int, rows: Int, ns: Long): Unit = passes += sequences -> rows: Unit
        val model = Transformer(gpu, file, 8)
        model.calibrate(2, 32)
        val texts = generate(model, tokenizer, 2)
        assertEquals(passes.count(_ == (2 -> 2)), if batch > 200 then 0 else 3)
        assertEquals(passes.count(_ == (1 -> 1)), if batch > 200 then 6 else 0)
        texts
      assertEquals(serve(300), serve(150))
    }
  }

  test("shorter draft context crosses into ordinary decoding and finishes at the target limit") {
    modelFile(3, everywhere = true, trained = 24, assistant = true, constantOutput = true) { target =>
      modelFile(3, everywhere = true, trained = 8, assistant = true, constantOutput = true) { draft =>
        val options = EngineOptions(device = Device.Cpu, contextSize = 24, draftModel = Some(draft.path.toString), draftMinConfidence = 0)
        Using.resource(Engine.load(target.path.toString, options)) { engine =>
          for (prompt, limit, reason) <- Seq((4, 24, FinishReason.Context), (10, 4, FinishReason.Length), (10, 24, FinishReason.Context)) do
            val result = engine.complete(CompletionRequest(Prompt.Raw("a" * prompt), SamplingParams.Greedy, limit, pastEnd = true))().ok
            assertEquals(result.completionTokens, limit.min(24 - result.promptTokens))
            assertEquals(result.finish, reason)
            assertEquals(result.text, "a" * result.completionTokens)
            assertEquals(result.draftedTokens > 0, prompt < 8)
        }
      }
    }
  }

  test("plain and standalone-draft engines report the sampled stop even at the last allowed position") {
    modelFile(3, everywhere = true, assistant = true, constantOutput = true) { file =>
      val options = EngineOptions(device = Device.Cpu, contextSize = 16, parallel = 1, draftMinConfidence = 0)
      for draft <- Seq(None, Some(file.path.toString)) do
        Using.resource(Engine.load(file.path.toString, options.copy(draftModel = draft))) { engine =>
          val request = CompletionRequest(Prompt.Raw("abc"), SamplingParams.Greedy, 1)
          val stop = engine.complete(request)().ok
          assertEquals((stop.finish, stop.stoppedBy, stop.text, stop.completionTokens), (FinishReason.Stop, Some(0), "", 0))
          val cut = engine.complete(request.copy(pastEnd = true))().ok
          assertEquals((cut.finish, cut.stoppedBy, cut.text), (FinishReason.Length, None, "a"))
        }
    }
  }

  test("a target tokenizer whose vocabulary or special IDs do not fit the model is refused before a backend opens") {
    def refused(tokenizerVocabulary: Int, eos: Int, bos: Option[Int], key: String): Unit =
      SlidingWindowFixture.modelFile(1, everywhere = true, assistant = true, tokenizerVocabulary = tokenizerVocabulary, eos = eos, bos = bos) { target =>
        val opened = new AtomicInteger
        val attempt = Try(Engine("target", target, _ => None, None, EngineOptions(device = Device.Cpu),
          Some(() => { opened.incrementAndGet(); CpuBackend() })))
        attempt.foreach(_.close())
        val error = attempt.failed.getOrElse(fail("the engine took a tokenizer that does not fit its model"))
        assert(error.getMessage.contains(key), error.getMessage)
        assertEquals(opened.get(), 0)
      }
    refused(SlidingWindowFixture.vocab - 1, 0, None, "vocabulary")
    refused(SlidingWindowFixture.vocab, 99, None, "eos_token_id")
    refused(SlidingWindowFixture.vocab, 0, Some(99), "bos_token_id")
  }

  test("a draft tokenizer shorter than the draft model's vocabulary is read in the target's tokenizer before a backend opens") {
    modelFile(1, everywhere = true, assistant = true) { target =>
      modelFile(2, everywhere = true, assistant = true, tokenizerVocabulary = SlidingWindowFixture.vocab - 1) { draft =>
        val config  = ModelConfig.fromGguf(target)
        val decoder = LoadParts.Decoder(Some(draft), target, EngineOptions(draftModel = Some("draft")), config)
        assert(decoder.invalid.isEmpty, decoder.invalid)
        assert(decoder.standalone.isDefined)
      }
    }
  }

  test("named draft vocabulary and EOS are checked before a backend opens") {
    modelFile(1, everywhere = true, assistant = true) { target =>
      for (size, end) <- Seq((18, 0), (17, 1)) do
        modelFile(2, everywhere = true, assistant = true, vocabulary = size, eos = end) { draft =>
          val opened = new AtomicInteger
          val error = intercept[IllegalArgumentException](Engine("target", target, _ => Some(draft), None,
            EngineOptions(draftModel = Some("draft")), Some(() => { opened.incrementAndGet(); CpuBackend() })))
          assert(error.getMessage.contains("same vocabulary"))
          assertEquals(opened.get(), 0)
        }
    }
  }

  for format <- Seq(KvCacheType.Native, KvCacheType.Q8) do
    test(s"Gemma 3 $format rings wrap independently and refuse unaffordable growth before allocating") {
      modelFile(15, family = "gemma3", independent = true, trained = 96) { file =>
        val config = ModelConfig.fromGguf(file)
        assertEquals(config.attention.map(_.window).toList, List(3, 3, 3, 3, 3, Int.MaxValue, 3))
        assertEquals(DenseRequest(file, config, 4, 96, 2).obstacle, None)
        var bytes = Long.MaxValue
        val allocations = mutable.ArrayBuffer.empty[Int]
        val cpu = new CpuBackend(format):
          override def kvCache(l: KvLayout): KvCache =
            allocations += l.positions
            super.kvCache(l)
        val split = DensePlacement(6, cpu, None, "gemma", hostRoom = _ <= bytes)
        val model = Transformer(card(split, format), file, 4)
        val ref = Transformer(CpuBackend(format), file, 4)
        def layout(n: Int) = KvLayout.windowed(n, config.kvWidths.toIndexedSeq, config.attention.toIndexedSeq.map(_.window))(_ => 4)
        val own = DenseState(split, layout, 96, 4)
        val other = DenseState(split, layout, 96, 4)
        interceptMessage[IllegalArgumentException]("requirement failed: windowed host KV cannot borrow prefix pages")(own.borrow(other, 0))
        Seq(own, other).foreach(_.release())
        def slot(m: Transformer) = m.newSession(96, paged = false, first = 4, cuts = false, pages = false)
        val a = slot(model)
        val b = slot(model)
        val control = slot(ref)
        assert(!model.canSharePrefixes)
        intercept[IllegalArgumentException](model.newSession(96, paged = true, first = 4, cuts = false, pages = false))
        def eval(s: Transformer#Session, n: Int, seed: Int) = s.eval(Input.tokens(tokens(n, seed))).clone().toList
        val expected = eval(control, 13, 2)
        assertEquals(eval(a, 13, 2), expected)
        assertEquals(eval(b, 13, 2), expected)
        val count = allocations.size
        bytes = 0
        assert(!a.room(65))
        intercept[ContextOverflow](eval(a, 65, 5))
        assertEquals(allocations.size, count)
        assertEquals(a.position, 13)
        bytes = Long.MaxValue
        val continuation = eval(control, 18, 6)
        assertEquals(eval(b, 18, 6), continuation)
        assertEquals(eval(a, 18, 6), continuation)
        Seq(a, b, control).foreach(_.release())
      }
    }

  test("the split builds its Gemma tower before heap admission and multiplies from the GGUF mapping") {
    SlidingWindowFixture.gemmaProjector { file =>
      val model = scallama.vision.Gemma3Vision(file)
      val card = new CpuBackend():
        override private[scallama] def splitting = true
      // Decoder admission begins at entry to serve, before it asks for the encoder.
      Using.resource(GgufFile.open(file.path)) { probe =>
        LoadParts.withVision(card, Some(scallama.vision.Gemma3Vision(probe))) { eyes =>
          probe.close()
          assert(eyes.isDefined, "constructing the tower was deferred past admission")
        }
      }
      val input = file.tensor("v.blk.0.attn_q.weight")
      LoadParts.withVision(card, Some(model)) { eyes =>
        val cpu = eyes match
          case Some(t: scallama.vision.Gemma3VisionEncoder) => t.backend match
            case b: CpuBackend => b
            case _ => fail("vision tower needs the processor")
          case _ => fail("missing Gemma tower")
        val loaded = scallama.backend.WeightLoader[cpu.type](cpu, file).product(input, 1, 2)
        assert(loaded.stored.exists(_.data.isMapped), "the product copied the file rows")
        assertEquals(loaded.stored.get.data.address(), input.data.address() + input.cols * 4L)
        val picture = model.prepared(scallama.vision.Image(4, 4, Array.fill[Byte](48)(3)), "fixture")
        val actual = eyes.get.encode(picture)
        val expected = Using.resource(CpuBackend())(ref => model.encoder(ref).encode(picture))
        assertEquals(actual.length, expected.length)
        actual.lazyZip(expected).foreach((a, b) => assertEqualsDouble(a, b, 1e-3))

        // A real pass still reads the original mapping. Its lifetime encloses the tower.
        file.close()
        intercept[IllegalStateException](eyes.get.encode(picture)): Unit
      }
    }
  }

  for split <- Seq(true, false) do test(s"Gemma 3 tower uses the serving card only for a resident model (split=$split)") {
    modelFile(7, family = "gemma3", independent = true, assistant = true) { target =>
      SlidingWindowFixture.gemmaProjector { media =>
        val installed = mutable.Set.empty[String]
        val boundaries = mutable.ArrayBuffer.empty[Set[String]]
        val gpu = new CpuBackend():
          override private[scallama] def splitting = split
          override def weight(t: scallama.gguf.TensorInfo): Weight =
            installed += t.name
            super.weight(t)
          override private[scallama] def densePlacement(f: GgufFile) =
            boundaries += installed.toSet
            Option.when(split)(DensePlacement(2, CpuBackend(), None, "Gemma 3", batch = 4))
        val options = EngineOptions(device = Device.Cpu, contextSize = 32)
        Using.resource(Engine("gemma", GgufFile.open(target.path), _ => None, Some(GgufFile.open(media.path)), options, Some(() => gpu))) { engine =>
          assert(engine.supportsImages)
          assertEquals(boundaries.size, 1)
          assertEquals(installed.contains("mm.input_projection.weight"), !split)
          engine.complete(CompletionRequest(Prompt.Raw("abc"), SamplingParams.Greedy, 4, pastEnd = true))().ok
        }
      }
    }
  }

  test("a split slot serves the next request under pressure after a recoverable pass failure") {
    modelFile(3, everywhere = true, assistant = true, constantOutput = true) { file =>
      val fault = CudaError("injected KV store failure")
      val split = DensePlacement(2, CpuBackend(), None, "private KV", batch = 4)
      val gpu = new CpuBackend():
        private var ready = false
        private var failed = false
        override private[scallama] def splitting = true
        override private[scallama] def densePlacement(f: GgufFile) = Some(split)
        override private[scallama] def servingReady(): Unit = ready = true
        override def kvCache(layout: KvLayout): KvCache =
          if ready then throw CudaError("no room for replacement KV", outOfMemory = true)
          super.kvCache(layout)
        override def kvStore(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf): Unit =
          super.kvStore(cache, layer, span, k, v)
          if ready && !failed && span.pos0 > 0 then
            failed = true
            throw fault
      val options = EngineOptions(device = Device.Cuda, contextSize = 32, parallel = 1)
      Using.resource(Engine("split", GgufFile.open(file.path), _ => None, None, options, Some(() => gpu))) { engine =>
        def ask(prompt: String) = engine.complete(CompletionRequest(Prompt.Raw(prompt), SamplingParams.Greedy, 2, pastEnd = true))()
        assert(intercept[CudaError](ask("abc")) eq fault)
        assertEquals(ask("def").ok.text, "aa")
      }
    }
  }

  test("host ring pressure ends one completion with context and the next slot can still generate") {
    modelFile(7, family = "gemma3", independent = true, assistant = true, constantOutput = true) { file =>
      val available = new java.util.concurrent.atomic.AtomicBoolean(true)
      val split = DensePlacement(6, CpuBackend(), None, "windowed", batch = 4, hostRoom = _ => available.get())
      val engine = Engine("rings", GgufFile.open(file.path), _ => None, None, EngineOptions(device = Device.Cpu, contextSize = 32, parallel = 2),
        Some(() => card(split)))
      def ask(limit: Int) = engine.complete(CompletionRequest(Prompt.Raw("abc"), SamplingParams.Greedy, limit, pastEnd = true))().ok
      try
        available.set(false)
        assertEquals(ask(16).finish, FinishReason.Context)
        available.set(true)
        assertEquals(ask(16).finish, FinishReason.Length)
      finally engine.close()
    }
  }

  for rings <- Seq(false, true) do test(s"a draft search shares a host reading and a later growth reads again (rings=$rings)") {
    modelFile(7, everywhere = !rings, family = "gemma3", independent = true, trained = 256) { file =>
      var readings = 0
      var available = true
      val split = DensePlacement(if rings then 6 else 2, CpuBackend(), None, "host KV", hostRoom = {
        readings += 1
        val fits = available
        _ => fits
      })
      val model = Transformer(card(split), file, 4)
      val slot = model.newSession(256, paged = false, first = 4, cuts = false, pages = false)
      try
        val initial = readings
        available = false
        val room = slot.capacity.draftRoom
        assertEquals(Drafting.fitting(72, _ => fail("lost cache"))(k => room(64 + k)), None)
        assertEquals(readings - initial, 1)
        available = true
        assert(slot.room(136))
        assertEquals(readings - initial, 2)
        assert(slot.room(136))
        assertEquals(readings - initial, 2)
        if !rings then
          assert(slot.room(200))
          assertEquals(readings - initial, 3)
      finally slot.release()
    }
  }

  test("a private host page is charged only when allocated, including a borrowed-page copy") {
    modelFile(7, everywhere = true, trained = 160) { file =>
      var paid = true
      val model = Transformer(card(DensePlacement(2, CpuBackend(), None, "pages", hostRoom = _ => paid)), file, 4)
      def slot() = model.newSession(160, paged = true, first = 4, cuts = false, pages = false)
      val a = slot()
      val b = slot()
      val prefix = Input.tokens(tokens(64, 0))
      a.eval(prefix)
      b.borrow(a, prefix, 64)
      paid = false
      assert(!a.room(1))
      b.truncate(63)
      assert(!b.room(1))
      assertEquals(b.position, 63)
      paid = true
      assert(b.room(1))
      b.eval(Array(Input.token(1)))
      a.eval(Array(Input.token(2)))
      Seq(a, b).foreach(_.release())
    }
  }

  test("a runtime OOM in Gemma ring allocation reaches the worker boundary with the old ring intact") {
    modelFile(7, family = "gemma3", independent = true, trained = 96) { file =>
      var failAllocation = true
      val cpu = new CpuBackend():
        override def kvCache(layout: KvLayout): KvCache =
          if failAllocation then throw OutOfMemoryError("lost the available heap")
          super.kvCache(layout)
      val model = Transformer(card(DensePlacement(6, cpu, None, "rings", hostRoom = _ => true)), file, 4)
      def slot() = model.newSession(96, paged = false, first = 4, cuts = false, pages = false)
      def oom(run: => Unit): Unit =
        try
          run
          fail("runtime heap exhaustion was recovered")
        catch case e: OutOfMemoryError => assertEquals(e.getMessage, "lost the available heap")
      oom { slot(): Unit }
      failAllocation = false
      val sequence = slot()
      val ref = slot()
      val prefix = Input.tokens(tokens(4, 0))
      val next = Input.tokens(tokens(6, 1))
      Seq(sequence, ref).foreach(_.eval(prefix))
      failAllocation = true
      oom { sequence.eval(next): Unit }
      assertEquals(sequence.position, 4)
      failAllocation = false
      assertEquals(sequence.eval(next).toList, ref.eval(next).toList)
      Seq(sequence, ref).foreach(_.release())
    }
  }

  test("closing a held engine releases its target and draft sessions and serializes draft pricing") {
    modelFile(3, everywhere = true, assistant = true, constantOutput = true) { file =>
      val target = GgufFile.open(file.path)
      val small = new AtomicInteger
      val host = new AtomicInteger
      val owner = Thread.currentThread()
      val proposer = new CpuBackend():
        override def releaseKv(cache: KvCache): Unit = small.incrementAndGet(): Unit
      val processor = new CpuBackend():
        override def releaseKv(cache: KvCache): Unit = host.incrementAndGet(): Unit
      val split = DensePlacement(2, processor, None, "fixture", partner = DensePlacement.Draft(host = Some(proposer),
        pricedHint = (_, _) => Some(if Thread.currentThread() == owner then "caller" else Thread.currentThread().getName)))
      val gpu = new CpuBackend():
        override private[scallama] def densePlacement(f: GgufFile) = Option.when(f eq target)(split)
      val engine = Engine("target", target, _ => Some(GgufFile.open(file.path)), None,
        EngineOptions(device = Device.Cpu, contextSize = 64, draftModel = Some("draft")), Some(() => gpu))
      try
        assertEquals(engine.draftPrice(file), Some("scallama-engine"))
        engine.complete(CompletionRequest(Prompt.Raw("abc"), SamplingParams.Greedy, 4, pastEnd = true))().ok
      finally engine.close()
      assertEquals(host.get(), 1)
      assertEquals(small.get(), 1)
      assertEquals(engine.draftPrice(file), None)
    }
  }

  test("an unsplit long prompt keeps main's greedy continuation across padded fixed blocks") {
    modelFile(5, everywhere = true, assistant = true) { file =>
      val model = Transformer(CpuBackend(), file, 4)
      val session = model.newSession(32)
      val input = Input.tokens(tokens(14, 2))
      intercept[IllegalArgumentException](model.evalPromptBlock(Seq(session -> input), input.length, None, () => ()))
      val first = input.grouped(4).map { block =>
        model.evalPromptBlock(Seq(session -> block), 4, Some(1), () => ()).head match
          case Top(ids, _) => ids.head
          case _           => fail("expected the top token")
      }.toVector.last
      assertEquals(session.position, input.length)
      def greedy(s: model.Session, start: Int) = Iterator.iterate(start)(id => argMax(s.eval(Array(Input.token(id))))).take(8).toList
      val ref = model.newSession(32)
      val fixed = greedy(session, first)
      assertEquals(fixed, greedy(ref, argMax(ref.eval(input))))
      // main (9a56657), the same 14 input rows in 4 + 4 + 4 + 2 and an eight-token continuation.
      assertEquals(Tokenizer.fromGguf(file).decode(fixed), "fgfgkggf")
      Seq(session, ref).foreach(_.release())
    }
  }

  test("a draft session is released when its first measured pass fails") {
    modelFile(3, everywhere = true, assistant = true, constantOutput = true) { file =>
      val releases = new AtomicInteger
      val fault = IllegalStateException("draft calibration")
      val proposer = new CpuBackend():
        override def kvStore(cache: KvCache, layer: Int, span: scallama.backend.Span, k: Buf, v: Buf): Unit = throw fault
        override def releaseKv(cache: KvCache): Unit = releases.incrementAndGet(): Unit
      val split = DensePlacement(2, CpuBackend(), None, "fixture", partner = DensePlacement.Draft(
        cost = Some(DenseDraftCost(_ => 1, 1, 1)), host = Some(proposer)))
      Using.resource(GgufFile.open(file.path)) { draft =>
        val error = intercept[IllegalStateException](Engine("target", file, _ => Some(draft), None,
          EngineOptions(device = Device.Cpu, contextSize = 64, draftModel = Some("draft")), Some(() => card(split))))
        assert(error eq fault)
        assertEquals(releases.get(), 1)
      }
    }
  }

  test("a JVM allocation failure in the third slot releases both earlier slots") {
    modelFile(3, everywhere = true, assistant = true) { file =>
      val released = new AtomicInteger
      val processor = new CpuBackend():
        override def releaseKv(cache: KvCache): Unit = released.incrementAndGet(): Unit
      val model = Transformer(card(DensePlacement(2, processor, None, "slots")), file, 4)
      val attempts = new AtomicInteger
      val fault = OutOfMemoryError("third slot")
      val thrown = try
        LoadParts.slots(model, 32, 3, false) {
          if attempts.incrementAndGet() == 3 then throw fault
          model.newSession(32)
        }
        fail("slot construction succeeded")
      catch case e: OutOfMemoryError => e
      assert(thrown eq fault)
      assertEquals(released.get(), 2)
    }
  }

  test("a routed draft cannot acquire expert memory on the card beside a split target") {
    modelFile(3, routedFirst = true, everywhere = true) { file =>
      val split = new CpuBackend():
        override private[scallama] def splitting = true
      val error = intercept[IllegalArgumentException](LoadParts.draft(split, file, 32, 4))
      assert(error.getMessage.contains("routed draft on CUDA beside a split target"), error.getMessage)
      DraftPlacement.comparing {
        // Either budget fits. A winning CPU measurement should finish this load.
        val choice = DraftPlacement.Choice(DraftPlacement.candidates(file, None), None, None, 3, 32, again = true)
        assertEquals(choice.side, Side.CPU)
        choice.confirm(scallama.cpu.DenseLayout.Float32, DenseDraftCost(_ => 100, 100, 1))
      }
    }
  }

  test("forcing a routed draft onto CUDA beside a split target names the processor override") {
    modelFile(3, routedFirst = true, everywhere = true) { file =>
      val error = intercept[IllegalArgumentException](DraftPlacement.candidates(file, Some(Side.CUDA)))
      assert(error.getMessage.contains("SCALLAMA_DENSE_DRAFT_DEVICE=cpu"), error.getMessage)
    }
  }

  for source <- Seq("uploads", "CPU timings") do test(s"clean singleton passes cannot certify disturbed $source") {
    modelFile(13, everywhere = true, assistant = true) { file =>
      var busy = source == "uploads"
      val input = scallama.backend.TrialConditions.Result((), Option.when(!busy)("CPU trial rejected"))
      var saved = Option.empty[Boolean]
      val stage = new DenseStage:
        def prefers(n: Int) = false
        def select(layer: Int): Unit = ()
        override def calibrate(): Unit = busy = false
        override def checking = true
        override def finish(result: scallama.backend.TrialConditions.Result[?], accepted: Boolean): Unit =
          assert(accepted)
          saved = Some(result.keep)
      val split = DensePlacement(2, CpuBackend(), Some(stage), "fixture", trials = DensePlacement.Trials(inputs = input, workCheck = Some(_ => fail("invalidated a saved boundary"))))
      val gpu = new CpuBackend():
        override private[scallama] def densePlacement(f: GgufFile) = Some(split)
        override private[scallama] def trialReading = scallama.backend.TrialConditions(other = busy)
      Transformer(gpu, file, 8).calibrate(2, 32)
      assertEquals(saved, Some(false))
      for _ <- 1 to 8 do split.singleRow(())
    }
  }

  test("a changing clock in overlap passes cannot certify an absolute draft cost") {
    modelFile(13, everywhere = true, assistant = true) { file =>
      val cost = DenseDraftCost(_ => 100, 100, 1)
      val stage = new DenseStage:
        def prefers(n: Int) = false
        def select(layer: Int): Unit = ()
        override def checking = true
      val split = DensePlacement(2, CpuBackend(), Some(stage), "fixture", partner = DensePlacement.Draft(cost = Some(cost)))
      val gpu = new CpuBackend():
        private var clock = 900
        override private[scallama] def densePlacement(f: GgufFile) = Some(split)
        override private[scallama] def trialReading =
          clock += 15
          scallama.backend.TrialConditions(sm = Some(clock))
      Transformer(gpu, file, 8).calibrate(2, 32)
      assert(!cost.reliable)
    }
  }

  for generation <- Seq(true, false) do
    test(s"disturbed draft ${if generation then "generation" else "verification"} cannot decide a saved placement") {
      modelFile(13, everywhere = true, assistant = true) { file =>
        val gpu = new CpuBackend():
          override private[scallama] def trialReading = scallama.backend.TrialConditions(other = true)
        val cost = DenseDraftCost(_ => 100, 100, 1)
        Using.resource(Transformer(gpu, file, 8).newSession(4)) { probe =>
          if generation then cost.measure(probe, 0) else cost.checkWidths(probe, 1)
        }
        assert(!cost.reliable)
      }
    }
