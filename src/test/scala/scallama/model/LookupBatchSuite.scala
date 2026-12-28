package scallama.model

import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import scala.collection.mutable
import scallama.*
import scallama.Fixtures.ok
import scallama.cuda.CudaError
import scallama.gguf.GgufFile
import scallama.backend.{Backend, CpuBackend, CpuPagedKv, KvLayout, KvPages, Measuring}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer

class LookupBatchSuite extends munit.FunSuite:
  import SlidingWindowFixture.*

  test("a loaded drafter or applicable stable text batching takes precedence over lookup") {
    modelFile(37, assistant = true) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = context)
      val assistant = GemmaAssistantConfig(dim, dim, dim, 2,
        IArray(model.config.attention(0).copy(borrowed = Some(0))), vocab, model.config.normEps)
      val options = EngineOptions(contextSize = context)
      def scheduler(settings: EngineOptions, draft: Option[Transformer#Session] = None, assisted: Boolean = false) =
        Scheduler(model, draft, None, None, None, settings, false, Metrics(), Set.empty,
          new LinkedBlockingQueue[Command], Option.when(assisted)(Assisting[model.type](model, file, assistant, settings.parallel)), lookup = true)
      assert(scheduler(options).promptLookup)
      assert(!scheduler(options, draft = Some(model.newSession(context))).promptLookup)
      for slots <- Seq(1, 2) do assert(!scheduler(options.copy(parallel = slots), assisted = true).promptLookup)
      val stable = options.copy(stableBatching = true, device = Device.Cuda)
      assert(stable.stableText(model.config, sharing = false))
      assert(!scheduler(stable).promptLookup)
    }
  }

  test("the current decode lanes and output mode price proposals, and prefills stay plain") {
    modelFile(37, assistant = true) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = context)
      val lookup = LookupDrafting[model.type](model, EngineOptions(device = Device.Cpu))
      val prompt = Encoded(Input.tokens(Array.fill(4)(0)), Nil)
      def lane(sampling: SamplingParams) =
        val request = CompletionRequest(Prompt.Raw("aaaa"), sampling, 8)
        val job = Job(request, prompt, _ => (), Metrics(), Tokenizer.fromGguf(file))
        job.completionTokens = 1
        val session = model.newSession(context)
        session.eval(prompt.inputs)
        BatchEntry(job, session, Input.tokens(Array(0)))
      val one = Vector(lane(SamplingParams.Greedy))
      val two = one :+ lane(SamplingParams.Greedy)
      val dense = Vector(lane(SamplingParams(topK = 0)))
      // A widened singleton costs ten plain steps. Two lanes and a dense singleton
      // have a cheap extra row, even if the most recent timing came from another shape.
      for _ <- 0 until DraftLength.Trials do
        lookup.timed(two, 2, Some(1), 100)
        lookup.timed(two, 3, Some(1), 110)
        lookup.timed(two, 4, Some(1), 900)
        lookup.timed(dense, 1, None, 100)
        lookup.timed(dense, 2, None, 110)
        lookup.timed(one, 1, Some(1), 100)
        lookup.timed(one, 2, Some(1), 1000)
      assertEquals(lookup.prepare(one).head.inputs.length, 1)
      val prefill = lane(SamplingParams.Greedy)
      prefill.job.completionTokens = 0
      assert(lookup.prepare(one :+ prefill).forall(_.inputs.length == 1))
      // Either lane could afford the first extra row. Charging the second lane for the
      // actual fourth row keeps its step plain.
      assertEquals(lookup.prepare(two).map(_.inputs.length), Seq(2, 1))
      assert(lookup.prepare(dense).head.inputs.length > 1)
    }
  }

  test("a pass with a seeded greedy request is not widened where arithmetic follows the width") {
    modelFile(37, assistant = true) { file =>
      val backend = new CpuBackend():
        override private[scallama] def widthIndependent: Boolean = false
      val model = Transformer(backend, file, maxBatch = context)
      val lookup = LookupDrafting[model.type](model, EngineOptions(device = Device.Cuda))
      val prompt = Encoded(Input.tokens(Array.fill(4)(0)), Nil)
      def lane(sampling: SamplingParams) =
        val job = Job(CompletionRequest(Prompt.Raw("aaaa"), sampling, 8), prompt, _ => (), Metrics(), Tokenizer.fromGguf(file))
        job.completionTokens = 1
        val session = model.newSession(context)
        session.eval(prompt.inputs)
        BatchEntry(job, session, Input.tokens(Array(0)))
      val seeded = lane(SamplingParams.Greedy.copy(seed = Some(7L)))
      val free = lane(SamplingParams(topK = 0))
      for _ <- 0 until DraftLength.Trials do
        lookup.timed(Vector(free), 1, None, 100)
        lookup.timed(Vector(free), 2, None, 110)
        lookup.timed(Vector(free, seeded), 2, None, 100)
        lookup.timed(Vector(free, seeded), 3, None, 110)
      assert(lookup.prepare(Vector(free)).head.inputs.length > 1)
      assert(lookup.prepare(Vector(free, seeded)).forall(_.inputs.length == 1))
    }
  }

  test("by the engine's choice lookup drafts for a dense model in passes of at most two requests") {
    modelFile(37, assistant = true) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = context)
      assertEquals(PromptLookup.chosen(model.config, None), Some(PromptLookup.FewRequests))
      assertEquals(PromptLookup.chosen(model.config, Some("0")), None)
      assertEquals(PromptLookup.chosen(model.config, Some("1")), Some(Int.MaxValue))
      for measuring <- Seq(Measuring.ForReport, Measuring.Anew) do // bench and tune
        assertEquals(PromptLookup.chosen(model.config, None, measuring), None)
        assertEquals(PromptLookup.chosen(model.config, Some("1"), measuring), Some(Int.MaxValue))
      val lookup = LookupDrafting[model.type](model, EngineOptions(device = Device.Cpu), PromptLookup.FewRequests)
      val prompt = Encoded(Input.tokens(Array.fill(4)(0)), Nil)
      def lane() =
        val job = Job(CompletionRequest(Prompt.Raw("aaaa"), SamplingParams.Greedy, 8), prompt, _ => (), Metrics(), Tokenizer.fromGguf(file))
        job.completionTokens = 1
        val session = model.newSession(context)
        session.eval(prompt.inputs)
        BatchEntry(job, session, Input.tokens(Array(0)))
      val (two, three) = (Vector(lane(), lane()), Vector(lane(), lane(), lane()))
      // An extra row costs nothing, so every lane that may draft does.
      for _ <- 0 until DraftLength.Trials; n <- Seq(2, 3); extra <- 0 to 3 * PromptLookup.Most do
        lookup.timed(Vector.fill(n)(two.head), n + extra, Some(1), 100)
      assert(lookup.prepare(two).exists(_.inputs.length > 1))
      assert(lookup.prepare(three).forall(_.inputs.length == 1))
    }
  }

  test("by the engine's choice a mixture of experts is drafted for only where its layers remember") {
    SlidingWindowFixture.modelFile(37, routedFirst = true, assistant = true) { file =>
      assertEquals(PromptLookup.chosen(ModelConfig.fromGguf(file), None), None)
    }
    Qwen4File(file => assertEquals(PromptLookup.chosen(ModelConfig.fromGguf(file), None), Some(PromptLookup.FewRequests)))
  }

  test("two pending tokens get their mandatory pages before a matching draft can take the last page") {
    val block = KvPages.BlockSize
    modelFile(37, everywhere = true, trained = block * 2, assistant = true, constantOutput = true) { file =>
      val cpu = CpuBackend()
      val allocations = mutable.ArrayBuffer.empty[Int]
      // Supply the real CPU page table with three physical pages across both slots.
      // Both prompts initially occupy one. The request at 64 needs the last page to
      // decode at all. The earlier request at 63 would use it only to verify a draft.
      def paged(layout: KvLayout) =
        val pages = CpuPagedKv(layout, cpu.kvFormat, page =>
          allocations += page.positions
          if allocations.size > 3 then throw CudaError("no free physical page", outOfMemory = true)
          cpu.kvCache(page))
        CpuBackend.Kv(IArray.empty, IArray.empty, layout, paging = Some(pages))
      val backend = RecordingBackend(cpu) { (name, args, delegate) =>
        args match
          case (layout: KvLayout) :: Nil if name == "pagedKvCache" => paged(layout)
          case _ => delegate()
      }
      val (jobs, metrics) = finishPair(backend, file, Seq(block - 1, block), 2 * block, sharing = true)
      val answers = jobs.map(_.result.join().ok)
      assertEquals(answers.map(_.text), Seq("aa", "aa"))
      assertEquals(allocations.toSeq, Seq.fill(4)(block))
      assertEquals(answers.map(_.acceptedDraftTokens), Seq(0, 1))
      assertEquals(metrics.verifyPasses.sum(), 1L)
    }
  }

  for paged <- Seq(true, false) do
    test(s"verification scratch exhaustion retries both pending tokens at their original positions (paged=$paged)") {
      val block = KvPages.BlockSize
      val sizes = if paged then Seq(block - 1, block) else Seq(8, 8)
      val widths = mutable.ArrayBuffer.empty[Int]
      val retries = mutable.ArrayBuffer.empty[Seq[Int]]
      val trims = mutable.ArrayBuffer.empty[Int]
      modelFile(37, everywhere = paged, trained = 2 * block, assistant = true, constantOutput = true) { file =>
        val backend = RecordingBackend(CpuBackend()) { (name, args, delegate) =>
          args match
            case _ :: (rows: Integer) :: _ if name == "top" =>
              widths += rows.intValue
              if rows.intValue > 2 then
                throw CudaError("no scratch for extra output rows", outOfMemory = true)
            case _ :: (lanes: Seq[?]) :: _ if name == "foreseen" =>
              retries += lanes.collect { case (_, pos: Int) => pos }
            case _ :: (keep: Integer) :: Nil if name == "truncateKv" && widths.lastOption.contains(3) =>
              trims += keep.intValue
            case _ => ()
          delegate()
        }
        val (jobs, metrics) = finishPair(backend, file, sizes, if paged then 2 * block else batch, paged)
        val answers = jobs.map(_.result.join().ok)
        assertEquals(widths.toList, List(2, 3, 2))
        assertEquals(retries.toList, List(sizes))
        if paged then assertEquals(trims.toSeq, sizes.map(_ + 1))
        assertEquals(answers.map(_.text), Seq("aa", "aa"))
        assert(answers.forall(a => a.draftedTokens == 0 && a.acceptedDraftTokens == 0))
        assertEquals(metrics.verifyPasses.sum(), 1L)
      }
    }

  test("a JVM OOM during lookup verification escapes without a second pass") {
    val widths = mutable.ArrayBuffer.empty[Int]
    val oom = OutOfMemoryError("verification")
    modelFile(37, everywhere = false, trained = 128, assistant = true, constantOutput = true) { file =>
      val backend = RecordingBackend(CpuBackend()) { (name, args, delegate) =>
        args match
          case _ :: (rows: Integer) :: _ if name == "top" =>
            widths += rows.intValue
            if rows.intValue > 2 then throw oom
          case _ => ()
        delegate()
      }
      try
        finishPair(backend, file, Seq(8, 8), batch, sharing = false)
        fail("verification recovered from JVM OOM")
      catch case error: OutOfMemoryError => assert(error eq oom)
      assertEquals(widths.toList, List(2, 3))
    }
  }

  private def finishPair(backend: Backend, file: GgufFile, sizes: Seq[Int], maxBatch: Int, sharing: Boolean) =
    val model = Transformer(backend, file, maxBatch = maxBatch)
    val tokenizer = Tokenizer.fromGguf(file)
    val metrics = Metrics()
    val inbox = new LinkedBlockingQueue[Command]
    val jobs = sizes.map { size =>
      val prompt = Encoded(Input.tokens(Array.fill(size)(0)), Nil)
      val request = CompletionRequest(Prompt.Raw("a" * size), SamplingParams.Greedy, 2, pastEnd = true)
      val job = Job(request, prompt, _ => (), metrics, tokenizer)
      inbox.put(Command.Generate(job))
      job
    }
    CompletableFuture.allOf(jobs.map(_.result)*).whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
    val options = EngineOptions(device = Device.Cpu, parallel = 2, contextSize = model.config.trainedContext)
    Scheduler(model, None, None, None, None, options, sharing, metrics, Set.empty, inbox, lookup = true).run()
    (jobs, metrics)
