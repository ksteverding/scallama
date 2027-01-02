package scallama.model

import java.util.concurrent.LinkedBlockingQueue
import scallama.*
import scallama.Fixtures.ok
import scallama.backend.{CpuBackend, GrownKv, KvLayout, KvPages}
import scallama.gguf.GgufFile
import scallama.sampling.{ConstrainedSampler, GrammarVocabulary, JsonGrammar, SamplingParams}
import scallama.tokenizer.Tokenizer
import scallama.vision.{Image, ImageEncoder, PreparedImage}
import scala.collection.mutable

/** Prompt-lookup drafting through a whole scheduler: what the requests' own text proposes
  * is checked by the passes the engine makes anyway, gives the same answer as without it,
  * never runs for a request a grammar constrains or a model with a recurrent memory on the
  * processor (`RememberingLookupSuite` has it on a card), and ends inside a burst as any answer does.
  */
class PromptLookupSchedulingSuite extends munit.FunSuite:
  import SlidingWindowFixture.*

  /** One request answered to its end by a scheduler of its own, with `stopTokens` the
    * engine's terminal tokens.
    */
  private def answer(model: Transformer, tokenizer: Tokenizer, prompt: Encoded, request: CompletionRequest,
      lookup: Boolean, stopTokens: Set[Int] = Set.empty, contextSize: Int = context, pastContext: Boolean = false, eyes: Option[ImageEncoder] = None): (Job, Metrics) =
    val metrics = Metrics()
    val job = Job(request, prompt, _ => (), metrics, tokenizer)
    val inbox = new LinkedBlockingQueue[Command]
    inbox.put(Command.Generate(job))
    job.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
    val options = EngineOptions(contextSize = contextSize, parallel = 2, draftLength = 1, pastContext = pastContext)
    Scheduler(model, None, eyes, None, None, options, false, metrics, stopTokens, inbox, lookup = lookup).run()
    (job, metrics)

  test("a request with an image is drafted for from its words, and is answered as without drafts") {
    modelFile(94, assistant = true) { file =>
      val source = SourceId(1, Reading.InOrder)
      val image  = PreparedImage(Image(1, 1, new Array[Byte](3)), 3, 2, "six rows")
      val eyes: ImageEncoder = shown => Fixtures.randomVector(shown.tokens * dim, 11L)
      val rows   = Array.tabulate(image.tokens)(Input.row(source, _))
      // The same words stand before the image and behind it.
      val words  = Input.tokens(tokens(12, 7))
      val prompt = Encoded(words ++ rows ++ words, Seq(source -> Prepared.Picture(image, 0)))
      val request = CompletionRequest(Prompt.Raw("ab"), SamplingParams.Greedy, 30, pastEnd = true)
      def run(lookup: Boolean) =
        answer(Transformer(CpuBackend(), file, maxBatch = context), Tokenizer.fromGguf(file), prompt, request, lookup, eyes = Some(eyes))
      val (plain, _) = run(lookup = false)
      val (drafted, metrics) = run(lookup = true)
      val (a, b) = (plain.result.join().ok, drafted.result.join().ok)
      assert(metrics.draftedTokens.sum() > 0, "nothing was drafted behind the image")
      assertEquals((b.text, b.finish, b.completionTokens), (a.text, a.finish, 30))
    }
  }

  test("a refused lookup check stops drafting for that request") {
    val block = KvPages.BlockSize
    modelFile(37, everywhere = true, trained = 2 * block, assistant = true) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = batch)
      val lookup = LookupDrafting[model.type](model, EngineOptions(device = Device.Cpu))
      val tokenizer = Tokenizer.fromGguf(file)
      val prompt = Encoded(Input.tokens(Array.fill(4)(0)), Nil)
      val job = Job(CompletionRequest(Prompt.Raw("aaaa"), SamplingParams.Greedy, 8), prompt, _ => (), Metrics(), tokenizer)
      job.completionTokens = 1
      val session = model.newSession(context)
      session.eval(prompt.inputs)
      try
        val lane = BatchEntry(job, session, Array(Input.token(0)))
        val lengths = mutable.ArrayBuffer.empty[Int]
        lookup.run(Seq(lane)) { prepared =>
          lengths += prepared.head.inputs.length
          if lengths.size == 1 then throw VerificationShortage(new OutOfMemoryError("scratch"))
        }
        assertEquals(lengths.toList, List(2, 1))
        assertEquals(lookup.prepare(Seq(lane)).head.inputs.length, 1)
      finally session.release()
    }
  }

  test("whether an answer copies its text can be asked twice at the same place") {
    val length = PromptLookup.Copied + 4
    modelFile(37, everywhere = true, trained = 4 * length, assistant = true) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = batch)
      val lookup = LookupDrafting[model.type](model, EngineOptions(device = Device.Cpu))
      // Without a period, or a text written twice over would be found in itself.
      val drawn = scala.util.Random(7L)
      val text = Array.fill(length)(drawn.nextInt(vocab))
      val job = Job(CompletionRequest(Prompt.Raw("a"), SamplingParams.Greedy, length), Encoded(Input.tokens(text), Nil), _ => (), Metrics(), Tokenizer.fromGguf(file))
      val session = model.newSession(4 * length)
      session.eval(Input.tokens(text))
      // The answer is the prompt once more. The prediction layer asks, and then the lookup itself.
      try
        val said = text.toSeq.map { token =>
          job.pending = Array(Input.token(token))
          val answers = Seq.fill(2)(lookup.copies(job, session))
          session.eval(job.pending)
          answers
        }
        assertEquals(said.last, Seq(true, true))
      finally session.release()
    }
  }

  test("a refused host page drops only that lane's lookup proposal") {
    val block = KvPages.BlockSize
    modelFile(37, everywhere = true, trained = 2 * block, assistant = true) { file =>
      var headroom = true
      val split = DensePlacement(2, CpuBackend(), None, "split", hostRoom = _ => headroom)
      val card = new CpuBackend():
        override private[scallama] def densePlacement(f: GgufFile) = Some(split)
      val model = Transformer(card, file, maxBatch = batch)
      val lookup = LookupDrafting[model.type](model, EngineOptions(device = Device.Cpu))
      val tokenizer = Tokenizer.fromGguf(file)
      val lanes = Seq(block - 1, 4).map { length =>
        val prompt = Encoded(Input.tokens(Array.fill(length)(0)), Nil)
        val job = Job(CompletionRequest(Prompt.Raw("a" * length), SamplingParams.Greedy, 2), prompt, _ => (), Metrics(), tokenizer)
        val session = model.newSession(2 * block)
        session.eval(prompt.inputs)
        job.completionTokens = 1
        BatchEntry(job, session, Array(Input.token(0)))
      }
      try
        headroom = false
        lanes.foreach(_.session.reserveAppend(1))
        val prepared = lookup.prepare(lanes)
        assertEquals(prepared.map(_.inputs.length), Seq(1, 2))
      finally lanes.foreach(_.session.release())
    }
  }

  /** A processor whose reading of free memory foresees no cache of more than `first`
    * positions: growth beyond it is refused without an error, as on a full card.
    */
  private final class FixedCache(first: Int) extends CpuBackend:
    var refusals = 0
    /** The rows a cache held when rows were taken out of it, cut after cut. */
    val cuts = scala.collection.mutable.ArrayBuffer.empty[Int]
    override def cutKv(cache: KvCache, keep: Int, drop: Int, used: Int): Unit =
      cuts += used
      super.cutKv(cache, keep, drop, used)
    override def grownKv(cache: KvCache, wanted: Seq[KvLayout], rows: Int): GrownKv[KvCache] =
      if wanted.forall(_.positions > first) then { refusals += 1; GrownKv(cache, None) } else super.grownKv(cache, wanted, rows)

  /** A processor whose heap refuses every cache of more than `first` positions during its
    * first `refused` growths, as a full or fragmented heap can after the reading of free
    * memory let the layout through; `refusals` counts the caches refused.
    */
  private final class RefusingHeap(first: Int, refused: Int) extends CpuBackend:
    var growths = 0
    var refusals = 0
    override def grownKv(cache: KvCache, wanted: Seq[KvLayout], rows: Int): GrownKv[KvCache] =
      growths += 1
      super.grownKv(cache, wanted, rows)
    override def kvCache(layout: KvLayout): KvCache =
      if layout.positions > first && growths > 0 && growths <= refused then
        refusals += 1
        throw OutOfMemoryError("a refused larger cache")
      else super.kvCache(layout)

  test("a refused optional page cannot hide a failed rollback after JVM exhaustion") {
    val block = KvPages.BlockSize
    modelFile(37, everywhere = true, trained = 2 * block, assistant = true) { file =>
      val heap = OutOfMemoryError("new page")
      val cleanup = IllegalStateException("free")
      val cpu = new CpuBackend():
        override def prepareKvAppend(cache: KvCache, from: Int, until: Int, optional: Boolean): Unit =
          if optional then
            heap.addSuppressed(cleanup)
            throw heap
          super.prepareKvAppend(cache, from, until, optional)
      val session = Transformer(cpu, file, maxBatch = block).newSession(2 * block, paged = true, 2 * block, cuts = false, pages = false)
      try
        session.eval(Input.tokens(Array.fill(block - 1)(0)))
        session.reserveAppend(1)
        session.capacity.reserveOptional(2)
        fail("optional reservation ignored the failed release")
      catch case error: OutOfMemoryError => assert((error eq heap) && error.getSuppressed.exists(_ eq cleanup))
      finally session.release()
    }
  }

  test("a heap that refuses an optional reservation's growth leaves the cache and its rows as they were") {
    val first = 8
    modelFile(37, everywhere = true) { file =>
      val heap = RefusingHeap(first, refused = Int.MaxValue)
      val model = Transformer(heap, file, maxBatch = batch)
      val reference = Transformer(CpuBackend(), file, maxBatch = batch)
      val session = model.newSession(context, paged = false, first, cuts = false, pages = false)
      val plain = reference.newSession(context)
      try
        val prompt = Input.tokens(tokens(first - 1, 5))
        session.eval(prompt)
        plain.eval(prompt)
        val before = session.cache
        assert(!session.capacity.reserveOptional(4), "a refused larger cache was reported as room")
        assert(heap.refusals > 0, "the reservation asked for no larger cache")
        assert(session.cache == before, "the refused growth replaced the cache")
        assertEquals((session.reservedPositions, session.position), (first, first - 1))
        // The mandatory row is still there: the ordinary step writes what a plain session does.
        val next = Input.tokens(Array(3))
        assertEquals(session.eval(next).toSeq, plain.eval(next).toSeq)
      finally
        session.release()
        plain.release()
    }
  }

  test("a heap that refuses a lookup draft's cache growth leaves the request on its ordinary step") {
    // The cache begins with room for `first` positions, and the prompt fills all but one. The
    // first lookup draft asks the cache to grow before any ordinary step does, and the heap
    // refuses that once; the ordinary step's growth for the second token is let through.
    val first = SessionCache.First
    modelFile(94, everywhere = true, trained = 2 * first, assistant = true, constantOutput = true) { file =>
      val tokenizer = Tokenizer.fromGguf(file)
      val prompt = Encoded(Input.tokens(Array.fill(first - 1)(0)), Nil)
      val request = CompletionRequest(Prompt.Raw("a" * (first - 1)), SamplingParams.Greedy, 2, pastEnd = true)
      val plain = answer(Transformer(CpuBackend(), file, maxBatch = context), tokenizer, prompt, request, lookup = false,
        contextSize = 2 * first)._1.result.join().ok
      val heap = RefusingHeap(first, refused = 1)
      val (job, metrics) = answer(Transformer(heap, file, maxBatch = context), tokenizer, prompt, request, lookup = true,
        contextSize = 2 * first)
      val done = job.result.join().ok
      assert(heap.refusals > 0, "no lookup draft asked the cache to grow")
      assertEquals((done.text, done.completionTokens, done.draftedTokens), (plain.text, 2, 0))
      assertEquals(metrics.verifyPasses.sum(), 0L)
    }
  }

  test("the pages for the rows of a draft are asked for as rows the sequence can do without, and those it must write are not") {
    // A model that looks back on everything: only such a cache is one of pages.
    modelFile(37, everywhere = true, trained = 2 * KvPages.BlockSize, assistant = true) { file =>
      val asked = scala.collection.mutable.ArrayBuffer.empty[(Int, Int, Boolean)]
      val backend = new CpuBackend():
        override def prepareKvAppend(cache: KvCache, from: Int, until: Int, optional: Boolean): Unit =
          asked += ((from, until, optional))
          super.prepareKvAppend(cache, from, until, optional)
      val model = Transformer(backend, file, maxBatch = batch)
      val session = model.newSession(2 * KvPages.BlockSize, paged = true, model.firstPositions, cuts = false, pages = false)
      try
        session.reserveAppend(1)
        assert(session.capacity.reserveOptional(3), "the fixture has no room for a draft of two")
        assertEquals(session.capacity.proposalRoom(1, 2), 2)
        assertEquals(asked.toSeq, Seq((0, 1, false), (0, 3, true), (0, 1, false), (0, 3, true)))
      finally session.release()
    }
  }

  test("a checked lookup draft can end a request at a stop string or the token budget") {
    modelFile(94, assistant = true, constantOutput = true) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = context)
      val tokenizer = Tokenizer.fromGguf(file)
      val prompt = Encoded(Input.tokens(Array.fill(4)(0)), Nil)
      for stop <- Seq(Seq("aa"), Seq.empty[String]) do
        val request = CompletionRequest(Prompt.Raw("aaaa"), SamplingParams.Greedy, 2, pastEnd = true, stop = stop)
        val plain = answer(model, tokenizer, prompt, request, lookup = false)._1.result.join().ok
        val (job, metrics) = answer(model, tokenizer, prompt, request, lookup = true)
        val done = job.result.join().ok
        assertEquals((done.text, done.finish, done.completionTokens), (plain.text, plain.finish, 2))
        assertEquals(done.finish, if stop.nonEmpty then FinishReason.Stop else FinishReason.Length)
        assertEquals(done.draftedTokens, 1)
        assertEquals(done.acceptedDraftTokens, 1)
        assertEquals(metrics.verifyPasses.sum(), 1L)
        assertEquals(metrics.acceptedDrafts.sum(), 1L)
    }
  }

  test("a rejected lookup proposal yields the plain model's correction") {
    modelFile(94, assistant = true, constantOutput = true) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = context)
      val tokenizer = Tokenizer.fromGguf(file)
      val prompt = Encoded(Input.tokens(Array(0, 1)), Nil)
      val request = CompletionRequest(Prompt.Raw("ab"), SamplingParams.Greedy, 4, pastEnd = true)
      val (job, metrics) = answer(model, tokenizer, prompt, request, lookup = true)
      val done = job.result.join().ok
      assertEquals(done.text, "aaaa")
      assert(done.draftedTokens > done.acceptedDraftTokens)
      assert(metrics.verifyPasses.sum() > 0)
    }
  }

  test("a grammar-constrained answer goes on undrafted for as long as it writes") {
    modelFile(93, assistant = true) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = context)
      val tokenizer = Tokenizer.fromGguf(file)
      // The fixture's tokens are letters with no JSON meaning, so the grammar reads them
      // through a vocabulary of its own: the answer it asks for is the string "ab", byte
      // by byte — four tokens, each of them a step the engine could draft for.
      val vocab = new GrammarVocabulary:
        val vocabSize = SlidingWindowFixture.vocab
        val stops = Set.empty[Int]
        def bytes(id: Int) = id match
          case 0            => Array('"'.toByte)
          case 1            => Array('a'.toByte)
          case 2            => Array('b'.toByte)
          case 3            => Array('"'.toByte)
          case other        => Array(('c' + other - 4).toByte)
        def isSpecial(id: Int) = false
        def specialToken(text: String) = None
      val grammar = JsonGrammar.compile(ujson.Obj("type" -> "string", "enum" -> ujson.Arr("ab"))).ok
      val constrained = ConstrainedSampler(vocab, grammar, objectOpened = false)
      val request = CompletionRequest(Prompt.Raw("ab"), SamplingParams.Greedy, 8, pastEnd = true)
      val prompt = Encoded(Input.tokens(tokens(6, 2)), Nil)
      val metrics = Metrics()
      val job = Job(request, prompt, _ => (), metrics, tokenizer, constrained = Some(constrained))
      val inbox = new LinkedBlockingQueue[Command]
      inbox.put(Command.Generate(job))
      job.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
      val options = EngineOptions(contextSize = context, parallel = 2, draftLength = 1)
      Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox, lookup = true).run()
      val done = job.result.join().ok
      assertEquals(done.finish, FinishReason.Stop)
      assertEquals(done.completionTokens, 4)
      assertEquals(done.text, "abcd")
      assertEquals(metrics.draftedTokens.sum(), 0L)
    }
  }

  test("stop strings, terminal tokens and the length limit end a lookup burst where it is") {
    modelFile(94, assistant = true) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = context)
      val tokenizer = Tokenizer.fromGguf(file)
      val pending = Input.tokens(Array(0, 1))
      val drafts = Vector(2, 3, 4) // 'c', 'd', 'e' — tokens the request's text had before
      val scores = Vector.fill(4)(Top(Array(2), Array(1f)))
      for ending <- Seq("stop string", "terminal token", "length limit", "the limit on the last draft") do
        val session = model.newSession(context)
        val _ = session.eval(pending ++ Input.tokens(drafts.toArray))
        val metrics = Metrics()
        val limit = if ending == "length limit" then 2 else if ending == "the limit on the last draft" then 4 else 8
        val request = CompletionRequest(Prompt.Raw("ab"), SamplingParams.Greedy, limit,
          stop = if ending == "stop string" then Seq("cd") else Nil)
        val job = Job(request, Encoded(pending.take(1), Nil), _ => (), metrics, tokenizer)
        job.accept(1): Unit // 'b', the first step of the answer
        val stops = if ending == "terminal token" then Set(3) else Set.empty
        val steps = Steps(stops, mutable.Map.empty, (_, _) => ())
        val result = Drafting.CheckResult(drafts, None)
        assert(steps.checked(job, session, scores, result).ended)
        val done = job.result.join().ok
        assertEquals(done.stoppedBy, Option.when(ending == "terminal token")(3))
        assertEquals(job.drafts.accepted,
          if ending == "length limit" then 1 else if ending == "the limit on the last draft" then 3 else 2)
        ending match
          case "stop string" =>
            // 'c' and 'd' complete the stop string: the answer ends inside the burst, at
            // its second token, and shows the text before the stop string.
            assertEquals((done.text, done.finish, done.completionTokens), ("b", FinishReason.Stop, 3))
            assertEquals(session.position, 3)
          case "terminal token" =>
            assertEquals((done.text, done.finish, done.completionTokens), ("bc", FinishReason.Stop, 2))
            assertEquals(session.position, 3)
          case "length limit" =>
            // The first kept draft reaches the limit; the rest of the burst is unwound.
            assertEquals((done.text, done.finish, done.completionTokens), ("bc", FinishReason.Length, 2))
            assertEquals(session.position, 2)
          case "the limit on the last draft" =>
            // A burst in production is never longer than the answer's remaining budget
            // (here three drafts for three tokens left), so this is the shape of one that
            // a full burst reaches the limit with: its last proposal is the token that
            // ends the answer, and nothing is unwound.
            assertEquals((done.text, done.finish, done.completionTokens), ("bcde", FinishReason.Length, 4))
            assertEquals(session.position, 4)
    }
  }

  test("a sequence that goes on past its context is drafted for by prompt lookup before its end, and answers as without it") {
    modelFile(94, assistant = true) { file =>
      val tokenizer = Tokenizer.fromGguf(file)
      // The prompt repeats on its own cycle, so lookup finds matches in it; the answer of 60
      // tokens runs past the context of 64, where rows are taken out of the cache. A burst
      // ends before the context does, and none is drafted once rows were taken out.
      val prompt = Encoded(Input.tokens(tokens(30, 7)), Nil)
      val request = CompletionRequest(Prompt.Raw("ab"), SamplingParams.Greedy, 60, pastEnd = true)
      def run(lookup: Boolean) =
        answer(Transformer(CpuBackend(), file, maxBatch = context), tokenizer, prompt, request, lookup, pastContext = true)
      val (plain, _) = run(lookup = false)
      val (drafted, metrics) = run(lookup = true)
      val (a, b) = (plain.result.join().ok, drafted.result.join().ok)
      assertEquals(b.completionTokens, 60)
      assert(metrics.draftedTokens.sum() > 0, "nothing was drafted before the context end")
      assertEquals((b.text, b.finish, b.completionTokens), (a.text, a.finish, a.completionTokens))
    }
  }

  test("where the cache cannot grow, a sequence that goes on past it drafts nothing that would make it cut rows") {
    val first = SessionCache.First
    modelFile(94, everywhere = true, trained = 2 * first, assistant = true) { file =>
      val tokenizer = Tokenizer.fromGguf(file)
      // No cache of more than `first` positions is to be had and the context is twice
      // that, so the answer goes on past the cache by cutting rows long before its context
      // ends. A burst that the cache could only take by cutting would be checked over the cut.
      val prompt = Encoded(Input.tokens(tokens(first - 40, 7)), Nil)
      val request = CompletionRequest(Prompt.Raw("ab"), SamplingParams.Greedy, 80, pastEnd = true)
      def run(lookup: Boolean) =
        val heap = FixedCache(first)
        val (job, metrics) = answer(Transformer(heap, file, maxBatch = context), tokenizer, prompt, request, lookup,
          contextSize = 2 * first, pastContext = true)
        (job.result.join().ok, metrics, heap)
      val (plain, _, held) = run(lookup = false)
      val (drafted, metrics, heap) = run(lookup = true)
      assert(heap.refusals > 0, "the cache was never refused")
      // Rows are taken out where the plain answer takes them out: no burst made room for itself.
      assert(held.cuts.nonEmpty, "the plain answer never cut")
      assertEquals(heap.cuts.headOption, held.cuts.headOption)
      assert(metrics.draftedTokens.sum() > 0, "nothing was drafted before the cache was full")
      assertEquals((drafted.text, drafted.completionTokens), (plain.text, plain.completionTokens))
      assertEquals(heap.cuts.toSeq, held.cuts.toSeq)
    }
  }

  test("a model with a recurrent memory is not drafted for on the processor") {
    RecurrentFixture.modelFile { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = 4)
      val tokenizer = Tokenizer.fromGguf(file)
      val metrics = Metrics()
      // The prompt repeats on its own cycle, so lookup would find a match in it: the four
      // tokens at the end occur again sixteen places earlier. The processor keeps no memory
      // inside a pass to go back to when a draft is wrong, so none is made.
      val promptTokens = Array.tabulate(30)(i => (5 + 3 * i) % 16)
      val index = PromptLookup.Index(promptTokens)
      assert(index.draft(PromptLookup.Most).isDefined, "the prompt holds no match lookup would draft from")
      val prompt = Encoded(Input.tokens(promptTokens), Nil)
      val request = CompletionRequest(Prompt.Raw("ab"), SamplingParams.Greedy, 12, pastEnd = true)
      val job = Job(request, prompt, _ => (), metrics, tokenizer)
      val inbox = new LinkedBlockingQueue[Command]
      inbox.put(Command.Generate(job))
      job.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
      val options = EngineOptions(contextSize = 64, parallel = 2, draftLength = 1)
      Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox, lookup = true).run()
      val done = job.result.join().ok
      assert(done.completionTokens > 0, "the recurrent model answered nothing")
      assertEquals(metrics.draftedTokens.sum(), 0L)
      assertEquals(metrics.draftedTokens.sum(), 0L)
    }
  }

private[scallama] object RecurrentFixture:
  /** A tiny Qwen3.5 with recurrent layers, and a tokenizer, so a scheduler can serve it:
    * the same fixture as `RecurrentRecoverySuite`, with the tokens a job needs.
    */
  def modelFile[A](run: GgufFile => A): A = modelFile(64)(run)
  def modelFile[A](context: Int)(run: GgufFile => A): A =
    RecurrentModelFile.file(delta = true, tokenizer = true, context)(run)
