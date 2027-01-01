package scallama.model

import java.util.concurrent.LinkedBlockingQueue
import scallama.*
import scallama.Fixtures.ok
import scallama.backend.{Backend, KvCacheType}
import scallama.cuda.{CudaBackend, DeviceBudget}
import scallama.gguf.GgufFile
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import scallama.vision.{Image, ImageEncoder, PreparedImage}
import scala.util.Using

/** Prompt lookup for models that remember: a pass checks up to seven proposals for a sequence that it reads alone, and goes
  * back to a state it kept. Whatever is proposed, the answer is that of plain steps.
  */
class RememberingLookupSuite extends CardSuite:
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")

  /** A small Qwen4 (experts, several streams, n-grams, an index of blocks), whose random weights seldom repeat a text, and a
    * small dense Qwen3.5 and a small LFM (short convolution in place of linear attention) that do; and a small looped
    * model (Inkling 2), every visit of whose layers keeps the last rows of four convolutions.
    */
  private val models: Seq[(String, (GgufFile => Unit) => Unit)] = Seq(
    "Qwen4" -> (run => Qwen4File(run)),
    "Qwen3.5" -> (run => PredictionFixture.file(4)(run)),
    "LFM" -> (run => ShortConvFixture.file(run)),
    "LFM2.5" -> (run => Lfm2MoeFixture().withFile(run)),
    Looped -> (run => Using.resource(GgufFile.open(Inkling2Fixtures.tiny))(run)))
  private def Looped = "a looped model"
  /** Proposals that the model keeps in the answers below, at the least (the looped model kept 7 of 30 on an RTX PRO 4000). */
  private val keeps = Map("Qwen4" -> 5, "Qwen3.5" -> 100, "LFM" -> 50, "LFM2.5" -> 1, Looped -> 3)
  /** A step reads an 8-bit cache by a kernel of its own, so a check has to do the same. A looped model reads none. */
  private val caches = Seq("a 16-bit" -> KvCacheType.Native, "an 8-bit" -> KvCacheType.Q8)

  /** A card for the model of `file`: a looped model's kernels are compiled with the bounds of its activation. */
  private def card(file: GgufFile, format: KvCacheType = KvCacheType.Auto): CudaBackend =
    val config = ModelConfig.fromGguf(file)
    val request = Option.when(config.architecture == Architecture.Lfm2Moe)(DenseRequest(file, config, 64, 256, 2))
    CudaBackend(kvCacheType = format, situ = config.looping.map(_.activation), dense = request)

  /** Tokens known already, tokens proposed behind them, and how many of these the model keeps. */
  private def checks(step: Int) = SoftCard.spread(step, for known <- Seq(0, 1, 3); proposed <- 0 to 7 - known if known + proposed > 0; kept <- 0 to proposed yield (known, proposed, kept))

  for (name, open) <- models; (bits, format) <- caches if name != Looped || format == KvCacheType.Native do
    test(s"a check of up to seven proposals leaves $name with $bits cache at a place it kept, and as plain steps do") {
      assume(Fixtures.hasCuda, "no CUDA device")
      open { file =>
        Using.resource(card(file, format)) { gpu =>
          val model = Transformer(gpu, file, maxBatch = 64, positions = 128)
          val vocabulary = model.config.vocabSize
          val text = Array.tabulate(80)(i => (i * 13 + i / 4) % 32)
          val boundary = model.config.indexer.fold(40)(_.exactUntil)
          for at <- Seq(9, boundary - 8, boundary) do
            val plain = Using.resource(model.newSession(128)) { session =>
              session.eval(Input.tokens(text.take(at)))
              (at until at + 16).map(i => session.eval(Input.tokens(Array(text(i)))).toSeq)
            }
            // The looped model takes four times as long as the others.
            for (known, proposed, kept) <- checks(if name == Looped then 17 else 5) do
              Using.resource(model.newSession(128)) { session =>
                session.eval(Input.tokens(text.take(at)))
                session.mark()
                val rows = known + 1 + proposed
                val inputs = Array.tabulate(rows)(i => if i <= known + kept then text(at + i) else (text(at + i) + 9) % vocabulary)
                val seen = model.evalRows(Seq(session -> Input.tokens(inputs)), _ => Sources.none, LogitRows(Seq(rows), known), None, () => (),
                  retryable = true, decode = false, scheduled = false).head
                for i <- 0 to known + kept do seen(i) match
                  case all: Array[Float] => assertEquals(all.toSeq, plain(i), clues(at, known, proposed, kept, i))
                  case _: Top => fail("every logit was asked for")
                // After the pending token, half-way through the proposals, or at the end.
                val places = Seq(1, 1 + (proposed + 1) / 2, 1 + proposed).map(known + _)
                val left = session.truncate(at + known + 1 + kept)
                assertEquals(left - at, places.filter(_ <= known + 1 + kept).max, clues(at, known, proposed, kept))
                for i <- left - at until left - at + 3 do
                  assertEquals(session.eval(Input.tokens(Array(text(at + i)))).toSeq, plain(i), clues(at, known, proposed, kept, i))
                assertEquals(session.truncate(at + known), at)
              }
        }
      }
    }

  private val source  = SourceId(1, Reading.InOrder)
  private val picture = PreparedImage(Image(1, 1, new Array[Byte](3)), 2, 2, "four rows")
  /** Where the image ends that `imaged` puts behind the fourth token. */
  private val behind  = 4 + picture.tokens
  private def imaged(text: Array[Input]): Encoded =
    Encoded(text.take(4) ++ Array.tabulate(picture.tokens)(Input.row(source, _)) ++ text.drop(4), Seq(source -> Prepared.Picture(picture, picture.columns)))
  private def eyes(model: Transformer): ImageEncoder = shown => Fixtures.randomVector(shown.tokens * model.config.inputWidth, 11L)

  /** The answers to `requests`, each to its end before the next, or all at once. With `image`, one of two rows by two
    * stands behind the fourth letter of each prompt, and the model keeps its state behind it.
    */
  private def answers(backend: Backend, file: GgufFile, requests: Seq[CompletionRequest], lookup: Boolean, together: Boolean = false, image: Boolean = false): (Seq[CompletionResult], Metrics) =
    val tokenizer = Tokenizer.fromGguf(file)
    val metrics = Metrics()
    val inbox = new LinkedBlockingQueue[Command]
    val jobs = requests.map { request =>
      val text = request.prompt match
        case Prompt.Raw(text) => text
        case _ => fail("a plain prompt")
      val prompt = Input.tokens(tokenizer.encode(text))
      Job(request, if image then imaged(prompt) else Encoded(prompt, Nil), _ => (), metrics, tokenizer, if image then Seq(behind) else Nil)
    }
    def put(jobs: Seq[Job]): Unit = jobs.foreach(job => inbox.put(Command.Generate(job)))
    if together then
      put(jobs)
      java.util.concurrent.CompletableFuture.allOf(jobs.map(_.result)*).whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
    else
      jobs.zip(jobs.drop(1)).foreach((job, next) => job.result.whenComplete((_, _) => put(Seq(next))))
      jobs.last.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
      put(jobs.take(1))
    val model = Transformer(backend, file, maxBatch = 64, positions = 256)
    Scheduler(model, None, Some(eyes(model)), None, None, EngineOptions(contextSize = 256, parallel = 2), false, metrics, Set.empty, inbox, lookup = lookup).run()
    (jobs.map(_.result.join().ok), metrics)

  private def ask(text: String, tokens: Int, sampling: SamplingParams = SamplingParams.Greedy) =
    CompletionRequest(Prompt.Raw(text), sampling, tokens, pastEnd = true)
  private def shown(r: CompletionResult) = (r.sampled, r.finish, r.completionTokens)

  for (name, open) <- models do
    test(s"$name drafts for a request alone from its own text and answers as by plain steps, sampled answers with a seed too") {
      assume(Fixtures.hasCuda, "no CUDA device")
      open { file =>
        // A low temperature repeats itself and now and then goes another way: bursts end at every place.
        val requests = Seq(ask("abcabcabcabc", 150), ask("the river and the bridge and the river", 150)) ++
          SoftCard.spread(6, 1 to 12).map(seed => ask("abcdefgh abcdefgh", 150, SamplingParams(temperature = 0.1f * seed, topK = if seed % 3 == 0 then 0 else 5, topP = 0.95f, seed = Some(seed.toLong))))
        def run(lookup: Boolean) = Using.resource(card(file))(answers(_, file, requests, lookup))
        val (drafted, metrics) = run(lookup = true)
        val (plain, none) = run(lookup = false)
        assertEquals(drafted.map(shown), plain.map(shown))
        val (proposed, kept) = (drafted.map(_.draftedTokens).sum, drafted.map(_.acceptedDraftTokens).sum)
        // How far it drafts goes by the clock, which says nothing on a card that the processor plays.
        assert(kept >= (if SoftCard.present then 0 else keeps(name)) && kept < proposed, s"$kept of $proposed")
        assertEquals((metrics.draftedTokens.sum(), metrics.acceptedDrafts.sum()), (proposed.toLong, kept.toLong))
        assertEquals((plain.map(_.draftedTokens).sum, none.verifyPasses.sum()), (0, 0L))
      }
    }

  for (name, open) <- models do
    test(s"$name drafts behind an image too, whose rows have positions of their own, and answers as by plain steps") {
      assume(Fixtures.hasCuda, "no CUDA device")
      open { file =>
        val requests = ask("abcabcabcabc", 150) +:
          SoftCard.spread(2, 1 to 4).map(seed => ask("abcdefgh abcdefgh", 150, SamplingParams(temperature = 0.2f * seed, topK = 5, topP = 0.95f, seed = Some(seed.toLong))))
        def run(lookup: Boolean) = Using.resource(card(file))(answers(_, file, requests, lookup, image = true))
        val (drafted, metrics) = run(lookup = true)
        assertEquals(drafted.map(shown), run(lookup = false)._1.map(shown))
        assert(metrics.draftedTokens.sum() > 0)
      }
    }

  test("the engine drafts so by itself on a card, and not where an option says otherwise") {
    Qwen4File { file =>
      def drafts(options: EngineOptions) = Using.resource(Engine.load(file.path.toString, options.copy(contextSize = 256)))(_.promptLookup)
      assert(!drafts(EngineOptions(device = Device.Cpu)))
      assume(Fixtures.hasCuda, "no CUDA device")
      assert(drafts(EngineOptions(device = Device.Cuda)))
      assert(!drafts(EngineOptions(device = Device.Cuda, promptLookup = false)))
    }
  }

  test("requests that share the passes of a model that remembers are not drafted for") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Qwen4File { file =>
      val requests = Seq("abcabcabcabc", "bcdbcdbcdbcd").map(ask(_, 60))
      val (all, metrics) = Using.resource(CudaBackend())(answers(_, file, requests, lookup = true, together = true))
      assertEquals(all.map(_.completionTokens), Seq(60, 60))
      assertEquals(metrics.draftedTokens.sum(), 0L)
    }
  }

  /** Drafting for `session`, which goes on in `text` with `known` tokens and the one after them, where `cost(k)` is the time of a pass of `k` rows more. */
  private def lane(model: Transformer & Singleton)(session: model.Session, text: Array[Int], known: Int, cost: Int => Long): (LookupDrafting[model.type], BatchEntry[model.Session]) =
    lane(model, Encoded(Input.tokens(text.take(5)), Nil))(session, text, known, cost)

  private def lane(model: Transformer & Singleton, prompt: Encoded)(session: model.Session, text: Array[Int], known: Int, cost: Int => Long): (LookupDrafting[model.type], BatchEntry[model.Session]) =
    val lookup = LookupDrafting[model.type](model, EngineOptions(device = Device.Cuda))
    val job = Job(ask("abc", 60), prompt, _ => (), Metrics(), Tokenizer.fromGguf(model.gguf))
    job.completionTokens = 5
    val lane = BatchEntry(job, session, Input.tokens(text.slice(session.position, session.position + known + 1)))
    for _ <- 1 to DraftLength.Trials; extra <- 0 to 7 do lookup.timed(Seq(lane), 1 + extra, Some(1), cost(extra))
    (lookup, lane)

  test("tokens that are read again are rows of a check, and no check crosses the place where blocks begin to be chosen") {
    Qwen4File { file =>
      Using.resource(scallama.backend.CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 64, positions = 128)
        val boundary = model.config.indexer.get.exactUntil
        val text = Array.tabulate(80)(_ % 11)
        def prepared(position: Int, known: Int, cost: Int => Long) = Using.resource(model.newSession(128)) { session =>
          session.eval(Input.tokens(text.take(position)))
          val (lookup, lane) = this.lane(model)(session, text, known, cost)
          val batch = lookup.prepare(Seq(lane))
          val (rows, asked) = (batch.head.inputs.map(_.fold(identity)((_, _) => -1)).toSeq, lookup.asked(batch))
          assertEquals(rows, text.slice(position, position + rows.length).toSeq)
          (rows.length, asked.asked, asked.known)
        }
        // Rows that cost nothing: the pass has as many as a check takes.
        for known <- 0 to 3 do assertEquals(prepared(20, known, _ => 100L), (8, Seq(8), known))
        // Rows that never pay: nothing is proposed, and the known tokens are still read as a check is.
        for known <- 0 to 3 do assertEquals(prepared(20, known, extra => 100L << (3 * extra)), (1 + known, Seq(1 + known), known))
        for before <- 1 to 9 do assertEquals(prepared(boundary - before, 0, _ => 100L)._1, before.min(8), before)
        assertEquals(prepared(boundary, 0, _ => 100L)._1, 8)
      }
    }
  }

  test("nothing is proposed behind an image that a failed check would have to read again") {
    Qwen4File { file =>
      Using.resource(scallama.backend.CpuBackend()) { cpu =>
        val model  = Transformer(cpu, file, maxBatch = 64, positions = 128)
        val text   = Array.tabulate(40)(_ % 11)
        val prompt = imaged(Input.tokens(text.take(20)))
        val rows   = Rows(eyes(model).encode(picture), picture.columns)
        for marked <- Seq(true, false) do Using.resource(model.newSession(128)) { session =>
          session.eval(prompt.inputs.take(behind), _ => rows)
          if marked then session.mark()
          session.eval(prompt.inputs.drop(behind))
          // The next token of the text, which repeats itself from the eleventh on.
          val (lookup, lane) = this.lane(model, prompt)(session, text.drop(20).prependedAll(new Array[Int](session.position)), known = 0, _ => 100L)
          assertEquals(lookup.prepare(Seq(lane)).head.inputs.length, if marked then 8 else 1, clues(marked))
        }
      }
    }
  }

  test("what a check goes back to is taken when it is first wanted, and given back for good") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Qwen4File { file =>
      val budget = DeviceBudget()
      budget.withBackend { gpu =>
        def model() = Transformer(gpu, file, maxBatch = 8, positions = 64)
        val (rich, poor) = (model(), model())
        val before = budget.used
        assert(CheckStates.ready(rich) && CheckStates.ready(rich))
        assert(budget.used > before)
        assert(CheckStates.giveBack(rich))
        assertEquals((budget.used, CheckStates.ready(rich), CheckStates.giveBack(rich)), (before, false, false))
        budget.leave(0)
        assert(!CheckStates.ready(poor))
        budget.lift()
        assert(!CheckStates.ready(poor), "asked for again after a refusal")
      }
    }
  }

  test("proposals take the rows that the cache has: growing it could take the memory of what a check goes back to") {
    assume(Fixtures.hasCuda, "no CUDA device")
    PredictionFixture.file(4) { file =>
      val text = Array.tabulate(80)(_ % 11)
      Using.resource(CudaBackend()) { gpu =>
        val model = Transformer(gpu, file, maxBatch = 8, positions = 256)
        for free <- 1 to 12 do Using.resource(model.newSession(256, paged = false, first = 64, cuts = false, pages = false)) { session =>
          session.eval(Input.tokens(text.take(64 - free)))
          val (lookup, lane) = this.lane(model)(session, text, known = 0, _ => 100L)
          assertEquals((lookup.prepare(Seq(lane)).head.inputs.length, session.reservedPositions), (free.min(8), 64), clues(free))
        }
      }
    }
  }

  test("what a check goes back to can be given back after a pass that proposed nothing, and after a check that found no memory") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Qwen4File { file =>
      val text = Array.tabulate(30)(_ % 11)
      for refused <- Seq(false, true) do
        val budget = DeviceBudget()
        if refused then budget.refuseTop(file.tensor("token_embd.weight").rows, 2)
        budget.withBackend { gpu =>
          val model = Transformer(gpu, file, maxBatch = 8, positions = 64)
          Using.resource(model.newSession(64)) { session =>
            session.eval(Input.tokens(text.take(20)))
            assert(CheckStates.ready(model))
            def check(known: Int) = model.evalRows(Seq(session -> Input.tokens(text.slice(20, 22))), _ => Sources.none, LogitRows(Seq(2), known), Some(1), () => (),
              retryable = true, decode = false, scheduled = false): Unit
            if refused then intercept[VerificationShortage](check(known = 0)): Unit else check(known = 1)
            assertEquals(session.position, if refused then 20 else 22)
            assert(CheckStates.giveBack(model), s"refused: $refused")
          }
        }
    }
  }

  test("a check that finds no memory leaves the answer as it was, and is the last one for its request") {
    assume(Fixtures.hasCuda, "no CUDA device")
    PredictionFixture.file(4) { file =>
      val requests = Seq("abcabcabcabc", "bcdbcdbcdbcd").map(ask(_, 150))
      for image <- Seq(false, true) do
        val (plain, _) = Using.resource(CudaBackend())(answers(_, file, requests, lookup = false, image = image))
        // Reading the winners of the rows is the last step, after every layer has written its state.
        val budget = DeviceBudget()
        budget.refuseTop(file.tensor("token_embd.weight").rows, 2)
        val (refused, metrics) = budget.withBackend(answers(_, file, requests, lookup = true, image = image))
        assertEquals(refused.map(shown), plain.map(shown))
        assertEquals((metrics.verifyPasses.sum(), refused.map(_.draftedTokens)), (2L, Seq(0, 0)), s"image: $image")
    }
  }

  test("agents that begin with what a drafting one has read, and conversations that come back after drafted answers, are answered as without drafts") {
    assume(Fixtures.hasCuda && Fixtures.parksOnHost, "needs CUDA and host memory to park in")
    RecurrentFixture.modelFile(4096) { file =>
      def said(seed: Int, n: Int) = Array.tabulate(n)(i => 1 + (seed * 7 + i * (3 + seed % 5) + i / 11) % 29)
      val end = 31
      val system = said(1, 600) :+ end
      def agent(seed: Int) = system ++ said(seed, 40) :+ end :+ 5
      val written = 150
      /** An answer of `written` tokens during which a second agent comes, two others that take both slots, and the next turn of the first. */
      def run(lookup: Boolean): (Seq[CompletionResult], Seq[Long]) =
        val metrics = Metrics()
        val inbox = new LinkedBlockingQueue[Command]
        val tokenizer = Tokenizer.fromGguf(file)
        def job(prompt: Array[Int], tokens: Int, onText: () => Unit = () => ()) =
          Job(ask("", tokens), Encoded(Input.tokens(prompt), Nil), _ => onText(), metrics, tokenizer, Job.resting(Input.tokens(prompt), Set(end)))
        val second = job(agent(2), 40)
        val texts = java.util.concurrent.atomic.AtomicInteger()
        val first = job(agent(1), written, () => if texts.incrementAndGet() == 10 then inbox.put(Command.Generate(second)))
        val others = Seq(3, 4).map(seed => job(said(seed, 500) :+ end :+ 5, 3))
        def answerOf(done: Job) = "t(\\d+)".r.findAllMatchIn(done.result.join().ok.text).map(_.group(1).toInt).toArray
        lazy val next = job(agent(1) ++ answerOf(first) ++ said(6, 30) ++ Array(end, 5), 40)
        java.util.concurrent.CompletableFuture.allOf(first.result, second.result).thenRun(() => others.foreach(j => inbox.put(Command.Generate(j))))
          .thenCompose(_ => java.util.concurrent.CompletableFuture.allOf(others.map(_.result)*))
          .thenCompose { _ => inbox.put(Command.Generate(next)); next.result }
          .whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        inbox.put(Command.Generate(first))
        // In exact mode an answer does not depend on which requests shared a pass.
        val options = EngineOptions(contextSize = 4096, parallel = 2, adapting = false, parkedBytes = None, exact = true)
        Using.resource(CudaBackend(exact = true)) { gpu =>
          Scheduler(Transformer(gpu, file, maxBatch = 256), None, None, None, None, options, false, metrics, Set.empty, inbox, lookup = lookup).run()
        }
        ((first +: second +: others :+ next).map(_.result.join().ok), Seq(metrics.draftedTokens.sum(), metrics.acceptedDrafts.sum()))
      val (drafted, Seq(proposed, kept)) = run(lookup = true): @unchecked
      val (plain, _) = run(lookup = false)
      // How much is proposed goes by what a step takes, and on the software card that is nobody's speed.
      assert(kept > (if SoftCard.present then 0 else 20) && proposed > kept, s"$kept of $proposed")
      assertEquals(drafted.map(shown), plain.map(shown))
      assertEquals(drafted.map(_.cachedTokens), Seq(0, system.length, 0, 0, agent(1).length + written - 1))
    }
  }
