package scallama.model

import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import scallama.*
import scallama.Fixtures.ok
import scallama.backend.{Backend, CheckingCpu, MemoryUse}
import scallama.gguf.{GgufFile, MetaValue}
import scallama.model.inkling2.{Inkling2Ops, Inkling2Weights}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import scallama.vision.{Image, ImageEncoder, PreparedImage}
import scala.collection.mutable
import scala.concurrent.duration.DurationInt
import scala.util.Using

/** Inkling 2 Mini's DSpark drafter behind the scheduler: greedy invariance, seeded sampling,
  * multi-part prompts, image prompts, and zero drafting overhead with two concurrent requests.
  */
class DSparkServingSuite extends CardSuite, DSparkChecks:
  override val cardLimit = 2.minutes

  private val pair    = TinyDSpark()
  private val longest = pair.blockSize - 1
  private val batch   = pair.blockSize

  private lazy val targetWeights: Inkling2Weights = Inkling2Fixtures.withTiny((_, w) => w)

  private val seen    = 4 until 11
  private val source  = SourceId(1, Reading.InOrder)
  private val picture = PreparedImage(Image(1, 1, new Array[Byte](3)), seen.length, 1, "words")

  private def prompt(rows: Int, step: Int): Array[Int] =
    Array.tabulate(rows)(i => (i * step + i / 5 * 3 + 7) % pair.vocab)

  private def tokensOf(held: Array[Input], original: Array[Int]): Array[Int] =
    held.map(_.fold(identity)((_, row) => original(seen(row))))

  /** Wraps `DSparkDrafter` to check every draft against `DSparkReference` and verify `starts.size == 1`. */
  private final class Compared[M <: Transformer & Singleton](val drafter: DSparkDrafter[M], taps: Vector[Int],
      original: Array[Int], greedy: Boolean, within: Double) extends Proposer[M]:
    val model: drafter.model.type = drafter.model
    val held = mutable.Map.empty[Transformer#Session, Array[Input]]
    var drafts = 0
    var maxStarts = 0

    override def alone: Boolean = drafter.alone
    override def takesMedia: Boolean = drafter.takesMedia
    override def whole: Boolean = drafter.whole
    override def most: Int = drafter.most
    override def follows(session: model.Session): Boolean = drafter.follows(session)
    override def follow(session: model.Session, kept: Int, next: Option[Int], first: Int): Unit =
      drafter.follow(session, kept, next, first)
      held(session) = Array.tabulate(session.position)(session.history(_))

    def draftBatch(starts: Seq[Start], length: Int, k: Option[Int])(propose: (Int, Array[Float] | Top) => Option[Int]): Unit =
      drafts += 1
      maxStarts = maxStarts.max(starts.size)
      assertEquals(starts.size, 1, "DSpark drafts for one sequence alone")
      val start = starts.head
      val seenRows = mutable.ArrayBuffer.empty[Array[Float] | Top]
      val chosen = mutable.ArrayBuffer.empty[Int]
      drafter.draftBatch(Seq(drafter.Start(start.session, start.row, start.token)), length, k) { (_, row) =>
        seenRows += row
        val next = propose(0, row)
        next.foreach(chosen += _)
        next
      }
      val toks = tokensOf(held(start.session), original)
      val feat = targetTaps(targetWeights, taps, toks)
      val ref = DSparkReference(pair, targetWeights, feat, start.token, seenRows.length,
        choose = (i, row) => if greedy && within <= PublishedRounding then Some(DSparkReference.argmax(row)) else chosen.lift(i))
      val checkSteps = if greedy then seenRows.length else 1
      for i <- 0 until checkSteps do seenRows(i) match
        case top: Top            => sameTop(top, ref.logits(i), s"draft pos=${start.session.position} step=$i", within)
        case scores: Array[Float] => near(scores, ref.logits(i), s"draft pos=${start.session.position} step=$i", within)

  private final case class Place(backend: () => Backend, within: Double)
  private val processor = Place(() => CheckingCpu(), Rounding)
  private val card      = Place(() => openCard(targetWeights, exact = true), OnCard.toMap.apply(true))

  private def plainAnswer(target: GgufFile, toks: Array[Int], answer: Int, on: Place,
      sampling: SamplingParams = SamplingParams.Greedy): String =
    Using.resource(on.backend()) { backend =>
      val inbox = new LinkedBlockingQueue[Command]
      val job = Job(CompletionRequest(Prompt.Raw("made up"), sampling, answer, pastEnd = true),
        Encoded(Input.tokens(toks), Nil), _ => (), Metrics(), Tokenizer.fromGguf(target))
      inbox.put(Command.Generate(job))
      job.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
      Scheduler(Transformer(backend, target, maxBatch = batch), None, None, None, None,
        EngineOptions(contextSize = pair.context), false, Metrics(), Set.empty, inbox).run()
      job.result.join().ok.text
    }

  private def serveOne(target: GgufFile, draft: GgufFile, opening: Array[Int], answer: Int, on: Place,
      sampling: SamplingParams = SamplingParams.Greedy, image: Boolean = false, turn2: Option[(Array[Int], Int)] = None): (Seq[String], Int, Int, Array[Int]) =
    Using.resource(on.backend()) { backend =>
      val model     = Transformer(backend, target, maxBatch = batch)
      val config    = DSparkConfig.from(draft, target, model.config)
      val options   = EngineOptions(contextSize = pair.context, parallel = 2)
      val drafter   = DSparkDrafter[model.type](model, draft, config, longest, pair.context)
      val compared  = Compared[model.type](drafter, config.taps, opening, greedy = sampling.temperature <= 0 || sampling.seed.isDefined, on.within)
      val tokenizer = Tokenizer.fromGguf(target)
      val metrics   = Metrics()
      val inbox     = new LinkedBlockingQueue[Command]
      drafter.rehearse(pair.context)

      // Inkling 2 normalizes token embeddings with token_embd_norm, but takes image rows as they come.
      val eyes: ImageEncoder = _ =>
        val rows = new Array[Float](seen.length * pair.dim)
        val raw  = new Array[Float](pair.dim)
        for (at, row) <- seen.zipWithIndex do
          model.embedding(opening(at), raw, 0)
          val normed = Inkling2Ops.rmsNorm(raw, Some(targetWeights.tokNorm), targetWeights.config.rmsEps)
          System.arraycopy(normed, 0, rows, row * pair.dim, pair.dim)
        rows

      def makeJob(inputs: Array[Input], maxToks: Int) =
        val sources = inputs.toSeq.flatMap(_.source).distinct.map(_ -> Prepared.Picture(picture, 0))
        Job(CompletionRequest(Prompt.Raw("made up"), sampling, maxToks, pastEnd = true), Encoded(inputs, sources), _ => (), metrics, tokenizer)

      val firstInputs = Input.tokens(opening).zipWithIndex.map((w, at) => if image && seen.contains(at) then Input.row(source, at - seen.head) else w)
      val first = makeJob(firstInputs, answer)

      turn2 match
        case None =>
          inbox.put(Command.Generate(first))
          first.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
          Scheduler(model, None, Some(eyes), None, None, options, false, metrics, Set.empty, inbox, ahead = Some(compared)).run()
          val res = first.result.join().ok
          (Seq(res.text), res.draftedTokens, res.acceptedDraftTokens, opening)
        case Some((followUp, answer2)) =>
          lazy val nextInputs = compared.held.values.head ++ Input.tokens(followUp)
          lazy val second = makeJob(nextInputs, answer2)
          val queued = CompletableFuture[Either[Rejection, Unit]]()
          first.result.whenComplete { (_, _) =>
            inbox.put(Command.BetweenPasses(() => inbox.put(Command.Generate(second)), queued))
          }: Unit
          inbox.put(Command.Generate(first))
          queued.thenCompose(_ => second.result).whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
          Scheduler(model, None, Some(eyes), None, None, options, false, metrics, Set.empty, inbox, ahead = Some(compared)).run()
          val r1 = first.result.join().ok
          val r2 = second.result.join().ok
          assertEquals(r2.cachedTokens, nextInputs.length - followUp.length, "second turn continues in its slot")
          (Seq(r1.text, r2.text), r1.draftedTokens + r2.draftedTokens, r1.acceptedDraftTokens + r2.acceptedDraftTokens, tokensOf(nextInputs, opening))
    }

  private def everywhere(name: String)(run: Place => Unit): Unit =
    test(name)(run(processor))
    test(s"$name, on the card") {
      assume(Fixtures.hasCuda, "no CUDA device")
      run(card)
    }

  everywhere("drafting never changes a greedy answer at temperature 0, across multi-part prompt, window wrap and second turn") { on =>
    pair.withFiles { (target, draft) =>
      val opening = prompt(20, step = 13) // > window=13, read in 3 batches (8, 8, 4)
      val follow  = prompt(6, step = 5)
      val (texts, drafted, _, next) = serveOne(target, draft, opening, answer = 18, on, turn2 = Some(follow -> 10))
      assert(drafted > 0, s"expected drafted tokens, got $drafted")
      assertEquals(texts, Seq(plainAnswer(target, opening, 18, on), plainAnswer(target, next, 10, on)))
    }
  }

  everywhere("with a seed, a sampled answer matches plain steps") { on =>
    pair.withFiles { (target, draft) =>
      val opening  = prompt(18, step = 11)
      val sampling = SamplingParams(temperature = 1f, topK = 0, topP = 1f, seed = Some(7))
      val (texts, drafted, _, _) = serveOne(target, draft, opening, answer = 20, on, sampling = sampling)
      assert(drafted > 0, s"expected drafted tokens, got $drafted")
      assertEquals(texts, Seq(plainAnswer(target, opening, 20, on, sampling)))
    }
  }

  everywhere("a conversation with an image drafts and gives the exact greedy answer of its words") { on =>
    pair.withFiles { (target, draft) =>
      val opening = prompt(20, step = 13)
      val (texts, drafted, _, _) = serveOne(target, draft, opening, answer = 18, on, image = true)
      assert(drafted > 0, s"expected drafted tokens, got $drafted")
      assertEquals(texts, Seq(plainAnswer(target, opening, 18, on)))
    }
  }

  everywhere("unseeded sampling drafts and accepts proposals") { on =>
    pair.withFiles { (target, draft) =>
      val opening  = prompt(14, step = 13)
      val sampling = SamplingParams(temperature = 1f, topK = 0, topP = 1f)
      // The first proposal can be rejected and the next trial fall beyond all 32
      // tokens. Check drafting in every answer and acceptance over independent draws.
      val answers = LazyList.fill(16) {
        val (_, offered, kept, _) = serveOne(target, draft, opening, answer = 32, on, sampling = sampling)
        assert(offered > 0 && kept >= 0 && kept <= offered, s"drafted=$offered, accepted=$kept")
        offered -> kept
      }
      // The software card takes a minute for each: the first with a token that was kept is the last there.
      val samples = if SoftCard.present then answers.take(answers.indexWhere(_(1) > 0) + 1) else answers
      val drafted = samples.map(_._1).sum
      val accepted = samples.map(_._2).sum
      assert(drafted > 0 && accepted > 0, s"drafted=$drafted, accepted=$accepted")
    }
  }

  everywhere("two concurrent requests do not draft while together and resume drafting once one is alone") { on =>
    pair.withFiles { (target, draft) =>
      val p1 = prompt(14, step = 13)
      val p2 = prompt(14, step = 29)
      // Part 1: two equal-length concurrent requests running together from start to finish -> zero drafts, zero overhead.
      Using.resource(on.backend()) { backend =>
        val model   = Transformer(backend, target, maxBatch = p1.length + p2.length)
        val config  = DSparkConfig.from(draft, target, model.config)
        val options = EngineOptions(contextSize = pair.context, parallel = 2)
        val drafter = DSparkDrafter[model.type](model, draft, config, longest, pair.context)
        val tok     = Tokenizer.fromGguf(target)
        val metrics = Metrics()
        val inbox   = new LinkedBlockingQueue[Command]
        val j1 = Job(CompletionRequest(Prompt.Raw("a"), SamplingParams.Greedy, 16, pastEnd = true), Encoded(Input.tokens(p1), Nil), _ => (), metrics, tok)
        val j2 = Job(CompletionRequest(Prompt.Raw("b"), SamplingParams.Greedy, 16, pastEnd = true), Encoded(Input.tokens(p2), Nil), _ => (), metrics, tok)
        inbox.put(Command.Generate(j1))
        inbox.put(Command.Generate(j2))
        CompletableFuture.allOf(j1.result, j2.result).whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox, ahead = Some(drafter)).run()
        val r1 = j1.result.join().ok
        val r2 = j2.result.join().ok
        assertEquals(r1.draftedTokens, 0, "no drafting while two requests run together")
        assertEquals(r2.draftedTokens, 0, "no drafting while two requests run together")
        assertEquals(r1.text, plainAnswer(target, p1, 16, on))
        assertEquals(r2.text, plainAnswer(target, p2, 16, on))
      }

      // Part 2: shorter + longer request together -> longer resumes drafting once shorter finishes, still exact greedy.
      Using.resource(on.backend()) { backend =>
        val model   = Transformer(backend, target, maxBatch = batch)
        val config  = DSparkConfig.from(draft, target, model.config)
        val options = EngineOptions(contextSize = pair.context, parallel = 2)
        val drafter = DSparkDrafter[model.type](model, draft, config, longest, pair.context)
        val tok     = Tokenizer.fromGguf(target)
        val metrics = Metrics()
        val inbox   = new LinkedBlockingQueue[Command]
        val short   = Job(CompletionRequest(Prompt.Raw("a"), SamplingParams.Greedy, 6, pastEnd = true), Encoded(Input.tokens(p1), Nil), _ => (), metrics, tok)
        val longer  = Job(CompletionRequest(Prompt.Raw("b"), SamplingParams.Greedy, 24, pastEnd = true), Encoded(Input.tokens(p2), Nil), _ => (), metrics, tok)
        inbox.put(Command.Generate(short))
        inbox.put(Command.Generate(longer))
        CompletableFuture.allOf(short.result, longer.result).whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox, ahead = Some(drafter)).run()
        val rShort  = short.result.join().ok
        val rLonger = longer.result.join().ok
        assertEquals(rShort.draftedTokens, 0, "shorter request never runs alone")
        assert(rLonger.draftedTokens > 0, "longer request drafts once alone")
        assertEquals(rShort.text, plainAnswer(target, p1, 6, on))
        assertEquals(rLonger.text, plainAnswer(target, p2, 24, on))
      }
    }
  }

  private final class CountingReader(drafter: DSparkDrafter[?]) extends LayerReader:
    var beforeCalls = 0
    var afterCalls = 0
    override def singleSequenceOnly: Boolean = drafter.singleSequenceOnly
    override def before(layer: Int, rows: Int): Unit =
      beforeCalls += 1
      drafter.before(layer, rows)
    def after(layer: Int, rows: Int): Unit =
      afterCalls += 1
      drafter.after(layer, rows)
    def giveBack(): Boolean = drafter.giveBack()

  test("DSpark skips even the passes of one reader while another request waits for its prefix") {
    pair.withFiles { (tiny, small) =>
      // The shared prompt has to be long enough for the scheduler to copy it to the second slot.
      val prefix = prompt(Job.LeastGain, step = 13)
      val context = prefix.length + pair.context
      def longer(file: GgufFile, key: String) =
        file.presented(file.metadata.updated(key, MetaValue.Num(context)), file.tensors)
      val target = longer(tiny, "inkling2_loop.context_length")
      val draft = longer(small, "dflash.context_length")
      Using.resource(CheckingCpu()) { cpu =>
        val model = Transformer(cpu, target, maxBatch = 64, longPasses = Some(false))
        val config = DSparkConfig.from(draft, target, model.config)
        val drafter = DSparkDrafter[model.type](model, draft, config, longest, context)
        val compared = Compared[model.type](drafter, config.taps, prefix, greedy = true, Rounding)
        val reader = CountingReader(drafter)
        model.layerPass.showLayers(Some(reader))
        val tok = Tokenizer.fromGguf(target)
        val metrics = Metrics()
        val inbox = new LinkedBlockingQueue[Command]
        val options = EngineOptions(contextSize = context, parallel = 2)
        def request(last: Int) =
          Job(CompletionRequest(Prompt.Raw("shared"), SamplingParams.Greedy, 4, pastEnd = true),
            Encoded(Input.tokens(prefix :+ last), Nil), _ => (), metrics, tok)
        val leader = request(1)
        val waiting = request(2)
        inbox.put(Command.Generate(leader))
        inbox.put(Command.Generate(waiting))
        CompletableFuture.allOf(leader.result, waiting.result).whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox, ahead = Some(compared)).run()
        val first = leader.result.join().ok
        val second = waiting.result.join().ok
        assertEquals(second.cachedTokens, prefix.length)
        assertEquals(first.draftedTokens + second.draftedTokens, 0)
        assertEquals((reader.beforeCalls, reader.afterCalls, compared.held.size, compared.drafts), (0, 0, 0, 0))
      }
    }
  }

  test("a next-token probe beside a generation skips the DSpark reader") {
    pair.withFiles { (target, draft) =>
      Using.resource(CheckingCpu()) { cpu =>
        val model = Transformer(cpu, target, maxBatch = batch)
        val config = DSparkConfig.from(draft, target, model.config)
        val drafter = DSparkDrafter[model.type](model, draft, config, longest, pair.context)
        val reader = CountingReader(drafter)
        model.layerPass.showLayers(Some(reader))
        val options = EngineOptions(contextSize = pair.context, parallel = 2)
        val metrics = Metrics()
        val inbox = new LinkedBlockingQueue[Command]
        val job = Job(CompletionRequest(Prompt.Raw("answer"), SamplingParams.Greedy, 6, pastEnd = true),
          Encoded(Input.tokens(prompt(6, step = 13)), Nil), _ => (), metrics, Tokenizer.fromGguf(target))
        val probe = new CompletableFuture[Either[Rejection, Seq[(Int, Double)]]]
        // Admission runs the probe after activating the generation and before its first pass.
        val duringProbe = probe.thenApply(_ => (reader.beforeCalls, reader.afterCalls))
        inbox.put(Command.Generate(job))
        inbox.put(Command.Probe(Encoded(Input.tokens(prompt(4, step = 17)), Nil), 2, probe))
        CompletableFuture.allOf(job.result, probe).whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox, ahead = Some(drafter)).run()
        assertEquals(probe.join().ok.size, 2)
        assertEquals(duringProbe.join(), (0, 0))
        assert(reader.beforeCalls > 0 && reader.afterCalls > 0 && job.result.join().ok.draftedTokens > 0)
      }
    }
  }

  test("three arrivals set aside a pending DSpark draft and the first request drafts again once alone") {
    pair.withFiles { (target, draft) =>
      val tok = Tokenizer.fromGguf(target)
      val metrics = Metrics()
      val inbox = new LinkedBlockingQueue[Command]
      val options = EngineOptions(contextSize = pair.context, parallel = 4)
      def request(tokens: Array[Int], answer: Int) =
        Job(CompletionRequest(Prompt.Raw("made up"), SamplingParams.Greedy, answer, pastEnd = true),
          Encoded(Input.tokens(tokens), Nil), _ => (), metrics, tok)
      val opening = prompt(6, step = 13)
      val first = request(opening, 16)
      val arrivals = Seq(5, 11, 17).map(step => request(prompt(3, step), 4))
      final case class Pass(sequences: Int, drafted: Int, checked: Long)
      val passes = mutable.ArrayBuffer.empty[Pass]
      val counting = new CheckingCpu():
        override def passed(sequences: Int, rows: Int, nanos: Long): Unit =
          passes += Pass(sequences, first.drafts.drafted, metrics.verifyPasses.sum())
          // The scheduler proposes after this pass and admits the others before checking.
          if passes.size == 1 then arrivals.foreach(job => inbox.put(Command.Generate(job)))
      Using.resource(counting) { cpu =>
        val model = Transformer(cpu, target, maxBatch = 16)
        val config = DSparkConfig.from(draft, target, model.config)
        val drafter = DSparkDrafter[model.type](model, draft, config, longest, pair.context)
        inbox.put(Command.Generate(first))
        CompletableFuture.allOf((first +: arrivals).map(_.result)*).whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox, ahead = Some(drafter)).run()
        val answer = first.result.join().ok
        arrivals.foreach(job => assertEquals(job.result.join().ok.draftedTokens, 0))
        val together = passes.filter(_.sequences > 1)
        assertEquals(together.size, 4)
        val pending = together.head.drafted
        assert(pending > 0)
        assertEquals(together.toList, List.fill(4)(Pass(4, pending, 0L)))
        assert(answer.draftedTokens > pending && metrics.verifyPasses.sum() > 0)
        assertEquals(answer.text, plainAnswer(target, opening, 16, processor))
      }
    }
  }

  test("a request that is not drafted for ends the history of its slot") {
    pair.withFiles { (target, draft) =>
      Using.resource(CheckingCpu()) { cpu =>
        val model     = Transformer(cpu, target, maxBatch = batch)
        val options   = EngineOptions(contextSize = pair.context, parallel = 2)
        val drafter   = DSparkDrafter[model.type](model, draft, DSparkConfig.from(draft, target, model.config), longest, pair.context)
        val ahead     = Drafting[model.type](drafter, options, Set.empty)
        val tokenizer = Tokenizer.fromGguf(target)
        Using.resource(model.newSession(pair.context)) { session =>
          def read(tokens: Array[Int], logProbs: Option[Int]): Unit =
            val request = CompletionRequest(Prompt.Raw("made up"), SamplingParams.Greedy, maxTokens = 8, logProbs = logProbs)
            val job     = Job(request, Encoded(Input.tokens(tokens), Nil), _ => (), Metrics(), tokenizer)
            session.eval(job.prompt.inputs): Unit
            ahead.follow(job, session, tokens.length, first = 0, alone = true)
          read(prompt(12, step = 13), logProbs = None)
          session.mark()
          read(prompt(4, step = 17), logProbs = None)
          assert(drafter.follows(session))
          assertEquals(session.truncate(12), 12)
          read(prompt(4, step = 7), logProbs = Some(1))
          assert(!drafter.follows(session))
        }
      }
    }
  }

  test("a DSpark file that comes with the model leaves layout alone, and an incompatible one is left out with a reason") {
    pair.withFiles { (target, draft) =>
      val config  = ModelConfig.fromGguf(target)
      val options = EngineOptions(contextSize = pair.context, parallel = 4, assistantAsComes = true)
      val decoder = LoadParts.Decoder(Some(draft), target, options, config)
      assert(decoder.unasked && !decoder.usable && decoder.invalid.isEmpty)
      assertEquals(decoder.onCard(sharing = false, withPartner = true), DenseRequest.Prediction.Off)
      // Wrong width: omitted with reason when unasked, refused when asked with --draft on or --draft FILE.
      val other = LoadParts.Decoder(Some(draft), target, options, config.copy(dim = config.dim * 2))
      assert(other.invalid.isDefined && !other.usable)
      intercept[IllegalArgumentException](LoadParts.Decoder(Some(draft), target, options.copy(assistantModel = Some("auto")), config.copy(dim = config.dim * 2)))
      intercept[IllegalArgumentException](LoadParts.Decoder(Some(draft), target, options.copy(draftModel = Some("a file")), config.copy(dim = config.dim * 2)))
    }
  }

  test("BlockDraft admission loads DSpark when experts and context keep room, declines otherwise, and registers shortage release first") {
    final class CardProbe(freeBytes: Long, roomAfterExperts: Option[Long], holdsLimit: Long) extends CheckingCpu():
      val shortage = mutable.ArrayBuffer.empty[(Boolean, () => Boolean)]
      override def deviceMemory: Option[MemoryUse] = Some(MemoryUse(free = freeBytes, total = freeBytes))
      override private[scallama] def residentKvRoom(kvReserved: Long, first: Long, state: Seq[Long]): Option[Long] = roomAfterExperts
      override private[scallama] def holdsExperts(yetToCome: Long): Boolean = yetToCome <= holdsLimit
      override def onKvShortage(reclaim: () => Boolean, last: Boolean = false): Unit = shortage += (last -> reclaim)

    pair.withFiles { (target, draft) =>
      val config  = ModelConfig.fromGguf(target)
      val options = EngineOptions(contextSize = pair.context, parallel = 4, assistantAsComes = true)
      val decoder = LoadParts.Decoder(Some(draft), target, options, config)
      val big     = 1L << 30 // 1 GiB

      // 1. Generous room: loads DSpark, mode is dspark, registers onKvShortage with last = false.
      Using.resource(CardProbe(freeBytes = big, roomAfterExperts = Some(big), holdsLimit = big)) { card =>
        val model = Transformer(card, target, maxBatch = batch)
        val slots = decoder.reserveSlots(model, pair.context, None, sharing = false)
        val load  = slots.loadPrediction(pair.context, alone = false)
        assert(load.proposer.isDefined, load)
        assertEquals(load.mode, EngineLoader.DraftMode.DSpark)
        assertEquals(load.leftOut, None)
        assertEquals(card.shortage.map(_._1).toSeq, Seq(false))
        load.proposer.foreach(_.giveBack())
      }

      // 2. Too little room for experts (e.g., 16 GB card): declined with clear reason, nothing loaded.
      Using.resource(CardProbe(freeBytes = big, roomAfterExperts = Some(-(1L << 28)), holdsLimit = -1L)) { card =>
        val model = Transformer(card, target, maxBatch = batch)
        val slots = decoder.reserveSlots(model, pair.context, None, sharing = false)
        val load  = slots.loadPrediction(pair.context, alone = false)
        assertEquals(load.proposer, None)
        assertEquals(load.mode, EngineLoader.DraftMode.Off)
        assert(load.leftOut.exists(_.contains("context, experts and drafter")), load.leftOut)
        assertEquals(card.shortage.size, 0)
      }

      // 3. Experts fit permanently without drafter, but adding drafter would push them over: declined.
      val margin = Using.resource(CheckingCpu()) { cpu =>
        val probe = Transformer(cpu, target, maxBatch = batch)
        val need  = DSparkDrafter.bytes(cpu, draft, config, DSparkConfig.from(draft, target, config), pair.context, probe.maxPass)
        val slots = decoder.reserveSlots(probe, pair.context, None, sharing = false)
        val full  = 4L * probe.cacheBytes(pair.context) + cpu.recurrentBytes(config.statePlanes(pair.context), 4)
        (full - slots.reserved) + need / 2
      }
      Using.resource(CardProbe(freeBytes = big, roomAfterExperts = Some(big), holdsLimit = margin)) { card =>
        val model = Transformer(card, target, maxBatch = batch)
        val slots = decoder.reserveSlots(model, pair.context, None, sharing = false)
        val load  = slots.loadPrediction(pair.context, alone = false)
        assertEquals(load.proposer, None)
        assert(load.leftOut.exists(_.contains("context, experts and drafter")), load.leftOut)
      }

      // 4. Experts already use lending mode (holdsExperts(slotExtra) is false), but room after all experts is ample: loads.
      Using.resource(CardProbe(freeBytes = big, roomAfterExperts = Some(big), holdsLimit = -1L)) { card =>
        val model = Transformer(card, target, maxBatch = batch)
        val slots = decoder.reserveSlots(model, pair.context, None, sharing = false)
        val load  = slots.loadPrediction(pair.context, alone = false)
        assert(load.proposer.isDefined, load)
        assertEquals(load.mode, EngineLoader.DraftMode.DSpark)
        load.proposer.foreach(_.giveBack())
      }
    }
  }

  test("DraftMode.DSpark reports dspark and allows logProbs, and --draft off disables it") {
    assertEquals(EngineLoader.DraftMode.DSpark.label, "dspark")
    assert(EngineLoader.DraftMode.DSpark.allowsLogProbs(1))
    assert(EngineLoader.DraftMode.DSpark.allowsLogProbs(4))
    assertEquals(DraftChoice.of(Args.parse(List("--draft", "off"))), DraftChoice.Off)
    assertEquals(DraftChoice.of(Args.parse(List("--draft", "on"))), DraftChoice.Packaged)
    assertEquals(DraftChoice.of(Args.parse(Nil)), DraftChoice.AsFits)
  }
