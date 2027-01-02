package scallama.model

import scallama.*
import scallama.Fixtures.ok
import scallama.backend.{CpuBackend, Span}
import scallama.gguf.GgufFile
import scallama.sampling.{DrawnAs, Sampler, SamplingParams}
import scallama.tokenizer.Tokenizer
import scala.collection.mutable
import scala.util.Using

class DraftRoundSuite extends munit.FunSuite:
  import SlidingWindowFixture.*

  private val options = EngineOptions(device = Device.Cpu, contextSize = context, draftLength = 2, draftMinConfidence = 0, assistantMinConfidence = 0)
  private val greedy = SamplingParams.Greedy.copy(seed = Some(7L))
  private val prompt = Array(1, 2, 3)
  private def bits(row: Array[Float]) = row.toVector.map(java.lang.Float.floatToRawIntBits)
  private def ids(in: Array[Input]) = in.toVector.map(_.fold(identity)((_, _) => fail("expected a token")))

  private class Answer(file: GgufFile, request: CompletionRequest, inputs: Array[Int] = prompt):
    val pieces = mutable.ArrayBuffer.empty[String]
    val job = Job(request, Encoded(Input.tokens(inputs), Nil), part => pieces += part.text, Metrics(), Tokenizer.fromGguf(file))
    def draws(n: Int): Unit =
      val reference = Sampler.random(request.sampling.seed)
      for _ <- 0 until n do reference.nextDouble(): Unit
      assertEquals(job.sampler.uniform(), reference.nextDouble())
    def check(text: String, reason: FinishReason, tokens: Int, drafted: Int, accepted: Int): Unit =
      assert(job.ended)
      val result = job.result.join().ok
      assertEquals((result.text, result.finish, result.completionTokens), (text, reason, tokens))
      assertEquals((result.draftedTokens, result.acceptedDraftTokens), (drafted, accepted))
      assertEquals(pieces.mkString, text)

  private def retained(model: Transformer, session: Transformer#Session, tokens: Array[Int]): Unit =
    assertEquals(session.position, tokens.length)
    assertEquals(session.commonPrefix(Input.tokens(tokens)), tokens.length)
    Using.resource(model.newSession(context)) { fresh =>
      fresh.eval(Input.tokens(tokens))
      val probe = Array(Input.token(5))
      assertEquals(bits(session.eval(probe)), bits(fresh.eval(probe)))
    }

  // Two trials of each shorter length cost the same, so the next trial has two proposals.
  private def timings(lanes: Int): DraftLength =
    val length = DraftLength()
    for k <- 0 to 1; _ <- 1 to DraftLength.Trials do
      length.passed(DraftLength.Round(DraftLength.Work(lanes, 0, dense = false), k), 100L)
    length

  private def assistant(model: Transformer & Singleton, lanes: Int) =
    val config = GemmaAssistantConfig(dim, dim, dim, 2, IArray(model.config.attention(0).copy(borrowed = Some(0))), vocab, model.config.normEps,
      rotaryDivisors = Some(Vector.fill(headDim / 2)(1f)))
    Assisting[model.type](model, model.gguf, config, lanes)

  private class Recording extends CpuBackend:
    val rows = mutable.ArrayBuffer.empty[Vector[Int]]
    val passes = mutable.ArrayBuffer.empty[(Int, Int)]
    override def read(src: Buf, offset: Int, dst: Array[Float]): Unit =
      super.read(src, offset, dst)
      if dst.length == vocab then rows += bits(dst)
    override def kvStore(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf): Unit =
      if layer == 0 then passes += span.pos0 -> span.n
      super.kvStore(cache, layer, span, k, v)

  test("an interrupted reader keeps only the proposals taken and never retains a stop token") {
    val stop = Set(9)
    val round = DraftRound.CheckResult(Vector(3, 4, 9), None, pending = false).consume(stop)
    val early = round.stopped(1)
    assertEquals((early.accepted, early.consumed, early.retainedRows, early.ended), (3, 1, 1, true))
    assertEquals((round.accepted, round.consumed, round.retainedRows, round.ended), (3, 3, 2, true))
    val corrected = DraftRound.CheckResult(Vector(3), Some(9)).consume(stop).stopped(2)
    assertEquals((corrected.accepted, corrected.consumed, corrected.retainedRows), (1, 1, 2))
  }

  test("a separate model proposes the first token and carries the scores after a full burst") {
    modelFile(94, everywhere = true, assistant = true) { file =>
      Using.resources(new Recording, new Recording) { (cpu, other) =>
        val model = Transformer(cpu, file, maxBatch = context)
        val small = Transformer(other, file, maxBatch = context)
        Using.resources(model.newSession(context), small.newSession(context), model.newSession(context)) { (target, draft, plain) =>
          val params = SamplingParams(topK = 5, seed = DrawnAs(17))
          val answer = Answer(file, CompletionRequest(Prompt.Raw("bcd"), params, 4, pastEnd = true))
          draft.eval(answer.job.prompt.inputs)
          draft.history.cacheSalt = "earlier"
          other.rows.clear()
          other.passes.clear()
          SpeculativeCompletion.run(answer.job, target, Left(draft), options, Set.empty, () => false)
          val checked = cpu.rows.toVector
          assertEquals(answer.pieces.toList, List("e", "e", "a", "a"))
          assertEquals(draft.history.cacheSalt, target.history.cacheSalt)
          val observed = cpu.passes.toList
          val sampler = Sampler(params)
          var current = plain.eval(Input.tokens(prompt))
          val scores = mutable.ArrayBuffer(bits(current))
          val output = (0 until 2).flatMap { _ =>
            val pair = Vector.fill(2) {
              val token = sampler.sample(current)
              current = plain.eval(Array(Input.token(token)))
              scores += bits(current)
              token
            }
            sampler.uniform()
            sampler.uniform()
            pair
          }
          assertEquals(output, Seq(4, 4, 0, 0))
          assertEquals(checked, scores.toVector)
          assertEquals(other.rows.toVector, checked.init)
          assertEquals(observed, List(0 -> 3, 3 -> 2, 5 -> 2))
          assertEquals(other.passes.toList, List(0 -> 3, 3 -> 1, 4 -> 1, 5 -> 1))
          answer.check("eeaa", FinishReason.Length, 4, 4, 4)
          answer.draws(8)
          retained(model, target, prompt ++ output)
          retained(small, draft, prompt ++ output.init)
        }
      }
    }
  }

  test("one Gemma assistant draws after the target, then checks both proposals together") {
    modelFile(55, everywhere = true, assistant = true) { file =>
      Using.resource(new Recording) { cpu =>
        val model = Transformer(cpu, file, maxBatch = context)
        val gemma = assistant(model, 1)
        Using.resources(model.newSession(context), model.newSession(context)) { (target, plain) =>
          val answer = Answer(file, CompletionRequest(Prompt.Raw("bcd"), greedy, 3, pastEnd = true))
          SpeculativeCompletion.run(answer.job, target, Right(gemma.bind(target)), options, Set.empty, () => false)
          answer.check("pgg", FinishReason.Length, 3, 3, 0)
          assertEquals(answer.pieces.toList, List("p", "g", "g"))
          assertEquals(cpu.passes.toList, List(0 -> 3, 3 -> 3, 4 -> 2))
          answer.draws(8)
          val seen = cpu.rows.toVector
          cpu.rows.clear()
          val first = Sampler(greedy).sample(plain.eval(Input.tokens(prompt)))
          val reference = gemma.bind(plain)
          reference.seed(0)
          val one = reference.top(first, 1).indices.head
          val two = reference.top(one, 1).indices.head
          val rows = plain.evalEach(Array(first, one, two))
          val correction = Sampler(greedy).sample(rows.head)
          assertEquals(Vector(first, one, two, correction), Vector(15, 14, 1, 6))
          assertEquals(plain.truncate(4), 4)
          reference.seed(0)
          val third = reference.top(correction, 1).indices.head
          plain.evalEach(Array(correction, third))
          assertEquals(seen, cpu.rows.toVector)
          retained(model, target, prompt ++ Array(15, 6))
        }
      }
    }
  }

  test("the dense prediction layer proposes twice and the seeded target draws once per token") {
    PredictionFixture.file(4) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = context, positions = context)
        val layer = PredictionLayer[model.type](model, context)
        val ahead = Drafting[model.type](layer, options, Set.empty, timings(1))
        val steps = Steps(Set.empty, mutable.Map.empty, ahead.checked)
        Using.resources(model.newSession(context), model.newSession(context)) { (session, plain) =>
          val answer = Answer(file, CompletionRequest(Prompt.Raw("bcd"), greedy, 4, pastEnd = true))
          val job = answer.job
          val start = session.eval(job.prompt.inputs)
          assert(!steps.advance(job, session, start))
          ahead.follow(job, session, prompt.length, first = 0, alone = true)
          ahead.seed(job, session, 0)
          ahead.propose(Seq(job), 1, steps = false, dense = false)
          assertEquals(ahead.attempted, Seq(job))
          val inputs = ids(job.pending ++ ahead.proposed(job))
          assertEquals(inputs, Vector(53, 0, 11))
          // CpuBackend has no recurrent checkpoint kernel. Read the same inputs one at a time as a reference.
          val rows = session.evalEach(inputs.toArray)
          assertEquals(bits(start), bits(plain.eval(job.prompt.inputs)))
          assertEquals(rows.map(bits), inputs.map(id => bits(plain.eval(Array(Input.token(id))))))
          val result = ahead.checkDraft(job, rows, 100L).get
          assertEquals(result.kept, Vector(0, 11))
          val decision = steps.checked(job, session, rows, result)
          assert(decision.ended)
          assertEquals((decision.accepted, decision.consumed, decision.retained), (2, 2, 2))
          answer.check("1alR", FinishReason.Length, 4, 2, 2)
          answer.draws(4)
          retained(model, session, prompt ++ inputs)
          // A later draft that fails is not charged to an answer that had no part in it.
          ahead.propose(Nil, 1, steps = false, dense = false)
          assertEquals(ahead.attempted, Nil)
        }
      }
    }
  }

  for end <- Seq("stop", "limit", "cancel", "eos") do
    test(s"present behaviour when lookup accepts through the end of the answer ($end)") {
      modelFile(94, everywhere = true, assistant = true, constantOutput = true) { file =>
        Using.resource(CpuBackend()) { cpu =>
          val model = Transformer(cpu, file, maxBatch = context)
          Using.resource(model.newSession(context)) { session =>
            val lookup = LookupDrafting[model.type](model, options)
            val text = prompt ++ Array(0, 0, 0, 0, 0, 5) ++ prompt
            val request = CompletionRequest(Prompt.Raw("bcdaaaaafbcd"), greedy, if end == "limit" then 4 else 10,
              stop = if end == "stop" then Seq("aaa") else Nil)
            val answer = Answer(file, request, text)
            val job = answer.job
            val steps = Steps(Set.empty, mutable.Map.empty, (_, _) => ())
            assert(!steps.advance(job, session, session.eval(job.prompt.inputs)))
            job.deliver()
            val batch = Seq(BatchEntry(job, session, job.takePending(1)))
            for _ <- 1 to DraftLength.Trials; width <- 1 to 5 do
              lookup.timed(batch, width, job.few, if width <= 4 then 100L else 500L)
            val inputs = ids(lookup.prepare(batch).head.inputs)
            assertEquals(inputs, Vector.fill(4)(0))
            val rows = session.evalEach(inputs.toArray)
            assertEquals(rows.map(bits), Vector.fill(4)(Vector.fill(vocab)(0)))
            val result = lookup.checkDraft(job, rows, 100L).get
            assertEquals(result.kept, Vector(0, 0, 0))
            // Cancel synchronously at the first acceptance notification.
            val consume = Steps(if end == "eos" then Set(0) else Set.empty, mutable.Map.empty, (_, _) =>
              if end == "cancel" then job.result.cancel(false): Unit)
            val decision = consume.checked(job, session, rows, result)
            assert(decision.ended)
            assertEquals(decision.accepted, 3)
            assertEquals(decision.consumed, job.drafts.accepted)
            answer.draws(4)
            val held = end match
              case "stop" =>
                answer.check("", FinishReason.Stop, 3, 3, 2)
                assertEquals(job.result.join().ok.stopSequence, Some("aaa"))
                2
              case "limit" =>
                answer.check("aaaa", FinishReason.Length, 4, 3, 3)
                3
              case "eos" =>
                answer.check("a", FinishReason.Stop, 1, 3, 1)
                assertEquals(job.result.join().ok.stoppedBy, Some(0))
                1
              case _ =>
                assert(job.result.isCancelled)
                assertEquals(answer.pieces.toList, List("a"))
                assertEquals((job.completionTokens, job.drafts.accepted), (2, 1))
                2
            assertEquals(decision.retained, held - 1)
            assertEquals(ids(decision.replay), Vector.empty[Int])
            retained(model, session, text ++ Array.fill(held)(0))
          }
        }
      }
    }

  test("a burst that is too long for what three arrivals leave keeps the tokens that fit, whatever was drawn behind them") {
    modelFile(94, everywhere = true, assistant = true, constantOutput = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val target = Transformer(cpu, file, maxBatch = context)
        for lastBurst <- Seq(Vector(0), Vector(1, 0)) do
          val fixed = new Proposer[target.type]:
            val model: target.type = target
            def draftBatch(starts: Seq[Start], length: Int, k: Option[Int])(propose: (Int, Array[Float] | Top) => Option[Int]): Unit =
              assertEquals(length, 2)
              for i <- starts.indices do
                val burst = if i == starts.size - 1 then lastBurst else Vector(1, 1)
                burst.foreach(token => propose(i, Top(Array(token, 1 - token), Array(0f, -1000f))))
          val ahead = Drafting[target.type](fixed, options, Set(0), timings(10))
          def job() = Answer(file, CompletionRequest(Prompt.Raw("bcd"), SamplingParams(1f, 2, 1f), 8)).job
          val jobs = Vector.fill(10)(job())
          val sessions = jobs.map(_ => target.newSession(context))
          try
            target.evalTogether(sessions.zip(jobs.map(_.prompt.inputs))): Unit
            for i <- jobs.indices do
              jobs(i).pending = Array(Input.token(1))
              ahead.seed(jobs(i), sessions(i), i)
            ahead.propose(jobs, 10, steps = false, dense = false)
            assertEquals(ids(ahead.proposed(jobs.last)), lastBurst)
            val active = jobs ++ Vector.fill(3)(job())
            // To drop the longer burst would draw its first token anew. Then the end of a text would come too often.
            assertEquals(ahead.fit(active, Transformer.MaxLogitRows - active.size), 19)
            assertEquals(ids(ahead.proposed(jobs.last)), lastBurst.take(1))
          finally sessions.foreach(_.release())
      }
    }
  }

  test("answers with less left to write than the longest draft have their rounds timed, and shorter drafts tried") {
    modelFile(94, everywhere = true, assistant = true, constantOutput = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val target = Transformer(cpu, file, maxBatch = context)
        val asked  = mutable.ArrayBuffer.empty[Int]
        val block  = new Proposer[target.type]:
          val model: target.type = target
          override def whole: Boolean = true
          def draftBatch(starts: Seq[Start], length: Int, k: Option[Int])(propose: (Int, Array[Float] | Top) => Option[Int]): Unit =
            asked += length
            while propose(0, Top(Array(1, 0), Array(0f, -1000f))).isDefined do ()
        val ahead = Drafting[target.type](block, options.copy(draftLength = 15), Set.empty, DraftLength())
        val job   = Answer(file, CompletionRequest(Prompt.Raw("bcd"), greedy, 5)).job
        Using.resource(target.newSession(context)) { session =>
          session.eval(job.prompt.inputs): Unit
          job.pending = Array(Input.token(1))
          for _ <- 1 to 2 * DraftLength.Trials do
            val rows = 1 + ahead.proposed(job).length
            ahead.seed(job, session, 0)
            ahead.propose(Seq(job), rows, steps = true, dense = false)
        }
        assertEquals(asked.toList, List(5, 5, 4, 4))
      }
    }
  }

  test("an answer that ends takes its luck with drafts along, and leaves the times to the next one") {
    modelFile(94, everywhere = true, assistant = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val target = Transformer(cpu, file, maxBatch = context)
        val block  = new Proposer[target.type]:
          val model: target.type = target
          override def alone: Boolean = true
          override def whole: Boolean = true
          def draftBatch(starts: Seq[Start], length: Int, k: Option[Int])(propose: (Int, Array[Float] | Top) => Option[Int]): Unit = ()
        val (length, work) = (DraftLength(), DraftLength.Work(1, 0, dense = false))
        val ahead = Drafting[target.type](block, options, Set.empty, length)
        for _ <- 1 to 80 do
          val k = length.choose(work, 7, whole = true)
          length.passed(DraftLength.Round(work, k), if k == 0 then 100L else 200L)
          for place <- 0 until k do length.checked(place, wasKept = true)
        assert(length.best(work).exists(_ > 0.03))
        ahead.forget(Answer(file, CompletionRequest(Prompt.Raw("bcd"), greedy, 5)).job)
        assertEquals(length.best(work), Some(0.01))
      }
    }
  }

  test("a proposer that gives its memory back in the middle of a draft leaves the tokens it has made to the check") {
    modelFile(94, everywhere = true, assistant = true, constantOutput = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val target = Transformer(cpu, file, maxBatch = context)
        val failing = new Proposer[target.type]:
          val model: target.type = target
          private var here = true
          override def most: Int = if here then Int.MaxValue else 0
          override def giveBack(): Boolean = { val gave = here; here = false; gave }
          def draftBatch(starts: Seq[Start], length: Int, k: Option[Int])(propose: (Int, Array[Float] | Top) => Option[Int]): Unit =
            propose(0, Top(Array(0, 1), Array(0f, 0f))): Unit
            throw scallama.cuda.CudaError("no memory", outOfMemory = true)
        val ahead  = Drafting[target.type](failing, options, Set(0), timings(1))
        val answer = Answer(file, CompletionRequest(Prompt.Raw("bcd"), SamplingParams(1f, 2, 1f, Some(2L)), 8))
        Using.resource(target.newSession(context)) { session =>
          assert(!Steps(Set(0), mutable.Map.empty, ahead.checked).advance(answer.job, session, session.eval(answer.job.prompt.inputs)))
          ahead.seed(answer.job, session, 0)
          ahead.propose(Seq(answer.job), 1, steps = false, dense = false)
          assertEquals(failing.most, 0)
          assertEquals(ahead.fit(Seq(answer.job), 31), 1)
          assertEquals(ids(ahead.proposed(answer.job)).length, 1)
        }
      }
    }
  }

  test("two Gemma lanes verify in one pass and draw corrections from the target excess") {
    modelFile(55, everywhere = true, assistant = true) { file =>
      Using.resource(new Recording) { cpu =>
        val model = Transformer(cpu, file, maxBatch = context)
        val ahead = Drafting[model.type](assistant(model, 2), options, Set.empty, timings(2))
        val steps = Steps(Set.empty, mutable.Map.empty, ahead.checked)
        Using.resources(model.newSession(context), model.newSession(context)) { (a, b) =>
          val sessions = Vector(a, b)
          val answers = Vector(prompt, prompt.reverse).map { p =>
            // With a seed no correction would be drawn from an excess.
            Answer(file, CompletionRequest(Prompt.Raw(Tokenizer.fromGguf(file).decode(p)), SamplingParams.Greedy, 3, pastEnd = true), p)
          }
          val jobs = answers.map(_.job)
          val start = model.evalTogether(sessions.zip(jobs.map(_.prompt.inputs)))
          for i <- jobs.indices do
            assert(!steps.advance(jobs(i), sessions(i), start(i)))
            ahead.seed(jobs(i), sessions(i), i)
          ahead.propose(jobs, 2, steps = false, dense = false)
          assertEquals(ahead.fit(jobs, 30), 4)
          val inputs = jobs.map(job => job.takePending(1) ++ ahead.proposed(job))
          val rows = model.evalTogetherEach(sessions.zip(inputs), Sources.none, Seq(3, 3), None, () => ())
          val seen = cpu.rows.toVector
          assertEquals(seen.length, 12)
          assertEquals(inputs.map(ids), Vector(Vector(15, 14, 1), Vector(4, 12, 12)))
          for i <- jobs.indices do
            val job = jobs(i)
            val session = sessions(i)
            val result = ahead.checkDraft(job, rows(i), 100L).get
            val decision = steps.checked(job, session, rows(i), result)
            assert(!decision.ended)
            assertEquals((decision.accepted, decision.consumed, decision.retained), (0, 0, 0))
            assertEquals(decision.retainedRows, 1)
            assert(steps.advance(job, session, session.eval(job.pending)))
            val correction = 6 + i
            assertEquals(result, Drafting.CheckResult(Vector.empty, Some(correction)))
            answers(i).check(if i == 0 then "pgg" else "ehh", FinishReason.Length, 3, 2, 0)
            // Compare each lane, including its two assistant rows, with a pass on its own.
            Using.resource(model.newSession(context)) { plain =>
              val single = assistant(model, 1).bind(plain)
              cpu.rows.clear()
              plain.eval(job.prompt.inputs)
              single.seed(0)
              val tokens = ids(inputs(i))
              single.top(tokens.head, 1)
              single.top(tokens(1), 1)
              plain.evalEach(tokens.toArray)
              val expected = Vector(i, 2 + i, 4 + i).map(seen) ++ seen.slice(6 + 3 * i, 9 + 3 * i)
              assertEquals(cpu.rows.toVector, expected)
              retained(model, session, ids(job.prompt.inputs).toArray ++ Array(tokens.head, correction))
            }
        }
      }
    }
  }

  test("a decision replays the consumed proposals after the rows it retains") {
    val decision = DraftRound.CheckResult(Vector(7, 8, 9), None).consume(Set.empty).copy(retained = 1)
    assertEquals(ids(decision.replay), Vector(8, 9))
  }

  test("lookup replays only newly consumed tokens after a recurrent rewind") {
    PredictionFixture.file(4) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = context, positions = context)
        Using.resource(model.newSession(context)) { session =>
          val answer = Answer(file, CompletionRequest(Prompt.Raw("bcd"), greedy, 12))
          val job = answer.job
          // An ordinary mark stands in for the checkpoint after two replayed tokens and the pending one.
          val committed = prompt ++ Array(4, 5, 6)
          session.eval(Input.tokens(committed))
          session.mark()
          session.eval(Input.tokens(Array(7, 8, 9, 10)))
          val rows = Vector(5, 6, 7, 8, 11, 12, 13).map(id => Top(Array(id), Array(1f)))
          val proposals = Vector(7, 8, 9, 10)
          val result = Drafting.check(job.sampler, rows, proposals.size, known = 2)(proposals.apply, _ => None)
          val steps = Steps(Set.empty, mutable.Map.empty, (_, _) => ())
          val decision = steps.checked(job, session, rows, result)
          assert(!decision.ended)
          assertEquals((decision.accepted, decision.consumed, decision.retained), (2, 2, 0))
          assertEquals(decision.retainedRows, 3)
          assertEquals(session.position, committed.length)
          assertEquals(ids(job.pending), Vector(7, 8, 11))
          job.deliver()
          assertEquals(answer.pieces.toList, List("hil"))
          answer.draws(3)
          session.eval(job.pending)
          retained(model, session, committed ++ Array(7, 8, 11))
        }
      }
    }
  }

  test("the prediction layer follows the retained target rows and their actual successor") {
    PredictionFixture.file(4) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = context, positions = context)
        def next(layer: PredictionLayer[model.type], session: model.Session, token: Int) =
          val scores = Vector.newBuilder[Int]
          layer.draftBatch(Seq(layer.Start(session, 0, token)), 1, None) { (_, row) =>
            row match
              case all: Array[Float] => scores ++= bits(all)
              case _: Top => fail("expected all logits")
            None
          }
          scores.result()

        Using.resources(model.newSession(context), model.newSession(context)) { (session, plain) =>
          val layer = PredictionLayer[model.type](model, context)
          val ahead = Drafting[model.type](layer, options, Set.empty, timings(1))
          val steps = Steps(Set.empty, mutable.Map.empty, ahead.checked)
          val job = Answer(file, CompletionRequest(Prompt.Raw("bcd"), greedy, 8, pastEnd = true)).job
          assert(!steps.advance(job, session, session.eval(job.prompt.inputs)))
          ahead.follow(job, session, prompt.length, first = 0, alone = true)
          ahead.seed(job, session, 0)
          ahead.propose(Seq(job), 1, steps = false, dense = false)
          val inputs = ids(job.takePending(1) ++ ahead.proposed(job))
          val rows = session.evalEach(inputs.toArray)
          val decision = steps.checked(job, session, rows, ahead.checkDraft(job, rows, 100L).get)
          assert(!decision.ended)
          assertEquals(ids(job.pending), Vector(43))
          ahead.follow(job, session, decision.retainedRows, first = 0, alone = true)
          val predicted = next(layer, session, 43)
          assertEquals(predicted.length, model.config.vocabSize)
          val reference = PredictionLayer[model.type](model, context)
          plain.eval(Input.tokens(prompt ++ inputs))
          reference.follow(plain, plain.position, Some(43))
          assertEquals(predicted, next(reference, plain, 43))
        }
      }
    }
  }

  test("timing a block includes the pass that replays accepted rows") {
    modelFile(94, everywhere = true, assistant = true, constantOutput = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val target = Transformer(cpu, file, maxBatch = context)
        val block  = new Proposer[target.type]:
          val model: target.type = target
          override def whole: Boolean = true
          override def alone: Boolean = true
          def draftBatch(starts: Seq[Start], length: Int, k: Option[Int])(propose: (Int, Array[Float] | Top) => Option[Int]): Unit =
            fail("there are no seeds during replay")
        val timing = DraftLength()
        val ahead  = Drafting[target.type](block, options, Set.empty, timing)
        val job    = Answer(file, CompletionRequest(Prompt.Raw("bcd"), greedy, 16)).job
        val work   = DraftLength.Work(1, 0, dense = false)
        for _ <- 1 to DraftLength.Trials do
          timing.await(DraftLength.Round(work, 4), 5, System.nanoTime())
          job.pending = Array(Input.token(1), Input.token(2))
          ahead.propose(Seq(job), 5, steps = true, dense = false)
          assertEquals(timing.best(work), None)
          job.pending = Array(Input.token(3))
          ahead.propose(Seq(job), 2, steps = false, dense = false)
        assert(timing.best(work).nonEmpty)
      }
    }
  }

  test("a draft following a replay starts a timed round of its own") {
    modelFile(94, everywhere = true, assistant = true, constantOutput = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val target = Transformer(cpu, file, maxBatch = context)
        val asked  = mutable.ArrayBuffer.empty[Int]
        val block  = new Proposer[target.type]:
          val model: target.type = target
          override def whole: Boolean = true
          override def alone: Boolean = true
          def draftBatch(starts: Seq[Start], length: Int, k: Option[Int])(propose: (Int, Array[Float] | Top) => Option[Int]): Unit =
            asked += length
            while propose(0, Top(Array(1, 0), Array(0f, -1000f))).isDefined do ()
        val ahead = Drafting[target.type](block, options.copy(draftLength = 7), Set.empty)
        val job   = Answer(file, CompletionRequest(Prompt.Raw("bcd"), greedy, 40)).job
        Using.resource(target.newSession(context)) { session =>
          session.eval(job.prompt.inputs): Unit
          for i <- 0 to DraftLength.Trials do
            job.pending = Array(Input.token(1))
            ahead.seed(job, session, 0)
            ahead.propose(Seq(job), if i == 0 then 1 else 2, steps = i == 0, dense = false)
            job.pending = Array(Input.token(1), Input.token(2))
            ahead.propose(Seq(job), 1 + ahead.proposed(job).length, steps = true, dense = false)
        }
        assertEquals(asked.toList, List(7, 7, 4))
      }
    }
  }
