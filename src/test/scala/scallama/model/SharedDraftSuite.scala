package scallama.model

import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import scallama.*
import scallama.Fixtures.ok
import scallama.backend.{CpuBackend, KvLost}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import scala.collection.mutable

class SharedDraftSuite extends munit.FunSuite:
  import SlidingWindowFixture.*

  test("a cache lost when sizing one burst leaves the next lane free to draft") {
    val errors = mutable.ArrayBuffer.empty[(Int, KvLost)]
    val loss = KvLost("lost slot 1", IllegalStateException("grow failed"))
    val lanes = (0 until 3).map { i =>
      Drafting.fitting(3, e => { errors += i -> e; () }) { k =>
        if i == 1 then throw loss else k <= i + 1
      }
    }
    assertEquals(lanes, Seq(Some(1), None, Some(3)))
    assertEquals(errors.toList, List(1 -> loss))
  }

  test("stream failure and stop strings keep only the consumed verification prefix") {
    modelFile(33, assistant = true) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = context)
      val tokenizer = Tokenizer.fromGguf(file)
      val pending = Input.tokens(Array(0, 1))
      val proposals = Vector(2, 3, 4)
      val scores = Vector.fill(4)(Top(Array(2), Array(1f)))
      for failure <- Seq("during pass", "during finish", "stop string") do
        val session = model.newSession(context)
        val _ = session.eval(pending ++ Input.tokens(proposals.toArray))
        val metrics = Metrics()
        val notes = mutable.ArrayBuffer.empty[(Int, Boolean)]
        val steps = Steps(Set.empty, mutable.Map.empty, (i, kept) => { notes += i -> kept; () })
        val req = CompletionRequest(Prompt.Raw("a"), SamplingParams.Greedy, if failure == "during finish" then 2 else 8,
          stop = if failure == "stop string" then Seq("c") else Nil)
        val job = Job(req, Encoded(pending.take(1), Nil), _ => if failure != "stop string" then throw IllegalStateException("stream failed"), metrics, tokenizer)
        job.drafts.drafted = proposals.size
        job.accept(1): Unit
        if failure == "during pass" then job.handOn()
        val verdict = if failure == "during pass" then Drafting.Verdict(Vector.empty, Some(5)) else Drafting.Verdict(proposals, None)
        def consume() = steps.checked(job, session, scores, verdict)
        if failure == "during finish" then intercept[IllegalStateException](consume())
        else assert(consume())
        assertEquals(session.position, pending.length)
        assertEquals(session.commonPrefix(pending), pending.length)
        if failure == "during pass" then assert(notes.isEmpty && job.result.isCompletedExceptionally)
        else assertEquals(notes.toList, List(0 -> true))
        if failure == "stop string" then
          val result = job.result.join().ok
          assertEquals((result.text, result.finish, result.acceptedDraftTokens), ("b", FinishReason.Stop, 1))
          assertEquals(metrics.acceptedDrafts.sum(), 1L)
    }
  }

  test("the scheduler counts shared checks once, backs off empty bursts and discards interrupted rounds") {
    modelFile(55, assistant = true) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = context)
      val tokenizer = Tokenizer.fromGguf(file)
      val assistant = GemmaAssistantConfig(dim, dim, dim, 2, IArray(model.config.attention(0).copy(borrowed = Some(0))), vocab, model.config.normEps)
      val prompt = Encoded(Input.tokens(tokens(4, 2)), Nil)
      for mode <- Seq("uninterrupted", "stable batching", "confidence gate", "probe", "tuning") do
        val inbox = new LinkedBlockingQueue[Command]
        val metrics = Metrics()
        val req = CompletionRequest(Prompt.Raw("abcd"), SamplingParams.Greedy, maxTokens = 20, pastEnd = true)
        def between(): Unit = mode match
          case "probe"  => inbox.put(Command.Probe(prompt, 1, new CompletableFuture))
          case "tuning" => inbox.put(Command.Aside(() => (), new CompletableFuture, changesTuning = true))
          case _        => ()
        val draftTimes = mutable.ArrayBuffer.empty[Long]
        lazy val lead: Job = Job(req, prompt, _ => { draftTimes += lead.drafts.draftNanos; between() }, metrics, tokenizer)
        val jobs = Seq(lead, Job(req, prompt, _ => (), metrics, tokenizer))
        jobs.foreach(job => inbox.put(Command.Generate(job)))
        CompletableFuture.allOf(jobs.map(_.result)*).whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        val options = EngineOptions(contextSize = context, parallel = 3, draftLength = 1, stableBatching = mode == "stable batching",
          assistantMinConfidence = if mode == "confidence gate" then 1 else 0)
        Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox, Some(Assisting[model.type](model, file, assistant, options.parallel))).run()
        val results = jobs.map(_.result.join().ok)
        assertEquals(results.head.text, results.last.text)
        val passes = metrics.verifyPasses.sum()
        // The CPU uses the same arithmetic at either width, so greedy drafts still run.
        if mode == "uninterrupted" || options.stableBatching then
          assert(passes > 0)
          assertEquals(results.map(_.draftedTokens.toLong), Seq(passes, passes))
        else
          assertEquals(passes, 0L)
          // The initial two confidence trials run the assistant. Its timer then stays still.
          if mode == "confidence gate" then assertEquals(draftTimes.filter(_ > 0).distinct.length, DraftLength.Trials)
    }
  }

  test("an unusable assistant row fails only its lane in a shared burst") {
    modelFile(55, assistant = true) { file =>
      val cpu = new CpuBackend():
        override def top(x: Buf, n: Int, width: Int, k: Int): IndexedSeq[Top] =
          if k == 2 then super.top(x, n, width, k)
          else
            assertEquals(n, 2)
            Vector(Top(Array.emptyIntArray, Array.emptyFloatArray), Top(Array(7), Array(5f)))
      val model = Transformer(cpu, file, maxBatch = context)
      val assistant = GemmaAssistantConfig(dim, dim, dim, 2, IArray(model.config.attention(0).copy(borrowed = Some(0))), vocab, model.config.normEps)
      val options = EngineOptions(parallel = 2, draftLength = 1, assistantMinConfidence = 0)
      val ahead = Drafting[model.type](Assisting[model.type](model, file, assistant, 2), options, Set.empty)
      val tokenizer = Tokenizer.fromGguf(file)
      val prompt = Encoded(Input.tokens(Array(1)), Nil)
      val req = CompletionRequest(Prompt.Raw("b"), SamplingParams.Greedy, maxTokens = 8)
      val jobs = Vector.fill(2)(Job(req, prompt, _ => (), Metrics(), tokenizer))
      val sessions = jobs.map(_ => model.newSession(context))
      jobs.foreach(_.pending = prompt.inputs)

      // Ask for two target logits so only the greedy assistant receives the injected rows.
      for _ <- 0 to DraftLength.Trials do
        val rows = model.evalTogetherTop(sessions.zip(jobs.map(_.pending)), Sources.none, 2)
        for i <- jobs.indices do
          jobs(i).pending = Input.tokens(Array(jobs(i).sampler.sample(rows(i))))
          ahead.seed(jobs(i), sessions(i), i)
        ahead.propose(jobs, rows.length, steps = true, dense = false)

      assert(jobs.head.result.isCompletedExceptionally)
      assert(ahead.proposed(jobs.head).isEmpty)
      assert(!jobs.last.ended)
      assertEquals(ahead.proposed(jobs.last).toList, List(Input.token(7)))
    }
  }
