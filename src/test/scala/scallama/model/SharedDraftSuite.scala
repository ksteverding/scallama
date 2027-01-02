package scallama.model

import java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED
import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import scallama.*
import scallama.Fixtures.ok
import scallama.backend.{CpuBackend, KvLost}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import scallama.vision.{Image, PreparedImage}
import scala.collection.mutable
import scala.util.Using

class SharedDraftSuite extends munit.FunSuite:
  import SlidingWindowFixture.*

  test("a cache lost when sizing one burst leaves the next lane free to draft") {
    val errors = mutable.ArrayBuffer.empty[(Int, KvLost)]
    val loss = KvLost("lost slot 1", IllegalStateException("grow failed"))
    val lanes = (0 until 3).map { i =>
      SessionRoom.longest(3, e => { errors += i -> e; () }) { k =>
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
        val result = if failure == "during pass" then Drafting.CheckResult(Vector.empty, Some(5)) else Drafting.CheckResult(proposals, None)
        def consume() = steps.checked(job, session, scores, result).ended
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
      for mode <- Seq("uninterrupted", "stable batching", "confidence gate", "probe", "query") do
        val inbox = new LinkedBlockingQueue[Command]
        val metrics = Metrics()
        val req = CompletionRequest(Prompt.Raw("abcd"), SamplingParams.Greedy, maxTokens = 20, pastEnd = true)
        def between(): Unit = mode match
          case "probe"  => inbox.put(Command.Probe(prompt, 1, new CompletableFuture))
          case "query"  => inbox.put(Command.BetweenPasses(() => (), new CompletableFuture))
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
          // The assistant ran, and was never sure enough of its first token.
          if mode == "confidence gate" then assert(draftTimes.exists(_ > 0) && results.forall(_.draftedTokens == 0))
    }
  }

  /** Drafts fixed tokens, so most checks keep fewer rows than they computed, and compares each start with the
    * state it names: a greedy answer's next token is the likeliest one behind that state.
    */
  private final class FixedDrafts[M <: Transformer & Singleton](val model: M) extends Proposer[M]:
    val starts = mutable.ArrayBuffer.empty[(Int, Int)]
    private val output = model.gguf.tensor("output.weight").data
    private def likeliest(row: Int): Int =
      val state = new Array[Float](dim)
      model.backend.read(model.finalStates, row * dim, state)
      (0 until vocab).maxBy(token => state.indices.map(i => state(i) * output.getAtIndex(JAVA_FLOAT_UNALIGNED, token * dim.toLong + i)).sum)
    def draftBatch(from: Seq[Start], length: Int, k: Option[Int])(propose: (Int, Array[Float] | Top) => Option[Int]): Unit =
      for (start, lane) <- from.zipWithIndex do
        starts += start.token -> likeliest(start.row)
        for step <- 0 until length do propose(lane, Top(Array((start.token + step) % vocab), Array(1f))): Unit

  test("each draft starts from the state behind the last row that its conversation kept") {
    modelFile(55, assistant = true) { file =>
      val model   = Transformer(CpuBackend(), file, maxBatch = context)
      val watch   = FixedDrafts[model.type](model)
      val inbox   = new LinkedBlockingQueue[Command]
      val metrics = Metrics()
      val request = CompletionRequest(Prompt.Raw("abcd"), SamplingParams.Greedy, maxTokens = 12, pastEnd = true)
      val jobs    = Seq(2, 9).map(seed => Job(request, Encoded(Input.tokens(tokens(4, seed)), Nil), _ => (), metrics, Tokenizer.fromGguf(file)))
      jobs.foreach(job => inbox.put(Command.Generate(job)))
      CompletableFuture.allOf(jobs.map(_.result)*).whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
      val options = EngineOptions(contextSize = context, parallel = 2, draftLength = 3, assistantMinConfidence = 0)
      Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox, ahead = Some(watch)).run()
      val results = jobs.map(_.result.join().ok)
      assert(results.exists(_.draftedTokens > 0), results)
      assertEquals(watch.starts.map(_(0)).toSeq, watch.starts.map(_(1)).toSeq)
    }
  }

  test("a small draft model reads tokens alone, so a conversation with an image takes plain steps") {
    modelFile(55, everywhere = true, assistant = true) { file =>
      val model   = Transformer(CpuBackend(), file, maxBatch = context)
      val drafter = DraftModel[model.type](model, Transformer(CpuBackend(), file, maxBatch = context), slots = 1, proposals = 2, sure = 0)
      val ahead   = Drafting[model.type](drafter, EngineOptions(parallel = 2), Set.empty)
      val source  = SourceId(1, Reading.InOrder)
      val image   = Prepared.Picture(PreparedImage(Image(1, 1, new Array[Byte](3)), 1, 1, "one row"), 0)
      val request = CompletionRequest(Prompt.Raw("abc"), SamplingParams.Greedy, maxTokens = 8)
      def followed(prompt: Encoded): Boolean = Using.resource(model.newSession(context)) { session =>
        session.eval(prompt.inputs, _ => Rows(new Array[Float](dim))): Unit
        ahead.follow(Job(request, prompt, _ => (), Metrics(), Tokenizer.fromGguf(file)), session, prompt.inputs.length, first = 0, alone = true)
        drafter.follows(session)
      }
      val words = Input.tokens(tokens(6, 2))
      assert(followed(Encoded(words, Nil)))
      assert(!followed(Encoded(words :+ Input.row(source, 0), Seq(source -> image))))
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

  test("overlapping distributions use a fractional acceptance probability and draw only from the excess") {
    val p = Top(Array(1, 0), Array(math.log(3).toFloat, 0f))
    val q = scallama.sampling.Distribution(Array(0, 1), Array(0.75, 0.25))
    // Token zero is accepted one time in three. On rejection only token one has excess. What a seed gives is not
    // promised, so many are asked, and each case has to come up.
    val outcomes = for seed <- 1L to 100L yield
      val params = SamplingParams(1f, 2, 1f, Some(seed))
      val sampler = scallama.sampling.Sampler(params)
      val reference = scallama.sampling.Sampler(params)
      val decision = Drafting.check(sampler, Vector(p, p), 1, known = 0)(_ => 0, _ => Some(q))
      val accepted = reference.uniform() < 1.0 / 3
      // A fresh target draw would repeat the rejected token.
      val repeated = !accepted && reference.sample(p) == 0
      assertEquals(decision, if accepted then Drafting.CheckResult(Vector(0), None) else Drafting.CheckResult(Vector.empty, Some(1)), seed)
      assertEquals(sampler.uniform(), reference.uniform(), seed)
      (accepted, repeated)
    assertEquals(outcomes.toSet, Set((true, false), (false, true), (false, false)))
  }

  test("two requests get drafts as long as their remaining answers allow") {
    modelFile(55, everywhere = true, assistant = true) { file =>
      val target = Transformer(CpuBackend(), file, maxBatch = context)
      val tokenizer = Tokenizer.fromGguf(file)
      val proposer = new Proposer[target.type]:
        val model: target.type = target
        override def whole: Boolean = true
        def draftBatch(starts: Seq[Start], length: Int, k: Option[Int])(propose: (Int, Array[Float] | Top) => Option[Int]): Unit =
          for i <- starts.indices do
            Iterator.continually(propose(i, Top(Array(1, 0), Array(0f, -1000f))))
              .takeWhile(_.isDefined)
              .foreach(_ => ())
      val options = EngineOptions(contextSize = context, parallel = 2, draftLength = 3, assistantMinConfidence = 0)
      val ahead = Drafting[target.type](proposer, options, Set.empty, DraftLength())
      def job(max: Int) =
        val request = CompletionRequest(Prompt.Raw("ab"), SamplingParams.Greedy, maxTokens = max, pastEnd = true)
        val made = Job(request, Encoded(Input.tokens(Array(1)), Nil), _ => (), Metrics(), tokenizer)
        made.completionTokens = 1
        made.pending = Array(Input.token(1))
        made
      val shortJob = job(2)
      val longJob = job(10)
      val sessions = Seq(shortJob, longJob).map(_ => target.newSession(context))
      try
        for (j, session) <- Seq(shortJob, longJob).zip(sessions) do ahead.seed(j, session, 0)
        ahead.propose(Seq(shortJob, longJob), 2, steps = false, dense = false)
        // The lane with one token left to write gets 1 draft; the other gets the option's 3.
        assertEquals(ahead.proposed(shortJob).length, 1)
        assertEquals(ahead.proposed(longJob).length, 3)
      finally sessions.foreach(_.release())
    }
  }
