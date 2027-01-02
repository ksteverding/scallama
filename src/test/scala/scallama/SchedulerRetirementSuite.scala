package scallama

import scallama.Fixtures.ok
import scallama.backend.{Backend, CheckingCpu, CpuBackend, KvLayout, KvOut, Span, StablePass}
import scallama.cuda.CudaError
import scallama.gguf.GgufFile
import scallama.model.{DensePlacement, Input, Reading, RecurrentFixture, SlidingWindowFixture, SourceId, Transformer}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import scallama.vision.{Gemma3Vision, Image, ImageEncoder, PreparedImage}
import java.lang.reflect.{InvocationTargetException, Proxy}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger, AtomicLong}
import java.util.concurrent.{CompletableFuture, CountDownLatch, LinkedBlockingQueue, TimeUnit}
import scala.collection.mutable.ArrayBuffer
import scala.concurrent.{Await, Future}
import scala.concurrent.ExecutionContext.Implicits.global
import scala.concurrent.duration.Duration
import scala.util.{Try, Using}

/** A request that fails, or whose session cannot be cleaned, ends there: the scheduler goes on
  * for the requests that come after it. Retirement never writes an answer.
  */
class SchedulerRetirementSuite extends munit.FunSuite:
  private val options = EngineOptions(device = Device.Cpu, contextSize = 64)

  private def job(tokenizer: Tokenizer, metrics: Metrics, inputs: Array[Int], tokens: Int,
      aloud: Option[SpeechSink] = None, rests: Seq[Int] = Nil): Job =
    val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = tokens, pastEnd = true)
    Job(request, Encoded(Input.tokens(inputs), Nil), _ => (), metrics, tokenizer, rests, aloud)

  private def run(scheduler: Scheduler): Unit = Await.result(Future(scheduler.run()), Duration(10, "s"))

  private final class ShortSlot(refuse: Int => Boolean) extends CpuBackend():
    val attempts = AtomicInteger()
    override def kvCache(layout: KvLayout): KvCache =
      if refuse(attempts.incrementAndGet()) then throw CudaError("no optional slot", outOfMemory = true)
      super.kvCache(layout)

  /** A voice whose code head always chooses code zero and whose codec makes one sample. */
  private final class ScriptedVoice(dim: Int) extends Voice:
    val codebooks = 12
    val codes     = 3
    val endCode   = 2
    val rate      = 8000
    val temperature = 0f
    val topK        = 0
    val penalty     = 1f
    val penaltyFrames = 1

    def propose(from: Array[Float], known: Array[Int]): Array[Float] =
      Array.tabulate(codebooks * codes)(i => if i % codes == 0 then 2f else -1f)

    def said(frame: Array[Int]): Array[Float] = new Array[Float](dim)

    def sounding(): Voice.SpeechSynth = new Voice.SpeechSynth:
      def more(frames: Array[Int], before: Int): Array[Float] = Array(0.25f, -0.25f)
      def end(): Array[Float] = Array.empty

  test("the scheduler samples device memory periodically and at occupancy changes") {
    val metrics = Metrics()
    val reads = AtomicInteger()
    def publish(ms: Int, active: Int, bytes: Long): Long =
      val memory = metrics.sampleMemory(active, bytes, metrics.startedNanos + ms * 1_000_000L) {
        Some(scallama.backend.MemoryUse(100L - reads.incrementAndGet(), 100L))
      }
      metrics.occupancy = Occupancy(active = active, cacheBytes = bytes, deviceMemory = memory)
      memory.get.free

    assertEquals(publish(0, 1, 8), 99L)
    for ms <- 1 until 100 do assertEquals(publish(ms, 1, 8), 99L)
    assertEquals(publish(100, 1, 8), 98L)
    assertEquals(publish(101, 1, 16), 97L)
    assertEquals(publish(102, 2, 16), 96L)
    assertEquals(publish(103, 0, 16), 95L)
    assertEquals(publish(104, 0, 16), 94L)
  }

  test("a failed repair keeps both errors on the reported failure") {
    val first = IllegalArgumentException("writer")
    val repair = IllegalStateException("cache")
    val failure = StepRepairFailed(first, repair)
    assertEquals(failure.getCause, first)
    assertEquals(failure.getSuppressed.toSeq, Seq[Throwable](repair))
    assertEquals(repair.getSuppressed.length, 0)
    assertEquals(StepRepairFailed(first, first).getCause, first)
  }

  test("each successful lane checks room once and makes no failure on delivery") {
    SlidingWindowFixture.modelFile(51, everywhere = true, assistant = true) { file =>
      val widths = scala.collection.mutable.ArrayBuffer.empty[Int]
      val backend = new CpuBackend():
        override def passed(sequences: Int, rows: Int, nanos: Long): Unit = widths += sequences: Unit
      Using.resource(backend) { b =>
        val model = Transformer(b, file, maxBatch = 8)
        val tokenizer = Tokenizer.fromGguf(file)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val limited = job(tokenizer, metrics, Array(1, 2, 3, 4), tokens = 9)
        val healthy = job(tokenizer, metrics, Array(5, 6), tokens = 3)
        val long = job(tokenizer, metrics, Array.fill(7)(2), tokens = 1)
        val jobs = Seq(long, limited, healthy)
        jobs.foreach(j => inbox.put(Command.Generate(j)))
        CompletableFuture.allOf(jobs.map(_.result)*).thenRun(() => inbox.put(Command.Shutdown))
        val scheduler = Scheduler(model, None, None, None, None, options.copy(contextSize = 6, parallel = 2), false, metrics, Set.empty, inbox)

        // Success.failed builds an exception even on the successful path.
        // Count real entries with the JDK recorder, including any such calls.
        val recording = java.nio.file.Files.createTempFile("scallama-room", ".jfr")
        try
          Using.resource(new jdk.jfr.Recording) { trace =>
            trace.enable("jdk.MethodTrace").`with`("filter", "scallama.model.SessionCache::room;scallama.Metrics::passed;scala.util.Success::failed").withoutStackTrace()
            trace.start()
            scheduler.run()
            trace.stop()
            trace.dump(recording)
          }
          import scala.jdk.CollectionConverters.*
          val calls = jdk.jfr.consumer.RecordingFile.readAllEvents(recording).asScala.iterator
            .filter(event => event.getEventType.getName == "jdk.MethodTrace" && event.getThread.getJavaThreadId == Thread.currentThread().threadId())
            .toVector.sortBy(_.getStartTime).map(_.getValue[jdk.jfr.consumer.RecordedMethod]("method").getName)
          assert(widths.contains(2), widths)
          assertEquals(calls, widths.toVector.flatMap(width => Vector.fill(width)("room") :+ "passed"))
        finally java.nio.file.Files.delete(recording)
        assertEquals(long.result.join(), Left(Rejection.ContextOverflow(7, 6)))
        assertEquals(limited.result.join().map(r => (r.finish, r.completionTokens)), Right(FinishReason.Context -> 2))
        assertEquals(healthy.result.join().map(r => (r.finish, r.completionTokens)), Right(FinishReason.Length -> 3))
      }
    }
  }

  test("a failing writer retires only its job and does not write the speech tail again") {
    SlidingWindowFixture.modelFile(51, everywhere = true, assistant = true) { file =>
      Using.resource(CpuBackend()) { backend =>
        val model     = Transformer(backend, file, maxBatch = 4)
        val tokenizer = Tokenizer.fromGguf(file)
        val metrics   = Metrics()
        val inbox     = new LinkedBlockingQueue[Command]
        val writes    = new AtomicInteger
        val marks     = SpeechTokens(audioStart = 1, mixedStart = 2, textEnd = 3, turnEnd = 4)
        val aloud     = SpeechSink(continuing = false, _ => { writes.incrementAndGet(); throw new java.io.IOException("client went away") })
        // Its last input starts the answer in speech; the sink fails on the first stretch.
        val failing   = job(tokenizer, metrics, Array(1, 5, 6, 1), tokens = 100, aloud = Some(aloud))
        val healthy   = job(tokenizer, metrics, Array(5, 6, 7), tokens = 2)
        failing.result.whenComplete((_, _) => inbox.add(Command.Generate(healthy)): Unit): Unit
        healthy.result.whenComplete((_, _) => inbox.add(Command.Shutdown): Unit): Unit
        inbox.add(Command.Generate(failing))
        val scheduler = Scheduler(model, None, None, None, Some(new ScriptedVoice(model.config.dim) -> marks), options, sharing = false,
          metrics, Set.empty, inbox)
        run(scheduler)

        val failure = intercept[java.util.concurrent.CompletionException](failing.result.join())
        assert(failure.getCause.isInstanceOf[java.io.IOException], failure.getCause)
        assertEquals(writes.get, 1, "the speech tail was written again after the writer failed")
        assertEquals(healthy.result.join().map(_.completionTokens), Right(2))
      }
    }
  }

  test("an interrupted sound consumer fails only its spoken answer") {
    SlidingWindowFixture.modelFile(51, everywhere = true, assistant = true) { file =>
      Using.resource(CpuBackend()) { backend =>
        val model = Transformer(backend, file, maxBatch = 4)
        val tokenizer = Tokenizer.fromGguf(file)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val interrupted = new InterruptedException("sound consumer interrupted")
        val marks = SpeechTokens(audioStart = 1, mixedStart = 2, textEnd = 3, turnEnd = 4)
        val aloud = SpeechOutput(continuing = false, _ => throw interrupted).aloud
        val speaking = job(tokenizer, metrics, Array(1, 5, 6, 1), tokens = 10, aloud = Some(aloud))
        val later = job(tokenizer, metrics, Array(5, 6, 7), tokens = 2)
        inbox.add(Command.Generate(speaking))
        inbox.add(Command.Generate(later))
        later.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        val scheduler = Scheduler(model, None, None, None, Some(ScriptedVoice(model.config.dim) -> marks),
          options, false, metrics, Set.empty, inbox)
        Await.result(Future {
          try scheduler.run()
          catch case _: InterruptedException => ()
        }, Duration(10, "s"))

        assertEquals(later.result.join().map(_.completionTokens), Right(2))
        val failure = intercept[java.util.concurrent.CompletionException](speaking.result.join())
        assert(failure.getCause eq interrupted)
      }
    }
  }

  test("an interrupted token consumer fails only its completion") {
    SlidingWindowFixture.modelFile(51, everywhere = true, assistant = true) { file =>
      Using.resource(CpuBackend()) { backend =>
        val model = Transformer(backend, file, maxBatch = 4)
        val tokenizer = Tokenizer.fromGguf(file)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val interrupted = new InterruptedException("token consumer interrupted")
        val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 2,
          pastEnd = true, logProbs = Some(1))
        val failing = Job(request, Encoded(Input.tokens(Array(1, 2)), Nil), _ => (), metrics, tokenizer,
          onTokens = _ => throw interrupted)
        val sibling = job(tokenizer, metrics, Array(3, 4), tokens = 3)
        val later = job(tokenizer, metrics, Array(5, 6), tokens = 1)
        val workerFailed = AtomicBoolean()
        inbox.add(Command.Generate(failing))
        inbox.add(Command.Generate(sibling))
        sibling.result.whenComplete((_, _) => inbox.put(Command.Generate(later))): Unit
        later.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        val scheduler = Scheduler(model, None, None, None, None, options.copy(parallel = 2), false, metrics,
          Set.empty, inbox, onFatal = (_, _) => workerFailed.set(true))
        // Catch the exception inside the Future so a worker failure is visible in the assertions.
        Await.result(Future {
          try scheduler.run()
          catch case _: InterruptedException => ()
        }, Duration(10, "s"))

        assertEquals(sibling.result.join().map(_.completionTokens), Right(3))
        assertEquals(later.result.join().map(_.completionTokens), Right(1))
        assert(!workerFailed.get())
        val failure = intercept[java.util.concurrent.CompletionException](failing.result.join())
        assert(failure.getCause eq interrupted)
      }
    }
  }

  test("an over-context image probe uses its source or returns a context refusal") {
    SlidingWindowFixture.modelFile(51, everywhere = true, assistant = true) { file =>
      Using.resource(CpuBackend()) { backend =>
        val model = Transformer(backend, file, maxBatch = 4)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val encodedImage = AtomicBoolean()
        val eyes: ImageEncoder = _ =>
          encodedImage.set(true)
          new Array[Float](model.config.inputWidth)
        val source = SourceId(1, Reading.Together)
        val picture = Prepared.Picture(PreparedImage(Image(1, 1, new Array[Byte](3)), 1, 1, "one pixel"), 0)
        val inputs = Array(Input.token(1), Input.row(source, 0)) ++ Input.tokens(Array.fill(23)(2))
        val probe = Encoded(inputs, Seq(source -> picture))
        val reply = new CompletableFuture[Either[Rejection, Seq[(Int, Double)]]]
        inbox.add(Command.Probe(probe, 1, reply))
        reply.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        run(Scheduler(model, None, Some(eyes), None, None,
          options.copy(contextSize = 24, pastContext = true, pagesOut = Some(false)), false, metrics, Set.empty, inbox))

        reply.join() match
          case Left(Rejection.ContextOverflow(_, _)) | Left(Rejection.Unsupported(_)) => ()
          case Left(reason) => fail(s"unexpected probe refusal: ${reason.code}")
          case Right(scores) =>
            assertEquals(scores.size, 1)
            assert(encodedImage.get(), "the probe skipped the image")
      }
    }
  }

  test("an in-context image probe returns scores with a named draft model loaded") {
    SlidingWindowFixture.modelFile(51, everywhere = true, assistant = true) { file =>
      Using.resource(CpuBackend()) { backend =>
        val model = Transformer(backend, file, maxBatch = 4)
        val draft = model.newSession(options.contextSize)
        val eyes: ImageEncoder = _ => new Array[Float](model.config.inputWidth)
        val source = SourceId(1, Reading.Together)
        val picture = Prepared.Picture(PreparedImage(Image(1, 1, new Array[Byte](3)), 1, 1, "one pixel"), 0)
        val prompt = Encoded(Array(Input.token(1), Input.row(source, 0)), Seq(source -> picture))
        val inbox = LinkedBlockingQueue[Command]()
        val reply = new CompletableFuture[Either[Rejection, Seq[(Int, Double)]]]
        inbox.add(Command.Probe(prompt, 1, reply))
        reply.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        run(Scheduler(model, Some(draft), Some(eyes), None, None,
          options.copy(draftModel = Some("draft")), false, Metrics(), Set.empty, inbox))

        assertEquals(reply.join().map(_.size), Right(1))
      }
    }
  }

  test("a request with an image takes plain steps with a named draft model and one slot") {
    SlidingWindowFixture.modelFile(51, everywhere = true, assistant = true) { file =>
      Using.resource(CpuBackend()) { backend =>
        val model   = Transformer(backend, file, maxBatch = 4)
        val source  = SourceId(1, Reading.InOrder)
        val picture = Prepared.Picture(PreparedImage(Image(1, 1, new Array[Byte](3)), 2, 1, "two rows"), 0)
        val prompt  = Encoded(Input.tokens(Array(1, 4)) ++ Array(Input.row(source, 0), Input.row(source, 1), Input.token(3)), Seq(source -> picture))
        val eyes: ImageEncoder = _ => Fixtures.randomVector(2 * model.config.inputWidth, 11L)
        def answer(draft: Option[Transformer#Session], options: EngineOptions): CompletionResult =
          val inbox = LinkedBlockingQueue[Command]()
          val asked = Job(CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 12, pastEnd = true), prompt, _ => (), Metrics(), Tokenizer.fromGguf(file))
          inbox.put(Command.Generate(asked))
          asked.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
          run(Scheduler(model, draft, Some(eyes), None, None, options, false, Metrics(), Set.empty, inbox))
          asked.result.join().ok
        val alone  = options.copy(parallel = 1)
        val beside = answer(Some(model.newSession(options.contextSize)), alone.copy(draftModel = Some("draft")))
        assertEquals((beside.text, beside.completionTokens, beside.draftedTokens), (answer(None, alone).text, 12, 0))
      }
    }
  }

  test("a cancelled active probe stops at its next pass boundary") {
    SlidingWindowFixture.modelFile(51, everywhere = true, assistant = true) { file =>
      val inbox = LinkedBlockingQueue[Command]()
      val metrics = Metrics()
      val reply = new CompletableFuture[Either[Rejection, Seq[(Int, Double)]]]
      val passes = AtomicInteger()
      val healthy = job(Tokenizer.fromGguf(file), metrics, Array(3, 4), tokens = 0)
      val backend = new CpuBackend():
        override private[scallama] def expertPass[A](decode: => Boolean, steps: Int)(pass: => A): A =
          val value = pass
          if passes.incrementAndGet() == 1 then
            // QueueSubmission cancels the reply when the caller leaves an activated probe.
            reply.cancel(false): Unit
            inbox.add(Command.Generate(healthy)): Unit
          value
      Using.resource(backend) { b =>
        val model = Transformer(b, file, maxBatch = 4)
        val probe = Encoded(Input.tokens(Array.fill(model.maxPass + 1)(2)), Nil)
        inbox.add(Command.Probe(probe, 1, reply))
        healthy.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        run(Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox))

        assert(reply.isCancelled)
        assertEquals(healthy.result.join().map(_.promptTokens), Right(2))
        assertEquals(passes.get(), 2, "expected one probe pass and one completion pass")
      }
    }
  }

  test("a cleanup step that throws during retirement leaves the loop running and the session out of idle") {
    SlidingWindowFixture.modelFile(52, everywhere = true, assistant = true) { file =>
      Using.resource(CpuBackend()) { backend =>
        val model     = Transformer(backend, file, maxBatch = 4)
        val tokenizer = Tokenizer.fromGguf(file)
        val metrics   = Metrics()
        val inbox     = new LinkedBlockingQueue[Command]
        val first     = job(tokenizer, metrics, Array(5, 6, 7, 8), tokens = 2)
        val healthy   = job(tokenizer, metrics, Array(8, 7, 6, 5), tokens = 2)
        val observed  = new CompletableFuture[Occupancy]
        val retired   = new CountDownLatch(1)
        val failOnce  = new AtomicBoolean(true)
        first.result.whenComplete { (_, _) =>
          // The aside is read after the loop has published the empty occupancy.
          inbox.add(Command.BetweenPasses(() => { observed.complete(metrics.occupancy); () }, new CompletableFuture()))
          inbox.add(Command.Generate(healthy)): Unit
        }: Unit
        healthy.result.whenComplete((_, _) => inbox.add(Command.Shutdown): Unit): Unit
        inbox.add(Command.Generate(first))
        val scheduler = Scheduler(model, None, None, None, None, options, sharing = false, metrics, Set.empty, inbox,
          retirement = _ => {
            retired.countDown()
            if failOnce.getAndSet(false) then throw new IllegalStateException("injected cleanup failure")
          })
        run(scheduler)

        assertEquals(first.result.join().map(_.completionTokens), Right(2))
        assertEquals(observed.join().slotsCreated, 0, "the session whose cleanup failed stayed in service")
        assertEquals(healthy.result.join().map(_.completionTokens), Right(2))
        assertEquals(metrics.occupancy.slotsCreated, 1)
        assertWaited(retired.await(1, TimeUnit.SECONDS), "the first request was never retired")
      }
    }
  }

  for short <- Seq(false, true) do test(if short then "a recurrent checkpoint without memory is left out, and its request is answered" else "a recurrent checkpoint that fails ends only its request") {
    RecurrentFixture.modelFile { file =>
      val faults = new MemoryFaults(CpuBackend(), CudaError("the checkpoint", outOfMemory = short))
      Using.resource(faults) { faults =>
        val model     = Transformer(faults.backend, file, maxBatch = 8)
        val tokenizer = Tokenizer.fromGguf(file)
        val metrics   = Metrics()
        val inbox     = new LinkedBlockingQueue[Command]
        // The first session is made at once; the checkpoint's allocation is the second call.
        val failing   = job(tokenizer, metrics, Array(1, 4, 2), tokens = 2, rests = Seq(3))
        val healthy   = job(tokenizer, metrics, Array(2, 5, 3), tokens = 2)
        failing.result.whenComplete((_, _) => inbox.add(Command.Generate(healthy)): Unit): Unit
        healthy.result.whenComplete((_, _) => inbox.add(Command.Shutdown): Unit): Unit
        inbox.add(Command.Generate(failing))
        run(Scheduler(model, None, None, None, None, options, sharing = false, metrics, Set.empty, inbox))

        if short then assertEquals(failing.result.join().map(_.completionTokens), Right(2))
        else
          val failure = intercept[java.util.concurrent.CompletionException](failing.result.join())
          assert(failure.getCause.isInstanceOf[CudaError], failure.getCause)
        assertEquals(healthy.result.join().map(_.completionTokens), Right(2))
      }
    }
  }

  test("a split makes no new slot for one that its cleanup lost: the memory was shared out before serving") {
    PredictionFixture.file(6, full = 2) { file =>
      Using.resource(CpuBackend()) { host =>
        val split = DensePlacement(3, host, None, "split")
        val card = new CheckingCpu():
          override private[scallama] def splitting: Boolean = true
          override private[scallama] def densePlacement(file: GgufFile): Option[DensePlacement] = Some(split)
        val model     = Transformer(card, file, maxBatch = 4)
        val tokenizer = Tokenizer.fromGguf(file)
        val metrics   = Metrics()
        val inbox     = new LinkedBlockingQueue[Command]
        val first     = job(tokenizer, metrics, Array(5, 6, 7, 8), tokens = 2)
        val next      = job(tokenizer, metrics, Array(8, 7, 6, 5), tokens = 2)
        first.result.whenComplete((_, _) => inbox.add(Command.Generate(next)): Unit): Unit
        next.result.whenComplete((_, _) => inbox.add(Command.Shutdown): Unit): Unit
        inbox.add(Command.Generate(first))
        run(Scheduler(model, None, None, None, None, options, sharing = false, metrics, Set.empty, inbox,
          retirement = job => if job eq first then throw new IllegalStateException("injected cleanup failure")))
        assertEquals(first.result.join().map(_.completionTokens), Right(2))
        assert(next.result.join().left.exists { case Rejection.NoCapacity(_) => true; case _ => false }, next.result.join())
      }
    }
  }

  test("releasing a slot gives back recurrent memory even when the KV release fails") {
    RecurrentFixture.modelFile { file =>
      val released = new AtomicInteger
      val backend = new CpuBackend():
        override def releaseMemory(memory: Memory): Unit = released.incrementAndGet(): Unit
        override def releaseKv(cache: KvCache): Unit = throw new IllegalStateException("kv release failed")
      Using.resource(backend) { backend =>
        val model   = Transformer(backend, file, maxBatch = 4)
        val session = model.newSession(64)
        val failure = intercept[IllegalStateException](session.release())
        assertEquals(failure.getMessage, "kv release failed")
        assert(released.get() > 0, "the live recurrent memory was not released")
      }
    }
  }

  test("a checkpoint free can fail while later checkpoints, spares and KV are released") {
    RecurrentFixture.modelFile { file =>
      val frees = AtomicInteger()
      val kv = AtomicBoolean()
      val backend = new CpuBackend():
        override def releaseMemory(state: Memory): Unit =
          if frees.incrementAndGet() == 2 then throw IllegalStateException("first checkpoint")
        override def releaseKv(cache: KvCache): Unit = kv.set(true)
      Using.resource(backend) { cpu =>
        val session = Transformer(cpu, file, maxBatch = 4).newSession(32)
        for token <- 1 to 3 do
          session.eval(Input.tokens(Array(token)))
          session.mark()
        session.truncate(2)
        assertEquals(intercept[IllegalStateException](session.release()).getMessage, "first checkpoint")
        assertEquals(frees.get(), 4)
        assert(kv.get())
      }
    }
  }

  test("a failed release and replacement refuse the waiting request and leave room for the next") {
    SlidingWindowFixture.modelFile(53, everywhere = true, assistant = true) { file =>
      val failNext    = new AtomicBoolean(true)
      val released    = new AtomicInteger
      val backend = ShortSlot(n => n == 2 && failNext.get())
      Using.resource(backend) { backend =>
        val model     = Transformer(backend, file, maxBatch = 4)
        val tokenizer = Tokenizer.fromGguf(file)
        val metrics   = Metrics()
        val inbox     = new LinkedBlockingQueue[Command]
        val first     = job(tokenizer, metrics, Array(5, 6, 7, 8), tokens = 2)
        val second    = job(tokenizer, metrics, Array(8, 7, 6, 5), tokens = 2)
        val third     = job(tokenizer, metrics, Array(1, 3, 5, 7), tokens = 2)
        first.result.whenComplete((_, _) => inbox.add(Command.Generate(second)): Unit): Unit
        second.result.whenComplete { (_, _) =>
          failNext.set(false)
          inbox.add(Command.Generate(third)): Unit
        }: Unit
        third.result.whenComplete((_, _) => inbox.add(Command.Shutdown): Unit): Unit
        inbox.add(Command.Generate(first))
        val scheduler = Scheduler(model, None, None, None, None, options.copy(parallel = 1), sharing = false, metrics, Set.empty, inbox,
          retirement = j => if j eq first then throw new IllegalStateException("injected cleanup failure"),
          releasing = _ => { released.incrementAndGet(); throw new IllegalStateException("injected release failure") })
        val running = Future(scheduler.run())
        try
          val refused = second.result.get(10, TimeUnit.SECONDS)
          assert(refused.left.exists(_.code == "capacity_exhausted"), refused)
          assertEquals(third.result.get(10, TimeUnit.SECONDS).map(_.completionTokens), Right(2))
          assert(released.get() > 0, "the discarded slot was not released")
        finally
          inbox.add(Command.Shutdown)
          Try(Await.result(running, Duration(10, "s"))): Unit
      }
    }
  }

  test("a failed release on one lane leaves the other lane and a later request serving") {
    SlidingWindowFixture.modelFile(55, everywhere = true, assistant = true) { file =>
      val released = new AtomicInteger
      Using.resource(CpuBackend()) { backend =>
        val model     = Transformer(backend, file, maxBatch = 4)
        val tokenizer = Tokenizer.fromGguf(file)
        val metrics   = Metrics()
        val inbox     = new LinkedBlockingQueue[Command]
        val first     = job(tokenizer, metrics, Array(5, 6, 7, 8), tokens = 2)
        val healthy   = job(tokenizer, metrics, Array(1, 3, 5, 7), tokens = 2)
        val later     = job(tokenizer, metrics, Array(2, 4, 6, 8), tokens = 2)
        healthy.result.whenComplete((_, _) => inbox.add(Command.Generate(later)): Unit): Unit
        later.result.whenComplete((_, _) => inbox.add(Command.Shutdown): Unit): Unit
        inbox.add(Command.Generate(first))
        inbox.add(Command.Generate(healthy))
        run(Scheduler(model, None, None, None, None, options.copy(parallel = 2), sharing = false, metrics, Set.empty, inbox,
          retirement = j => if j eq first then throw new IllegalStateException("injected cleanup failure"),
          releasing = _ => { released.incrementAndGet(); throw new IllegalStateException("injected release failure") }))

        assertEquals(first.result.join().map(_.completionTokens), Right(2))
        assertEquals(healthy.result.join().map(_.completionTokens), Right(2))
        assertEquals(later.result.join().map(_.completionTokens), Right(2))
        assert(released.get() > 0, "the failed lane was not released")
      }
    }
  }

  test("fatal retirement at synchronous activation prevents the next admission") {
    SlidingWindowFixture.modelFile(69, everywhere = true, assistant = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val metrics = Metrics()
        val model = Transformer(cpu, file, maxBatch = 4)
        val tokenizer = Tokenizer.fromGguf(file)
        val inbox = LinkedBlockingQueue[Command]()
        def matching() = job(tokenizer, metrics, Array(1, 2), 1)
        val prime = matching()
        val cached = matching()
        val next = matching()
        prime.result.thenRun(() => {
          inbox.put(Command.Generate(cached))
          inbox.put(Command.Generate(next))
        })
        inbox.put(Command.Generate(prime))
        val scheduler = Scheduler(model, None, None, None, None, options.copy(parallel = 1), false, metrics,
          Set.empty, inbox, retirement = j => if j eq cached then throw CudaError("retirement", terminal = true))
        intercept[CudaError](run(scheduler))
        assertEquals(cached.result.join().map(_.cachedTokens), Right(2))
        assertEquals(next.completionTokens, 0)
        assertEquals(next.result.join(), Left(Rejection.Closed))
        assertEquals(metrics.passes.sum(), 1L)
      }
    }
  }

  test("encoder batch assembly retains every removed command through a fatal exit") {
    val peeks = AtomicInteger()
    val inbox = new LinkedBlockingQueue[Command]:
      override def peek(): Command =
        if peeks.incrementAndGet() == 2 then throw CudaError("assembly", terminal = true)
        super.peek()
    val failed = AtomicBoolean()
    val replies = Vector.fill(3)(new CompletableFuture[Either[Rejection, Seq[Embedding]]])
    replies.foreach(r => inbox.add(Command.Encode(Seq(Array(1)), r)))
    intercept[CudaError](EncoderWorker.run(inbox, 3, _ => fail("pass started"), () => failed.set(true)))
    assert(replies.forall(_.isDone), "removed encoder batch member was lost")
    assert(failed.get())
    replies.foreach(r => assertEquals(r.join(), Left(Rejection.Closed)))
  }

  test("fatal shared evaluation settles active and waiting jobs before the first free") {
    SlidingWindowFixture.modelFile(68, everywhere = true, assistant = true) { file =>
      val failed = AtomicBoolean()
      val freeing = new CountDownLatch(1)
      val release = new CountDownLatch(1)
      val backend = new CpuBackend():
        override private[scallama] def expertPass[A](decode: => Boolean, steps: Int)(pass: => A): A = throw CudaError("pass", terminal = true)
        override def releaseKv(cache: KvCache): Unit =
          freeing.countDown()
          require(release.await(10, TimeUnit.SECONDS))
          super.releaseKv(cache)
      Using.resource(backend) { b =>
        val model = Transformer(b, file, maxBatch = 4)
        val tokenizer = Tokenizer.fromGguf(file)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val jobs = (1 to 3).map(i => job(tokenizer, metrics, Array(i, i + 1), 3))
        jobs.foreach(j => inbox.add(Command.Generate(j)))
        val scheduler = Scheduler(model, None, None, None, None, options.copy(parallel = 2), false, metrics,
          Set.empty, inbox, onFatal = (_, _) => failed.set(true))
        val running = Future(Try(scheduler.run()))
        try
          assertWaited(freeing.await(10, TimeUnit.SECONDS))
          assert(failed.get(), "slot release preceded failure publication")
          assert(jobs.forall(_.result.isDone))
          jobs.foreach(j => assertEquals(j.result.join(), Left(Rejection.Closed)))
        finally
          release.countDown()
          Await.ready(running, Duration(10, "s"))
      }
    }
  }

  test("a dequeued request is answered before physical teardown on a sticky fault") {
    SlidingWindowFixture.modelFile(65, everywhere = true, assistant = true) { file =>
      val device = 165
      val taken = new CountDownLatch(1)
      val resume = new CountDownLatch(1)
      val freeing = new CountDownLatch(1)
      val free = new CountDownLatch(1)
      val backend = new CpuBackend():
        override def cudaOrdinal = Some(device)
        override def releaseKv(cache: KvCache): Unit =
          freeing.countDown()
          require(free.await(10, TimeUnit.SECONDS))
          super.releaseKv(cache)
      Using.resource(backend) { b =>
        val inbox = new LinkedBlockingQueue[Command]:
          override def take(): Command =
            val command = super.take()
            taken.countDown()
            require(resume.await(10, TimeUnit.SECONDS))
            command
        val model = Transformer(b, file, maxBatch = 4)
        val metrics = Metrics()
        val request = job(Tokenizer.fromGguf(file), metrics, Array(1, 2), 1)
        val failed = AtomicBoolean()
        inbox.add(Command.Generate(request))
        val scheduler = Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox,
          onFatal = (_, _) => failed.set(true))
        val running = Future(Try(scheduler.run()))
        try
          assertWaited(taken.await(10, TimeUnit.SECONDS))
          CudaError.observed(device, CudaError("shared context", terminal = true))
          resume.countDown()
          assertWaited(freeing.await(10, TimeUnit.SECONDS))
          assert(failed.get())
          assert(request.result.isDone, "dequeued command was lost")
          assertEquals(request.result.join(), Left(Rejection.Closed))
        finally
          resume.countDown()
          free.countDown()
          Await.ready(running, Duration(10, "s"))
          CudaError.forget(device)
      }
    }
  }

  test("an optional slot shortage waits for the busy slot") {
    SlidingWindowFixture.modelFile(66, everywhere = true, assistant = true) { file =>
      val backend = ShortSlot(_ > 1)
      Using.resource(backend) { b =>
        val model = Transformer(b, file, maxBatch = 4)
        val metrics = Metrics()
        val tokenizer = Tokenizer.fromGguf(file)
        val inbox = LinkedBlockingQueue[Command]()
        val jobs = Seq(Array(1, 2), Array(3, 4)).map(ids => job(tokenizer, metrics, ids, 3))
        jobs.foreach(j => inbox.add(Command.Generate(j)))
        CompletableFuture.allOf(jobs.map(_.result)*).thenRun(() => inbox.put(Command.Shutdown))
        val scheduler = Scheduler(model, None, None, None, None, options.copy(parallel = 2), false, metrics, Set.empty, inbox)
        Await.result(Future(scheduler.run()), Duration(10, "s"))
        assert(b.attempts.get() > 1)
        jobs.foreach(j => assertEquals(j.result.join().map(_.completionTokens), Right(3)))
      }
    }
  }

  test("a processor state shortage while opening another slot waits for the busy slot") {
    RecurrentFixture.modelFile { file =>
      val short = new RuntimeException("layer state") with scallama.backend.MemoryFault:
        val outOfMemory = true
        val terminal = false
      val attempts = AtomicInteger()
      val backend = new CpuBackend():
        override def memory(layers: Int, size: scallama.backend.MemorySize): Memory =
          if attempts.incrementAndGet() > 1 then throw short
          super.memory(layers, size)
      Using.resource(backend) { b =>
        val model = Transformer(b, file, maxBatch = 4)
        val metrics = Metrics()
        val tokenizer = Tokenizer.fromGguf(file)
        val inbox = LinkedBlockingQueue[Command]()
        val jobs = Seq(Array(1, 2), Array(3, 4)).map(ids => job(tokenizer, metrics, ids, 3))
        jobs.foreach(j => inbox.add(Command.Generate(j)))
        CompletableFuture.allOf(jobs.map(_.result)*).whenComplete((_, _) => inbox.put(Command.Shutdown))
        val log = new java.io.ByteArrayOutputStream()
        Console.withErr(log) {
          Scheduler(model, None, None, None, None, options.copy(parallel = 2), false, metrics, Set.empty, inbox).run()
        }
        assert(log.toString(java.nio.charset.StandardCharsets.UTF_8).contains("no memory for sequence slot 2, serving 1 slot: layer state"))
        assertEquals(metrics.occupancy.slotsCreated, 1)
        jobs.foreach(j => assertEquals(j.result.join().map(_.completionTokens), Right(3)))
      }
    }
  }

  test("an optional slot is retried for later overlapping requests") {
    SlidingWindowFixture.modelFile(66, everywhere = true, assistant = true) { file =>
      Using.resource(ShortSlot(_ == 2)) { backend =>
        val model = Transformer(backend, file, maxBatch = 4)
        val metrics = Metrics()
        val tokenizer = Tokenizer.fromGguf(file)
        val inbox = LinkedBlockingQueue[Command]()
        val before = AtomicLong()
        val first = Seq(Array(1, 2), Array(3, 4)).map(ids => job(tokenizer, metrics, ids, tokens = 3))
        val later = Seq(Array(5, 6), Array(7, 8)).map(ids => job(tokenizer, metrics, ids, tokens = 3))
        def sharedLanes: Long = metrics.passSeqs.sum() - metrics.passes.sum()
        first.foreach(j => inbox.put(Command.Generate(j)))
        CompletableFuture.allOf(first.map(_.result)*).thenRun(() => {
          before.set(sharedLanes)
          later.foreach(j => inbox.put(Command.Generate(j)))
        }): Unit
        CompletableFuture.allOf(later.map(_.result)*).thenRun(() => inbox.put(Command.Shutdown)): Unit
        run(Scheduler(model, None, None, None, None, options.copy(parallel = 2), false, metrics, Set.empty, inbox))

        (first ++ later).foreach(j => assertEquals(j.result.join().map(_.completionTokens), Right(3)))
        assert(backend.attempts.get() >= 2, "the optional allocation was never attempted")
        assert(sharedLanes > before.get(), s"the later requests never shared a pass after ${backend.attempts.get()} allocations")
      }
    }
  }

  test("a sequence slot shortage is said once with the slots that fit, and a slot that fits later is said too") {
    SlidingWindowFixture.modelFile(66, everywhere = true, assistant = true) { file =>
      val attempts = AtomicInteger()
      val extra = AtomicInteger()
      val backend = new CpuBackend():
        override def kvCache(layout: KvLayout): KvCache =
          if attempts.incrementAndGet() == 1 || extra.getAndUpdate(n => Math.max(0, n - 1)) > 0 then super.kvCache(layout)
          else throw CudaError("no optional slot", outOfMemory = true)
      Using.resource(backend) { b =>
        val model = Transformer(b, file, maxBatch = 4)
        val metrics = Metrics()
        val tokenizer = Tokenizer.fromGguf(file)
        val inbox = LinkedBlockingQueue[Command]()
        def batch(count: Int, seed: Int) =
          (0 until count).map(i => job(tokenizer, metrics, Array(seed + i, seed + i + 1), tokens = 2))
        val first = batch(3, 1)
        val second = batch(2, 11)
        val third = batch(3, 5)
        first.foreach(j => inbox.put(Command.Generate(j)))
        CompletableFuture.allOf(first.map(_.result)*).thenRun(() => {
          extra.set(1)
          second.foreach(j => inbox.put(Command.Generate(j)))
        }): Unit
        CompletableFuture.allOf(second.map(_.result)*).thenRun(() => {
          extra.set(0)
          third.foreach(j => inbox.put(Command.Generate(j)))
        }): Unit
        CompletableFuture.allOf(third.map(_.result)*).thenRun(() => inbox.put(Command.Shutdown)): Unit
        val log = new java.io.ByteArrayOutputStream()
        Console.withErr(log) {
          Scheduler(model, None, None, None, None, options.copy(parallel = 4), false, metrics, Set.empty, inbox).run()
        }
        (first ++ second ++ third).foreach(j => assertEquals(j.result.join().map(_.completionTokens), Right(2)))
        val lines = log.toString(java.nio.charset.StandardCharsets.UTF_8).linesIterator.toVector
        assertEquals(lines.filter(_.contains("sequence slot")), Vector(
          "no memory for sequence slot 2, serving 1 slot: no optional slot",
          "there is memory for sequence slot 2 now, serving 2 slots"))
        assertEquals(metrics.occupancy.slotsCreated, 2)
      }
    }
  }

  for preparing <- Seq(false, true) do test(s"a failed in-place KV cut leaves no prefix for a matching prompt (preparing=$preparing)") {
    SlidingWindowFixture.modelFile(67, everywhere = true, assistant = true) { file =>
      val cuts = AtomicInteger()
      val backend = new CpuBackend():
        override def cutKv(cache: KvCache, keep: Int, drop: Int, used: Int): Unit =
          super.cutKv(cache, keep, drop, used)
          if cuts.incrementAndGet() == 1 then throw IllegalStateException("after moving rows")
      Using.resource(backend) { b =>
        val model = Transformer(b, file, maxBatch = 4)
        val metrics = Metrics()
        val tokenizer = Tokenizer.fromGguf(file)
        val inbox = LinkedBlockingQueue[Command]()
        val prefix = if preparing then SlidingWindowFixture.tokens(23, 0) else Array(1, 2, 3, 4)
        val first = job(tokenizer, metrics, if preparing then prefix ++ Array(5, 6, 7, 8) else prefix, 32)
        val next = job(tokenizer, metrics, prefix, 1)
        first.result.whenComplete((_, _) => inbox.put(Command.Generate(next)))
        next.result.whenComplete((_, _) => inbox.put(Command.Shutdown))
        if preparing then
          val prime = job(tokenizer, metrics, prefix, 0)
          prime.result.thenRun(() => inbox.put(Command.Generate(first)))
          inbox.put(Command.Generate(prime))
        else inbox.put(Command.Generate(first))
        val scheduler = Scheduler(model, None, None, None, None,
          options.copy(parallel = 1, contextSize = 24, pastContext = true, pagesOut = Some(false)), false, metrics, Set.empty, inbox)
        Await.result(Future(scheduler.run()), Duration(10, "s"))
        assertEquals(first.completionTokens == 0, preparing)
        assertEquals(cuts.get(), 1)
        assert(first.result.isCompletedExceptionally)
        assertEquals(next.result.join().map(_.cachedTokens), Right(0))
      }
    }
  }

  test("cancellation during a failed KV cut invalidates the prefix") {
    SlidingWindowFixture.modelFile(67, everywhere = true, assistant = true) { file =>
      val metrics = Metrics()
      val tokenizer = Tokenizer.fromGguf(file)
      val inbox = LinkedBlockingQueue[Command]()
      val prompt = SlidingWindowFixture.tokens(24, 0)
      val first = job(tokenizer, metrics, prompt, 1)
      val next = job(tokenizer, metrics, prompt.take(20), 1)
      val cuts = AtomicInteger()
      val backend = new CpuBackend():
        override def cutKv(cache: KvCache, keep: Int, drop: Int, used: Int): Unit =
          super.cutKv(cache, keep, drop, used)
          if cuts.incrementAndGet() == 1 then
            // The future changes after the in-place move and before retirement sees its failure.
            first.result.cancel(false): Unit
            throw IllegalStateException("injected after moving KV")
      Using.resource(backend) { b =>
        val model = Transformer(b, file, maxBatch = 4)
        first.result.whenComplete((_, _) => inbox.put(Command.Generate(next)))
        next.result.whenComplete((_, _) => inbox.put(Command.Shutdown))
        inbox.put(Command.Generate(first))
        run(Scheduler(model, None, None, None, None,
          options.copy(contextSize = prompt.length, pastContext = true, pagesOut = Some(false)),
          false, metrics, Set.empty, inbox))
        assert(first.result.isCancelled)
        assertEquals(cuts.get(), 1)
        assertEquals(next.result.join().map(_.cachedTokens), Right(0))
      }
    }
  }

  test("overlong forget-mode prompts settle in tiny contexts") {
    SlidingWindowFixture.modelFile(67, everywhere = true, assistant = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 4)
        val tokenizer = Tokenizer.fromGguf(file)
        val outcomes = (1 to 5).map { context =>
          val metrics = Metrics()
          val inbox = LinkedBlockingQueue[Command]()
          val request = job(tokenizer, metrics, SlidingWindowFixture.tokens(6, 0), 1)
          // Settle the future and stop the scheduler if an admitted job never advances.
          request.result.orTimeout(3, TimeUnit.SECONDS).whenComplete((_, _) => inbox.put(Command.Shutdown))
          inbox.put(Command.Generate(request))
          run(Scheduler(model, None, None, None, None,
            options.copy(contextSize = context, pastContext = true, pagesOut = Some(false)),
            false, metrics, Set.empty, inbox))
          context -> Try(request.result.join())
        }
        val failed = outcomes.filterNot(_._2.toOption.exists {
          case Right(result) => result.completionTokens == 1
          case Left(Rejection.ContextOverflow(_, _)) => true
          case _ => false
        })
        assert(failed.isEmpty, failed)
      }
    }
  }

  test("a recycled media number invalidates the old image prefix") {
    SlidingWindowFixture.modelFile(67, family = "gemma3", independent = true, assistant = true) { file =>
      SlidingWindowFixture.gemmaProjector { projector =>
        Using.resource(CpuBackend()) { cpu =>
          val model = Transformer(cpu, file, maxBatch = 8)
          val tokenizer = Tokenizer.fromGguf(file)
          val vision = Gemma3Vision(projector)
          val encoder = PromptEncoder("gemma3", tokenizer, None, Some(vision), None, false, 0)
          val metrics = Metrics()
          val inbox = LinkedBlockingQueue[Command]()
          val before = Input.tokens(Array(1, 2))

          def picture(rgb: Int): Job =
            val pixel = new java.awt.image.BufferedImage(1, 1, java.awt.image.BufferedImage.TYPE_INT_RGB)
            pixel.setRGB(0, 0, rgb)
            val png = new java.io.ByteArrayOutputStream()
            assert(javax.imageio.ImageIO.write(pixel, "png", png))
            val media = encoder.bare(Seq(png.toByteArray)).fold(r => fail(r.toString), identity)
            assert(media.sources.nonEmpty)
            val encoded = media.copy(inputs = before ++ media.inputs ++ Array(Input.token(3)))
            val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 1, pastEnd = true)
            Job(request, encoded, _ => (), metrics, tokenizer)

          val first = picture(0xff0000)
          // Jump to the last allocation before wrap, leaving the first job's encoded inputs live.
          classOf[PromptEncoder].getDeclaredFields.find(_.getName == "nextNumber").foreach { counter =>
            counter.setAccessible(true)
            counter.setInt(encoder, SourceId.Count - 1)
          }
          val next = picture(0x0000ff)
          first.result.whenComplete((_, _) => inbox.put(Command.Generate(next)))
          next.result.whenComplete((_, _) => inbox.put(Command.Shutdown))
          inbox.put(Command.Generate(first))
          run(Scheduler(model, None, Some(vision.encoder(cpu)), None, None,
            options, false, metrics, Set.empty, inbox))
          assert(first.result.join().isRight)
          val completed = next.result.join().fold(r => fail(r.toString), identity)
          assert(completed.cachedTokens <= before.length, completed.cachedTokens)
        }
      }
    }
  }

  test("cache room preserves bidirectional image blocks during prefill and cuts") {
    SlidingWindowFixture.modelFile(67, everywhere = true, family = "gemma3", independent = true, assistant = true) { file =>
      val edits = scala.collection.mutable.ArrayBuffer.empty[(Int, Int)]
      val imageSpans = scala.collection.mutable.ArrayBuffer.empty[Int]
      val backend = new CpuBackend():
        override def cutKv(cache: KvCache, keep: Int, drop: Int, used: Int): Unit =
          edits += ((keep, keep + drop))
          super.cutKv(cache, keep, drop, used)
        override def kvStore(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf): Unit =
          if layer == 0 && !span.causal then imageSpans += span.n
          super.kvStore(cache, layer, span, k, v)
      Using.resource(backend) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 8)
        val tokenizer = Tokenizer.fromGguf(file)
        assert(model.config.cutsRows)
        val source = SourceId(1, Reading.Together)
        val image = PreparedImage(Image(1, 1, Array[Byte](0, 0, 0)), 2, 2, "four image rows")
        val eyes = new ImageEncoder:
          def encode(image: PreparedImage): Array[Float] = Array.fill(image.tokens * model.config.inputWidth)(0.5f)
        val start = Array(Input.token(1))
        val end = start.length + image.tokens
        val inputs = start ++ Array.tabulate(image.tokens)(Input.row(source, _)) ++ Input.tokens(Array(2, 3, 4))
        val firstEdits = Seq(inputs, inputs :+ Input.token(5)).flatMap { prompt =>
          edits.clear()
          val metrics = Metrics()
          val inbox = LinkedBlockingQueue[Command]()
          val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 1, pastEnd = true)
          val completion = Job(request, Encoded(prompt, Seq(source -> Prepared.Picture(image, 0))), _ => (), metrics, tokenizer)
          completion.result.orTimeout(3, TimeUnit.SECONDS).whenComplete((_, _) => inbox.put(Command.Shutdown))
          inbox.put(Command.Generate(completion))
          run(Scheduler(model, None, Some(eyes), None, None,
            options.copy(contextSize = inputs.length, pastContext = true, pagesOut = Some(false)),
            false, metrics, Set.empty, inbox))
          completion.result.join() match
            case Right(result) => assert(result.completionTokens == 1 || result.finish == FinishReason.Context, result)
            case Left(Rejection.ContextOverflow(_, _)) | Left(Rejection.PassOverflow(_, _)) => ()
            case Left(reason) => fail(reason.toString)
          edits.headOption
        }
        val partial = firstEdits.filter { (from, until) =>
          from < end && until > start.length && (from > start.length || until < end)
        }
        assert(partial.isEmpty && imageSpans.forall(_ == image.tokens), clues(partial, imageSpans))
      }
    }
  }

  test("two serving lanes share the host paging budget") {
    // SessionCache reads the budget once at initialization. The probe starts with its own environment.
    final class HostPagingProbe:
      def main(args: Array[String]): Unit =
        SlidingWindowFixture.modelFile(67, everywhere = true, trained = 3072, assistant = true) { file =>
          val stores = scala.collection.mutable.ArrayBuffer.empty[KvOut[CpuBackend.Kv, Array[Float]]]
          var peak = Vector.empty[Long]
          val backend = new CpuBackend():
            override def outKv(layout: KvLayout): KvOut[KvCache, Buf] =
              val out = super.outKv(layout)
              stores += out
              out
            override def passed(sequences: Int, rows: Int, nanos: Long): Unit =
              val held = stores.iterator.map(_.hostBytes).toVector
              if sequences == 2 && held.size == 2 && held.forall(_ > 0) && held.sum > peak.sum then peak = held
          Using.resource(backend) { cpu =>
            val model = Transformer(cpu, file, maxBatch = 64)
            val tokenizer = Tokenizer.fromGguf(file)
            val metrics = Metrics()
            val inbox = LinkedBlockingQueue[Command]()
            // Keep the first lane decoding while the second reads enough of its prompt to page out.
            val tokens = 128
            val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = tokens, pastEnd = true)
            val jobs = Seq(1, 2).map { seed =>
              val prompt = Input.tokens(SlidingWindowFixture.tokens(2816, seed))
              Job(request, Encoded(prompt, Nil), _ => (), metrics, tokenizer)
            }
            jobs.foreach(j => inbox.put(Command.Generate(j)))
            CompletableFuture.allOf(jobs.map(_.result)*).orTimeout(45, TimeUnit.SECONDS).whenComplete((_, _) => inbox.put(Command.Shutdown))
            // Nothing says what becomes of the oldest pages: by default they go out and can come back.
            val scheduler = Scheduler(model, None, None, None, None,
              EngineOptions(device = Device.Cpu, contextSize = 320, parallel = 2, pastContext = true),
              false, metrics, Set.empty, inbox)
            scheduler.run()
            jobs.foreach { j =>
              val result = j.result.join().map(_.completionTokens)
              Predef.assert(result == Right(tokens), s"lane completion: $result")
            }
            Predef.assert(stores.size == 2 && peak.nonEmpty, "both serving lanes must hold pages out during a shared pass")
            // Allow a full page across all layers from one in-flight paging step.
            val step = model.cacheBytes(scallama.backend.KvPool.Rows)
            val budget = 1L << 20
            Predef.assert(peak.sum <= budget + step,
              s"two lanes held ${peak.sum} host bytes (${peak.mkString(" + ")}, budget $budget plus one page of $step bytes)")
          }
        }

    import java.nio.file.Files
    val output = Files.createTempFile("scallama-host-paging", ".log")
    try
      val builder = Fixtures.testJvm(classOf[HostPagingProbe].getName)
      // Instance main methods are a preview feature on Java 22 through 24.
      builder.command().add(1, "--enable-preview")
      builder.command().add(1, "--add-modules=jdk.incubator.vector")
      builder.environment().put("SCALLAMA_PAGE_HOST_MB", "1")
      val child = builder.redirectOutput(output.toFile).start()
      try
        assertWaited(child.waitFor(60, TimeUnit.SECONDS), "host paging probe timed out")
        assertEquals(child.exitValue(), 0, Files.readString(output))
      finally if child.isAlive then child.destroyForcibly().waitFor(): Unit
    finally Files.delete(output)
  }

  test("an expired queue lease never attempts another slot allocation") {
    SlidingWindowFixture.modelFile(66, everywhere = true, assistant = true) { file =>
      val backend = ShortSlot(_ => false)
      Using.resource(backend) { b =>
        val model = Transformer(b, file, maxBatch = 4)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val clock = java.util.concurrent.atomic.AtomicLong()
        val limits = ServingLimits.resolve(64L << 20, Map.empty).copy(queueSeconds = 1)
        val queue = WorkQueue(limits, clock.get, (_, _) => () => ())
        val tokenizer = Tokenizer.fromGguf(file)
        val active = job(tokenizer, metrics, Array(1, 2), 1)
        val expired = job(tokenizer, metrics, Array(3, 4), 1)
        inbox.add(Command.Generate(active))
        queue.offer(inbox, Command.Generate(expired))
        clock.set(TimeUnit.SECONDS.toNanos(1))
        active.result.thenRun(() => inbox.put(Command.Shutdown))
        run(Scheduler(model, None, None, None, None, options.copy(parallel = 2), false, metrics, Set.empty, inbox))
        assertEquals(expired.result.join(), Left(Rejection.QueueTimeout))
        assertEquals(b.attempts.get(), 1)
      }
    }
  }

  test("a cancelled waiting request releases its lease before the alarm") {
    SlidingWindowFixture.modelFile(66, everywhere = true, assistant = true) { file =>
      val clock = () => 0L
      val scope = WorkScope(TimeUnit.SECONDS.toNanos(2), clock)
      val released = AtomicInteger()
      val backend = new CpuBackend():
        override def passed(sequences: Int, rows: Int, nanos: Long): Unit = scope.stop(CancelReason.PeerGone)
      Using.resource(backend) { b =>
        val model = Transformer(b, file, maxBatch = 4)
        val metrics = Metrics()
        val tokenizer = Tokenizer.fromGguf(file)
        val inbox = LinkedBlockingQueue[Command]()
        val limits = ServingLimits.resolve(64L << 20, Map.empty).copy(queuedCommands = 1, queueSeconds = 1)
        val queue = WorkQueue(limits, clock, (_, _) => () => ())
        val active = job(tokenizer, metrics, Array(1, 2), tokens = 3)
        inbox.add(Command.Generate(active))
        // Keep caller withdrawal out of this schedule. The scope is stopped after the first
        // pass, when the lease is in the scheduler's FIFO and the active job still owns the slot.
        scope.run {
          ResponseMemory.withClaim(() => () => { released.incrementAndGet(); () }) {
            val waiting = job(tokenizer, metrics, Array(3, 4), tokens = 1)
            assert(queue.offer(inbox, Command.Generate(waiting)).isDefined)
          }
        }
        active.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        run(Scheduler(model, None, None, None, None, options.copy(parallel = 1), false, metrics, Set.empty, inbox))

        val releasedBeforeRetry = released.get()
        val next = queue.offer(inbox, Command.Generate(job(tokenizer, metrics, Array(5, 6), tokens = 1)))
        next.foreach(_.abandon(Rejection.Closed))
        assertEquals((releasedBeforeRetry, next.isDefined), (1, true))
      }
    }
  }

  test("encoder runtime OOM publishes failed before releasing its batch") {
    val inbox = LinkedBlockingQueue[Command]()
    val failed = AtomicBoolean()
    val replies = Vector.fill(2)(new CompletableFuture[Either[Rejection, Seq[Embedding]]])
    val states = replies.map(_.thenApply(_ => failed.get()))
    replies.foreach(r => inbox.add(Command.Encode(Seq(Array(1)), r)))
    inbox.add(Command.Shutdown)
    val oom = OutOfMemoryError("pass")
    try
      EncoderWorker.run(inbox, 2, _ => throw oom, () => failed.set(true))
      fail("encoder recovered from runtime OOM")
    catch case error: OutOfMemoryError => assert(error eq oom)
    assert(states.forall(_.join()))
    replies.foreach(r => assertEquals(r.join(), Left(Rejection.Closed)))
  }

  test("fatal retirement during batch preparation leaves later lanes untouched") {
    SlidingWindowFixture.modelFile(67, everywhere = true, assistant = true) { file =>
      val backend = new CpuBackend():
        override def cutKv(cache: KvCache, keep: Int, drop: Int, used: Int): Unit = throw IllegalStateException("cut")
      Using.resource(backend) { b =>
        val model = Transformer(b, file, maxBatch = 4)
        val metrics = Metrics()
        val tokenizer = Tokenizer.fromGguf(file)
        val inbox = LinkedBlockingQueue[Command]()
        val prefix = SlidingWindowFixture.tokens(23, 0)
        val prime = job(tokenizer, metrics, prefix, 0)
        val first = job(tokenizer, metrics, prefix ++ Array(5, 6, 7, 8), 32)
        val later = job(tokenizer, metrics, Array(1, 2, 3, 4), 1)
        prime.result.thenRun(() => { inbox.put(Command.Generate(first)); inbox.put(Command.Generate(later)) })
        inbox.put(Command.Generate(prime))
        val scheduler = Scheduler(model, None, None, None, None,
          options.copy(parallel = 2, contextSize = 24, pastContext = true, pagesOut = Some(false)), false,
          metrics, Set.empty, inbox, retirement = j => if j eq first then throw CudaError("reset", terminal = true))
        intercept[CudaError](run(scheduler))
        assertEquals(later.pending.length, 4)
        assertEquals(later.result.join(), Left(Rejection.Closed))
      }
    }
  }

  test("a prompt's blocks are read in the prefill pass, whose kernels their rows need") {
    SlidingWindowFixture.modelFile(51, everywhere = true, assistant = true) { file =>
      val seen = ArrayBuffer.empty[StablePass]
      val backend = new CpuBackend():
        override def stablePass[A](pass: StablePass)(run: => A): A =
          seen += pass
          run
      Using.resource(backend) { backend =>
        val model = Transformer(backend, file, maxBatch = 4)
        Using.resource(model.newSession(64))(session => model.evalPromptBlock(Seq(session -> Input.tokens(Array(1))), 1, None, () => ()))
      }
      assert(seen.contains(StablePass.Prefill), seen)
    }
  }

  /** A backend that lets the session be made, then refuses the checkpoint's memory. */
  private final class MemoryFaults(real: Backend, second: CudaError) extends AutoCloseable:
    private val allocations = new AtomicInteger
    val backend: Backend = Proxy.newProxyInstance(classOf[Backend].getClassLoader, Array(classOf[Backend]), (_, method, args) =>
      if method.getName == "memory" && allocations.incrementAndGet() == 2 then throw second
      try method.invoke(real, Option(args).getOrElse(Array.empty[AnyRef])*)
      catch case e: InvocationTargetException => throw e.getCause
    ).asInstanceOf[Backend]

    def close(): Unit = real.close()
