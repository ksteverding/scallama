package scallama

import scallama.Fixtures.ok
import scallama.backend.{CpuBackend, GrownKv, KvLayout}
import scallama.cuda.{CudaBackend, CudaError, DeviceBudget}
import scallama.model.{Input, SessionCache, SlidingWindowFixture, Transformer}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import scala.util.Using

/** Slots are made as requests come, until memory ends; the scratch of a long prompt is made
  * later. A pass that then finds no memory takes that of a slot nobody is using.
  */
class SlotPressureSuite extends munit.FunSuite:
  // The default 30 s are too short on slow cards: 34 to 48 s on a GTX 1650 and a Tesla P100 (11 Dec).
  override val munitTimeout = scala.concurrent.duration.Duration(5, "min")
  test("an allocation that finds no memory is given an unused slot's, and the next request is answered as before") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda)
    val budget = DeviceBudget()
    budget.withBackend { gpu =>
      val gguf      = Fixtures.quantized.get
      val model     = Transformer(gpu, gguf, maxBatch = 64)
      val tokenizer = Tokenizer.fromGguf(gguf)
      val options   = EngineOptions(contextSize = 256, parallel = 2)
      val metrics   = Metrics()
      val inbox     = new LinkedBlockingQueue[Command]
      def job(text: String, count: Int): Job =
        val request = CompletionRequest(Prompt.Raw(text), SamplingParams.Greedy, maxTokens = count, pastEnd = true)
        Job(request, Encoded(Input.tokens(tokenizer.bos.toArray ++ tokenizer.encode(text)), Nil), _ => (), metrics, tokenizer)
      def after(job: Job)(commands: Command*): Unit =
        job.result.whenComplete((_, _) => commands.foreach(inbox.add)): Unit

      val question = "The capital of France is"
      val first    = job(question, 8)
      val beside   = job("The largest ocean is", 8)
      val again    = job(question, 8)
      val checked  = new CompletableFuture[Either[Rejection, Unit]]
      val pressure = Command.Aside(() => {
        assertEquals(metrics.occupancy.active, 0)
        assertEquals(metrics.occupancy.slotsCreated, 2)
        val used = budget.used
        // More than any card has: the driver refuses it, and the scheduler is asked for memory.
        val error = intercept[CudaError](gpu.kvCache(Int.MaxValue, Seq(1024)))
        assert(error.getMessage.contains("out of GPU memory"), error.getMessage)
        assert(budget.used < used, "no slot's memory came back")
      }, checked, changesTuning = false)

      // The two arrive together, so each gets a slot of its own.
      inbox.put(Command.Generate(first))
      inbox.put(Command.Generate(beside))
      CompletableFuture.allOf(first.result, beside.result).whenComplete((_, _) => { inbox.add(pressure); inbox.add(Command.Generate(again)): Unit }): Unit
      after(again)(Command.Shutdown)
      Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox).run()

      checked.join().ok
      assertEquals(metrics.occupancy.slotsCreated, 1)
      assertEquals(again.result.join().ok.text, first.result.join().ok.text)
      assertEquals(again.result.join().ok.completionTokens, 8)
    }
  }

  test("a resumed prompt reports the rows it needs against the rows the cache holds") {
    SlidingWindowFixture.modelFile(44, everywhere = true, trained = 2048) { file =>
      val model   = Transformer(CpuBackend(), file)
      val session = model.newSession(1024, paged = false, first = 8, cuts = true, pages = false)
      val prompt  = SlidingWindowFixture.tokens(1600, 0)
      prompt.grouped(8).foreach { part =>
        assert(session.room(part.length), s"at ${session.position}")
        session.eval(Input.tokens(part)): Unit
      }
      assertEquals(session.position, 1600)
      assert(session.cutAway > 0)
      val full = session.overflow(1600).getOrElse(fail("the resumed prompt was not reported as too long"))
      assertEquals(full.needed, 1600 + 1600 - session.cutAway)
      assertEquals(full.available, 1024)
    }
  }

  test("a refused KV growth rejects just that prompt before the shared pass") {
    val first = SessionCache.First
    val context = first + 16
    SlidingWindowFixture.modelFile(44, everywhere = true, trained = context, assistant = true) { file =>
      val growth = new java.util.concurrent.atomic.AtomicInteger
      val backend = new CpuBackend():
        override def grownKv(cache: KvCache, wanted: Seq[KvLayout], rows: Int): GrownKv[KvCache] =
          growth.incrementAndGet()
          GrownKv(cache, None)
      Using.resource(backend) { b =>
        val model = Transformer(b, file, maxBatch = Math.ceilDiv(first + 4, 4))
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val tokenizer = Tokenizer.fromGguf(file)
        def ask(size: Int) =
          val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, 3, pastEnd = true)
          Job(request, Encoded(Input.tokens(SlidingWindowFixture.tokens(size, 1)), Nil), _ => (), metrics, tokenizer)
        val long = ask(first + 1)
        val short = ask(2)
        Seq(long, short).foreach(j => inbox.put(Command.Generate(j)))
        CompletableFuture.allOf(long.result, short.result).thenRun(() => inbox.put(Command.Shutdown))
        Scheduler(model, None, None, None, None, EngineOptions(device = Device.Cpu, contextSize = context, parallel = 2),
          false, metrics, Set.empty, inbox).run()
        assertEquals(growth.get, 1)
        assertEquals(long.result.join(), Left(Rejection.ContextOverflow(first + 1, first)))
        assertEquals(short.result.join().map(r => (r.finish, r.completionTokens)), Right(FinishReason.Length -> 3))
      }
    }
  }

  test("a competing allocation turns away only the long prompt while two answers continue") {
    turnedAwayByItself((_, budget) => budget.leave(4L << 20))
  }

  test("when the engine's caches exhaust its budget, only the long prompt is turned away") {
    turnedAwayByItself { (gpu, budget) =>
      budget.leave(32L << 20)
      // Allocate exactly as another slot would. A refusal can reclaim excess
      // scratch, but must preserve the operands the two answers still need.
      def fill(positions: Int): Unit =
        def cache() =
          try Some(gpu.kvCache(positions, Seq(1024)))
          catch case error: CudaError if error.outOfMemory => None
        Iterator.continually(cache()).takeWhile(_.isDefined).foreach(_ => ())
      Seq(1 << 11, 1 << 9).foreach(fill)
    }
  }

  private def turnedAwayByItself(press: (CudaBackend, DeviceBudget) => Unit): Unit =
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda)
    val budget = DeviceBudget()
    budget.withBackend { gpu =>
      val gguf      = Fixtures.quantized.get
      val model     = Transformer(gpu, gguf, maxBatch = 64)
      val tokenizer = Tokenizer.fromGguf(gguf)
      val first     = SessionCache.First
      val options   = EngineOptions(contextSize = 4 * first, parallel = 2)
      val metrics   = Metrics()
      val inbox     = new LinkedBlockingQueue[Command]
      def job(length: Int, count: Int, seed: Int, onText: String => Unit = _ => ()): Job =
        val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = count, pastEnd = true)
        Job(request, Encoded(Input.tokens(Array.tabulate(length)(i => 1000 + (seed + 7 * i) % 5000)), Nil), piece => onText(piece.text), metrics, tokenizer)

      // Both slots are active. Neither is available for the scheduler to reclaim.
      val filled = new CompletableFuture[Either[Rejection, Unit]]
      val pressure = Command.Aside(() => {
        assertEquals(metrics.occupancy.active, 2)
        assert(budget.used > 0L, "the model must be in the bounded arena")
        press(gpu, budget)
        val step = model.cacheBytes(first + SessionCache.Least) - model.cacheBytes(first)
        val error = intercept[CudaError](gpu.kvCache((step / (4 * 1024)).toInt, Seq(1024)))
        assert(error.outOfMemory, error.getMessage)
      }, filled, changesTuning = false)
      val long    = job(first + first / 4, 8, 3)
      val started = new java.util.concurrent.atomic.AtomicBoolean
      // A long answer that stays within the cache it has, and a short one whose slot the long prompt takes.
      val going   = job(first - 600, 500, 1, _ => if !started.getAndSet(true) then { inbox.add(pressure); inbox.add(Command.Generate(long)): Unit })
      val beside  = job(16, 300, 2)
      inbox.put(Command.Generate(going))
      inbox.put(Command.Generate(beside))
      CompletableFuture.allOf(going.result, long.result).whenComplete((_, _) => inbox.add(Command.Shutdown): Unit): Unit
      Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox).run()

      filled.join().ok
      assertEquals(long.result.join(), Left(Rejection.ContextOverflow(first + first / 4, first)))
      assertEquals(going.result.join().ok.completionTokens, 500)
      assertEquals(beside.result.join().ok.completionTokens, 300)
    }
