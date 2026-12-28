package scallama

import scallama.Fixtures.ok
import scallama.backend.{CpuBackend, GrownKv, KvLayout, KvPages, MemoryUse}
import scallama.cuda.{CudaBackend, CudaError, DeviceBudget}
import scallama.gguf.GgufFile
import scallama.model.{DensePlacement, Input, SessionCache, SlidingWindowFixture, Transformer}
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
        assertEquals(long.result.join(), Left(Rejection.NoCapacity(s"no memory to grow the cache beyond $first positions for a prompt of ${first + 1} tokens")))
        assertEquals(short.result.join().map(r => (r.finish, r.completionTokens)), Right(FinishReason.Length -> 3))
      }
    }
  }

  test("a stream whose prompt begins early takes no memory that another request needs") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda)
    val budget = DeviceBudget()
    budget.withBackend { gpu =>
      val gguf      = Fixtures.quantized.get
      val model     = Transformer(gpu, gguf, maxBatch = 256)
      val tokenizer = Tokenizer.fromGguf(gguf)
      val metrics   = Metrics()
      val inbox     = new LinkedBlockingQueue[Command]
      val ring      = OutputHandover(64, 1L << 20, () => ())
      def job(length: Int, seed: Int): Job =
        val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 2, pastEnd = true)
        Job(request, Encoded(Input.tokens(Array.tabulate(length)(i => 1000 + (seed + 7 * i) % 5000)), Nil), _ => (), metrics, tokenizer)
      val short = job(2000, 1)
      val long  = ring.reading(_ => ())(job(5000, 2))
      inbox.put(Command.Generate(short))
      inbox.put(Command.Generate(long))
      CompletableFuture.allOf(short.result, long.result).whenComplete((_, _) => inbox.add(Command.Shutdown): Unit): Unit
      // The two need 7,000 rows. The long prompt can have the short one's when that is answered.
      budget.leave(model.cacheBytes(6500))
      Scheduler(model, None, None, None, None, EngineOptions(contextSize = 6144, parallel = 2), true, metrics, Set.empty, inbox).run()
      assertEquals(short.result.join().ok.completionTokens, 2)
      assertEquals(long.result.join().ok.completionTokens, 2)
      assert(ring.opened)
    }
  }

  test("a stream's status waits until the memory there is holds every prompt that is being read") {
    val page = KvPages.BlockSize
    SlidingWindowFixture.modelFile(37, everywhere = true, trained = 8 * page, assistant = true) { file =>
      // The two prompts take two pages and five.
      for pages <- Seq(7, 6) do
        val ring = OutputHandover(64, 1L << 20, () => ())
        val seen = scala.collection.mutable.ArrayBuffer.empty[(Int, Boolean)]
        val backend = new CpuBackend():
          private val caches = scala.collection.mutable.ArrayBuffer.empty[(KvCache, Long)]
          override def pagedKvCache(layout: KvLayout): KvCache =
            val cache = super.pagedKvCache(layout)
            caches += cache -> pages * kvCacheBytes(page, layout.layers.map(_.width))
            cache
          override def deviceMemory: Option[MemoryUse] =
            caches.headOption.map((_, all) => MemoryUse(all - physicalKvBytes(caches.map(_._1).toSeq), all))
          override def passed(sequences: Int, rows: Int, nanos: Long): Unit = seen += sequences -> ring.opened
        val model = Transformer(backend, file, maxBatch = 8)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        def job(length: Int, seed: Int) =
          val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, 1, pastEnd = true)
          Job(request, Encoded(Input.tokens(SlidingWindowFixture.tokens(length, seed)), Nil), _ => (), metrics, Tokenizer.fromGguf(file))
        val short = job(2 * page, 1)
        val long  = ring.reading(_ => ())(job(5 * page, 2))
        Seq(short, long).foreach(j => inbox.put(Command.Generate(j)))
        CompletableFuture.allOf(short.result, long.result).whenComplete((_, _) => inbox.add(Command.Shutdown): Unit): Unit
        Scheduler(model, None, None, None, None, EngineOptions(device = Device.Cpu, contextSize = 8 * page, parallel = 2),
          true, metrics, Set.empty, inbox).run()
        assert(long.result.join().isRight && short.result.join().isRight)
        // Once the short prompt is answered, its pages count as memory the long one can have.
        val (together, alone) = seen.toSeq.partition(_._1 == 2)
        assert(together.nonEmpty && together.forall(_._2 == (pages == 7)), s"$pages pages: $seen")
        assert(alone.sizeIs > 1 && alone.forall(_._2), s"$pages pages: $seen")
    }
  }

  test("a failed page reservation propagates a terminal error found during rollback") {
    SlidingWindowFixture.modelFile(37, everywhere = true, trained = 64, assistant = true) { file =>
      val error = CudaError("no page", outOfMemory = true)
      error.addSuppressed(CudaError("device lost", terminal = true))
      val backend = new CpuBackend():
        override def prepareKvAppend(cache: KvCache, from: Int, until: Int, optional: Boolean): Unit = throw error
      Using.resource(backend) { b =>
        val model = Transformer(b, file, maxBatch = 8)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, 1, pastEnd = true)
        val job = Job(request, Encoded(Input.tokens(Array(1, 2)), Nil), _ => (), metrics, Tokenizer.fromGguf(file))
        inbox.put(Command.Generate(job))
        job.result.whenComplete((_, _) => inbox.put(Command.Shutdown))
        val scheduler = Scheduler(model, None, None, None, None, EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 2),
          true, metrics, Set.empty, inbox)
        assert(intercept[CudaError](scheduler.run()) eq error)
        assertEquals(job.result.join(), Left(Rejection.Closed))
      }
    }
  }

  test("a stream whose pages cannot be had is refused before its status is sent") {
    SlidingWindowFixture.modelFile(37, everywhere = true, trained = 64, assistant = true) { file =>
      // Free memory is a reading of a moment ago: the pages can be gone although it holds the prompt.
      for free <- Seq(0L, 1L << 40) do
        val ring = OutputHandover(64, 1L << 20, () => ())
        val asked = java.util.concurrent.atomic.AtomicInteger()
        val backend = new CpuBackend():
          override def deviceMemory: Option[MemoryUse] = Some(MemoryUse(free, 1L << 40))
          override def prepareKvAppend(cache: KvCache, from: Int, until: Int, optional: Boolean): Unit =
            asked.incrementAndGet()
            throw CudaError("no page", outOfMemory = true)
        val model = Transformer(backend, file, maxBatch = 8)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, 1, pastEnd = true)
        // The whole prompt is one piece.
        val job = ring.reading(_ => ())(Job(request, Encoded(Input.tokens(SlidingWindowFixture.tokens(4, 1)), Nil), _ => (),
          metrics, Tokenizer.fromGguf(file)))
        inbox.put(Command.Generate(job))
        job.result.whenComplete((_, _) => inbox.add(Command.Shutdown): Unit): Unit
        Scheduler(model, None, None, None, None, EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 2),
          true, metrics, Set.empty, inbox).run()
        assert(asked.get > 0 && scala.util.Try(job.result.join()).toEither.forall(_.isLeft), s"$free bytes free")
        assert(!ring.opened, s"the status went out before the pages were there, $free bytes free")
    }
  }

  test("a stream that waits for the pages of a common prefix has its status and outlives its work time") {
    val page = KvPages.BlockSize
    SlidingWindowFixture.modelFile(37, everywhere = true, trained = 8 * page, assistant = true) { file =>
      // What the caches can have counts, and not what the driver has left beside it.
      for free <- Seq(0L, 1L << 40) do
        val now = java.util.concurrent.atomic.AtomicLong()
        val second = 1000000000L
        val rings = Seq.fill(2)(OutputHandover(64, 1L << 20, () => ()))
        val seen = scala.collection.mutable.ArrayBuffer.empty[Seq[Boolean]]
        val backend = new CpuBackend():
          override def deviceMemory: Option[MemoryUse] = Some(MemoryUse(0L, 1L << 40))
          override private[scallama] def freeForKv = Some(free)
          // One page of the prefix takes eight passes, and so longer than the work time.
          override def passed(sequences: Int, rows: Int, nanos: Long): Unit =
            now.addAndGet(50 * second)
            seen += rings.map(_.opened)
        val model = Transformer(backend, file, maxBatch = 8, longPasses = Some(false))
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val prefix = SlidingWindowFixture.tokens(3 * page, 1)
        val jobs = rings.zipWithIndex.map { (ring, i) =>
          val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, 1, pastEnd = true)
          val made = CompletableFuture[Job]()
          WorkScope(300 * second, now.get).run(ring.reading(_ => ())(made.complete(
            Job(request, Encoded(Input.tokens(prefix ++ SlidingWindowFixture.tokens(4, 5 + i)), Nil), _ => (), metrics, Tokenizer.fromGguf(file))): Unit))
          made.join()
        }
        jobs.foreach(j => inbox.put(Command.Generate(j)))
        CompletableFuture.allOf(jobs.map(_.result)*).whenComplete((_, _) => inbox.add(Command.Shutdown): Unit): Unit
        Scheduler(model, None, None, None, None, EngineOptions(device = Device.Cpu, contextSize = 8 * page, parallel = 2),
          true, metrics, Set.empty, inbox).run()
        assertEquals(seen.head, Seq.fill(2)(free > 0), s"$free bytes free")
        assertEquals(jobs.map(_.result.join().ok.cachedTokens), Seq(0, 3 * page))
        assert(rings.forall(_.opened) && now.get > 1000 * second, s"${rings.map(_.opened)} after ${now.get / second} s")
    }
  }

  test("the status of a stream on a split model waits for host memory") {
    val page = KvPages.BlockSize
    SlidingWindowFixture.modelFile(37, everywhere = true, trained = 8 * page, assistant = true) { file =>
      val asked = scala.collection.mutable.ArrayBuffer.empty[Long]
      def atFirstPass(room: Long => Boolean): Boolean =
        val ring = OutputHandover(64, 1L << 20, () => ())
        val seen = scala.collection.mutable.ArrayBuffer.empty[Boolean]
        val backend = new CpuBackend():
          override private[scallama] def splitting = true
          override private[scallama] def densePlacement(f: GgufFile) = Some(DensePlacement(1, CpuBackend(), None, "split", hostRoom = room))
          override def passed(sequences: Int, rows: Int, nanos: Long): Unit = seen += ring.opened
        val model = Transformer(backend, file, maxBatch = 8)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, 1, pastEnd = true)
        val job = ring.reading(_ => ())(Job(request, Encoded(Input.tokens(SlidingWindowFixture.tokens(5 * page, 1)), Nil), _ => (),
          metrics, Tokenizer.fromGguf(file)))
        inbox.put(Command.Generate(job))
        job.result.whenComplete((_, _) => inbox.add(Command.Shutdown): Unit): Unit
        Scheduler(model, None, None, None, None, EngineOptions(device = Device.Cpu, contextSize = 8 * page, parallel = 2),
          true, metrics, Set.empty, inbox).run()
        assertEquals(job.result.join().ok.completionTokens, 1)
        assert(seen.sizeIs > 1 && ring.opened)
        seen.head
      // Five pages of 64 rows, with eight keys and eight values in floats per row.
      val bytes = 5L * 64 * (8 + 8) * 4
      assert(atFirstPass { n => asked += n; n <= bytes })
      assertEquals(asked.max, bytes)
      assert(!atFirstPass(_ <= bytes - 1))
    }
  }

  test("with a draft model, too, a stream's status waits for the memory of its whole prompt") {
    val length = SessionCache.First + 1
    SlidingWindowFixture.modelFile(37, everywhere = true, trained = 2 * length, assistant = true) { file =>
      for free <- Seq(0L, 1L << 40) do
        val ring = OutputHandover(64, 1L << 20, () => ())
        val backend = new CpuBackend():
          override def deviceMemory: Option[MemoryUse] = Some(MemoryUse(free, 1L << 40))
        val model = Transformer(backend, file, maxBatch = 1024)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, 2, pastEnd = true)
        val job = ring.reading(_ => ())(Job(request, Encoded(Input.tokens(SlidingWindowFixture.tokens(length, 1)), Nil), _ => (),
          metrics, Tokenizer.fromGguf(file)))
        inbox.put(Command.Generate(job))
        job.result.whenComplete((_, _) => inbox.add(Command.Shutdown): Unit): Unit
        Scheduler(model, Some(model.newSession(2 * length)), None, None, None, EngineOptions(device = Device.Cpu, contextSize = 2 * length),
          false, metrics, Set.empty, inbox).run()
        assertEquals(job.result.join().ok.completionTokens, 2)
        assertEquals(ring.opened, free > 0)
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
      assertEquals(long.result.join(), Left(Rejection.NoCapacity(s"no memory to grow the cache beyond $first positions for a prompt of ${first + first / 4} tokens")))
      assertEquals(going.result.join().ok.completionTokens, 500)
      assertEquals(beside.result.join().ok.completionTokens, 300)
    }
