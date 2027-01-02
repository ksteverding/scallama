package scallama.model

import scallama.{CardSuite, Command, CompletionRequest, Device, Encoded, Engine, EngineOptions, Fixtures, IdleMemory, Job, Metrics, Prompt, Scheduler}
import scallama.backend.{Backend, CpuBackend, GrownKv, KvLayer, KvLayout, KvLost, KvPages, LendingBenefit, PageAllocation, Spilled}
import scallama.cuda.{CudaBackend, CudaError}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import java.util.concurrent.LinkedBlockingQueue
import scala.collection.mutable.ArrayBuffer
import scala.util.Using

/** A session's cache begins small and is enlarged as the sequence grows. What the model
  * computes must not depend on that: the same logits whether the cache was enlarged five
  * times on the way or had all its positions from the first.
  */
class GrowingCacheSuite extends CardSuite:
  import SlidingWindowFixture.*
  // The first CUDA test of a fresh checkout compiles its kernels, which took 43 s on two hosts.
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")

  test("a fresh prompt that fits the reservation can be batched despite the full context's ring lookback") {
    Using.resource(CpuBackend()) { backend =>
      val layout = (n: Int) => KvLayout.windowed(n, Vector(1, 1), Vector(4096, Int.MaxValue))(_ => 256)
      val cache = new SessionCache[backend.type](backend, layout, 5120, paged = false, first = 4096)(Some((_, _, _, _, _) => ()))
      try
        cache.keep(1500)
        assert(cache.passRoom(0, 1500) >= 1500)
        assertEquals(cache.passRoom(4095, 2), 1, "a pass beyond the reservation still observes the lookback")
      finally cache.release()
    }
  }

  /** The logits of every pass of a sequence that fills the context in passes of mixed sizes,
    * goes back to the middle and goes on from there, with a cache that begins at `first`.
    */
  private def walked(backend: Backend, first: Int): Seq[List[Float]] =
    modelFile(23) { file =>
      val model   = Transformer(backend, file, maxBatch = batch)
      val session = model.newSession(context, paged = false, first = first, cuts = false, pages = false)
      def passes(sizes: Seq[Int]) = sizes.map(n => session.eval(Input.tokens(tokens(n, session.position))).toList)
      val there = passes(Seq(1, 1, 3, 1, 4, 1, 1, 9, 1, 2, 1, 16, 1, 1))
      assert(session.reservedPositions >= session.position)
      val back  = session.truncate(session.position / 2)
      there ++ passes(Seq(1, 2, 1, 5, 1)) ++ passes(Seq.fill(context - session.position)(1)) :+ List(back.toFloat)
    }

  test("the processor's backend computes the same with a cache that grew as with a whole one") {
    for first <- Seq(1, 2, 5, 8, 33) do assertEquals(walked(CpuBackend(), first), walked(CpuBackend(), context), s"first $first")
  }

  test("the device computes the same with a cache that grew as with a whole one") {
    assume(Fixtures.hasCuda, "no CUDA device")
    def on(first: Int) = Using.resource(CudaBackend())(walked(_, first))
    val whole = on(context)
    for first <- Seq(1, 5, 33) do assertEquals(on(first), whole, s"first $first")
  }

  test("a cache has memory for what was written and no more than twice that, and none beyond the context") {
    modelFile(5) { file =>
      val model   = Transformer(CpuBackend(), file, maxBatch = batch)
      val session = model.newSession(context, paged = false, first = 2, cuts = false, pages = false)
      assertEquals(session.reservedPositions, 2)
      for _ <- 0 until context do
        assert(session.room(1))
        session.eval(Input.tokens(tokens(1, session.position)))
        assert(session.reservedPositions >= session.position && session.reservedPositions <= Math.max(2, 2 * session.position), session.reservedPositions)
      assertEquals(session.reservedPositions, context)
      assert(!session.room(1))
      intercept[ContextOverflow](session.eval(Input.tokens(tokens(1, 0))))
    }
  }

  test("a layer that is a ring is taken over whole, one that is not by the rows written") {
    val ring = KvLayer(4, 10, 3)
    assertEquals(KvLayout.kept(ring, ring, 500), 10)
    assertEquals(KvLayout.kept(KvLayer(4, 8, Int.MaxValue), KvLayer(4, 16, Int.MaxValue), 6), 6)
    assertEquals(KvLayout.kept(KvLayer(4, 8, 12), KvLayer(4, 11, 12), 8), 8)
    intercept[IllegalArgumentException](KvLayout.kept(KvLayer(4, 16, 3), KvLayer(4, 8, 3), 1))
  }

  test("the engine chooses a context: all of it for one request, a share of half the free memory for several") {
    val bytes   = (positions: Int) => positions * 1000L
    val chosen  = EngineOptions(contextAsFits = true)
    assertEquals(Engine.slotContext(131072, EngineOptions(contextSize = 131072), Some(1L), bytes), 131072) // asked for: as asked
    assertEquals(Engine.slotContext(131072, chosen, Some(1L << 40), bytes), 131072)
    assertEquals(Engine.slotContext(131072, chosen, Some(1L), bytes), 131072) // one request: as far as memory takes it
    assertEquals(Engine.slotContext(131072, chosen.copy(parallel = 4), Some(8L * 20000 * 1000), bytes), 19968)
    assertEquals(Engine.slotContext(131072, chosen.copy(parallel = 4), Some(1000L), bytes), 4096) // never less than before
    assertEquals(Engine.slotContext(2048, chosen.copy(parallel = 4), Some(1000L), bytes), 2048)
    assertEquals(Engine.slotContext(131072, chosen, None, bytes), 4096) // a device that does not say what is free
    assertEquals(Engine.cacheBudget(8192, 4, Some(1L << 40), bytes), Engine.CacheBudget((4 * 8192 - 4096) * 1000L, bytes(4096), (4 * 8192 - 4096) * 1000L))
    assertEquals(Engine.cacheBudget(8192, 4, Some(1L << 40), bytes, first = SessionCache.Small),
      Engine.CacheBudget((4 * 8192 - SessionCache.Small) * 1000L, bytes(SessionCache.Small), (4 * 8192 - SessionCache.Small) * 1000L))
    // Shared pages: each slot may need its own whole final page.
    val pageBytes = Some(PageAllocation.single(bytes(KvPages.BlockSize)))
    // Decoded weights, which give their memory back, leave free only growth beyond the first slot's beginning.
    assertEquals(Engine.cacheBudget(8191, 4, Some(1L << 40), bytes, pageBytes), Engine.CacheBudget(4 * bytes(8192), 0L, 4 * bytes(8192) - bytes(4096)))
    assertEquals(Engine.cacheBudget(8191, 4, Some(10_000_000L), bytes, pageBytes), Engine.CacheBudget(5_000_000L, 4 * bytes(8192) - 5_000_000L, 5_000_000L))
    assertEquals(Engine.cacheBudget(131072, 1, Some(10_000_000L), bytes).reserved, 5_000_000L)
    assertEquals(Engine.cacheBudget(2048, 1, None, bytes), Engine.CacheBudget(0L, bytes(2048), 0L))
    assertEquals(Engine.cacheBudget(8192, 1, None, bytes, allocated = bytes(4096)), Engine.CacheBudget(bytes(4096), 0L, bytes(4096)))
    // A backend without growth owns the whole first slot when prefetch is called.
    assertEquals(Engine.cacheBudget(8192, 2, None, bytes, grows = false), Engine.CacheBudget(bytes(8192), bytes(8192), bytes(8192)))
    assertEquals(Engine.cacheBudget(8192, 1, None, bytes, allocated = bytes(8192), grows = false), Engine.CacheBudget(0L, 0L, 0L))
  }

  test("a context that is asked for holds a position at least") {
    intercept[IllegalArgumentException](EngineOptions(contextSize = 0))
    intercept[IllegalArgumentException](EngineOptions(contextSize = -1))
    assertEquals(EngineOptions(contextSize = 0, contextAsFits = true).contextAsFits, true) // the engine chooses: the number is not read
  }

  test("beside lent memory a cache starts at 512 positions and trims back to that size, and stays at 4,096 without it") {
    modelFile(11, everywhere = true, trained = 8192) { file =>
      Using.resource(CpuBackend()) { plain =>
        val session = Transformer(plain, file, maxBatch = 64).newSession(8192)
        try assertEquals(session.reservedPositions, SessionCache.First)
        finally session.release()
      }
      val lending = new CpuBackend():
        override private[scallama] def lendingWorth(bytes: Long) = Some(LendingBenefit(1.0, 1.0))
        override private[scallama] def stowKv(cache: KvCache, rows: Int) = Some(new Spilled[KvLayout, KvCache]:
          def bytes = 0L
          def back(size: KvLayout) = kvCache(size)
          def close() = ())
      Using.resource(lending) { cpu =>
        val session = Transformer(cpu, file, maxBatch = 64).newSession(8192)
        try
          assertEquals(session.reservedPositions, SessionCache.Small)
          session.eval(Input.tokens(tokens(2100, 0))): Unit
          assertEquals(session.reservedPositions, 4096)
          assertEquals(session.truncate(0), 0)
          assertEquals(session.reservedPositions, SessionCache.Small)
          session.eval(Input.tokens(tokens(2100, 0))): Unit
          assertEquals(session.reservedPositions, 4096)
          assertEquals(session.truncate(600), 600)
          assertEquals(session.reservedPositions, 1024)
        finally session.release()
      }
    }
  }

  test("a failed trim cannot resume the suffix that was never stowed") {
    modelFile(11, everywhere = true) { file =>
      val refused = CudaError("no room to restore the prefix", outOfMemory = true)
      val attempts = ArrayBuffer.empty[Int]
      val closed = ArrayBuffer.empty[Int]
      val lending = new CpuBackend:
        override private[scallama] def expertsBorrow: Boolean = true
        override private[scallama] def stowKv(cache: KvCache, rows: Int) = Some(new Spilled[KvLayout, KvCache]:
          def bytes = kvCacheBytes(cache.layout)
          def back(size: KvLayout): KvCache =
            attempts += rows
            if attempts.size == 1 then throw refused
            val made = kvCache(size)
            copyKv(cache, made, rows)
            made
          def close(): Unit = closed += rows)
      Using.resource(lending) { cpu =>
        val model = Transformer(cpu, file, maxBatch = batch)
        Using.resource(model.newSession(context, paged = false, first = 8, cuts = false, pages = false)) { session =>
          val prompt = Input.tokens(tokens(32, 0))
          val expected = session.eval(prompt).toList
          assert(intercept[CudaError](session.truncate(7)) eq refused)
          assertEquals(attempts.headOption, Some(7))
          val usable = session.usable
          val kept = session.truncate(prompt.length)
          assertEquals(kept, 0)
          assert(!usable, "the host copy holds only seven of the 32 positions")
          assertEquals(closed.toList, List(7))
          assertEquals(attempts.toList, List(7))
          assertEquals(session.position, kept)
          assertEquals(session.eval(prompt.drop(kept)).toList, expected)
        }
      }
    }
  }

  test("a cache that was lost while it grew is not given back a second time") {
    modelFile(11, everywhere = true) { file =>
      val calls = ArrayBuffer.empty[String]
      val losing = new CpuBackend:
        override def grownKv(cache: KvCache, wanted: Seq[KvLayout], rows: Int): GrownKv[KvCache] =
          calls += "lost"
          throw KvLost("another program took the memory", CudaError("out of memory", outOfMemory = true))
        override def truncateKv(cache: KvCache, keep: Int): Unit = { calls += "cut"; super.truncateKv(cache, keep) }
        override def releaseKv(cache: KvCache): Unit = { calls += "released"; super.releaseKv(cache) }
      Using.resource(losing) { cpu =>
        val session = Transformer(cpu, file, maxBatch = batch).newSession(context, paged = false, first = 8, cuts = false, pages = false)
        assert(intercept[KvLost](session.eval(Input.tokens(tokens(32, 0)))).getMessage.contains("another program"))
        session.release()
      }
      assertEquals(calls.toList, List("lost"))
    }
  }

  test("an idle sequence can answer after restoring only the rows it saved") {
    modelFile(11, everywhere = true, routedFirst = true, trained = 2048) { file =>
      val tried = ArrayBuffer.empty[Int]
      val closed = new java.util.concurrent.atomic.AtomicBoolean()
      val growth = ArrayBuffer.empty[Int]
      val lending = new CpuBackend:
        override def grownKv(cache: KvCache, wanted: Seq[KvLayout], rows: Int): GrownKv[KvCache] =
          if !closed.get() then super.grownKv(cache, wanted, rows)
          else
            growth ++= wanted.map(_.positions)
            val fit = wanted.filter(_.positions <= 700)
            if fit.isEmpty then GrownKv(cache, None) else super.grownKv(cache, fit, rows)
        override private[scallama] def lendingWorth(bytes: Long) = Some(LendingBenefit(bytes.toDouble, 1.0))
        override private[scallama] def stowKv(cache: KvCache, rows: Int) = Some(new Spilled[KvLayout, KvCache]:
          def bytes = kvCacheBytes(cache.layout)
          def back(size: KvLayout): KvCache =
            assert(!closed.get())
            tried += size.positions
            if size.positions > rows then throw CudaError("no room for unused rows", outOfMemory = true)
            val made = kvCache(size)
            copyKv(cache, made, rows)
            close()
            made
          def close(): Unit = assert(closed.compareAndSet(false, true)))
      Using.resource(lending) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 64)
        Using.resource(model.newSession(2048)) { session =>
          val last = Input.tokens(Array(1))
          session.eval(Input.tokens(tokens(599, 0))): Unit
          val expected = session.eval(last).toList
          assertEquals(session.reservedPositions, 1024)
          // Two passes pay for copying 600 rows out and back while experts use the slot's memory.
          val idle = IdleMemory[model.type](model, shared = false)()
          for _ <- 1 to 2 do idle.passed(Seq(session), 1, 1000000L, None)
          assertEquals(session.reservedPositions, 0)
          val kept = session.truncate(599)
          assertEquals((tried.toSeq, kept, session.reservedPositions), (Seq(1024, 600), 599, 600))
          assert(closed.get())
          assertEquals(session.capacity.stowedBytes, 0L)
          assertEquals(session.eval(last).toList, expected)
          assert(session.capacity.roomForNext, growth.toSeq)
          assert(session.reservedPositions <= 700)
        }
      }
    }
  }

  test("a prompt longer than the first size grows the cache once to the size the prompt needs") {
    modelFile(17, everywhere = true, trained = 8192, assistant = true) { file =>
      val grown = ArrayBuffer.empty[Int]
      val backend = new CpuBackend():
        override private[scallama] def lendingWorth(bytes: Long) = Some(LendingBenefit(1.0, 1.0))
        override def grownKv(cache: KvCache, wanted: Seq[KvLayout], rows: Int): GrownKv[KvCache] =
          val res = super.grownKv(cache, wanted, rows)
          res.layout.foreach(grown += _.positions)
          res
      Using.resource(backend) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 64)
        val prompt = Input.tokens(tokens(1500, 3))
        // Direct eval: grows once to 2,048 (not 1,500), so the first token after the prompt needs no second growth.
        val direct = model.newSession(8192)
        try
          assertEquals(direct.reservedPositions, SessionCache.Small)
          direct.eval(prompt): Unit
          direct.eval(Input.tokens(Array(1))): Unit
          assertEquals(grown.toSeq, Seq(2048))
        finally direct.release()
        // Through the scheduler across passes of 256 rows, both stopping and continuing caches grow once.
        for past <- Seq(false, true) do
          grown.clear()
          val metrics = Metrics()
          val inbox = LinkedBlockingQueue[Command]()
          val job = Job(CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 4, pastEnd = true),
            Encoded(prompt, Nil), _ => (), metrics, Tokenizer.fromGguf(file))
          inbox.put(Command.Generate(job))
          job.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
          Scheduler(model, None, None, None, None, EngineOptions(device = Device.Cpu, contextSize = 8192, parallel = 1, pastContext = past),
            sharing = false, metrics, Set.empty, inbox).run()
          assertEquals(job.result.join().map(_.completionTokens), Right(4))
          assertEquals(grown.toSeq, Seq(2048), clues(past))
      }
    }
  }

  test("a windowed model computes the same with a 512-position first cache as with 4,096") {
    modelFile(29, everywhere = false, trained = 8192, assistant = true) { file =>
      def answer(backend: => Backend, first: Int): (String, List[Float]) = Using.resource(backend) { b =>
        val model = Transformer(b, file, maxBatch = 64)
        val prompt = Input.tokens(tokens(1500, 7))
        val session = model.newSession(8192, paged = false, first = first, cuts = false, pages = false)
        try
          val logits = session.eval(prompt).toList
          val next = (0 until 12).map(i => session.eval(Input.tokens(Array(i % vocab))).zipWithIndex.maxBy(_._1)._2).mkString(",")
          (next, logits)
        finally session.release()
      }
      assertEquals(answer(CpuBackend(), SessionCache.Small), answer(CpuBackend(), SessionCache.First))
      if Fixtures.hasCuda then assertEquals(answer(CudaBackend(), SessionCache.Small), answer(CudaBackend(), SessionCache.First))
    }
  }
