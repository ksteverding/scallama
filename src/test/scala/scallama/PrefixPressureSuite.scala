package scallama

import scallama.Fixtures.ok
import scallama.backend.{Backend, KvCacheType, KvPages, PagedAttentionUse}
import scallama.cuda.{CudaBackend, CudaError, PageAllocations}
import scallama.model.{Input, Transformer}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import java.lang.foreign.Arena
import java.lang.reflect.{InvocationTargetException, Proxy}
import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import scala.collection.mutable.ArrayBuffer
import scala.util.Using

class PrefixPressureSuite extends munit.FunSuite:
  // Observe calls after the real backend has performed them, including its driver allocations.
  private def observe(gpu: CudaBackend, slots: ArrayBuffer[CudaBackend.DevKv])(after: (String, AnyRef) => Unit): Backend =
    Proxy.newProxyInstance(classOf[Backend].getClassLoader, Array(classOf[Backend]), (_, method, args) =>
      val result = try method.invoke(gpu, Option(args).getOrElse(Array.empty[AnyRef])*)
                   catch case error: InvocationTargetException => throw error.getCause
      if method.getName == "pagedKvCache" then slots += result.asInstanceOf[CudaBackend.DevKv]
      after(method.getName, result)
      result
    ).asInstanceOf[Backend]

  private def shortage(gpu: CudaBackend): Unit =
    // Even the Q8 plane is over 2 TiB. Exercise the driver's OOM and scheduler retry on any card.
    val error = intercept[CudaError](gpu.kvCache(Int.MaxValue, Seq(1024)))
    assert(error.getMessage.contains("out of GPU memory"), error.getMessage)

  test("CUDA shortage evicts an idle donor while its reader keeps generating from shared pages") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda)
    Using.resources(CudaBackend(exact = true), Arena.ofConfined()) { (gpu, arena) =>
      val slots = ArrayBuffer.empty[CudaBackend.DevKv]
      val borrowed = new CompletableFuture[Unit]
      val observed = observe(gpu, slots) { (name, _) =>
        if name == "shareKvPrefix" then borrowed.complete(()): Unit
      }
      val gguf = Fixtures.quantized.get
      val model = Transformer(observed, gguf, maxBatch = 64)
      val tokenizer = Tokenizer.fromGguf(gguf)
      val options = EngineOptions(contextSize = 256, parallel = 2, exact = true, prefixSharing = Some(true))
      val metrics = Metrics()
      val inbox = new LinkedBlockingQueue[Command]
      def scheduler(sharing: Boolean) =
        Scheduler(model, None, None, None, None, options, sharing, metrics, Set.empty, inbox)

      val prefix = "Red green blue. " * 20
      def job(suffix: String, count: Int): Job =
        val text = prefix + suffix
        val request = CompletionRequest(Prompt.Raw(text), SamplingParams.Greedy, maxTokens = count, pastEnd = true)
        val inputs = Input.tokens(tokenizer.bos.toArray ++ tokenizer.encode(text))
        Job(request, Encoded(inputs, Nil), _ => (), metrics, tokenizer)
      def after(job: Job)(commands: Command*): Unit =
        job.result.whenComplete((_, _) => commands.foreach(inbox.add)): Unit

      val question = "The capital of France is"
      val control = job(question, 8)
      inbox.put(Command.Generate(control))
      after(control)(Command.Shutdown)
      scheduler(sharing = false).run()
      val expected = control.result.join().ok

      val donor = job("The largest ocean is", 1)
      val reader = job(question, 8)
      val replay = job(question, 8)
      val checks = ArrayBuffer.empty[CompletableFuture[Either[Rejection, Unit]]]
      def aside(check: => Unit): Command =
        val reply = new CompletableFuture[Either[Rejection, Unit]]
        checks += reply
        Command.Aside(() => check, reply, changesTuning = false)

      val allocations = PageAllocations(arena)
      val pageBytes = model.cacheBytes(KvPages.BlockSize)
      def bytes = gpu.physicalKvBytes(slots.toSeq)

      val pressure = aside {
        assert(donor.ended && !reader.ended)
        assertEquals(metrics.occupancy.active, 1)
        assertEquals(slots.size, 2)
        val idle = allocations.pages(slots.head)
        val busy = allocations.pages(slots.last)
        val shared = idle.intersect(busy)
        val privateTail = idle.diff(busy)
        assert(shared.nonEmpty && privateTail.nonEmpty && busy.diff(idle).nonEmpty)
        assertEquals(reader.cached, shared.size * KvPages.BlockSize)
        assertEquals(bytes, (idle ++ busy).distinct.size * pageBytes)
        assert((idle ++ busy).forall(allocations.live))
        val busySlabs = busy.flatMap(allocations.slab).toSet
        val kept = privateTail.filter(p => allocations.slab(p).exists(busySlabs))
        shortage(gpu)
        assert(allocations.pages(slots.head).isEmpty)
        assertEquals(allocations.pages(slots.last), busy)
        assertEquals(bytes, busy.size * pageBytes)
        assertEquals(privateTail.filter(allocations.live), kept)
        assert(busy.forall(allocations.live))
      }
      def drain = aside {
        assertEquals(metrics.occupancy.active, 0)
        val held = slots.toVector.flatMap(allocations.pages).distinct
        assert(held.nonEmpty && held.forall(allocations.live))
        shortage(gpu)
        assertEquals(bytes, 0L)
        assert(slots.forall(slot => allocations.pages(slot).isEmpty))
        assert(held.forall(p => !allocations.live(p)))
      }

      // Both cold requests arrive together. The donor finishes in one pass. Borrowing
      // queues the Aside for the boundary after the reader has evaluated its own suffix.
      borrowed.thenRun(() => inbox.put(pressure)): Unit
      inbox.put(Command.Generate(donor))
      inbox.put(Command.Generate(reader))
      after(reader)(drain, Command.Generate(replay))
      after(replay)(drain, Command.Shutdown)
      scheduler(sharing = true).run()

      assertEquals(donor.result.join().ok.completionTokens, 1)
      for job <- Seq(reader, replay) do
        val result = job.result.join().ok
        assertEquals(result.completionTokens, 8)
        assertEquals(result.text, expected.text)
      checks.foreach { reply =>
        assert(reply.isDone, "scheduled shortage was never exercised")
        reply.join().ok
      }
      assertEquals(replay.cached, 0)
    }
  }

  test("IdleHistories.reclaimOne truncates idle sessions least-recently-used first") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda)
    Using.resources(CudaBackend(exact = true), Arena.ofConfined()) { (gpu, arena) =>
      val gguf = Fixtures.quantized.get
      val model = Transformer(gpu, gguf, maxBatch = 64)
      val tokenizer = Tokenizer.fromGguf(gguf)
      val contextSize = 256

      def session(text: String) =
        val s = model.newSession(contextSize)
        val inputs = Input.tokens(tokenizer.bos.toArray ++ tokenizer.encode(text))
        s.eval(inputs): Unit   // gives the session a history (position > 0)
        s

      // least-recently-used first: the head is the one idle the longest.
      val least  = session("alpha beta gamma delta epsilon zeta eta theta iota kappa")
      val middle = session("one two three four five six seven eight nine ten eleven twelve")
      val most   = session("a b c d e")

      val idle = Vector(least, middle, most)
      assertEquals(idle.map(_.position).count(_ > 0), 3)

      val middlePosition = middle.position
      val mostPosition   = most.position

      assertEquals(IdleHistories.reclaimOne(idle), true)
      assertEquals(least.position, 0)                       // least recently used reclaimed first
      assertEquals(middle.position, middlePosition)         // others keep their positions
      assertEquals(most.position, mostPosition)

      assertEquals(IdleHistories.reclaimOne(idle), true)
      assertEquals(middle.position, 0)                      // next reclaim takes the next
      assertEquals(most.position, mostPosition)

      // Idle histories are given up least-recently-used first under pressure.
      assertEquals(most.position, mostPosition)             // most recently used survived until the others were gone
      assertEquals(IdleHistories.reclaimOne(idle), true)    // under pressure the last idle history is reclaimed
      assertEquals(most.position, 0)

      assertEquals(IdleHistories.reclaimOne(idle), false)   // nothing left to reclaim
      assertEquals(most.position, 0)
    }
  }

  for (format, label) <- Seq(KvCacheType.Auto -> "FP16", KvCacheType.Q8 -> "Q8") do
    test(s"CUDA $label direct paged decode survives idle donor eviction with two active readers") {
      assume(Fixtures.quantized.isDefined && Fixtures.hasCuda)
      val reference = multiReaderDecode(format, evict = false)
      assertEquals(multiReaderDecode(format, evict = true), reference)
    }

  private def multiReaderDecode(format: KvCacheType, evict: Boolean): Vector[Vector[Int]] =
    val backend = CudaBackend(kvCacheType = format, attentionBy = Some("rows"), pagedAttentionBy = Some("direct"),
      productsBy = Some("rows"), rowWarps = Some(1))
    Using.resources(backend, Arena.ofConfined()) { (gpu, arena) =>
      val slots = ArrayBuffer.empty[CudaBackend.DevKv]
      val tokens = ArrayBuffer.empty[Vector[Int]]
      val firstDecode = new CompletableFuture[Unit]
      val observed = observe(gpu, slots) { (name, result) =>
        if name == "top" then
          val rows = result.asInstanceOf[IndexedSeq[Top]]
          if rows.size == 2 then
            tokens += rows.map(_.indices(0)).toVector
            // Each reader's prompt supplies the first token, then the two decode together.
            if tokens.size == 2 then firstDecode.complete(()): Unit
      }
      val gguf = Fixtures.quantized.get
      val model = Transformer(observed, gguf, maxBatch = 128)
      val tokenizer = Tokenizer.fromGguf(gguf)
      val block = KvPages.BlockSize
      val prefix = tokenizer.encode("Red green blue. " * block).take(block)
      val metrics = Metrics()
      val inbox = new LinkedBlockingQueue[Command]
      val options = EngineOptions(contextSize = 3 * block, parallel = 3, prefixSharing = Some(true), kvCacheType = format)
      val scheduler = Scheduler(model, None, None, None, None, options, true, metrics, Set.empty, inbox)

      def job(suffix: String, length: Int, budget: Int): Job =
        val ids = prefix ++ tokenizer.encode(suffix * block).take(length - block)
        assertEquals(ids.length, length)
        val request = CompletionRequest(Prompt.Raw(tokenizer.decode(ids)), SamplingParams.Greedy, maxTokens = budget, pastEnd = true)
        Job(request, Encoded(Input.tokens(ids), Nil), _ => (), metrics, tokenizer)

      val budget = 8
      val donor = job("Ocean and land. ", block + 16, 1)
      // The two readers acquire their third page on different decode steps, after the shortage.
      val readers = Vector(job("Paris and Lyon. ", 2 * block - 4, budget), job("Mars and Venus. ", 2 * block - 2, budget))
      val jobs = donor +: readers
      val allocations = PageAllocations(arena)
      val pageBytes = model.cacheBytes(block)
      val check = new CompletableFuture[Either[Rejection, Unit]]
      var before = PagedAttentionUse()
      def atBoundary(): Unit =
        before = gpu.pagedAttentionUsage
        assert(before.batches > 0, "two-reader direct decode must run before eviction")
        assertEquals(metrics.occupancy.active, 2)
        assert(donor.ended && readers.forall(r => !r.ended && r.completionTokens == 2 && r.cached == block))
        assertEquals(slots.size, 3)
        val tables = slots.toVector.map(allocations.pages)
        assert(tables.forall(_.size == 2))
        assertEquals(tables.map(_.head).distinct.size, 1)
        assertEquals(tables.flatten.distinct.size, 4)
        assert(tables.flatten.forall(allocations.live))
        assertEquals(gpu.physicalKvBytes(slots.toSeq), 4 * pageBytes)
        if evict then
          val tail = tables.head.last
          val sharedSlab = tables.tail.flatten.exists(p => allocations.slab(p) == allocations.slab(tail))
          shortage(gpu)
          // Query before another device allocation could reuse the freed address.
          assertEquals(allocations.live(tail), sharedSlab)
          assert(tables.tail.flatten.forall(allocations.live))
          assert(allocations.pages(slots.head).isEmpty)
          assertEquals(slots.tail.toVector.map(allocations.pages), tables.tail)
          assertEquals(gpu.physicalKvBytes(slots.toSeq), 3 * pageBytes)

      firstDecode.thenRun(() => inbox.put(Command.Aside(() => atBoundary(), check, changesTuning = false))): Unit
      jobs.foreach(job => inbox.put(Command.Generate(job)))
      val finalPages = new CompletableFuture[Either[Rejection, Unit]]
      CompletableFuture.allOf(jobs.map(_.result)*).whenComplete { (_, _) =>
        inbox.put(Command.Aside(() => assert(slots.tail.forall(slot => allocations.pages(slot).size == 3)), finalPages, false))
        inbox.put(Command.Shutdown)
      }: Unit
      scheduler.run()

      assertEquals(donor.result.join().ok.completionTokens, 1)
      readers.foreach { reader =>
        val result = reader.result.join().ok
        assertEquals(result.finish, FinishReason.Length)
        assertEquals(result.completionTokens, budget)
      }
      assert(check.isDone, "the readers never reached their first joint decode")
      check.join().ok
      val after = gpu.pagedAttentionUsage
      assert(after.batches > before.batches, "two-reader direct decode must continue after the pressure boundary")
      assertEquals(after.directRows - before.directRows, 2 * (after.batches - before.batches))
      assertEquals(after.gatheredRows, before.gatheredRows)
      finalPages.join().ok
      assert(slots.forall(slot => allocations.pages(slot).isEmpty))
      assertEquals(tokens.length, budget)
      tokens.toVector
    }

package cuda {
  import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_LONG}

  /** Query immediately across eviction, before another allocation can reuse an address. */
  private[scallama] final class PageAllocations(arena: Arena) extends Bindings(Libraries.load(arena, "libcuda.so.1", "libcuda.so")):
    private val addressRange = fn("cuMemGetAddressRange_v2", ADDRESS, ADDRESS, JAVA_LONG)
    private val base = arena.allocate(JAVA_LONG)
    private val size = arena.allocate(JAVA_LONG)
    def pages(slot: CudaBackend.DevKv): Seq[DevPtr] = slot.paging.get.table.pages.map(_.base)
    def live(page: DevPtr): Boolean = slab(page).isDefined
    def slab(page: DevPtr): Option[DevPtr] =
      val rc = addressRange.invokeExact(base, size, page.address): Int
      rc match
        case 0 =>
          val start = base.get(JAVA_LONG, 0)
          require(page.address >= start && page.address - start < size.get(JAVA_LONG, 0))
          Some(DevPtr(start))
        case 1 | 500 => None // INVALID_VALUE / NOT_FOUND for a freed allocation
        case other   => throw CudaError(s"cuMemGetAddressRange_v2 failed with status $other")
}
