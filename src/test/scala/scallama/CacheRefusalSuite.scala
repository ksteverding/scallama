package scallama

import scallama.backend.{CpuBackend, GrownKv, KvLayout, LendingBenefit, MemorySize}
import scallama.model.{Input, LensPlan, LensReading, LensTap, SlidingWindowFixture, TinyRecurrentFiles, Transformer}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import java.io.ByteArrayOutputStream
import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import scala.collection.mutable
import scala.util.Using

class CacheRefusalSuite extends munit.FunSuite with TinyRecurrentFiles:
  private val first = 8
  private final case class Seen(reply: Either[Rejection, CompletionResult], sent: String, growth: Seq[Int], metrics: Metrics, log: String)

  /** The first cache holds two passes. The backend keeps it when asked for a larger one. */
  private def ask(length: Int, context: Int = 2 * first, speculative: Boolean = false): Seen =
    SlidingWindowFixture.modelFile(44, everywhere = true, trained = 2 * first, assistant = true, constantOutput = true, eos = 16) { file =>
      val attempts = mutable.ArrayBuffer.empty[Int]
      val backend = new CpuBackend():
        override def grownKv(cache: KvCache, wanted: Seq[KvLayout], rows: Int): GrownKv[KvCache] =
          attempts += rows
          GrownKv(cache, None)
      Using.resource(backend) { b =>
        val model = Transformer(b, file, maxBatch = first / 2, longPasses = Some(false))
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val sent = StringBuilder()
        val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 3, pastEnd = true)
        val job = Job(request, Encoded(Input.tokens(Array.fill(length)(1)), Nil), piece => { sent ++= piece.text; () }, metrics, Tokenizer.fromGguf(file))
        inbox.put(Command.Generate(job))
        job.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        val options = EngineOptions(device = Device.Cpu, contextSize = context)
        val log = ByteArrayOutputStream()
        Console.withErr(log) {
          val draft = Option.when(speculative)(model.newSession(context))
          Scheduler(model, draft, None, None, None, options, false, metrics, Set.empty, inbox, firstPositions = Some(first), pool = None).run()
        }
        Seen(job.result.join(), sent.result(), attempts.toVector, metrics, log.toString)
      }
    }

  for (length, stage) <- Seq((first + 1, "reading the prompt"), (first, "sampling the first token")) do
    test(s"refused cache growth while $stage rejects the request for lack of memory") {
      val seen = ask(length)
      assertEquals(seen.growth, Seq(first))
      assertEquals(seen.metrics.passRows.sum(), first.toLong)
      assertEquals(seen.sent, "")
      assertEquals(seen.reply.left.map(_.code), Left("capacity_exhausted"))
      assertEquals((seen.metrics.rejected.sum(), seen.metrics.limited.sum()), (1L, 0L))
    }

  test("refused cache growth after one token preserves the answer and reports the memory cutoff") {
    val seen = ask(first - 1)
    assertEquals(seen.growth, Seq(first))
    assertEquals(seen.sent, "a")
    assertEquals(seen.reply.map(r => (r.finish, r.completionTokens, r.text)), Right((FinishReason.Context, 1, "a")))
    assertEquals(seen.log.linesIterator.count(_.contains("no memory")), 1, seen.log)
  }

  for length <- Seq(first + 1, first, first - 1) do
    test(s"with a draft model, refused growth after a prompt of $length tokens reports the same shortage") {
      val seen = ask(length, speculative = true)
      assert(seen.growth.nonEmpty)
      if length >= first then
        assertEquals(seen.sent, "")
        assertEquals(seen.reply.left.map(_.code), Left("capacity_exhausted"))
      else
        assertEquals(seen.sent, "a")
        assertEquals(seen.reply.map(r => (r.finish, r.completionTokens, r.text)), Right((FinishReason.Context, 1, "a")))
        assertEquals(seen.log.linesIterator.count(_.contains("no memory")), 1, seen.log)
    }

  for speculative <- Seq(false, true) do test(s"at the configured context the same prompts reach a real limit without asking for memory (draft=$speculative)") {
    val long = ask(first + 1, context = first, speculative = speculative)
    assertEquals(long.growth, Seq.empty[Int])
    assertEquals(long.reply, Left(Rejection.ContextOverflow(first + 1, first)))
    for length <- Seq(first, first - 1) do
      val seen = ask(length, context = first, speculative = speculative)
      assertEquals(seen.growth, Seq.empty[Int])
      assertEquals(seen.reply.map(r => (r.finish, r.completionTokens)), Right(FinishReason.Context -> (first - length)))
      assert(!seen.log.contains("no memory"), seen.log)
  }

  for part <- Seq("index", "cache") do test(s"a slot that cannot replace its $part reports a shortage and can serve again") {
    Using.resource(scallama.gguf.GgufFile.open(tiny)) { file =>
      val short = new java.util.concurrent.atomic.AtomicBoolean()
      val backend = new CpuBackend:
        override private[scallama] def lendingWorth(bytes: Long) = Some(LendingBenefit(1e9, 1.0))
        override def memory(layers: Int, size: MemorySize): Memory =
          if part == "index" && short.compareAndSet(true, false) then throw scallama.cuda.CudaError(part, outOfMemory = true)
          super.memory(layers, size)
        override def kvCache(layout: KvLayout): KvCache =
          if part == "cache" && short.compareAndSet(true, false) then throw scallama.cuda.CudaError(part, outOfMemory = true)
          super.kvCache(layout)
      Using.resource(backend) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 64)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val tokenizer = Tokenizer.fromGguf(file)
        def job(inputs: Array[Input]) = Job(CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 1, pastEnd = true),
          Encoded(inputs, Nil), _ => (), metrics, tokenizer)
        val warm = job(said(1, 50))
        val refused = job(said(2, 1))
        val next = job(said(2, 1))
        inbox.put(Command.Generate(warm))
        warm.result.whenComplete { (_, _) =>
          short.set(true)
          inbox.put(Command.Generate(refused))
        }: Unit
        refused.result.whenComplete((_, _) => inbox.put(Command.Generate(next))): Unit
        next.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        Scheduler(model, None, None, None, None, EngineOptions(device = Device.Cpu, contextSize = 256),
          false, metrics, Set.empty, inbox, firstPositions = Some(16), pool = None).run()
        assert(warm.result.join().isRight)
        assert(!short.get())
        assert(next.result.join().isRight)
        assertEquals(refused.result.join().left.map(_.code), Left("capacity_exhausted"))
      }
    }
  }

  for lens <- Seq(false, true); paged <- Seq(false, true) do test(s"a refused cache for a single pass reports capacity (lens=$lens, paged=$paged)") {
    SlidingWindowFixture.modelFile(44, everywhere = true, trained = 2 * first) { file =>
      val backend = new CpuBackend:
        override def grownKv(cache: KvCache, wanted: Seq[KvLayout], rows: Int) = GrownKv(cache, None)
        override def prepareKvAppend(cache: KvCache, from: Int, until: Int, optional: Boolean): Unit =
          if paged then throw scallama.cuda.CudaError("no page", outOfMemory = true)
          else super.prepareKvAppend(cache, from, until, optional)
      Using.resource(backend) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 2 * first)
        val inbox = LinkedBlockingQueue[Command]()
        val inputs = Input.tokens(Array.fill(first + 1)(1))
        val reading = CompletableFuture[Either[Rejection, LensReading]]()
        val scores = CompletableFuture[Either[Rejection, Seq[(Int, Double)]]]()
        inbox.put(if lens then Command.Lens(LensPlan(inputs, IndexedSeq(LensTap(0, 0)), 1), reading, salt = "") else Command.Probe(Encoded(inputs, Nil), 1, scores))
        val reply = if lens then reading else scores
        reply.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        Scheduler(model, None, None, None, None, EngineOptions(device = Device.Cpu, contextSize = 2 * first, parallel = 2),
          paged, Metrics(), Set.empty, inbox, firstPositions = Some(first), pool = None).run()
        assertEquals(reply.join().left.toOption.map(_.code), Some("capacity_exhausted"))
      }
    }
  }
