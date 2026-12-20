package scallama

import scallama.Fixtures.ok
import scallama.backend.{Backend, CpuBackend}
import scallama.cuda.{CudaBackend, CudaError}
import scallama.model.{Input, ModelConfig, Transformer}
import scallama.sampling.SamplingParams
import scallama.server.MetricsReport
import scallama.tokenizer.Tokenizer
import java.util.concurrent.{CompletableFuture, CompletionException, LinkedBlockingQueue}
import scala.collection.mutable.ArrayBuffer
import scala.util.Using

/** Conversations that lose their slot are parked in host memory and come back from there:
  * through the scheduler, where a slot is taken by another conversation and where a shortage
  * of device memory takes a history or a slot; and through an engine, with what it says and
  * counts. A conversation is a prompt that a later one went on from (`on`): a prompt that is
  * asked once is not parked. Answer comparisons use exact inference. The replay checks use fast
  * CUDA passes.
  */
class ParkedConversationsSuite extends munit.FunSuite:
  private val Budget = 64L << 20
  private val texts = Seq("Red green blue. " * 20, "One two three four. " * 18, "Sun moon and stars. " * 19)
  // What a next turn adds: more than a page, so that it goes on from the last whole page of the prompt before it.
  private val on = " And now name a fruit, a tree and a river, each of them in one word." * 5

  /** A scheduler of `parallel` slots on `backend`, the jobs it is given, and what it counted. */
  private final class Bench(backend: Backend, parallel: Int, sharing: Boolean, parked: Option[Long], exact: Boolean = true, weighing: Boolean = false):
    val gguf      = Fixtures.quantized.get
    val model     = Transformer(backend, gguf, maxBatch = 64)
    val tokenizer = Tokenizer.fromGguf(gguf)
    val metrics   = Metrics()
    val inbox     = new LinkedBlockingQueue[Command]
    // (Not adapting unless `weighing`: whatever came back is parked, whatever a copy costs on the card at hand; `ParkingCostSuite` has the cost.)
    val options   = EngineOptions(contextSize = 512, parallel = parallel, exact = exact, parkedBytes = parked, adapting = weighing)
    val scheduler = Scheduler(model, None, None, None, None, options, sharing, metrics, Set.empty, inbox, weights = "test")
    val checks    = ArrayBuffer.empty[CompletableFuture[Either[Rejection, Unit]]]

    def job(text: String, salt: String = "", count: Int = 6): Job =
      val request = CompletionRequest(Prompt.Raw(text), SamplingParams.Greedy, maxTokens = count, pastEnd = true, cacheSalt = salt)
      job(request, Input.tokens(tokenizer.bos.toArray ++ tokenizer.encode(text)))
    def job(request: CompletionRequest, inputs: Array[Input]): Job =
      Job(request, Encoded(inputs, Nil), _ => (), metrics, tokenizer)
    def aside(check: => Unit): Command =
      val reply = new CompletableFuture[Either[Rejection, Unit]]
      checks += reply
      Command.Aside(() => check, reply, changesTuning = false)
    /** Runs the commands one after the other, each job when the job before it has ended, and then shuts down. */
    def inTurn(commands: Seq[Command]): Unit =
      def put(i: Int): Unit = commands.lift(i).fold(inbox.add(Command.Shutdown): Unit) {
        case command @ Command.Generate(job) =>
          job.result.whenComplete((_, _) => put(i + 1)): Unit
          inbox.add(command): Unit
        case command =>
          inbox.add(command): Unit
          put(i + 1)
      }
      put(0)
      scheduler.run()
      checks.foreach(completed)
      commands.foreach(_.generating.foreach(job => completed(job.result): Unit))
    def use: ParkedUse = metrics.occupancy.parked

  private def completed[A](reply: CompletableFuture[Either[Rejection, A]]): A =
    assert(reply.isDone, "the scheduler did not finish the command")
    reply.join().ok

  test("an assertion in a scheduler aside fails the calling test") {
    assume(Fixtures.quantized.isDefined, "needs a model")
    Using.resource(CpuBackend()) { cpu =>
      val bench = Bench(cpu, parallel = 1, sharing = false, Some(0L))
      val error = intercept[CompletionException] {
        bench.inTurn(Seq(bench.aside(assert(false, "failed inside the scheduler"))))
      }
      assert(error.getCause.getMessage.contains("failed inside the scheduler"))
    }
  }

  test("saved scores on a single slot are reused only within their salt even with parking disabled") {
    assume(Fixtures.quantized.isDefined, "needs a model")
    Using.resource(CpuBackend()) { cpu =>
      val bench = Bench(cpu, parallel = 1, sharing = false, Some(0L))
      val jobs = Seq("one", "two", "two").map(salt => bench.job("A short prompt", salt, count = 1))
      bench.inTurn(jobs.map(Command.Generate(_)))
      assertEquals(jobs.map(_.result.join().ok.cachedTokens), Seq(0, 0, jobs.last.prompt.inputs.length))
    }
  }

  private def shortage(gpu: CudaBackend): Unit =
    val error = intercept[CudaError](gpu.kvCache(Int.MaxValue, Seq(1024)))
    assert(error.getMessage.contains("out of GPU memory"), error.getMessage)

  /** The answers and cached tokens of conversations a and b in turn on one slot: each asked, each
    * going on, which makes it a conversation that came back, and each going on once more.
    */
  private def oneSlot(parked: Option[Long], sharing: Boolean = false): (Seq[String], Seq[Int], ParkedUse, Option[Either[String, Long]]) =
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val (jobs, bench) = taking(Bench(gpu, parallel = 1, sharing, parked))
      (jobs.map(_.result.join().ok.text), jobs.map(_.cached), bench.use, bench.scheduler.parkedIn)
    }
  private def taking(bench: Bench): (Seq[Job], Bench) =
    val (a, b) = (texts(0) + "Name a color.", texts(1) + "The next number is")
    val jobs = Seq(a, b, a + on, b + on, a + on + " And a bird: an", b + on + " And then").map(bench.job(_))
    bench.inTurn(jobs.map(Command.Generate(_)))
    (jobs, bench)

  for sharing <- Seq(false, true) do
    test(s"a conversation whose slot was taken comes back from host memory and is answered as if read again (${if sharing then "shared pages" else "a cache in one piece"})") {
      assume(Fixtures.quantized.isDefined && Fixtures.hasCuda && Fixtures.parksOnHost, "needs a model, CUDA and host memory to park in")
      val (expected, read, none, off) = oneSlot(parked = Some(0L), sharing)
      assertEquals(off, None)
      assertEquals(none, ParkedUse())
      // (Without a store, only what the slot's last conversation happens to share is cached.)
      assert(read.forall(_ < ParkedStore.Rows), read)
      val (answers, cached, use, in) = oneSlot(parked = Some(Budget), sharing)
      assertEquals(in, Some(Right(Budget)))
      assertEquals(answers, expected)
      // The first time a conversation returns it is read again: only then is it known to be one.
      assertEquals(cached.take(4), read.take(4))
      assert(cached.drop(4).forall(n => n >= 2 * ParkedStore.Rows && n % ParkedStore.Rows == 0), cached)
      assertEquals(use.hits, 2L)
      assertEquals(use.lookups, 6L)
      // What came back beyond what the slot held of the prompt itself.
      assertEquals(use.restored, cached.drop(4).sum.toLong - read.drop(4).sum)
      assert(use.parked >= use.restored && use.pages * ParkedStore.Rows == use.parked && use.evicted == 0, use)
      assert(use.bytes > 0 && use.bytes <= Budget, use)
    }

  test("a scheduler that weighs what parking costs parks the first conversation that came back, whatever a copy costs here, and answers as if all was read again") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda && Fixtures.parksOnHost, "needs a model, CUDA and host memory to park in")
    val (expected, _, _, _) = oneSlot(parked = Some(0L))
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val (jobs, bench) = taking(Bench(gpu, parallel = 1, sharing = false, Some(Budget), weighing = true))
      val (cached, use) = (jobs.map(_.cached), bench.use)
      assertEquals(jobs.map(_.result.join().ok.text), expected)
      // No page was copied before the first conversation lost its slot, so nothing said that a copy does not pay: its
      // whole pages are parked and come back. What the second one gets depends on the card, and is a page at least.
      assert(cached(4) >= 2 * ParkedStore.Rows && cached(4) % ParkedStore.Rows == 0, cached)
      assert(use.hits >= 1 && use.parked > cached(4) && use.evicted == 0, use)
      // What it weighed by: the scheduler's passes said what reading a page takes, and the card's own steps the rest.
      val times = bench.scheduler.parked.fold(fail("a scheduler without parking"))(_.times)
      val known = Seq(times.read, times.memory, times.out, times.back).map(_.ms)
      assert(known.forall(_.exists(_ > 0.0)), known)
    }
  }

  test("prompts that are asked once are not parked and take no host memory") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda && Fixtures.parksOnHost, "needs a model, CUDA and host memory to park in")
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val bench = Bench(gpu, parallel = 1, sharing = false, Some(Budget))
      val jobs = Seq("Name a color.", "The next number is", "At night we see").zip(texts).map((end, text) => bench.job(text + end))
      bench.inTurn(jobs.map(Command.Generate(_)))
      // Each takes the slot of the one before it, whose whole pages are lost and not copied.
      assert(jobs.forall(_.prompt.inputs.length >= ParkedStore.Rows), jobs.map(_.prompt.inputs.length))
      assertEquals(bench.use, ParkedUse(budget = Budget, lookups = 3))
    }
  }

  test("prompts that share a beginning and end in it are not parked, nor are their answers") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda && Fixtures.parksOnHost, "needs a model, CUDA and host memory to park in")
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val bench = Bench(gpu, parallel = 1, sharing = false, Some(Budget))
      // A system prompt of some pages before a few words: every prompt's last whole page is of the part they share.
      val jobs = Seq("Name a color.", "Name a fruit.", "Name a tree.", "Name a river.").map(end => bench.job(texts(0) * 2 + end, count = 2 * ParkedStore.Rows))
      bench.inTurn(jobs.map(Command.Generate(_)))
      val lengths = jobs.map(_.prompt.inputs.length)
      assert(lengths.forall(n => n >= 2 * ParkedStore.Rows && n / ParkedStore.Rows == lengths.head / ParkedStore.Rows), lengths)
      // Each keeps the beginning in the slot and loses the pages of the answer before it, which are not copied.
      assert(jobs.tail.forall(_.cached >= ParkedStore.Rows), jobs.map(_.cached))
      assertEquals(bench.use.copy(lookups = 0), ParkedUse(budget = Budget))
    }
  }

  test("a conversation comes back only to its own cache_salt") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda && Fixtures.parksOnHost, "needs a model, CUDA and host memory to park in")
    Using.resource(CudaBackend(exact = true)) { gpu =>
      // (Room for the three conversations, of two and three pages each.)
      val bench = Bench(gpu, parallel = 1, sharing = false, Some(3 * Budget))
      val (a, b) = (texts(0) + "Name a color.", texts(1) + "The next number is")
      // Each of the three is asked and then goes on, which makes it a conversation that came back, of its own salt.
      val began = Seq(a -> "one", b -> "one", a -> "two", (a + on) -> "one", (b + on) -> "one", (a + on) -> "two").map(bench.job(_, _))
      val jobs = began ++ Seq(bench.job(b + on, "one"), bench.job(a + on, "one"), bench.job(a + on, "two"), bench.job(a + on))
      val hits = ArrayBuffer.empty[Long]
      bench.inTurn(jobs.flatMap(job => Seq(Command.Generate(job), bench.aside(hits += bench.use.hits))))
      // a of "two", going on, finds nothing of "one"'s, parked by then; b of "one", a of "one" and at last a of "two" find their own; no salt is another again.
      assertEquals(hits.toSeq, Seq.fill(6)(0L) ++ Seq(1L, 2L, 3L, 3L))
      assertEquals(jobs.map(_.cached >= ParkedStore.Rows), Seq.fill(6)(false) ++ Seq(true, true, true, false))
      val answers = jobs.map(_.result.join().ok.text)
      assertEquals(answers, Seq(0, 1, 0, 3, 4, 3, 4, 3, 3, 3).map(answers))
    }
  }

  test("a store too small for two conversations keeps the one used last, and the other is read again") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda && Fixtures.parksOnHost, "needs a model, CUDA and host memory to park in")
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val page  = gpu.kvParking(ModelConfig.fromGguf(Fixtures.quantized.get).kvWidths.toIndexedSeq, Some(Budget)).fold(fail(_), _.pageBytes)
      val bench = Bench(gpu, parallel = 1, sharing = false, Some(page))
      val (a, b, c) = (texts(0) + "Name a color.", texts(1) + "The next number is", texts(2) + "At night we see")
      val jobs = Seq(a, b, c, a + on, b + on, c + on, a + on, b + on).map(bench.job(_))
      bench.inTurn(jobs.map(Command.Generate(_)))
      // One page, and the three are conversations once they went on: a's first is parked when b, going
      // on, takes the slot, and makes room for b's when c does; a finds nothing (and c's page takes the
      // place of b's), so b finds nothing either.
      assertEquals(bench.use.pages, 1L)
      assertEquals(bench.use.bytes, page)
      assertEquals(bench.use.hits, 0L)
      assertEquals(bench.use.evicted, 3L)
      assert(jobs.forall(_.cached < ParkedStore.Rows))
    }
  }

  test("on one slot a one-page store keeps the incoming hit while parking the outgoing conversation") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda && Fixtures.parksOnHost, "needs a model, CUDA and host memory to park in")
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val page = gpu.kvParking(ModelConfig.fromGguf(Fixtures.quantized.get).kvWidths.toIndexedSeq, Some(Budget)).fold(fail(_), _.pageBytes)
      val bench = Bench(gpu, parallel = 1, sharing = false, Some(page))
      // (Each asked and then going on: conversations that came back.)
      val jobs = Seq(texts(0), texts(1), texts(0) + on, texts(1) + on, texts(0) + on, texts(1) + on).map(bench.job(_))
      bench.inTurn(jobs.map(Command.Generate(_)))
      assertEquals(jobs(4).cached, ParkedStore.Rows)
      assert(jobs.patch(4, Nil, 1).forall(_.cached < ParkedStore.Rows), jobs.map(_.cached))
      assertEquals(bench.use.hits, 1L)
      assertEquals(bench.use.pages, 1L)
    }
  }

  test("a parked sibling on one fast slot resumes at a full pass and a short seeded replay counts no hit") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda && Fixtures.parksOnHost, "needs a model, CUDA and host memory to park in")
    Using.resource(CudaBackend()) { gpu =>
      val bench = Bench(gpu, parallel = 1, sharing = false, Some(Budget), exact = false)
      val pass = bench.model.maxPass
      val head = Input.tokens(Array.tabulate(pass + 2 * ParkedStore.Rows)(i => 11 + i % 97))
      val request = CompletionRequest(Prompt.Raw("fixture"), SamplingParams.Greedy, maxTokens = 1, pastEnd = true)
      def away = bench.job(request, Input.tokens(Array(7, 8)))
      val first = bench.job(request, head)
      // Going on from the head by more than a page makes it a conversation, parked when the slot is taken again.
      val longer = bench.job(request, head ++ Input.tokens(Array.tabulate(ParkedStore.Rows + 6)(i => 5 + i % 89)))
      val sibling = bench.job(request, head.take(pass + ParkedStore.Rows) :+ Input.token(9))
      val short = bench.job(request.copy(sampling = SamplingParams.Greedy.copy(seed = Some(7L))), head.take(ParkedStore.Rows + 1))
      val jobs = Seq(first, away, longer, away, sibling, away, short)
      bench.inTurn(jobs.map(Command.Generate(_)))
      assertEquals(jobs.map(_.cached), Seq(0, 0, 0, 0, pass, 0, 0))
      assertEquals(bench.use.hits, 1L)
      assertEquals(bench.use.restored, pass.toLong)
    }
  }

  test("reusing saved prompt scores parks the whole pages of the answer before discarding them") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda && Fixtures.parksOnHost, "needs a model, CUDA and host memory to park in")
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val bench = Bench(gpu, parallel = 1, sharing = false, Some(Budget))
      // (A turn before it, which the prompt goes on from: a conversation that came back.)
      val before = bench.job(texts(0) + "Count to ten", count = 1)
      val first = bench.job(texts(0) + "Count to ten" + on, count = 2 * ParkedStore.Rows)
      val repeat = bench.job(texts(0) + "Count to ten" + on, count = 0)
      bench.inTurn(Seq(before, first, repeat).map(Command.Generate(_)))
      assertEquals(first.result.join().ok.completionTokens, 2 * ParkedStore.Rows)
      assertEquals(repeat.cached, first.prompt.inputs.length)
      val pages = (first.prompt.inputs.length + 2L * ParkedStore.Rows) / ParkedStore.Rows
      assert(first.prompt.inputs.length / ParkedStore.Rows > before.prompt.inputs.length / ParkedStore.Rows, first.prompt.inputs.length)
      assertEquals(bench.use.parked, pages * ParkedStore.Rows)
      assertEquals(bench.use.pages, pages)
    }
  }

  test("a history that a shortage of device memory takes from an idle slot is parked first (shared pages)") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda && Fixtures.parksOnHost, "needs a model, CUDA and host memory to park in")
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val bench = Bench(gpu, parallel = 1, sharing = true, Some(Budget))
      val a = texts(0) + "Name a color."
      // (Going on in its slot, the conversation has come back before the shortage.)
      val (first, next, again) = (bench.job(a), bench.job(a + on), bench.job(a + on))
      val taken = bench.aside {
        assertEquals(bench.use.pages, 0L)
        shortage(gpu)
      }
      bench.inTurn(Seq(Command.Generate(first), Command.Generate(next), taken, Command.Generate(again)))
      assert(bench.use.pages > 0 && bench.use.hits == 1, bench.use)
      assert(again.cached >= ParkedStore.Rows && again.cached % ParkedStore.Rows == 0, again.cached)
      assertEquals(again.result.join().ok.completionTokens, 6)
    }
  }

  test("a slot that a shortage of device memory gives back is parked first (a cache in one piece)") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda && Fixtures.parksOnHost, "needs a model, CUDA and host memory to park in")
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val bench = Bench(gpu, parallel = 2, sharing = false, Some(Budget))
      val (a, b) = (texts(0) + "Name a color.", texts(1) + "The next number is")
      val (first, beside, again) = (bench.job(a), bench.job(b), bench.job(a + on))
      // Both go on in their slots: conversations that came back.
      val (next, other) = (bench.job(a + on), bench.job(b + on))
      val both = CompletableFuture.allOf(first.result, beside.result)
      val taken = bench.aside {
        assertEquals(bench.metrics.occupancy.slotsCreated, 2)
        shortage(gpu)
      }
      both.whenComplete((_, _) => { bench.inbox.add(Command.Generate(next)); bench.inbox.add(Command.Generate(other)): Unit }): Unit
      CompletableFuture.allOf(next.result, other.result).whenComplete((_, _) => { bench.inbox.add(taken); bench.inbox.add(Command.Generate(again)): Unit }): Unit
      again.result.whenComplete((_, _) => bench.inbox.add(Command.Shutdown): Unit): Unit
      bench.inbox.add(Command.Generate(first))
      bench.inbox.add(Command.Generate(beside))
      bench.scheduler.run()
      bench.checks.foreach(completed)
      completed(beside.result): Unit
      // The slot with the shorter history was given back; whichever it was, it is parked, and
      // a's second request is answered from its slot or from the store.
      assert(bench.use.pages > 0, bench.use)
      assertEquals(again.result.join().ok.text, next.result.join().ok.text)
      assert(again.cached >= ParkedStore.Rows, again.cached)
    }
  }

  test("an engine says where its conversations are parked, and counts them in /stats and the Prometheus metrics") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda && Fixtures.parksOnHost, "needs a model, CUDA and host memory to park in")
    def request(text: String) = CompletionRequest(Prompt.Raw(text), SamplingParams.Greedy, maxTokens = 4, pastEnd = true)
    // (Not adapting, as the bench above: what is parked here does not depend on what a copy costs.)
    val options = EngineOptions(contextSize = 512, parallel = 1, exact = true, adapting = false)
    Using.resource(Engine.load("qwen3:0.6b", options.copy(parkedBytes = Some(Budget)))) { engine =>
      assertEquals(engine.parkedIn, Some(Right(Budget)))
      assert(Messages.parkedSaid(Right(Budget)).contains("0.1 GiB of host memory"), Messages.parkedSaid(Right(Budget)))
      // (Going on makes each a conversation that came back; asked once more, the first is found parked.)
      val began = Seq(texts(0), texts(1)).map(_ + "Name a color.")
      val results = (began ++ began.map(_ + on) :+ (began(0) + on)).map(text => engine.complete(request(text))().ok)
      assert(results(4).cachedTokens >= ParkedStore.Rows && results.take(4).forall(_.cachedTokens < ParkedStore.Rows), results.map(_.cachedTokens))
      assertEquals(results(4).text, results(2).text)
      // (An engine that is idle publishes what it holds.)
      val stats = Iterator.continually { Thread.sleep(10); MetricsReport.json(engine)("parked_conversations") }.take(500).find(_("hits").num >= 1)
        .getOrElse(fail("the engine never published a hit"))
      assertEquals(stats("misses").num, 4.0)
      assert(stats("tokens_restored").num > 0 && stats("tokens_restored").num <= results(4).cachedTokens, stats)
      assertEquals(stats("budget_bytes").num, Budget.toDouble)
      assert(stats("host_bytes").num > 0 && stats("pages").num > 0 && stats("tokens_parked").num >= stats("tokens_restored").num, stats)
      val samples = MetricsReport.prometheus(engine).linesIterator.collect {
        case s"scallama_parked_${name} ${value}" => name -> value.toLong
      }.toMap
      for (name, field) <- Seq("host_bytes" -> "host_bytes", "budget_bytes" -> "budget_bytes", "pages" -> "pages",
          "lookups_total" -> "lookups", "hits_total" -> "hits", "tokens_restored_total" -> "tokens_restored",
          "tokens_parked_total" -> "tokens_parked", "pages_evicted_total" -> "pages_evicted") do
        assertEquals(samples.get(name), Some(stats(field).num.toLong), name)
    }
    // Without a store nothing is said and nothing is counted; and with a small model that drafts there is none, and why is said.
    Using.resource(Engine.load("qwen3:0.6b", options)) { engine =>
      assertEquals(engine.parkedIn, None)
      assertEquals(MetricsReport.json(engine)("parked_conversations"), ujson.Null)
      assert(!MetricsReport.prometheus(engine).contains("parked"))
    }
    assertEquals(options.parkingUnmet(ModelConfig.fromGguf(Fixtures.quantized.get), drafting = false, sharing = false), Seq.empty)
    assertEquals(options.parkingUnmet(ModelConfig.fromGguf(Fixtures.quantized.get), drafting = true, sharing = false), Seq("a small model that drafts ahead"))
    assert(Messages.parkedSaid(Left("a small model that drafts ahead")).startsWith("Conversations are not parked in host memory with a small model that drafts ahead"))
  }
