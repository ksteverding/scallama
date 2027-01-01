package scallama

import scallama.Fixtures.ok
import scallama.backend.{Backend, CpuBackend, Footprint, KvLayout, KvPages, PageAllocation, Spilled}
import scallama.cuda.{CudaBackend, CudaError}
import scallama.gguf.GgufFile
import scallama.model.{Input, SessionCache, SessionRoom, SlidingWindowFixture, Transformer}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import java.lang.reflect.{InvocationTargetException, Proxy}
import java.util.concurrent.atomic.{AtomicLong, AtomicReference}
import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import scala.annotation.tailrec
import scala.collection.mutable
import scala.util.Using

/** One memory for all slots (`SlotPool`), at the shortage itself: pools of a few pages, on the
  * processor's backend, whose caches of shared pages are counted as a card's are.
  */
class SlotPoolSuite extends CardSuite:
  // A card test serves several schedulers one after another, and the first use of a card prepares its kernels.
  override val cardLimit = scala.concurrent.duration.Duration(150, "s")
  private val page = KvPages.BlockSize

  /** A pass as the backend saw it: the sequences it held, the requests that ran and waited for a
    * slot when it began, and the pages all caches held after it.
    */
  private final case class Seen(sequences: Int, active: Int, waiting: Int, pages: Long)

  /** What a scheduler says of memory while `serve` runs it on this thread, the first thousand lines of it: a
    * scheduler that said the same for ever would fill a log. One that no longer moves is shut down after
    * `seconds`, and its test fails by what it then lacks.
    */
  private final class Listening(seconds: Int, shutdown: () => Unit):
    val said = mutable.ArrayBuffer.empty[String]
    /** What a test does at each line, on the scheduler's thread, where the scheduler says it. */
    val each = mutable.ArrayBuffer.empty[String => Unit]
    private val line = new java.io.ByteArrayOutputStream
    private val lines = new java.io.PrintStream(new java.io.OutputStream:
      def write(byte: Int): Unit =
        if byte != '\n' then { if line.size < 400 then line.write(byte) }
        else
          val whole = line.toString
          line.reset()
          if said.length < 1000 then said += whole
          each.foreach(_(whole))
    , true)
    def serve(run: => Unit): Unit =
      val late  = java.util.concurrent.atomic.AtomicBoolean(false)
      val limit = CompletableFuture.runAsync(() => { late.set(true); shutdown() }, CompletableFuture.delayedExecutor(seconds, java.util.concurrent.TimeUnit.SECONDS))
      try Console.withErr(lines)(run)
      finally
        limit.cancel(false): Unit
        if late.get then Console.err.println(s"a scheduler was shut down after $seconds s; the last it said:\n${said.takeRight(20).mkString("\n")}")
    /** How often a request was put aside, and how often one came back. */
    def putAside: Int = said.count(_.contains("is put aside"))
    def cameBack: Int = said.count(_.contains("was put aside goes on"))

  /** A scheduler of `slots` slots of eight pages over `pool`, on a backend that says what it sees and
    * has memory for `card` pages, where that is given: beyond them it refuses as a full card does,
    * once nobody gives a page back. With `whole` the caches are in one piece, in slots of 32 pages, and without
    * `room` the host has no memory for rows that are to wait there. With `lookup` it drafts from the text, as the
    * engine has it for a model without experts. With `stable` its passes are those of stable batching, which the
    * options take for a card's.
    */
  private final class Serving(file: GgufFile, pool: Option[SlotPool], slots: Int, card: Option[Long] = None, whole: Boolean = false, room: Boolean = true, lookup: Boolean = false,
      stable: Boolean = false):
    val metrics   = Metrics()
    /** The most bytes of rows that waited in host memory when a step ended. */
    val aside     = AtomicLong(0L)
    val inbox     = LinkedBlockingQueue[Command]()
    val seen      = mutable.ArrayBuffer.empty[Seen]
    val retired   = mutable.ArrayBuffer.empty[Job]
    val watching  = mutable.ArrayBuffer.empty[Seen => Unit]
    /** The most pages all caches ever held, also in what no pass of the scheduler read. */
    val most      = AtomicLong(0L)
    /** The rows of all passes: what was read and written, and read again. */
    val rows      = AtomicLong(0L)
    private val tokenizer = Tokenizer.fromGguf(file)
    private val pageBytes = AtomicLong(1L)
    /** What the scheduler has the backend ask when it finds no memory, as a card's does on the scheduler's thread. */
    val givers    = mutable.ArrayBuffer.empty[() => Boolean]
    /** Set for the next cache that goes to host memory to be lost on the way, as where a card fails to give its memory back. */
    val losing    = java.util.concurrent.atomic.AtomicBoolean(false)
    private def lost(cache: Any): Boolean = losing.getAndSet(false) && (throw scallama.backend.KvLost(s"a test lost $cache", IllegalStateException("lost")))
    private val backend = new CpuBackend():
      private val caches = mutable.ArrayBuffer.empty[KvCache]
      private val bytes  = mutable.ArrayBuffer.empty[Long]
      private val caps   = mutable.ArrayBuffer.empty[Long]
      // Caches in one piece are read where the scheduler says what they hold, after each of its steps.
      private def held = if whole then Math.ceilDiv(metrics.occupancy.cacheBytes, pageBytes.get) else bytes.headOption.fold(0L)(physicalKvBytes(caches.toSeq) / _)
      // They begin with 512 positions here, as where experts borrow what a sequence does not use: a few hundred rows reach the shortage.
      override private[scallama] def expertsBorrow: Boolean = whole
      // Their rows wait aside as a card's do in host memory: the cache they were written to keeps them, and counts for nothing.
      // A cache without rows goes whatever the host has, as a card's does.
      override private[scallama] def stowKv(cache: KvCache, rows: Int): Option[Spilled[KvLayout, KvCache]] = Option.when(whole && (room || rows == 0) && !lost(cache))(new Spilled[KvLayout, KvCache]:
        def back(size: KvLayout): KvCache =
          val to = kvCache(size)
          copyKv(cache, to, rows)
          to
        def bytes: Long = if rows == 0 then 0L else kvCacheBytes(cache.layout)
        def close(): Unit = ())
      override def pagedKvCache(layout: KvLayout): KvCache =
        val cache = super.pagedKvCache(layout)
        caches += cache
        bytes += kvCacheBytes(page, layout.layers.map(_.width))
        cache
      override def onKvShortage(reclaim: () => Boolean, last: Boolean): Unit = givers += reclaim
      // As the card's page pool takes it (`cuda.PagePool.cap`): its own reclaimer gives, or the page is refused.
      override def capKvPages(pageBytes: Long, pages: Long, reclaim: () => Boolean): Unit =
        caps += pages
        givers += reclaim
      @tailrec private def short(wanted: Int): Boolean =
        (card ++ caps).exists(_ < held + wanted) && (!givers.exists(_()) || short(wanted))
      override def prepareKvAppend(cache: KvCache, from: Int, until: Int, optional: Boolean): Unit =
        if short(cache.paging.fold(0)(_.table.needed(from, until))) then throw CudaError("no page", outOfMemory = true)
        else super.prepareKvAppend(cache, from, until, optional)
        most.updateAndGet(_.max(held)): Unit
      override def passed(sequences: Int, rows: Int, nanos: Long): Unit =
        Serving.this.rows.addAndGet(rows): Unit
        val now = Seen(sequences, metrics.occupancy.active, metrics.occupancy.waiting, held)
        aside.updateAndGet(_.max(metrics.occupancy.stowedBytes)): Unit
        seen += now
        watching.foreach(_(now))
    private val model = Transformer(backend, file, maxBatch = 8)
    pageBytes.set(model.cacheBytes(page))

    def job(length: Int, seed: Int, tokens: Int, onText: () => Unit = () => (), logProbs: Option[Int] = None): Job =
      val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, tokens, pastEnd = true, logProbs = logProbs)
      Job(request, Encoded(Input.tokens(SlidingWindowFixture.tokens(length, seed)), Nil), _ => onText(), metrics, tokenizer)

    /** A request for what `first` asked and what it answered, and `more` tokens behind that: its next turn.
      * With `kept`, for no more than so many tokens of the answer.
      */
    def next(first: Job, more: Int, tokens: Int, kept: Int = Int.MaxValue): Job =
      val said = first.result.join().ok.logProbs.map(_.token).toArray.take(kept)
      val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, tokens, pastEnd = true, logProbs = Some(1))
      Job(request, Encoded(first.prompt.inputs ++ Input.tokens(said ++ SlidingWindowFixture.tokens(more, 11)), Nil), _ => (), metrics, tokenizer)

    /** The request of `job` again, for this scheduler. */
    def same(job: Job): Job = Job(job.request, job.prompt, _ => (), metrics, tokenizer)

    /** A request whose prompt begins as that of `first` and goes on with `more` tokens of its own. */
    def behind(first: Job, more: Int, seed: Int, tokens: Int): Job =
      val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, tokens, pastEnd = true, logProbs = Some(3))
      Job(request, Encoded(first.prompt.inputs ++ Input.tokens(SlidingWindowFixture.tokens(more, seed)), Nil), _ => (), metrics, tokenizer)

    /** The passes in their order, each kind with how often it came in a row: sequences/running/waiting/pages. */
    def passes: String =
      seen.foldLeft(Vector.empty[(Seen, Int)]) {
        case (runs :+ ((last, times)), pass) if last == pass => runs :+ (last -> (times + 1))
        case (runs, pass) => runs :+ (pass -> 1)
      }.map((pass, times) => s"${pass.sequences}/${pass.active}/${pass.waiting}/${pass.pages} x$times").mkString(", ")

    def send(jobs: Job*): Unit = jobs.foreach(j => inbox.put(Command.Generate(j)))
    def after(jobs: Job*)(next: => Unit): Unit = CompletableFuture.allOf(jobs.map(_.result)*).whenComplete((_, _) => next): Unit
    def shutdown(): Unit = inbox.put(Command.Shutdown)

    val heard = Listening(60, () => shutdown())
    private val scheduler = AtomicReference(Option.empty[Scheduler])
    private val options   = EngineOptions(device = if stable then Device.Cuda else Device.Cpu, contextSize = (if whole then 32 else 8) * page, parallel = slots, stableBatching = stable)
    /** Whether the engine's stable batching applies to the model, so that a test says something of it. */
    def stableApplies: Boolean = options.stableText(model.config, sharing = !whole)
    def run(): Unit = heard.serve {
      scheduler.set(Some(Scheduler(model, None, None, None, None, options, !whole, metrics, Set.empty, inbox,
        retirement = retired += _, pool = pool, lookup = lookup, lookupRequests = PromptLookup.FewRequests)))
      scheduler.get.foreach(_.run())
    }

    /** The sequence of `job` while it runs, read out of the scheduler: for what a draft does to it at a moment a test chooses. */
    def sessionOf(job: Job): Option[Transformer#Session] = scheduler.get.flatMap { made =>
      classOf[Scheduler].getMethod("active").invoke(made) match
        case running: mutable.ArrayBuffer[?] => running.collectFirst { case r: Product if r.productElement(0) == job => r.productElement(1) }.collect { case session: Transformer#Session => session }
        case _ => None
    }

  private def serving[A](pool: Option[SlotPool], slots: Int, card: Option[Long] = None, whole: Boolean = false, room: Boolean = true, lookup: Boolean = false, stable: Boolean = false)(
      test: Serving => A): A =
    SlidingWindowFixture.modelFile(37, everywhere = true, trained = (if whole then 32 else 8) * page, assistant = true)(file => test(Serving(file, pool, slots, card, whole, room, lookup, stable)))

  /** What the request of `job` writes where it is alone, in slots of the same kind. */
  private def alone(job: Job, whole: Boolean = false, stable: Boolean = false): Seq[(Int, Long, Seq[(Int, Long)])] = serving(None, slots = 1, whole = whole, stable = stable) { s =>
    val same = s.same(job)
    s.send(same)
    s.after(same)(s.shutdown())
    s.run()
    written(same)
  }

  /** What a request wrote, to the bit: each token with its log probability and the alternatives' ones. */
  private def written(job: Job): Seq[(Int, Long, Seq[(Int, Long)])] =
    job.result.join().ok.logProbs.map(t => (t.token, java.lang.Double.doubleToRawLongBits(t.logProb), t.top.map(a => (a.token, java.lang.Double.doubleToRawLongBits(a.logProb)))))

  test("the pool takes whole slabs of the room and spares pages for what nobody can count; a slot's context is what one conversation has alone") {
    val plan = PageAllocation(pageBytes = 1000, pagesPerSlab = 10, slabBytes = 10240)
    // 100 slabs and 5 kB over: 1,000 pages, of which two a slot are spared.
    val pool = SlotPool.within(100 * 10240L + 5000, plan, slots = 4, context = 40960).get
    assertEquals(pool, SlotPool(992, spare = 8))
    assertEquals(pool.positions, 992L * page)
    assertEquals(pool.alone(40960), 40960)
    // A model that takes more than the pool holds gets what it holds, in the steps of a context.
    assertEquals(pool.alone(131072), 992 * page / Footprint.Step * Footprint.Step)
    assert(pool.alone(131072) <= pool.positions)
    // A room that does not hold the least a context has for one conversation makes no pool.
    assertEquals(SlotPool.within(10240L * (SessionCache.First / page / 10 + 1), plan, slots = 4, context = 40960), None)
    assertEquals(SlotPool.within(0L, plan, slots = 4, context = 40960), None)
    // A larger room never gives a shorter context.
    val contexts = (0L to 400L).flatMap(slabs => SlotPool.within(slabs * 10240, plan, 4, 131072).map(_.alone(131072)))
    assert(contexts.nonEmpty && contexts.sliding(2).forall(pair => pair.head <= pair.last), contexts)
  }

  test("a pool for contiguous caches must hold the first allocation and one growth step") {
    val needed = SessionCache.First + SessionCache.Least
    val spare = 2L * SlotPool.Margin
    def pool(pages: Long) = SlotPool.whole((pages + spare) * page, page, slots = 2, context = needed)(SlotPool.pagesOf(_))
    val pages = SlotPool.pagesOf(needed)
    assertEquals(pool(pages - 1), None)
    assertEquals(pool(pages), Some(SlotPool(pages, spare)))
  }

  test("a grant is the prompt and an allowance for the answer, within the context and the pool") {
    val pool = SlotPool(100, allowance = 2048)
    assertEquals(pool.grant(prompt = 1000, maxTokens = Int.MaxValue, context = 8192), SlotPool.pagesOf(3048))
    assertEquals(pool.grant(prompt = 1000, maxTokens = 24, context = 8192), 16L)
    assertEquals(pool.grant(prompt = 1000, maxTokens = 25, context = 8192), 17L)
    assertEquals(pool.grant(prompt = 1000, maxTokens = Int.MaxValue, context = 2000), SlotPool.pagesOf(2000))
    // One conversation alone always fits: no grant is more than the pool.
    assertEquals(pool.grant(prompt = 6300, maxTokens = Int.MaxValue, context = 8192), 100L)
    assertEquals(pool.grant(prompt = 0, maxTokens = 0, context = 8192), 0L)
  }

  test("the engine does not take the pool by itself yet; the variable turns it on where a model is eligible") {
    assert(!SlotPool.chosen(eligible = true, setting = None))
    assert(!SlotPool.chosen(eligible = true, setting = Some("0")))
    assert(SlotPool.chosen(eligible = true, setting = Some("1")))
    // What is not eligible (experts, a split, a state beside the cache) is not in it, whatever is set.
    assert(!SlotPool.chosen(eligible = false, setting = Some("1")))
  }

  test("with a pool the engine's context is one conversation's, and a named context is kept") {
    val pool = SlotPool(992, spare = 8)
    val four = EngineOptions(parallel = 4, contextAsFits = true)
    def bytes(positions: Int) = 1000L * positions
    val quarter = Engine.slotContext(131072, four, Some(40L << 20), bytes)
    assertEquals(Engine.slotContext(131072, four, Some(40L << 20), bytes, pool = Some(pool)), pool.alone(131072))
    assert(pool.alone(131072) > quarter, s"${pool.alone(131072)} against $quarter")
    assertEquals(Engine.slotContext(32768, four.copy(contextAsFits = false), Some(40L << 20), bytes, pool = Some(pool)), 32768)
    assertEquals(Engine.slotContext(131072, four.copy(parallel = 1), Some(40L << 20), bytes, pool = Some(pool)), 131072)
  }

  test("a request waits at the door until its prompt and its allowance have their pages, and those behind it wait their turn") {
    for pool <- Seq(Some(SlotPool(7, allowance = 4)), None) do serving(pool, slots = 4) { s =>
      // Three grants of three pages and one of one, in a pool of seven: the third waits, and the fourth behind it.
      val jobs = Seq(s.job(2 * page, 1, 4), s.job(2 * page, 3, 4), s.job(2 * page, 5, 4), s.job(4, 9, 4))
      s.send(jobs*)
      s.after(jobs*)(s.shutdown())
      s.run()
      assertEquals(jobs.map(_.result.join().ok).map(r => (r.finish, r.completionTokens)), Seq.fill(4)(FinishReason.Length -> 4))
      if pool.isDefined then
        assert(s.seen.forall(_.pages <= 7), s.passes)
        assert(s.seen.exists(pass => pass.active == 2 && pass.waiting == 2), s.passes)
        // The small one would fit beside the first two, and does not pass the one before it.
        assert(!s.seen.exists(pass => pass.waiting > 0 && pass.active > 2), s.passes)
      // Without a pool all four are read at once, and hold more than the seven pages.
      else assert(s.seen.exists(_.active == 4) && s.seen.exists(_.pages > 7), s.passes)
    }
  }

  test("a request whose client goes away while it waits at the door leaves the queue, and the one behind it enters") {
    serving(Some(SlotPool(7, allowance = 4)), slots = 4) { s =>
      // Two grants of three pages fill six of the seven: the third waits at the door, and the small fourth behind it.
      val running = Seq(s.job(2 * page, 1, 60), s.job(2 * page, 3, 60))
      val gone    = s.job(2 * page, 5, 4)
      val small   = s.job(4, 9, 4)
      s.watching += (pass => if pass.waiting == 2 then gone.result.cancel(true): Unit)
      s.send((running :+ gone :+ small)*)
      s.after((running :+ small)*)(s.shutdown())
      s.run()
      assert(gone.result.isCancelled, s.passes)
      assertEquals((running :+ small).map(_.result.join().ok).map(r => (r.finish, r.completionTokens)), Seq(FinishReason.Length -> 60, FinishReason.Length -> 60, FinishReason.Length -> 4))
      // The small one took the seventh page beside the two that ran: nobody waited for the one that had gone.
      assert(s.seen.exists(pass => pass.active == 3 && pass.waiting == 0), s.passes)
      assert(s.seen.forall(_.pages <= 7) && !s.retired.contains(gone), (s.passes, s.retired.length))
    }
  }

  test("a request beyond its allowance waits in place for a page until another ends, goes on with the same answer, and is served before who came later") {
    def alone = serving(None, slots = 1) { s =>
      val waiter = s.job(page, 3, 100, logProbs = Some(3))
      s.send(waiter)
      s.after(waiter)(s.shutdown())
      s.run()
      written(waiter)
    }
    serving(Some(SlotPool(4, allowance = 8)), slots = 3) { s =>
      val sent = mutable.Set.empty[String]
      // The waiter wants a third page while the mover, which came later, has the two pages of its grant: the pool of four
      // has one for the waiter only when the mover is done and its conversation, then idle, gives way.
      val mover = s.job(2 * page - 20, 1, 20)
      val later = s.job(page, 5, 4)
      lazy val waiter: Job = s.job(page, 3, 100, logProbs = Some(3), onText = () =>
        if waiter.completionTokens >= 60 && sent.add("mover") then s.send(mover))
      s.watching += (pass => if pass.active == 2 && pass.sequences == 1 && sent.add("later") then s.send(later))
      s.send(waiter)
      s.after(waiter, mover)(if sent("later") then s.after(later)(s.shutdown()) else s.shutdown())
      s.run()
      assertEquals(Seq(waiter, mover).map(_.result.join().ok).map(r => (r.finish, r.completionTokens)), Seq(FinishReason.Length -> 100, FinishReason.Length -> 20))
      assert(s.seen.forall(_.pages <= 4), s.passes)
      // While the mover wrote, the waiter was in no pass: it stood at the end of its second page.
      assert(s.seen.count(pass => pass.active == 2 && pass.sequences == 1) > 10, s.passes)
      assert(sent("later"), "nobody was seen waiting in place")
      assertEquals(later.result.join().ok.completionTokens, 4)
      // Who came while the waiter stood still got no slot before it had gone on and ended.
      assertEquals(s.retired.toSeq, Seq(mover, waiter, later))
      assertEquals(written(waiter), alone)
    }
  }

  test("when every running request waits for a page, the newest is put aside, comes back when the oldest has ended, and both write what they write alone") {
    // A pool of six pages, and none.
    for pool <- Seq(Some(SlotPool(6, allowance = 8)), None) do serving(pool, slots = 2) { s =>
      // Two grants of three pages fill the six; both then want a fourth page in the same step.
      val oldest = s.job(2 * page, 1, 250, logProbs = Some(3))
      val newest = s.job(2 * page, 3, 250, logProbs = Some(3))
      // The six to the last page: only there if everything the two held came back.
      val whole  = s.job(5 * page, 7, 8)
      s.send(oldest, newest)
      s.after(oldest, newest)(s.send(whole))
      s.after(whole)(s.shutdown())
      s.run()
      val Seq(first, second, last) = Seq(oldest, newest, whole).map(_.result.join().ok)
      assertEquals((first.finish, first.completionTokens), (FinishReason.Length, 250))
      // No answer ends for memory: the newest stood aside with nothing of the pool, and read its own text again when the oldest was done.
      assertEquals((second.finish, second.completionTokens), (FinishReason.Length, 250))
      assertEquals((last.finish, last.completionTokens), (FinishReason.Length, 8))
      if pool.isDefined then
        assertEquals(s.seen.map(_.pages).max, 6L, s.passes)
        // The oldest wrote on alone from where both stood, at the end of their third pages, with the pages of the newest.
        assert(s.seen.count(pass => pass.active == 2 && pass.sequences == 1) > 150, s.passes)
        assertEquals(s.retired.toSeq, Seq(oldest, newest, whole))
        assertEquals((s.heard.putAside, s.heard.cameBack), (1, 1), s.heard.said)
        assertEquals(written(oldest), alone(oldest))
        assertEquals(written(newest), alone(newest))
      else assert(s.seen.map(_.pages).max > 6 && !s.seen.exists(pass => pass.active == 2 && pass.sequences == 1), s.passes)
    }
  }

  test("a request that shares the beginning of its prompt with the one beside it is put aside and comes back to those pages, and both write what they write alone") {
    serving(Some(SlotPool(8, allowance = 8)), slots = 2) { s =>
      // Two pages that both have, counted once: the oldest holds them, the newest reads ten tokens of its own behind them.
      val oldest = s.job(2 * page, 1, 300, logProbs = Some(3))
      val newest = s.behind(oldest, 10, 3, 300)
      s.send(oldest, newest)
      s.after(oldest, newest)(s.shutdown())
      s.run()
      assertEquals(Seq(oldest, newest).map(_.result.join().ok).map(r => (r.finish, r.completionTokens)), Seq(FinishReason.Length -> 300, FinishReason.Length -> 300))
      // The eight pages were full with the two shared and three of each: the newest gave its three and kept none.
      assertEquals((s.seen.map(_.pages).max, s.heard.putAside, s.heard.cameBack), (8L, 1, 1), (s.passes, s.heard.said))
      assertEquals(s.retired.toSeq, Seq(oldest, newest))
      // It came back to the two pages the oldest had left in its slot, and read again only what stood behind them when it
      // was put aside, at the end of its fifth page: the 128 of the beginning were read once, by the oldest. The last
      // token of an answer is not read.
      assertEquals(s.rows.get, (2L * page + 299) + (10 + 299) + (5 * page - 2 * page), s.passes)
      assertEquals(written(oldest), alone(oldest))
      assertEquals(written(newest), alone(newest))
    }
  }

  test("a request within its share of the pool is not put aside while another has more: the newest with more goes, and all write what they write alone") {
    // Twelve pages for three slots, a share of four. Two requests of five pages and one of two fill them; then each wants a page more.
    serving(Some(SlotPool(12, allowance = 8)), slots = 3) { s =>
      val first  = s.job(4 * page, 1, 200, logProbs = Some(3))
      val second = s.job(4 * page, 3, 200, logProbs = Some(3))
      val small  = s.job(page, 5, 150, logProbs = Some(3))
      val jobs   = Seq(first, second, small)
      // How long each stood still while it had begun and not ended, in passes.
      val still  = mutable.Map.empty[Job, (Int, Int, Int)].withDefaultValue((0, 0, 0))
      s.watching += (_ => for job <- jobs if job.completionTokens > 0 && !job.result.isDone do
        val (tokens, now, most) = still(job)
        val run = if job.completionTokens == tokens then now + 1 else 0
        still(job) = (job.completionTokens, run, most.max(run)))
      s.send(jobs*)
      s.after(jobs*)(s.shutdown())
      s.run()
      assertEquals(jobs.map(_.result.join().ok).map(r => (r.finish, r.completionTokens)), Seq(FinishReason.Length -> 200, FinishReason.Length -> 200, FinishReason.Length -> 150))
      // The newest of the three has two pages and stays: the second, the newer of the two with five, stood aside until the first had ended,
      // since its text with the next row is six pages. The first waited in place for a few passes, until the other two wanted a page too.
      assert(still(small)._3 <= 2 && still(first)._3 < 30 && still(second)._3 > 50, jobs.map(still))
      assertEquals((s.heard.putAside, s.heard.cameBack, s.retired.toSeq), (1, 1, Seq(small, first, second)), s.heard.said)
      assertEquals(s.seen.map(_.pages).max, 12L, s.passes)
      for job <- jobs do assertEquals(written(job), alone(job))
    }
  }

  test("a request that was put aside lets others in for the pool's patience, and after it nobody enters until it has ended") {
    // With patience a short request that comes while one stands aside is served beside the oldest; without it waits at the door.
    for patience <- Seq(SlotPool.Patience, 0.0) do serving(Some(SlotPool(6, allowance = 8, patience = patience)), slots = 3) { s =>
      val oldest = s.job(2 * page, 1, 250)
      val newest = s.job(2 * page, 3, 250)
      val short  = s.job(page, 5, 4)
      lazy val sent = s.send(short)
      s.heard.each += (line => if line.contains("is put aside") then sent)
      s.send(oldest, newest)
      s.after(oldest, newest, short)(s.shutdown())
      s.run()
      assertEquals(Seq(oldest, newest, short).map(_.result.join().ok).map(r => (r.finish, r.completionTokens)), Seq(FinishReason.Length -> 250, FinishReason.Length -> 250, FinishReason.Length -> 4))
      assertEquals(s.retired.toSeq, if patience > 0 then Seq(short, oldest, newest) else Seq(oldest, newest, short), s.heard.said)
    }
  }

  test("a request that came back from standing aside is not left behind again: nobody enters until it has ended") {
    // Within the patience: a short request that comes as the newest goes on waits at the door for it.
    serving(Some(SlotPool(6, allowance = 8)), slots = 3) { s =>
      val oldest = s.job(2 * page, 1, 250)
      val newest = s.job(2 * page, 3, 250)
      val short  = s.job(page, 5, 4)
      lazy val sent = s.send(short)
      s.heard.each += (line => if line.contains("goes on after") then sent)
      s.send(oldest, newest)
      s.after(oldest, newest, short)(s.shutdown())
      s.run()
      assertEquals(Seq(oldest, newest, short).map(_.result.join().ok).map(r => (r.finish, r.completionTokens)), Seq(FinishReason.Length -> 250, FinishReason.Length -> 250, FinishReason.Length -> 4))
      assertEquals((s.heard.putAside, s.heard.cameBack), (1, 1), s.heard.said)
      assertEquals(s.retired.toSeq, Seq(oldest, newest, short), s.heard.said)
    }
  }

  test("a request whose client goes away while it stands aside leaves, and what it would have had goes to the others") {
    serving(Some(SlotPool(6, allowance = 8)), slots = 2) { s =>
      val oldest = s.job(2 * page, 1, 250)
      val newest = s.job(2 * page, 3, 250)
      val whole  = s.job(5 * page, 7, 8)
      s.heard.each += (line => if line.contains("is put aside") then newest.result.cancel(true): Unit)
      s.send(oldest, newest)
      s.after(oldest)(s.send(whole))
      s.after(oldest)(s.after(whole)(s.shutdown()))
      s.run()
      assert(newest.result.isCancelled, s.heard.said)
      assertEquals(Seq(oldest, whole).map(_.result.join().ok).map(r => (r.finish, r.completionTokens)), Seq(FinishReason.Length -> 250, FinishReason.Length -> 8))
      assertEquals((s.heard.putAside, s.heard.cameBack, s.retired.toSeq), (1, 0, Seq(newest, oldest, whole)), s.heard.said)
    }
  }

  test("with drafts looked up in the text a request is put aside and reads its own text again as without them") {
    val texts = Seq(1, 3).map { seed =>
      serving(None, slots = 1) { s => val job = s.job(2 * page, seed, 250); s.send(job); s.after(job)(s.shutdown()); s.run(); job.result.join().ok.text }
    }
    serving(Some(SlotPool(6, allowance = 8)), slots = 2, lookup = true) { s =>
      val oldest = s.job(2 * page, 1, 250)
      val newest = s.job(2 * page, 3, 250)
      s.send(oldest, newest)
      s.after(oldest, newest)(s.shutdown())
      s.run()
      val answers = Seq(oldest, newest).map(_.result.join().ok)
      assertEquals(answers.map(r => (r.finish, r.completionTokens)), Seq.fill(2)(FinishReason.Length -> 250), s.heard.said)
      assertEquals((s.heard.putAside, s.heard.cameBack), (1, 1), s.heard.said)
      assertEquals(answers.map(_.text), texts)
    }
  }

  test("a request the pool holds no more of even alone ends as at a full context") {
    // Slots of eight pages over a pool of four: the answer fills the fourth page with nobody beside it.
    serving(Some(SlotPool(4, allowance = 8)), slots = 2) { s =>
      val job = s.job(2 * page, 1, 250)
      s.send(job)
      s.after(job)(s.shutdown())
      s.run()
      val answer = job.result.join().ok
      assertEquals((answer.finish, answer.completionTokens), (FinishReason.Context, 2 * page + 1))
      assertEquals(s.seen.map(_.pages).max, 4L, s.passes)
    }
  }

  test("a client that fails with the last text of an answer that ends for memory fails its own request, and the next is served") {
    serving(Some(SlotPool(4, allowance = 8)), slots = 2) { s =>
      // Alone it comes to the pool's last page and ends there. Nobody ran in that step, so the text of its
      // last token was not handed on yet: it goes to a client that is gone by then.
      val gone = s.job(2 * page, 1, 250, onText = () => if s.heard.said.exists(_.contains("one ends after")) then throw java.io.IOException("the client went away"))
      val next = s.job(page, 3, 5)
      s.send(gone)
      s.after(gone)(s.send(next))
      s.after(gone, next)(s.shutdown())
      s.run()
      assertEquals(intercept[java.util.concurrent.CompletionException](gone.result.join()).getCause.getMessage, "the client went away")
      assertEquals(gone.completionTokens, 2 * page + 1)
      assertEquals(next.result.join().ok.completionTokens, 5)
    }
  }

  test("a request that goes away in the step in which nobody ran gives its memory back, and the one that waits beside it is neither ended nor put aside") {
    serving(Some(SlotPool(6, allowance = 8)), slots = 2) { s =>
      // Two grants of three pages fill the six, and both want a fourth page in the same step. The client of the
      // newest goes away as it begins to wait: it has ended, and is taken out as the next step begins.
      val oldest = s.job(2 * page, 1, 250)
      val newest = s.job(2 * page, 3, 250)
      val began  = java.util.concurrent.atomic.AtomicInteger(0)
      s.heard.each += (line => if line.contains("waits in place") && began.incrementAndGet() == 2 then newest.result.cancel(true): Unit)
      s.send(oldest, newest)
      s.after(oldest)(s.shutdown())
      s.run()
      assert(newest.result.isCancelled && began.get >= 2, s.heard.said)
      assertEquals(Some(oldest.result.join().ok).map(r => (r.finish, r.completionTokens)), Some(FinishReason.Length -> 250))
      assert(!s.heard.said.exists(_.contains("one ends after")) && s.heard.putAside == 0, s.heard.said)
    }
  }

  test("a draft takes no page that the gate would not give: beside a request that drafts beyond its grant, one within its grant has all of it") {
    serving(Some(SlotPool(8, allowance = 2 * page)), slots = 2) { s =>
      val sent   = mutable.Set.empty[String]
      // Two grants of four pages fill the eight. The first is at the end of its own when the second begins.
      val within = s.job(2 * page, 3, 2 * page)
      lazy val beyond: Job = s.job(2 * page, 1, 300, onText = () => if beyond.completionTokens >= 100 && sent.add("within") then s.send(within))
      // What a draft does, after every pass: eight rows behind the next token, taken through the sequence's own door for them.
      val drafts = mutable.ArrayBuffer.empty[Boolean]
      s.watching += (_ => drafts ++= s.sessionOf(beyond).map(_.capacity.reserveOptional(9)))
      s.send(beyond)
      s.after(beyond, within)(s.shutdown())
      s.run()
      assertEquals(Seq(beyond, within).map(_.result.join().ok).map(r => (r.finish, r.completionTokens)), Seq(FinishReason.Length -> 300, FinishReason.Length -> 2 * page))
      assert(s.most.get <= 8, s.passes)
      // A draft has its rows where their page is there or the pool has one for it, and is left out while the page is the other's.
      assert(drafts.count(identity) > 100 && drafts.count(!_) > 50, drafts.groupBy(identity).view.mapValues(_.length).toMap)
      // The first stood at the end of its fourth page until the second had written all of its answer.
      assertEquals(s.retired.toSeq, Seq(within, beyond))
    }
  }

  test("a cache in one piece is promised the row behind a draft, and idle conversations give way for it") {
    // The doors a draft takes its rows through: that of a prompt lookup and a prediction, and that of an assistant.
    for door <- Seq[(SessionRoom, Int) => Boolean](_.reserveOptional(_), (room, rows) => room.draft(rows - 1, throw _).contains(rows - 1)) do
      serving(Some(SlotPool(32, spare = 8, allowance = 8)), slots = 4, whole = true) { s =>
        val idle = s.job(300, 5, 4)
        val long = s.job(17 * page, 1, 300)
        // What a draft does, after every pass of the answer: eight rows behind the next token. Where the model keeps
        // them all, the sequence stands behind the last of them, and the token it writes then needs the next row.
        val behind = mutable.ArrayBuffer.empty[(Int, Boolean)]
        s.watching += (_ => if long.completionTokens > 0 then s.sessionOf(long).foreach { session =>
          if door(session.capacity, 9) then behind += session.position -> session.capacity.room(10) })
        s.send(idle)
        s.after(idle)(s.send(long))
        s.after(idle, long)(s.shutdown())
        s.run()
        assertEquals(Some(long.result.join().ok).map(r => (r.finish, r.completionTokens)), Some(FinishReason.Length -> 300))
        assert(behind.length > 250, behind.length)
        assertEquals(behind.collect { case (position, false) => position }.toSeq, Nil)
      }
  }

  test("where the pool has memory left no draft is refused: of two requests beyond their grants each has the rows of every draft") {
    for whole <- Seq(false, true) do serving(Some(SlotPool(if whole then 128 else 32, spare = 4, allowance = 8)), slots = 2, whole = whole) { s =>
      val both   = Seq(s.job(2 * page, 1, 200), s.job(2 * page, 3, 200))
      // After every pass, for each of them: eight rows behind the next token, across the borders of their pages too.
      val drafts = mutable.ArrayBuffer.empty[Boolean]
      s.watching += (_ => both.filter(_.completionTokens > 0).foreach(job => drafts ++= s.sessionOf(job).map(_.capacity.reserveOptional(9))))
      s.send(both*)
      s.after(both*)(s.shutdown())
      s.run()
      assertEquals(both.map(_.result.join().ok).map(r => (r.finish, r.completionTokens)), Seq.fill(2)(FinishReason.Length -> 200))
      assert(drafts.length > 300, drafts.length)
      assertEquals(drafts.count(!_), 0)
    }
  }

  test("an idle conversation gives way, the one idle longest first, and is answered as before when it returns") {
    for pool <- Seq(Some(SlotPool(4, allowance = 4)), None) do serving(pool, slots = 3) { s =>
      val first  = s.job(page + 30, 1, 4, logProbs = Some(1))
      val second = s.job(page + 30, 3, 4, logProbs = Some(1))
      val third  = s.job(page + 30, 5, 4, logProbs = Some(1))
      lazy val firstAgain  = s.next(first, 2, 4)
      lazy val secondAgain = s.next(second, 2, 4)
      // Each holds two pages. The third takes those of the first, which has been idle longest.
      s.send(first)
      s.after(first)(s.send(second))
      s.after(second)(s.send(third))
      s.after(third)(s.send(secondAgain))
      s.after(third)(s.after(secondAgain)(s.send(firstAgain)))
      s.after(third)(s.after(secondAgain)(s.after(firstAgain)(s.shutdown())))
      s.run()
      val prompt = page + 30
      assert(secondAgain.result.join().ok.cachedTokens >= prompt, secondAgain.result.join())
      if pool.isDefined then
        assert(s.seen.forall(_.pages <= 4), s.passes)
        assertEquals(firstAgain.result.join().ok.cachedTokens, 0)
      else assert(firstAgain.result.join().ok.cachedTokens >= prompt && s.seen.exists(_.pages > 4), s.passes)
      // Read again or not, its next turn is what it is for a request that is alone.
      val reference = serving(None, slots = 1) { alone =>
        val again = alone.same(firstAgain)
        alone.send(again)
        alone.after(again)(alone.shutdown())
        alone.run()
        written(again)
      }
      assertEquals(written(firstAgain), reference)
    }
  }

  test("a prompt the pool never holds is refused at once as too long, and nobody waits for it") {
    serving(Some(SlotPool(2, allowance = 4)), slots = 2) { s =>
      val long  = s.job(2 * page + 1, 1, 4)
      val short = s.job(page, 3, 4)
      s.send(long, short)
      s.after(long, short)(s.shutdown())
      s.run()
      assertEquals(long.result.join(), Left(Rejection.ContextOverflow(2 * page + 1, 2 * page)))
      assertEquals(short.result.join().ok.completionTokens, 4)
    }
  }

  test("a card that has no page where the pool counts one ends the request that asked, at once and with its pages given back") {
    // A pool of eight pages on a card of six, and the card alone: both requests hold three pages when each wants a fourth.
    for pool <- Seq(Some(SlotPool(8, allowance = 8)), None) do serving(pool, slots = 2, card = Some(6L)) { s =>
      val asks  = s.job(2 * page, 1, 250)
      val other = s.job(2 * page, 3, 250)
      val whole = s.job(5 * page, 7, 8)
      s.send(asks, other)
      s.after(asks, other)(s.send(whole))
      s.after(whole)(s.shutdown())
      s.run()
      // Nobody stood still with pages in hand: the one the card turned away was out of the next pass for good.
      assert(!s.seen.exists(pass => pass.active == 2 && pass.sequences == 1), s.passes)
      val ended = scala.util.Try(asks.result.join()).map(_.ok).map(r => (r.finish, r.completionTokens))
      // With a pool its answer ends as at a full context; without one with the driver's error, as it always did.
      if pool.isDefined then assertEquals(ended, scala.util.Success((FinishReason.Context, page + 1)))
      else assert(ended.failed.toOption.flatMap(scallama.backend.MemoryFault.find(_) { case e: CudaError if e.outOfMemory => e }).isDefined, ended)
      val Seq(second, last) = Seq(other, whole).map(_.result.join().ok)
      assertEquals((second.finish, second.completionTokens), (FinishReason.Length, 250))
      assertEquals((last.finish, last.completionTokens), (FinishReason.Length, 8))
      assertEquals(s.seen.map(_.pages).max, 6L, s.passes)
    }
  }

  test("a page the driver refuses turns a request away as short of memory, with a pool and without one") {
    for pool <- Seq(Some(SlotPool(8)), None) do serving(pool, slots = 2, card = Some(0L)) { s =>
      val job = s.job(4, 1, 4)
      s.send(job)
      s.after(job)(s.shutdown())
      s.run()
      assertEquals(scala.util.Try(job.result.join()).map(_.left.map(_.getClass)), scala.util.Success(Left(classOf[Rejection.NoCapacity])))
    }
  }

  test("what is read outside the passes takes no page beyond the pool either: an idle conversation gives way for it") {
    serving(Some(SlotPool(4, allowance = 4)), slots = 2) { s =>
      // Three pages stay with a conversation that rests. A prompt of two pages that is read at once, in no pass
      // and by no gate, would be the fifth page and the sixth.
      val resting = s.job(2 * page + 20, 1, 4)
      val asked   = CompletableFuture[Either[Rejection, Seq[(Int, Double)]]]()
      s.send(resting)
      s.after(resting)(s.inbox.put(Command.Probe(Encoded(Input.tokens(SlidingWindowFixture.tokens(2 * page, 5)), Nil), 1, asked)))
      asked.whenComplete((_, _) => s.shutdown())
      s.run()
      assertEquals(resting.result.join().ok.completionTokens, 4)
      assertEquals(asked.join().map(_.length), Right(1))
      // The fourth page was free; for the fifth the resting conversation gave its three.
      assertEquals(s.most.get, 4L, s.passes)
    }
  }

  test("with caches in one piece a request waits at the door until the pool has what its cache is promised, and those behind it wait their turn") {
    for pool <- Seq(Some(SlotPool(30, allowance = 4)), None) do serving(pool, slots = 4, whole = true) { s =>
      // Each is promised twelve pages, what a cache begins with and is enlarged by at the least: two are let in, the third waits.
      val jobs = Seq(s.job(2 * page, 1, 4), s.job(2 * page, 3, 4), s.job(2 * page, 5, 4), s.job(4, 9, 4))
      s.send(jobs*)
      s.after(jobs*)(s.shutdown())
      s.run()
      assertEquals(jobs.map(_.result.join().ok).map(r => (r.finish, r.completionTokens)), Seq.fill(4)(FinishReason.Length -> 4))
      if pool.isDefined then
        assert(s.seen.forall(_.pages <= 30), s.passes)
        assert(s.seen.exists(pass => pass.active == 2 && pass.waiting == 2), s.passes)
        assert(!s.seen.exists(pass => pass.waiting > 0 && pass.active > 2), s.passes)
      // Without a pool all four are read at once, each in the eight pages a cache begins with.
      else assert(s.seen.exists(_.active == 4) && s.seen.exists(_.pages > 30), s.passes)
    }
  }

  test("a cache in one piece that wants more than was promised waits in place until another ends, goes on with the same answer, and is served before who came later") {
    def alone = serving(None, slots = 1, whole = true) { s =>
      val waiter = s.job(page, 3, 900, logProbs = Some(3))
      s.send(waiter)
      s.after(waiter)(s.shutdown())
      s.run()
      written(waiter)
    }
    serving(Some(SlotPool(24, allowance = 8)), slots = 3, whole = true) { s =>
      val sent = mutable.Set.empty[String]
      // Each is promised twelve pages. The waiter wants a thirteenth where it stands at 511 rows: its cache of 512 has to
      // grow for the next token, by what a cache is enlarged by at the least. The mover, which came later, holds the other twelve.
      val mover = s.job(page + 44, 1, 200)
      val later = s.job(page, 5, 4)
      lazy val waiter: Job = s.job(page, 3, 900, logProbs = Some(3), onText = () =>
        if waiter.completionTokens >= 300 && sent.add("mover") then s.send(mover))
      s.watching += (pass => if pass.active == 2 && pass.sequences == 1 && sent.add("later") then s.send(later))
      s.send(waiter)
      s.after(waiter, mover)(if sent("later") then s.after(later)(s.shutdown()) else s.shutdown())
      s.run()
      // Refused growth, the waiter would have ended at its 768 rows as at a full context.
      assertEquals(Seq(waiter, mover).map(_.result.join().ok).map(r => (r.finish, r.completionTokens)), Seq(FinishReason.Length -> 900, FinishReason.Length -> 200))
      assert(s.seen.forall(_.pages <= 24), s.passes)
      assert(s.seen.count(pass => pass.active == 2 && pass.sequences == 1) > 10, s.passes)
      assert(sent("later"), "nobody was seen waiting in place")
      assertEquals(later.result.join().ok.completionTokens, 4)
      assertEquals(s.retired.toSeq, Seq(mover, waiter, later))
      assertEquals(written(waiter), alone)
    }
  }

  test("when every cache in one piece wants more than was promised, the newest request is put aside with its rows in host memory, and both write what they write alone") {
    // With room in host memory for the rows of the request that is put aside, and without: then it reads its own text again.
    for (pool, room) <- Seq((Some(SlotPool(24, allowance = 8)), true), (Some(SlotPool(24, allowance = 8)), false), (None, true)) do serving(pool, slots = 2, whole = true, room = room) { s =>
      val oldest = s.job(2 * page, 1, 900, logProbs = Some(3))
      val newest = s.job(2 * page, 3, 900, logProbs = Some(3))
      // Twenty of the 24 pages: only there if everything the two held came back.
      val whole  = s.job(1000, 7, 8)
      s.send(oldest, newest)
      s.after(oldest, newest)(s.send(whole))
      s.after(whole)(s.shutdown())
      s.run()
      val Seq(first, second, last) = Seq(oldest, newest, whole).map(_.result.join().ok)
      assertEquals((first.finish, first.completionTokens), (FinishReason.Length, 900))
      // It stood at 511 rows, where its cache had to grow for the next token and the oldest held the other half: no answer ends there.
      assertEquals((second.finish, second.completionTokens), (FinishReason.Length, 900))
      assertEquals((last.finish, last.completionTokens), (FinishReason.Length, 8))
      if pool.isDefined then
        assert(s.seen.forall(_.pages <= 24), s.passes)
        // The oldest wrote its other 516 tokens with the newest in no pass.
        assert(s.seen.count(pass => pass.active == 2 && pass.sequences == 1) > 500, s.passes)
        assertEquals(s.retired.toSeq, Seq(oldest, newest, whole))
        assertEquals((s.heard.putAside, s.heard.cameBack), (1, 1), s.heard.said)
        assertEquals(s.aside.get > 0, room)
        assertEquals(written(oldest), alone(oldest, whole = true))
        assertEquals(written(newest), alone(newest, whole = true))
      else assert(s.seen.exists(_.pages > 24) && !s.seen.exists(pass => pass.active == 2 && pass.sequences == 1), s.passes)
    }
  }

  test("under stable batching a request is put aside only with its rows in host memory, and writes what it writes alone; without room there the newest ends as at a full context") {
    for room <- Seq(true, false) do serving(Some(SlotPool(24, allowance = 8)), slots = 2, whole = true, room = room, stable = true) { s =>
      assert(s.stableApplies, "stable batching does not apply to the model of the test")
      val oldest = s.job(2 * page, 1, 900, logProbs = Some(3))
      val newest = s.job(2 * page, 3, 900, logProbs = Some(3))
      s.send(oldest, newest)
      s.after(oldest, newest)(s.shutdown())
      s.run()
      val Seq(first, second) = Seq(oldest, newest).map(_.result.join().ok)
      assertEquals((first.finish, first.completionTokens), (FinishReason.Length, 900))
      assertEquals(written(oldest), alone(oldest, whole = true, stable = true))
      if room then
        assertEquals((second.finish, second.completionTokens), (FinishReason.Length, 900))
        assertEquals((s.heard.putAside, s.heard.cameBack, s.aside.get > 0), (1, 1, true), s.heard.said)
        assertEquals(written(newest), alone(newest, whole = true, stable = true))
      else
        // Reading its own text again would not keep the order of passes that is promised to repeat: it ends where it stood, at 511 rows.
        assertEquals((second.finish, second.completionTokens, s.heard.putAside), (FinishReason.Context, 511 - 2 * page + 1, 0), s.heard.said)
    }
  }

  test("a prompt too long for the pool is refused before a slot is made for it: no cache stands beside the pool") {
    // Thirteen pages hold one cache of the first size, eight pages, and what it is enlarged by: no second one beside it.
    serving(Some(SlotPool(13, spare = 0, allowance = 200)), slots = 4, whole = true) { s =>
      val runs = s.job(100, 1, 150)
      val long = Seq.tabulate(3)(i => s.job(28 * page, 2 + i, 10))
      // Sent while the first is answered, in the only slot there is.
      lazy val sent = s.send(long*)
      s.watching += (_ => sent)
      s.send(runs)
      s.after(runs +: long*)(s.shutdown())
      s.run()
      assertEquals(long.map(_.result.join().left.map(_.getClass)), Seq.fill(3)(Left(classOf[Rejection.ContextOverflow])))
      assertEquals(Some(runs.result.join().ok).map(r => (r.finish, r.completionTokens)), Some(FinishReason.Length -> 150))
      assertEquals((s.seen.map(_.pages).max, s.metrics.occupancy.slotsCreated), (8L, 1), s.passes)
    }
  }

  test("an idle slot whose cache is lost as it gives way is given up, and the request that needed its memory is served") {
    serving(Some(SlotPool(24, allowance = 4)), slots = 2, whole = true) { s =>
      val first   = s.job(300, 1, 4)
      // It is promised 804 rows and what a cache is enlarged by, seventeen pages: with the eight of the idle cache more than the pool.
      val second  = s.job(800, 3, 40)
      val again   = s.same(first)
      val created = mutable.Set.empty[Int]
      s.watching += (_ => if first.result.isDone && !second.result.isDone then created += s.metrics.occupancy.slotsCreated)
      s.send(first)
      s.after(first) { s.losing.set(true); s.send(second) }
      s.after(second)(s.send(again))
      s.after(second)(s.after(again)(s.shutdown()))
      s.run()
      assertEquals(scala.util.Try(second.result.join().ok).map(r => (r.finish, r.completionTokens)), scala.util.Success(FinishReason.Length -> 40), s.heard.said)
      assert(!s.losing.get && s.heard.said.exists(_.contains("its slot is given up")), s.heard.said)
      // The conversation went with its slot, the only one beside the request's: who continues it reads it again.
      assertEquals((created.toSet, again.result.join().ok.completionTokens, again.result.join().ok.cachedTokens), (Set(1), 4, 0))
    }
  }

  test("where a pass finds no memory for its work, the cache of an idle slot waits aside and the slot stays; without a pool the slot is given up") {
    for pool <- Seq(Some(SlotPool(24, allowance = 4)), None) do serving(pool, slots = 2, whole = true) { s =>
      val asked  = mutable.ArrayBuffer.empty[Boolean]
      val first  = s.job(300, 1, 4, logProbs = Some(1))
      val second = s.job(300, 3, 40)
      lazy val firstAgain = s.next(first, 2, 4)
      // While the second is answered, a pass of its finds no memory, as a card's would that is full: the scheduler is asked once.
      s.watching += (pass => if first.result.isDone && pass.active == 1 && asked.isEmpty then asked += s.givers.exists(_()))
      s.send(first)
      s.after(first)(s.send(second))
      s.after(second)(s.send(firstAgain))
      s.after(second)(s.after(firstAgain)(s.shutdown()))
      s.run()
      assertEquals(asked.toSeq, Seq(true))
      assertEquals(second.result.join().ok.completionTokens, 40)
      if pool.isDefined then
        // Its rows came back from where they waited: the slot was never given up.
        assertEquals((s.metrics.occupancy.slots, s.aside.get > 0, firstAgain.result.join().ok.cachedTokens >= 300), (2, true, true))
      else assertEquals((s.metrics.occupancy.slots, s.aside.get, firstAgain.result.join().ok.cachedTokens), (1, 0L, 0))
    }
  }

  test("a cache in one piece takes no more than it was promised while the rest is promised to another") {
    for pool <- Seq(Some(SlotPool(28, allowance = 8)), None) do serving(pool, slots = 2, whole = true) { s =>
      // Each is promised fourteen pages for its 600 rows. A cache that grows takes twice what it had where that is free: sixteen pages.
      val jobs = Seq(s.job(600, 1, 4), s.job(600, 3, 4))
      s.send(jobs*)
      s.after(jobs*)(s.shutdown())
      s.run()
      assertEquals(jobs.map(_.result.join().ok).map(r => (r.finish, r.completionTokens)), Seq.fill(2)(FinishReason.Length -> 4))
      assert(s.seen.exists(_.active == 2), s.passes)
      // With a pool each takes the 856 rows that its prompt and the least a cache is enlarged by come to.
      assertEquals(s.seen.map(_.pages).max, if pool.isDefined then SlotPool.pagesOf(2 * 856) else 32L, s.passes)
    }
  }

  test("a request goes on within the pages it was promised where a slot beside it came with more than its own request was") {
    serving(Some(SlotPool(26, spare = 8, allowance = 8)), slots = 2, whole = true) { s =>
      val first = s.job(page, 1, 500, logProbs = Some(1))
      // Promised 864 rows, fourteen pages: it stands at 607 where the size it needs passes the 864, within the same pages.
      val reader = s.job(600, 3, 20)
      // The first conversation again from its 464th row: its slot comes with the sixteen pages the first answer grew it to,
      // where twelve were counted at the door. The two then hold thirty pages of the 26 and the eight spared.
      lazy val again = s.next(first, 2, 300, kept = 400)
      s.send(first)
      s.after(first)(s.send(reader, again))
      s.after(first)(s.after(reader, again)(s.shutdown()))
      s.run()
      assertEquals(Seq(reader, again).map(_.result.join().ok).map(r => (r.finish, r.completionTokens)), Seq(FinishReason.Length -> 20, FinishReason.Length -> 300))
      assert(again.result.join().ok.cachedTokens >= 464, again.result.join())
      // Nobody stood still: the reader took no page that it did not have.
      assert(s.seen.count(pass => pass.active == 2 && pass.sequences == 1) < 10 && s.seen.exists(_.pages > 26), s.passes)
    }
  }

  test("the cache in one piece of an idle conversation waits in host memory while a request needs its place, and comes back as it was") {
    for pool <- Seq(Some(SlotPool(24, allowance = 4)), None) do serving(pool, slots = 3, whole = true) { s =>
      val first  = s.job(300, 1, 4, logProbs = Some(1))
      val second = s.job(300, 3, 4, logProbs = Some(1))
      // The first two rest in the eight pages a cache begins with. The third is promised fourteen: one of them goes aside.
      val third  = s.job(600, 5, 4, logProbs = Some(1))
      lazy val firstAgain  = s.next(first, 2, 4)
      lazy val secondAgain = s.next(second, 2, 4)
      s.send(first)
      s.after(first)(s.send(second))
      s.after(second)(s.send(third))
      s.after(third)(s.send(secondAgain))
      s.after(third)(s.after(secondAgain)(s.send(firstAgain)))
      s.after(third)(s.after(secondAgain)(s.after(firstAgain)(s.shutdown())))
      s.run()
      // Aside or not, both go on from what they had written.
      assert(Seq(firstAgain, secondAgain).forall(_.result.join().ok.cachedTokens >= 300), (firstAgain.result.join(), secondAgain.result.join()))
      if pool.isDefined then assert(s.seen.forall(_.pages <= 24) && s.aside.get > 0, (s.passes, s.aside.get))
      else assert(s.seen.exists(_.pages > 24) && s.aside.get == 0, (s.passes, s.aside.get))
      val reference = serving(None, slots = 1, whole = true) { alone =>
        val again = alone.same(firstAgain)
        alone.send(again)
        alone.after(again)(alone.shutdown())
        alone.run()
        written(again)
      }
      assertEquals(written(firstAgain), reference)
    }
  }

  /** A scheduler of two slots of eight pages over `pool` on the card, with a small model, and the
    * most pages its caches held at once, read after each time one of them took pages.
    */
  private final class OnCard(gpu: CudaBackend, gguf: GgufFile, pool: SlotPool):
    val metrics = Metrics()
    val inbox   = LinkedBlockingQueue[Command]()
    private val tokenizer = Tokenizer.fromGguf(gguf)
    private val caches    = mutable.ArrayBuffer.empty[CudaBackend.DevKv]
    private val bytes     = AtomicLong(0L)
    // Calls are seen after the card's backend has performed them, its allocations included.
    private val seeing = Proxy.newProxyInstance(classOf[Backend].getClassLoader, Array(classOf[Backend]), (_, method, args) =>
      val result = try method.invoke(gpu, Option(args).getOrElse(Array.empty[AnyRef])*)
                   catch case error: InvocationTargetException => throw error.getCause
      if method.getName == "pagedKvCache" then caches += result.asInstanceOf[CudaBackend.DevKv]
      if method.getName == "prepareKvAppend" then bytes.updateAndGet(_.max(gpu.physicalKvBytes(caches.toSeq))): Unit
      result
    ).asInstanceOf[Backend]
    private val model = Transformer(seeing, gguf, maxBatch = 64)

    def tokens(length: Int, seed: Int): Array[Input] = Input.tokens(Array.tabulate(length)(i => 1000 + (131 * seed + 7 * i) % 4000))
    def job(length: Int, seed: Int, count: Int): Job =
      Job(CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, count, pastEnd = true, logProbs = Some(3)), Encoded(tokens(length, seed), Nil), _ => (), metrics, tokenizer)

    val heard = Listening(240, () => inbox.put(Command.Shutdown))
    /** Serves what was sent until a shutdown; the most pages the caches of this time held. */
    def run(): Long =
      caches.clear()
      bytes.set(0L)
      val options = EngineOptions(contextSize = 8 * page, parallel = 2, exact = true, prefixSharing = Some(true))
      heard.serve(Scheduler(model, None, None, None, None, options, true, metrics, Set.empty, inbox, pool = Some(pool)).run())
      bytes.get / model.cacheBytes(page)

  private def onCard[A](pool: SlotPool)(test: OnCard => A): A =
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda)
    Using.resource(CudaBackend(exact = true))(gpu => test(OnCard(gpu, Fixtures.quantized.get, pool)))

  test("on a card the pool is filled to its last page and no further: of two that want more the newest is put aside, and both write what they write alone") {
    onCard(SlotPool(6, allowance = 8)) { card =>
      val oldest = card.job(2 * page, 1, 250)
      val newest = card.job(2 * page, 3, 250)
      val whole  = card.job(5 * page, 7, 8)
      Seq(oldest, newest).foreach(job => card.inbox.put(Command.Generate(job)))
      CompletableFuture.allOf(oldest.result, newest.result).whenComplete((_, _) => card.inbox.put(Command.Generate(whole)))
      whole.result.whenComplete((_, _) => card.inbox.put(Command.Shutdown))
      val most = card.run()
      val Seq(first, second, last) = Seq(oldest, newest, whole).map(_.result.join().ok)
      assertEquals((first.finish, first.completionTokens), (FinishReason.Length, 250))
      assertEquals((second.finish, second.completionTokens), (FinishReason.Length, 250))
      // Five of the six pages: only there if everything the two held came back.
      assertEquals((last.finish, last.completionTokens), (FinishReason.Length, 8))
      assertEquals((most, card.heard.putAside, card.heard.cameBack), (6L, 1, 1), card.heard.said)
      // The oldest stood still for a step and went on in other pages than it would have alone; the newest stood aside with
      // nothing on the card and read its own text again, with exact kernels: the same answers to the bit.
      for (job, seed) <- Seq(oldest -> 1, newest -> 3) do
        val alone = card.job(2 * page, seed, 250)
        card.inbox.put(Command.Generate(alone))
        alone.result.whenComplete((_, _) => card.inbox.put(Command.Shutdown))
        card.run()
        assertEquals(written(job), written(alone))
    }
  }

  test("on a card a request the pool holds no more of even alone ends as at a full context, and the pool has all of it again") {
    onCard(SlotPool(4, allowance = 8)) { card =>
      // Slots of eight pages over a pool of four: the answer fills the fourth page with nobody beside it.
      val job   = card.job(2 * page, 1, 250)
      // The four pages to the last row: only there if the answer that was ended gave back all it held.
      val whole = card.job(4 * page - 8, 7, 8)
      card.inbox.put(Command.Generate(job))
      job.result.whenComplete((_, _) => card.inbox.put(Command.Generate(whole)))
      whole.result.whenComplete((_, _) => card.inbox.put(Command.Shutdown))
      val most = card.run()
      val Seq(first, last) = Seq(job, whole).map(_.result.join().ok)
      assertEquals((first.finish, first.completionTokens), (FinishReason.Context, 2 * page + 1))
      assertEquals((last.finish, last.completionTokens), (FinishReason.Length, 8))
      assertEquals(most, 4L)
    }
  }

  test("on a card the page pool refuses beyond the pool's pages: a prompt read outside the passes has a resting conversation give way") {
    onCard(SlotPool(4, allowance = 4)) { card =>
      val resting = card.job(2 * page + 20, 1, 4)
      val asked   = CompletableFuture[Either[Rejection, Seq[(Int, Double)]]]()
      card.inbox.put(Command.Generate(resting))
      resting.result.whenComplete((_, _) => card.inbox.put(Command.Probe(Encoded(card.tokens(2 * page, 5), Nil), 1, asked)))
      asked.whenComplete((_, _) => card.inbox.put(Command.Shutdown))
      val most = card.run()
      assertEquals(resting.result.join().ok.completionTokens, 4)
      assertEquals(asked.join().map(_.length), Right(1))
      // Three pages rest and two are read: without the cap of the page pool the caches would hold five.
      assert(most >= 3 && most <= 4, most)
    }
  }

  /** A scheduler on the card under stable batching whose caches are in one piece, in slots of 32 pages, and begin
    * with 512 positions as where experts borrow: the most pages they held and the most bytes of rows that waited in
    * host memory when a pass ended, and the passes that computed one sequence while two requests ran.
    */
  private final class WholeOnCard(gpu: CudaBackend, gguf: GgufFile):
    val metrics = Metrics()
    val inbox   = LinkedBlockingQueue[Command]()
    val most    = AtomicLong(0L)
    val aside   = AtomicLong(0L)
    val waited  = AtomicLong(0L)
    private val tokenizer = Tokenizer.fromGguf(gguf)
    private val pageBytes = AtomicLong(1L)
    private val seeing = Proxy.newProxyInstance(classOf[Backend].getClassLoader, Array(classOf[Backend]), (_, method, args) =>
      if method.getName == "expertsBorrow" then java.lang.Boolean.TRUE
      else
        val result = try method.invoke(gpu, Option(args).getOrElse(Array.empty[AnyRef])*)
                     catch case error: InvocationTargetException => throw error.getCause
        if method.getName == "passed" then
          most.updateAndGet(_.max(Math.ceilDiv(metrics.occupancy.cacheBytes, pageBytes.get))): Unit
          aside.updateAndGet(_.max(metrics.occupancy.stowedBytes)): Unit
          if metrics.occupancy.active == 2 && args(0) == Integer.valueOf(1) then waited.incrementAndGet(): Unit
        result
    ).asInstanceOf[Backend]
    private val model   = Transformer(seeing, gguf, maxBatch = 64)
    private val options = EngineOptions(contextSize = 32 * page, stableBatching = true)
    pageBytes.set(model.cacheBytes(page))

    /** Whether the engine's stable batching applies to the model, so that the test says something of it. */
    def stable: Boolean = options.stableText(model.config, sharing = false)
    def job(length: Int, seed: Int, count: Int, onText: () => Unit = () => ()): Job =
      val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, count, pastEnd = true, logProbs = Some(3))
      Job(request, Encoded(Input.tokens(Array.tabulate(length)(i => 1000 + (131 * seed + 7 * i) % 4000)), Nil), _ => onText(), metrics, tokenizer)

    /** A request for what `first` asked and what it answered, and `more` tokens behind that: its next turn. */
    def next(first: Job, more: Int, tokens: Int): Job =
      val said = first.result.join().ok.logProbs.map(_.token).toArray
      val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, tokens, pastEnd = true, logProbs = Some(3))
      Job(request, Encoded(first.prompt.inputs ++ Input.tokens(said ++ Array.tabulate(more)(i => 2000 + 11 * i)), Nil), _ => (), metrics, tokenizer)
    def same(job: Job): Job = Job(job.request, job.prompt, _ => (), metrics, tokenizer)
    def send(jobs: Job*): Unit = jobs.foreach(j => inbox.put(Command.Generate(j)))
    def after(jobs: Job*)(next: => Unit): Unit = CompletableFuture.allOf(jobs.map(_.result)*).whenComplete((_, _) => next): Unit

    val heard = Listening(240, () => inbox.put(Command.Shutdown))
    /** Serves what was sent until a shutdown. */
    def run(pool: Option[SlotPool], slots: Int): Unit =
      heard.serve(Scheduler(model, None, None, None, None, options.copy(parallel = slots), false, metrics, Set.empty, inbox, pool = pool).run())

  private def wholeOnCard[A](test: WholeOnCard => A): A =
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda)
    Using.resource(CudaBackend(stableBatching = true))(gpu => test(WholeOnCard(gpu, Fixtures.quantized.get)))

  test("on a card under stable batching a cache in one piece waits in place within the pool, and its request writes what it writes alone") {
    wholeOnCard { card =>
      assert(card.stable, "stable batching does not apply to the small model")
      val sent  = mutable.Set.empty[String]
      val mover = card.job(page + 44, 1, 200)
      lazy val waiter: Job = card.job(page, 3, 900, onText = () => if waiter.completionTokens >= 300 && sent.add("mover") then card.send(mover))
      card.send(waiter)
      card.after(waiter, mover)(card.inbox.put(Command.Shutdown))
      card.run(Some(SlotPool(24, allowance = 8)), slots = 3)
      assertEquals(Seq(waiter, mover).map(_.result.join().ok).map(r => (r.finish, r.completionTokens)), Seq(FinishReason.Length -> 900, FinishReason.Length -> 200))
      // The waiter stood still while the mover wrote, and no cache took what the pool does not have.
      assert(card.waited.get > 10 && card.most.get <= 24, (card.waited.get, card.most.get))
      val alone = card.same(waiter)
      card.send(alone)
      card.after(alone)(card.inbox.put(Command.Shutdown))
      card.run(None, slots = 1)
      assertEquals(written(waiter), written(alone))
    }
  }

  test("on a card under stable batching a request whose cache in one piece finds no memory is put aside with its rows in host memory, and both write what they write alone") {
    wholeOnCard { card =>
      assert(card.stable, "stable batching does not apply to the small model")
      // Each is promised half of the pool with its prompt; both stand at the end of that when their caches are to grow.
      val oldest = card.job(2 * page, 1, 600)
      val newest = card.job(2 * page, 3, 600)
      card.send(oldest, newest)
      card.after(oldest, newest)(card.inbox.put(Command.Shutdown))
      card.run(Some(SlotPool(24, allowance = 8)), slots = 2)
      assertEquals(Seq(oldest, newest).map(_.result.join().ok).map(r => (r.finish, r.completionTokens)), Seq(FinishReason.Length -> 600, FinishReason.Length -> 600))
      assertEquals((card.heard.putAside, card.heard.cameBack), (1, 1), card.heard.said)
      assert(card.most.get <= 24 && card.aside.get > 0, (card.most.get, card.aside.get))
      for job <- Seq(oldest, newest) do
        val alone = card.same(job)
        card.send(alone)
        card.after(alone)(card.inbox.put(Command.Shutdown))
        card.run(None, slots = 1)
        assertEquals(written(job), written(alone))
    }
  }

  test("on a card the cache in one piece of an idle conversation waits in host memory for a request that needs its place, and comes back to the bit") {
    wholeOnCard { card =>
      val first  = card.job(300, 1, 4)
      val second = card.job(300, 3, 4)
      val third  = card.job(600, 5, 4)
      lazy val firstAgain  = card.next(first, 2, 4)
      lazy val secondAgain = card.next(second, 2, 4)
      card.send(first)
      card.after(first)(card.send(second))
      card.after(second)(card.send(third))
      card.after(third)(card.send(secondAgain))
      card.after(third)(card.after(secondAgain)(card.send(firstAgain)))
      card.after(third)(card.after(secondAgain)(card.after(firstAgain)(card.inbox.put(Command.Shutdown))))
      card.run(Some(SlotPool(24, allowance = 4)), slots = 3)
      // The one whose rows waited aside goes on from as much as the one that stayed: what stable batching takes of a turn before.
      val cached = Seq(firstAgain, secondAgain).map(_.result.join().ok.cachedTokens)
      assert(cached.head > 0 && cached.head == cached.last, cached)
      assert(card.most.get <= 24 && card.aside.get > 0, (card.most.get, card.aside.get))
      val alone = card.same(firstAgain)
      card.send(alone)
      card.after(alone)(card.inbox.put(Command.Shutdown))
      card.run(None, slots = 1)
      assertEquals(written(firstAgain), written(alone))
    }
  }
