package scallama

import scallama.backend.{CpuBackend, CpuStateParking, KvLayout, LendingBenefit, MemorySize, StateParking, Spilled}
import scallama.backend.StateParking.Rows as Held
import scallama.cuda.CudaError
import scallama.model.{Input, ParkedStates, RecurrentFixture, Transformer}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import scala.collection.mutable
import scala.util.Using

/** Conversations of a model with recurrent state that lose their slot and come back from host memory. */
class StatefulParkingSuite extends munit.FunSuite with RecurrentServing:
  private val block = ParkedStore.Rows
  /** Pages of a state. */
  private val state = 3

  private class Parks(budget: Long = 1000) extends CpuBackend():
    override private[scallama] def stateParking(shape: StateParking.Shape, reading: Long, asked: Option[Long]): Either[String, StateParking[KvCache, Memory]] =
      Right(CpuStateParking(shape, asked.getOrElse(budget), state))
  private val options = EngineOptions(device = Device.Cpu, contextSize = 4096, parkedBytes = None)

  private def parked(groups: Seq[Asked], parallel: Int, backend: CpuBackend = Parks(), options: EngineOptions = options): (Seq[CompletionResult], ParkedUse) =
    val use = mutable.ArrayBuffer.empty[ParkedUse]
    val answers = serve(groups.map(Seq(_)), parallel, backend, options, ended = occupancy => use += occupancy.parked)
    answers -> use.head

  /** Another conversation, that has nothing in common with the agents'. */
  private def other(seed: Int): Asked = Asked(turn(seed, 500) ++ opening)

  for slots <- Seq(1, 2) do test(s"a conversation that lost its slot goes on behind its answer the first time it comes back, with $slots slots") {
    val first = agent(1)
    val asked = first +: (1 to slots).map(i => other(60 + i)) :+ goesOn(first, 41)
    val (answers, use) = parked(asked, slots)
    // The last token of an answer is not read before the next turn.
    val stood = first.prompt.length + first.tokens - 1
    assertEquals(answers.map(_.cachedTokens), Vector.fill(slots + 1)(0) :+ stood)
    assertEquals(answers.map(_.text), asked.map(alone))
    assertEquals((use.hits, use.restored), (1L, stood.toLong))
  }

  test("a conversation whose next turn does not repeat its answer goes on behind the system message") {
    val asked = Seq(agent(1), other(61), agent(1, turns = 2))
    val (answers, _) = parked(asked, 1)
    assertEquals(answers.map(_.cachedTokens), Vector(0, 0, system.length))
    assertEquals(answers.map(_.text), asked.map(alone))
  }

  test("a conversation that goes on in its slot with its last answer in other words is not parked") {
    // The answer ends in another page than the turn before it, and the next turn has another in its place.
    val first = agent(1).copy(tokens = 40)
    val turns = first.prompt.length - opening.length
    assert((first.prompt.length + first.tokens - 1) / block > turns / block)
    val asked = Seq(first, agent(1, turns = 2))
    val (answers, use) = parked(asked, 1)
    assertEquals(answers.map(_.cachedTokens), Vector(0, turns))
    assertEquals(answers.map(_.text), asked.map(alone))
    assertEquals((use.pages, use.parked), (0L, 0L))
  }

  test("conversations that begin alike have what they share in host memory once") {
    val (answers, use) = parked(Seq(agent(1), agent(2), agent(3)), 1)
    assertEquals(answers.map(_.cachedTokens), Vector(0, system.length, system.length))
    // Of the first: its whole pages, the states behind the tools and the system message, and the one behind the answer. Of the second only its last page and state.
    val whole = (agent(1).prompt.length + 2) / block
    assertEquals(system.length / block, whole - 1)
    assertEquals(use.pages, whole + 3L * state + 1 + state)
  }

  test("a budget holds, and what is kept of a conversation is what can come back") {
    // Room for one of the two conversations.
    val room = 746 / block + 3 * state + 2
    val (first, second) = (agent(1), Asked(turn(3, 300) ++ turn(4, 400) ++ turn(43, 40) ++ opening))
    val asked = Seq(first, second, other(61), goesOn(second, 44), other(62), goesOn(first, 41))
    val (answers, use) = parked(asked, 1, Parks(room))
    assertEquals(answers.map(_.cachedTokens).take(5), Vector(0, 0, 0, second.prompt.length + 2, 0))
    assertEquals(answers.map(_.text), asked.map(alone))
    assert(use.pages <= room && use.bytes <= room && use.evicted > 0, use)
  }

  test("of a conversation that makes room its first state goes before its pages, without which no state is of use") {
    val first = agent(1)
    // The first takes 11 pages and three states, the next 7 and two: two pages too many.
    val asked = Seq(first, other(61), other(62), goesOn(first, 41))
    val (answers, _) = parked(asked, 1, Parks(11 + 3 * state + 7 + 2 * state - 2))
    assertEquals(answers.map(_.cachedTokens), Vector(0, 0, 0, first.prompt.length + 2))
    assertEquals(answers.map(_.text), asked.map(alone))
  }

  test("conversations of a looped model are parked where every layer holds a whole text, and not where layers keep a ring of it") {
    Using.resource(scallama.gguf.GgufFile.open(Inkling2Fixtures.tiny)) { file =>
      // The tiny model reads 64 positions and its windows are of 8: batches of 4 rows leave such a layer 11 positions.
      def parking(batch: Int): Option[Either[String, Unit]] = Using.resource(Parks()) { backend =>
        val model = Transformer(backend, file, maxBatch = batch)
        Parking.of[model.type](model, options.copy(contextSize = 64), "", drafting = false, sharing = false).map(_.map(_.close()))
      }
      assertEquals(parking(64), Some(Right(())))
      assertEquals(parking(4), Some(Left(Parking.Ringed)))
      assert(Messages.parkedSaid(Left(Parking.Ringed)).contains("one whose slot was taken is read again"))
    }
  }

  test("a parked conversation comes back to its own salt alone, and none is parked where the store is switched off") {
    val mine  = agent(1).copy(salt = "a")
    val next  = goesOn(agent(1), 41)
    val asked = Seq(mine, other(61), next.copy(salt = "b"), other(62), next.copy(salt = "a"))
    assertEquals(parked(asked, 1)(0).map(_.cachedTokens), Vector(0, 0, 0, 0, mine.prompt.length + 2))
    val (answers, use) = parked(asked, 1, options = options.copy(parkedBytes = Some(0L)))
    assertEquals(answers.map(_.cachedTokens).sum -> use, 0 -> ParkedUse())
  }

  test("a conversation that never came back is parked where one return in eight pays") {
    RecurrentFixture.modelFile(4096) { file =>
      Using.resource(Parks()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 256)
        /** Pages parked of each of three conversations, where a page is read in `nanos`. */
        def pages(nanos: Long, returns: Option[Int] = Some(3)): Seq[Long] =
          val parking = Parking.stateful[model.type](model, "model", returns)(model.backend.stateParking(ParkedStates.shape(model, 4096), 0L, None).fold(fail(_), identity))
          parking.read(Seq(block), nanos)
          (1 to 3).map { seed =>
            val slot = model.newSession(4096)
            slot.eval(Input.tokens(said(seed, 5 * block))): Unit
            parking.park(slot)
            slot.close()
            parking.use.pages
          }
        val each = 5L + state
        assertEquals(pages(60_000_000_000L), Seq(each, 2 * each, 3 * each))
        // The first says what a copy takes here, and a page of the second says it again.
        assertEquals(pages(1L), Seq(each, each + 1, each + 1))
        assertEquals(pages(1L, returns = None), Seq(each, 2 * each, 3 * each))
      }
    }
  }

  test("the host memory a conversation is parked in is taken while it is read and answered, not when it loses its slot") {
    val made = mutable.ArrayBuffer.empty[CpuStateParking]
    val backend = new CpuBackend:
      override private[scallama] def stateParking(shape: StateParking.Shape, reading: Long, asked: Option[Long]): Either[String, StateParking[KvCache, Memory]] =
        made += CpuStateParking(shape, 1000, state, early = true)
        Right(made.last)
    val asked = Seq(agent(1), other(61), goesOn(agent(1), 41))
    val (answers, use) = parked(asked, 1, backend)
    assertEquals(answers.map(_.cachedTokens), Vector(0, 0, agent(1).prompt.length + 2))
    assert(use.parked > 0)
    assertEquals(made.head.waited.get(), 0, "pages somebody waited for")
    assertEquals(made.head.there.get(), 0, "memory was left behind")
    // While a slot is free no conversation will lose its own, and no memory is taken.
    assertEquals(parked(asked.take(2), 3, backend)(1).bytes, 0L)
  }

  test("memory that was taken ahead counts in the price of parking, and none is taken for a conversation that does not pay") {
    /** Pages the store has memory for, and pages parked of a conversation of five that loses its slot, where a page is read in 80 ms and its memory takes `price`. */
    def pages(price: Double): (Long, Long) = RecurrentFixture.modelFile(4096) { file =>
      val backend = new CpuBackend:
        override private[scallama] def stateParking(shape: StateParking.Shape, reading: Long, asked: Option[Long]): Either[String, StateParking[KvCache, Memory]] =
          Right(CpuStateParking(shape, 1000, state, early = true, price = (price * 1e6).toLong))
      Using.resource(backend) { cpu =>
        val model   = Transformer(cpu, file, maxBatch = 256)
        val parking = Parking.stateful[model.type](model, "model", Some(Parking.Returns))(model.backend.stateParking(ParkedStates.shape(model, 4096), 0L, None).fold(fail(_), identity))
        import parking.times
        for (step, ms) <- Seq(times.read -> 80.0, times.out -> 1.0, times.back -> 1.0) do step.took(1, ms)
        val slot = model.newSession(4096)
        slot.eval(Input.tokens(said(1, 5 * block))): Unit
        // Wanted, taken, and wanted again, now that its price is known.
        for _ <- 1 to 3 do parking.expects(Seq(slot), Parking.ReservedShare)
        val taken = parking.use.bytes
        parking.park(slot)
        slot.close()
        taken -> parking.use.pages
      }
    }
    // Eight pages go out to save an eighth of reading five: 50 ms, less a millisecond a page for the copies.
    assertEquals(pages(price = 4.0), (5L + state, 5L + state))
    assertEquals(pages(price = 7.0), (5L + state, 1L))
  }

  test("a conversation that had its next turn in its slot counts as one that comes back, also where the turn was shorter than a page") {
    /** Memory for a page takes half as long as reading one: too long for one return in eight, and not for three. */
    val backend = new CpuBackend:
      private val page = java.util.concurrent.atomic.AtomicLong(Long.MaxValue)
      override def passed(sequences: Int, rows: Int, nanos: Long): Unit =
        if rows >= block then page.accumulateAndGet(nanos * block / rows, Math.min(_, _)): Unit
      override private[scallama] def stateParking(shape: StateParking.Shape, reading: Long, asked: Option[Long]): Either[String, StateParking[KvCache, Memory]] =
        Right(CpuStateParking(shape, 1000, state, taking = { () =>
          val until = System.nanoTime() + page.get() / 2
          while System.nanoTime() < until do Thread.onSpinWait()
        }))
    val (once, twice) = (Asked(turn(61, 460) ++ opening), Asked(turn(62, 460) ++ opening))
    val second = goesOn(twice, 41)
    assertEquals(second.prompt.length / block, twice.prompt.length / block)
    // The first that loses its slot is parked whatever that takes, which says what it does.
    val asked = Seq(agent(1), once, twice, second, agent(2), goesOn(once, 42), goesOn(second, 43))
    val (answers, _) = parked(asked, 1, backend)
    assertEquals(answers.map(_.cachedTokens).takeRight(2), Vector(0, second.prompt.length + second.tokens - 1))
    assertEquals(answers.map(_.text), asked.map(alone))
  }

  test("where only answers were written no conversation is parked, but for the page that measures what that takes") {
    // Prompts shorter than a page, and an answer that is long enough.
    val asked = (1 to 2).map(i => Asked(turn(60 + i, 30) ++ opening, tokens = 400))
    assertEquals(parked(asked, 1)(1).pages, 1L)
  }

  /** A backend whose experts want the memory of idle sequences, and what is copied beside slots. */
  private class Wanted(worth: LendingBenefit) extends Parks():
    val stowed = mutable.ArrayBuffer.empty[Int]
    override private[scallama] def lendingWorth(bytes: Long) = Some(worth)
    override private[scallama] def stowKv(cache: KvCache, rows: Int): Option[Spilled[KvLayout, KvCache]] =
      stowed += rows
      Some(new Spilled[KvLayout, KvCache]:
        def bytes = 1L
        def back(size: KvLayout) = kvCache(size)
        def close() = ())

  /** Pages parked of an idle conversation of five, and how much of it is still in its slot, after each of `passes` that pay for two copies
    * of a millisecond, where a page is read in `read` milliseconds; and the rows copied beside its slot.
    */
  private def idle(read: Double, passes: Int): (Seq[(Long, Int)], Seq[Int]) =
    RecurrentFixture.modelFile(4096) { file =>
      Using.resource(Wanted(LendingBenefit(1e9, 1000.0))) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 256)
        val times = Parking.Times()
        for (step, ms) <- Seq(times.read -> read, times.out -> 1.0, times.back -> 1.0) do step.took(1, ms)
        val via     = model.backend.stateParking(ParkedStates.shape(model, 4096), 0L, None).fold(fail(_), identity)
        val parking = StatefulParking[model.type](ParkedStates[model.type](model)(via), "model", times, Some(Parking.Returns))
        val memory  = IdleMemory[model.type](model, shared = false)(Some(parking.idle))
        val slot    = model.newSession(4096)
        slot.eval(Input.tokens(said(1, 5 * block))): Unit
        val seen = (1 to passes).map { _ =>
          memory.passed(Seq(slot), 1, 40_000_000L, None)
          (parking.use.pages, slot.position)
        }
        slot.close()
        seen -> cpu.stowed.toSeq
      }
    }

  test("a sequence whose memory experts want goes to the store a few pages after each pass, its state behind them") {
    // The third pass has a copy left for the state, which goes whole. Nothing of it is on the device then, or beside the slot.
    assertEquals(idle(read = 100.0, passes = 3), (Seq((2L, 5 * block), (4L, 5 * block), (5L + state, 0)), Seq(0)))
  }

  test("a sequence whose memory experts want waits beside its slot where parking does not pay") {
    // One page is parked all the same, which measures the copy again.
    assertEquals(idle(read = 0.001, passes = 2), (Seq((1L, 5 * block), (1L, 5 * block)), Seq(5 * block)))
  }

  test("an idle slot that holds an image keeps its memory beside it where only the text before the image was parked") {
    RecurrentFixture.modelFile(4096) { file =>
      Using.resource(Wanted(LendingBenefit(1e9, 1000.0))) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 256)
        val times = Parking.Times()
        for (step, ms) <- Seq(times.read -> 100.0, times.out -> 1.0, times.back -> 1.0) do step.took(1, ms)
        val via = model.backend.stateParking(ParkedStates.shape(model, 4096), 0L, None).fold(fail(_), identity)
        val parking = StatefulParking[model.type](ParkedStates[model.type](model)(via), "model", times, Some(Parking.Returns))
        val memory = IdleMemory[model.type](model, shared = false)(Some(parking.idle))
        val slot = model.newSession(4096)
        slot.eval(Input.tokens(said(1, 5 * block))): Unit
        slot.mark()
        val source = scallama.model.SourceId(1, scallama.model.Reading.InOrder)
        val rows = scallama.model.Rows(new Array[Float](model.config.inputWidth))
        slot.eval(Array(Input.row(source, 0)), _ => rows): Unit
        val held = slot.position
        (1 to 3).foreach { _ => memory.passed(Seq(slot), 1, 40_000_000L, None) }
        assertEquals(slot.position, held)
        assertEquals(cpu.stowed.toSeq, Seq(held))
        slot.close()
      }
    }
  }

  test("a sequence whose memory experts want goes to the store, not beside its slot, and comes back into any") {
    val backend = Wanted(LendingBenefit(1e9, 1e-9))
    val first = agent(1)
    // The other goes on for some passes, in which nobody continues the first.
    val asked = Seq(first, other(61).copy(tokens = 6), goesOn(first, 41))
    val (answers, use) = parked(asked, 2, backend)
    assert(backend.stowed.nonEmpty && backend.stowed.forall(_ == 0), backend.stowed)
    assertEquals(answers.map(_.cachedTokens), Vector(0, 0, first.prompt.length + 2))
    assertEquals(answers.map(_.text), asked.map(alone))
    assertEquals(use.hits, 1L)
  }

  /** The copies of `inner`, which are under way until `finish`. Those after the first `most` fail, where that was said. */
  private final class Queued[C, M](val inner: StateParking[C, M]) extends StateParking[C, M]:
    type Page = inner.Page
    val asked = java.util.concurrent.atomic.AtomicInteger()
    private val pending = mutable.ArrayBuffer.empty[() => Unit]
    def underWay: Int = pending.size
    private val most = java.util.concurrent.atomic.AtomicInteger(Int.MaxValue)
    def failAfter(copies: Int): Unit =
      asked.set(0)
      most.set(copies)
    export inner.{pageBytes, budget, pages, allocate, free, short}
    private def queue(copy: => Unit): Unit =
      if asked.incrementAndGet() > most.get then throw CudaError("a copy", outOfMemory = false)
      pending += (() => copy)
    def out(rows: Held[C, M], page: Int, to: Page): Unit  = queue(inner.out(rows, page, to))
    def in(rows: Held[C, M], page: Int, from: Page): Unit = queue(inner.in(rows, page, from))
    def out(rows: Held[C, M], state: M, position: Int, to: IndexedSeq[Page]): Unit  = queue(inner.out(rows, state, position, to))
    def in(rows: Held[C, M], state: M, position: Int, from: IndexedSeq[Page]): Unit = queue(inner.in(rows, state, position, from))
    def finish(): Unit =
      pending.foreach(_())
      pending.clear()
      inner.finish()

  test("a slot whose rows wait beside it brings them back before the store registers the pages of its state") {
    RecurrentFixture.modelFile(4096) { file =>
      var seen = Option.empty[Long]
      var pagesNow = () => 0L
      val backend = new Parks():
        override private[scallama] def stowKv(cache: KvCache, rows: Int): Option[Spilled[KvLayout, KvCache]] =
          Some(new Spilled[KvLayout, KvCache]:
            def back(size: KvLayout): KvCache =
              seen = Some(pagesNow())
              kvCache(size)
            def bytes = 1L
            def close() = ())
      Using.resource(backend) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 256)
        val via = model.backend.stateParking(ParkedStates.shape(model, 4096), 0L, None).fold(fail(_), identity)
        val parking = StatefulParking[model.type](ParkedStates[model.type](model)(via), "model", Parking.Times(), None)
        pagesNow = () => parking.use.pages
        val shared = said(1, 5 * block)
        val stored = model.newSession(4096)
        stored.eval(Input.tokens(shared)): Unit
        parking.park(stored)
        val pages = parking.use.pages
        val beside = model.newSession(4096)
        beside.eval(Input.tokens(shared ++ said(2, 10))): Unit
        assert(beside.capacity.stow(), "the slot's rows did not wait beside it")
        parking.park(beside)
        assertEquals(seen, Some(pages))
        stored.close()
        beside.close()
      }
    }
  }

  test("a slot whose rows wait beside it leaves them there where parking does not pay") {
    RecurrentFixture.modelFile(4096) { file =>
      var back = 0
      val backend = new Parks():
        override private[scallama] def stowKv(cache: KvCache, rows: Int): Option[Spilled[KvLayout, KvCache]] =
          Some(new Spilled[KvLayout, KvCache]:
            def back(size: KvLayout): KvCache =
              back_()
              kvCache(size)
            def bytes = 1L
            def close() = ())
        private def back_(): Unit = back += 1
      Using.resource(backend) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 256)
        def parkedWith(read: Double): (Int, Long) =
          back = 0
          val parking = Parking.stateful[model.type](model, "model", Some(1))(model.backend.stateParking(ParkedStates.shape(model, 4096), 0L, None).fold(fail(_), identity))
          for (step, ms) <- Seq(parking.times.read -> read, parking.times.out -> 1000.0, parking.times.back -> 1.0) do step.took(1, ms)
          val slot = model.newSession(4096)
          slot.eval(Input.tokens(said(1, 5 * block))): Unit
          assert(slot.capacity.stow(), "the slot's rows did not wait beside it")
          parking.park(slot)
          val seen = back -> parking.use.pages
          slot.close()
          seen
        assertEquals(parkedWith(read = 0.001), (0, 0L))
        val (brought, pages) = parkedWith(read = 1e6)
        assert(brought == 1 && pages > 0, s"brought $brought times, $pages pages")
      }
    }
  }

  test("a parked conversation that comes back leaves nothing of what its slot held to a proposer") {
    RecurrentFixture.modelFile(4096) { file =>
      Using.resource(Parks()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 256)
        val via = Queued(model.backend.stateParking(ParkedStates.shape(model, 4096), 0L, None).fold(fail(_), identity))
        val parking = StatefulParking[model.type](ParkedStates[model.type](model)(via), "model", Parking.Times(), None)
        val text = said(1, 5 * block)
        val slot = model.newSession(4096)
        slot.eval(Input.tokens(text)): Unit
        parking.park(slot)
        // All five pages and the state must be safe to overwrite as soon as park completes.
        assertEquals((via.asked.get, via.underWay), (6, 0))
        val tail = Input.tokens(said(2, 10))
        val expected = slot.eval(tail).toList
        assertEquals(slot.truncate(0), 0)
        slot.eval(Input.tokens(said(3, text.length))): Unit
        val target = model.newSession(4096)
        target.eval(Input.tokens(said(4, 20))): Unit
        target.history.noted()
        val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 1, pastEnd = true)
        val job = Job(request, Encoded(Input.tokens(text) ++ tail, Nil), _ => (), Metrics(), Tokenizer.fromGguf(file))
        val back = parking.bringBack(target, Command.Generate(job), "", 0, Parking.RestoreLimit.All)
        assertEquals(back, Some(text.length))
        assertEquals(target.history.stayed, 0)
        assertEquals((via.asked.get, via.underWay), (12, 0))
        assertEquals(target.eval(tail).toList, expected)
        slot.close()
        target.close()
        parking.close()
      }
    }
  }

  test("where a copy fails nothing is given up before the copies ahead of it have ended") {
    RecurrentFixture.modelFile(4096) { file =>
      Using.resource(Parks()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 256)
        val slot  = model.newSession(4096)
        val text  = Input.tokens(said(1, 5 * block))
        slot.eval(text): Unit
        def queued() = Queued(model.backend.stateParking(ParkedStates.shape(model, 4096), 0L, None).fold(fail(_), identity))
        // The third page of five, and the state behind them.
        for most <- Seq(2, 5) do
          val via     = queued()
          via.failAfter(most)
          val parking = StatefulParking[model.type](ParkedStates[model.type](model)(via), "model", Parking.Times(), None)
          parking.park(slot)
          assertEquals((via.asked.get, via.underWay), (most + 1, 0))
          assertEquals(parking.use.pages, 0L)
        // On the way back too.
        for most <- Seq(2, 5) do
          val via  = queued()
          val rows = ParkedStates[model.type](model)(via)
          val pages = IndexedSeq.fill(5)(rows.via.allocate().get)
          val behind = IndexedSeq.fill(state)(rows.via.allocate().get)
          for page <- 0 until 5 do rows.out(slot, page, pages(page))
          rows.out(slot, 5 * block, behind)
          via.finish()
          via.failAfter(most)
          val to = model.newSession(4096)
          intercept[CudaError](rows.back(to, text, 5 * block)(Some(pages -> behind))): Unit
          assertEquals((via.asked.get, via.underWay, to.position), (most + 1, 0, 0))
          to.close()
        slot.close()
      }
    }
  }

  test("what is parked is looked up when the device has the memory for its state, which can cost others their pages") {
    RecurrentFixture.modelFile(4096) { file =>
      val looked = java.util.concurrent.atomic.AtomicBoolean(false)
      val after  = mutable.ArrayBuffer.empty[MemorySize]
      val backend = new Parks():
        override def memory(layers: Int, size: MemorySize): Memory =
          if looked.get then after += size
          super.memory(layers, size)
      Using.resource(backend) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 256)
        val rows  = ParkedStates[model.type](model)(model.backend.stateParking(ParkedStates.shape(model, 4096), 0L, None).fold(fail(_), identity))
        val text  = Input.tokens(said(1, 2 * block))
        val (from, to) = (model.newSession(4096), model.newSession(4096))
        from.eval(text): Unit
        val pages  = IndexedSeq.fill(2)(rows.via.allocate().get)
        val behind = IndexedSeq.fill(state)(rows.via.allocate().get)
        for page <- 0 to 1 do rows.out(from, page, pages(page))
        rows.out(from, 2 * block, behind)
        val stands = rows.back(to, text, 2 * block) {
          looked.set(true)
          Some(pages -> behind)
        }
        assertEquals((stands, after.toSeq), (2 * block, Nil))
        Seq(from, to).foreach(_.close())
      }
    }
  }
