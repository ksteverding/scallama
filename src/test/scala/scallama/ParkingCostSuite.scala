package scallama

import scallama.backend.{CpuBackend, KvPages, KvParking}
import scallama.model.{Input, SlidingWindowFixture, Transformer}

/** What parking costs, weighed against reading again: the rule by itself with the times of
  * the cards it was made for, how the times are taken, and a parking on the CPU backend that
  * is told what reading a page takes, whose copies take a time that is known to be more than
  * none.
  */
class ParkingCostSuite extends munit.FunSuite:
  private val block = KvPages.BlockSize

  test("a conversation in host memory that the card has no memory to bring back is said to be given up, not a prompt to be too long") {
    // What a cache says that may not be made again for the rows that wait beside its slot, as where the slots' one memory is full.
    assertEquals(Parking.unparked(scallama.model.ContextOverflow(2048, 0)), "a conversation that waited in host memory is given up: the card has no memory to bring it back, as parking it needs")
    assertEquals(Parking.unparked(IllegalStateException("a copy failed")), "a conversation was not parked: a copy failed")
    assertEquals(Parking.unparked(scallama.model.ContextOverflow(2048, 1024)), "a conversation was not parked: prompt needs 2048 tokens but the context holds 1024")
  }

  test("a page is parked where it comes back three times for less than reading it three times, by the times measured") {
    def pays(read: Double, memory: Double, out: Double, back: Double) = Parking.pays(Some(read), Some(memory), Some(out), Some(back))
    // Milliseconds a page, measured on 20 December 2026. A rented RTX 4090 whose host pins 1.5 GB a second:
    // llama2:7b, pages of 33.5 MB that the card reads again in 6 ms, where conversations were slower parked;
    assert(!pays(read = 5.9, memory = 22.5, out = 6.0, back = 3.0))
    // llama3.1:8b on the same card and host, pages of 8.4 MB, where parking gained;
    assert(pays(read = 7.1, memory = 5.7, out = 1.5, back = 1.2))
    // and the RTX A4000, which takes 30 ms to read a page of llama2:7b again.
    assert(pays(read = 30.5, memory = 8.5, out = 1.7, back = 2.0))
    // A second rented RTX 4090, by the engine's own times: llama2:7b, where parking lost, and llama3.1:8b, where it gained.
    assert(!pays(read = 6.1, memory = 21.2, out = 1.3, back = 1.4))
    assert(pays(read = 6.5, memory = 5.7, out = 3.6, back = 0.5))
    // The owner's RTX 4090, whose host gives a page of llama2:7b its memory in 10 ms: parking gains a quarter over
    // twelve turns there and loses 7% over six, and it is parked; with two returns it is not.
    assert(pays(read = 6.2, memory = 10.0, out = 2.0, back = 1.85))
    assert(!Parking.pays(Some(6.2), Some(10.0), Some(2.0), Some(1.85), returns = 2))
    // Memory that the store has to use again costs nothing: the same page, parked where a fresh one is not.
    assert(!pays(read = 6.0, memory = 14.0, out = 2.0, back = 1.0))
    assert(Parking.pays(Some(6.0), None, Some(2.0), Some(1.0)))
    // The bound itself, with `Parking.Returns` returns: 5 + 1 + 3 * 2 against 3 * 4.
    assertEquals(Parking.Returns, 3)
    assert(pays(read = 4.0, memory = 5.0, out = 1.0, back = 2.0))
    assert(!pays(read = 4.0, memory = 5.01, out = 1.0, back = 2.0))
  }

  test("until a prompt was read and a page copied out parking pays, and coming back counts for nothing until a page did") {
    assert(Parking.pays(None, None, None, None))
    assert(Parking.pays(None, Some(100.0), Some(100.0), Some(100.0)))
    assert(Parking.pays(Some(0.001), Some(100.0), None, None))
    // No page came back yet: 3 against 3 * 1, and against 3 * 0.99.
    assert(Parking.pays(Some(1.0), None, Some(3.0), None))
    assert(!Parking.pays(Some(0.99), None, Some(3.0), None))
    // The times of llama3.1:8b on the second rented RTX 4090 before a page came back, where the copy out is slow and
    // the copy back, once known, is not, weighed with two returns: 5.7 + 3.6 against 2 * 6.6. Taken to come back as
    // it went out, it is not parked.
    assert(Parking.pays(Some(6.6), Some(5.7), Some(3.6), None, returns = 2))
    assert(!Parking.pays(Some(6.6), Some(5.7), Some(3.6), Some(3.6), returns = 2))
  }

  test("an engine weighs what parking costs with three returns, or as many as the variable says, unless it is told not to adapt") {
    assertEquals(Parking.returns(EngineOptions(), None), Some(Parking.Returns))
    assertEquals(Parking.returns(EngineOptions(), Some("")), Some(Parking.Returns))
    assertEquals(Parking.returns(EngineOptions(), Some("5")), Some(5))
    assertEquals(Parking.returns(EngineOptions(adapting = false), None), None)
    assertEquals(Parking.returns(EngineOptions(adapting = false), Some("5")), None)
    // A word that is no such number is refused, also where the engine would not weigh by it.
    for said <- Seq("0", "-1", "two", "2.5"); options <- Seq(EngineOptions(), EngineOptions(adapting = false)) do
      val refused = intercept[IllegalArgumentException](Parking.returns(options, Some(said)))
      assertEquals(refused.getMessage, s"SCALLAMA_PARKED_RETURNS is a whole number from 1, not '$said'")
    // More returns make a page worth more: 3 + 1 + 2 * 2 against 2 * 3.9, and 3 + 1 + 3 * 2 against 3 * 3.9.
    assert(!Parking.pays(Some(3.9), Some(3.0), Some(1.0), Some(2.0), returns = 2))
    assert(Parking.pays(Some(3.9), Some(3.0), Some(1.0), Some(2.0), returns = 3))
  }

  test("the time of a page is the least of the last four runs that did pages") {
    val time = Parking.PageTime()
    assertEquals(time.ms, None)
    time.took(0, 5.0)
    assertEquals(time.ms, None)
    time.took(2, 20.0)
    assertEquals(time.ms, Some(10.0))
    // A run that something held up says nothing, and a faster one is what the step takes.
    time.took(1, 40.0)
    assertEquals(time.ms, Some(10.0))
    time.took(4, 16.0)
    assertEquals(time.ms, Some(4.0))
    // A step that got slower is taken as slower once `Parking.Runs` runs said so.
    assertEquals(Parking.Runs, 4)
    for _ <- 1 to 3 do time.took(1, 8.0)
    assertEquals(time.ms, Some(4.0))
    time.took(1, 8.0)
    assertEquals(time.ms, Some(8.0))
    // A step that is run is timed: twenty milliseconds for two pages, and whatever a sleep takes longer.
    val run = Parking.PageTime()
    assertEquals(run.timed[Int](identity)(0), 0)
    assertEquals(run.ms, None)
    assertEquals(run.timed[Int](identity) { Thread.sleep(20); 2 }, 2)
    assert(run.ms.exists(_ >= 10.0), run.ms)
  }

  /** Pages in memory that is only counted, whose steps take the milliseconds they are given. */
  private final class Counted[C](val budget: Long, memory: Int, copy: Int, pages: Int = Int.MaxValue) extends KvParking[C]:
    type Page = Unit
    val pageBytes = 1L
    var (taken, freed) = (0, 0)
    def allocate(): Option[Unit] =
      Thread.sleep(memory)
      Option.when(taken < pages)(taken += 1)
    def free(page: Unit): Unit = freed += 1
    def short: Long = 7L
    def out(cache: C, page: Int, to: Unit): Unit = Thread.sleep(copy)
    def in(cache: C, page: Int, from: Unit): Unit = Thread.sleep(copy)

  test("the steps of a backend are timed one by one, and memory the host did not give is no page") {
    val times = Parking.Times()
    val inner = Counted[String](budget = 64, memory = 4, copy = 2, pages = 1)
    val timed = Parking.Timed(inner, times)
    assertEquals((timed.pageBytes, timed.budget, timed.short), (1L, 64L, 7L))
    assertEquals(Seq(times.memory.ms, times.out.ms, times.back.ms, times.read.ms), Seq.fill(4)(None))
    val page = timed.allocate().getOrElse(fail("the first page was not given"))
    assert(times.memory.ms.exists(_ >= 4.0), times.memory.ms)
    // The host has no second page: the wait for that answer is not what a page takes.
    val before = times.memory.ms
    assertEquals(timed.allocate(), None)
    assertEquals(times.memory.ms, before)
    timed.out("cache", 0, page)
    assert(times.out.ms.exists(_ >= 2.0) && times.back.ms.isEmpty, (times.out.ms, times.back.ms))
    timed.in("cache", 0, page)
    assert(times.back.ms.exists(_ >= 2.0), times.back.ms)
    timed.free(page)
    assertEquals((inner.taken, inner.freed), (1, 1))
    assertEquals(times.read.ms, None)
  }

  /** The tokens parked after each of the conversations of `seeds`, which went on and so came back, lost its slot: by
    * a parking that weighs the cost for `returns` returns, in `budget` pages whose memory and copies take the
    * milliseconds given, after `told` said what was read.
    */
  private def parkedInTurn(returns: Option[Int] = Some(Parking.Returns), budget: Long = 64, memory: Int = 0, copy: Int = 1, seeds: Seq[Int] = Seq(1, 5, 9))(
      told: Parking[?] => Unit): Seq[Long] =
    SlidingWindowFixture.modelFile(42, everywhere = true, trained = 4 * block) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = 64)
      val store = Parking.weighing[model.type](model, "model", returns)(Counted[model.backend.KvCache](budget, memory, copy))
      told(store)
      for seed <- seeds yield
        val turn = Input.tokens(SlidingWindowFixture.tokens(3 * block + 9, seed))
        store.arrives("", turn.take(block + 9))
        store.arrives("", turn)
        val slot = model.newSession(4 * block, paged = true, 4 * block, cuts = false, pages = false)
        slot.eval(turn): Unit
        store.park(slot, "")
        slot.release()
        store.use.parked
    }

  // A page read in a minute, and one read in a millionth of a millisecond: a thousand pages in a microsecond.
  private val slowly: Parking[?] => Unit = _.read(Seq(block), 60_000_000_000L)
  private val atOnce: Parking[?] => Unit = _.read(Seq(1000 * block), 1000L)

  test("a pass says what reading a page takes where a sequence read a page of its prompt or more, by all its rows") {
    parkedInTurn(seeds = Nil) { store =>
      // Rows that only decode, however many, and prompts of less than a page each say nothing.
      store.read(Seq.fill(4 * block)(1), 1_000_000L)
      store.read(Seq(block - 1, block - 1), 1_000_000L)
      assertEquals(store.times.read.ms, None)
      // A page of a prompt beside two sequences that generate: 66 rows in 66 ms.
      store.read(Seq(block, 1, 1), 66_000_000L)
      assertEquals(store.times.read.ms, Some(64.0))
    }: Unit
  }

  test("a conversation that came back is parked where reading it again is slow, where no pass read a page, and where the cost is not weighed") {
    val all = Seq(3L * block, 6L * block, 9L * block)
    assertEquals(parkedInTurn()(slowly), all)
    assertEquals(parkedInTurn()(_ => ()), all)
    // A pass of less than a page says nothing about reading one, however fast it was.
    assertEquals(parkedInTurn()(_.read(Seq(block - 1), 1L)), all)
    assertEquals(parkedInTurn(returns = None)(atOnce), all)
  }

  test("a store in which no page came back yet weighs the copy out alone against reading again") {
    // A copy out of 30 ms or more against three readings of 39 ms pays. Counted to come back as it went out, the
    // second conversation would not be parked: four copies of 30 ms against the same 117.
    val read: Parking[?] => Unit = _.read(Seq(block), 39_000_000L)
    assertEquals(parkedInTurn(copy = 30)(read), Seq(3L * block, 6L * block, 9L * block))
  }

  test("where reading is faster than the copy the first conversation is parked, which says what a page costs, then one page to measure again, and no more") {
    // The copy takes a millisecond at least. The second conversation is the first that does not pay: a page of it
    // is parked for the times, and none of the third, which loses its slot well within `Parking.MeasuredSeconds`.
    assertEquals(parkedInTurn()(atOnce), Seq(3L * block, 4L * block, 4L * block))
    // A conversation that is parked whole has no page to measure by: the next one that has gets its page.
    assertEquals(parkedInTurn(seeds = Seq(1, 1, 5))(atOnce), Seq(3L * block, 3L * block, 4L * block))
  }

  test("memory that takes long counts where the next page takes it from the host, and not in a store that is full") {
    // A page is read in ten milliseconds and copied in next to none, but its memory takes fifty.
    val read: Parking[?] => Unit = _.read(Seq(block), 10_000_000L)
    // A store with room takes the memory of every page from the host: after the first conversation, a page to measure.
    assertEquals(parkedInTurn(memory = 50, copy = 0)(read), Seq(3L * block, 4L * block, 4L * block))
    // A store of three pages is full after the first: the next conversations are written into the memory it has.
    assertEquals(parkedInTurn(budget = 3, memory = 50, copy = 0)(read), Seq(3L * block, 6L * block, 9L * block))
  }

  test("what is done every so many seconds is due at once, and again when they have passed") {
    val seldom = Parking.Every(3600)
    assertEquals(Seq(seldom.due(), seldom.due()), Seq(true, false))
    val always = Parking.Every(0)
    assertEquals(Seq(always.due(), always.due(), always.due()), Seq(true, true, true))
  }
