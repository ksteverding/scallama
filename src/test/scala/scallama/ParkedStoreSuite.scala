package scallama

import scallama.ParkedStore.{Key, Rows}
import scallama.backend.{CpuBackend, KvLayout, KvParking, Spilled}
import scallama.model.{Input, ParkedRows, Reading, SlidingWindowFixture, SourceId, Transformer}
import scala.collection.mutable
import scala.util.Using

/** The store of parked conversations by itself, with memory that is only counted: what the
  * keys keep apart, what makes room, and what the host gets back.
  */
class ParkedStoreSuite extends munit.FunSuite:
  /** A page of memory that knows what was written into it. */
  private final class Page(val number: Int):
    val written = mutable.ArrayBuffer.empty[String]

  /** A host that hands out numbered pages, as long as it is `willing`, and says what it is short of. */
  private final class Host(pageBytes: Long) extends ParkedStore.Host[Page]:
    val live = mutable.LinkedHashSet.empty[Int]
    val made = mutable.ArrayBuffer.empty[Page]
    val willing = new java.util.concurrent.atomic.AtomicBoolean(true)
    val missing = new java.util.concurrent.atomic.AtomicLong(0)
    def allocate(bytes: Long): Option[Page] =
      assertEquals(bytes, pageBytes)
      Option.when(willing.get()) {
        val page = Page(made.length)
        made += page
        live += page.number
        page
      }
    def free(page: Page): Unit = assert(live.remove(page.number), s"page ${page.number} freed twice or never made")
    def short: Long = missing.get()

  private val PageBytes = 1000L
  private def store(pages: Int): (ParkedStore[Page], Host) =
    val host = Host(PageBytes)
    ParkedStore[Page](PageBytes, pages * PageBytes, host) -> host

  private def tokens(n: Int, from: Int = 0): Array[Input] = Input.tokens(Array.tabulate(n)(i => from + i % 50))
  private def keys(inputs: Array[Input], salt: String = "", identity: String = "model"): IndexedSeq[Key] =
    ParkedStore.chain(ParkedStore.seed(identity, salt), inputs.length)(inputs(_)).toIndexedSeq
  /** Parks `chain` under `name`, and says which pages of it were written. */
  private def park(to: ParkedStore[Page], chain: IndexedSeq[Key], name: String, fixed: Int = 0): (Int, Seq[Int]) =
    val wrote = mutable.ArrayBuffer.empty[Int]
    val kept = to.park(chain, fixed) { (page, memory) =>
      memory.written += s"$name$page"
      wrote += page
    }
    kept -> wrote.toSeq
  private def names(pages: Seq[Page]): Seq[String] = pages.map(_.written.last)

  test("a chain has a key for every whole page, each made from all the tokens before its end") {
    val a = tokens(200)
    assertEquals(keys(a).length, 3)
    assertEquals(keys(a.take(191)).length, 2)
    assertEquals(keys(a.take(192)), keys(a))
    assertEquals(keys(a).distinct.length, 3)
    // A token changed in the first page changes every key; one in the last page only the last.
    val early = a.updated(3, Input.token(49))
    assert(keys(early).zip(keys(a)).forall(_ != _))
    val late = a.updated(190, Input.token(49))
    assertEquals(keys(late).take(2), keys(a).take(2))
    assertNotEquals(keys(late)(2), keys(a)(2))
    // The same tokens later in a text are another page: the key holds what came before.
    val twice = a.take(64) ++ a.take(64)
    assertNotEquals(keys(twice)(0), keys(twice)(1))
  }

  test("another salt, another model or format is another chain from its first page") {
    val a = tokens(128)
    assert(keys(a, salt = "one").zip(keys(a, salt = "two")).forall(_ != _))
    assert(keys(a, salt = "one").zip(keys(a)).forall(_ != _))
    assert(keys(a, identity = "model|q8").zip(keys(a)).forall(_ != _))
    for unit <- Seq(0xd800, 0xd801, 0xdc00) do
      val salt = unit.toChar.toString
      assertNotEquals(keys(a, salt), keys(a, "?"))
      assertNotEquals(keys(a, salt), keys(a, (unit + 1).toChar.toString))
    // The parts of a seed do not run into each other.
    assertNotEquals(ParkedStore.seed("ab", "c"), ParkedStore.seed("a", "bc"))
    assertNotEquals(ParkedStore.seed("ab", ""), ParkedStore.seed("a", "b"))
  }

  test("a chain ends before the first page that holds a row of an image") {
    val picture = Input.row(SourceId(1, Reading.InOrder), 0)
    val a = tokens(200).updated(100, picture)
    assertEquals(keys(a), keys(tokens(64)))
    assertEquals(keys(tokens(200).updated(5, picture)), IndexedSeq.empty)
  }

  test("what is parked is found again, as far as the chains agree, and written once") {
    val (parked, host) = store(pages = 16)
    val a = tokens(200)
    assertEquals(park(parked, keys(a), "a"), 3 -> Seq(0, 1, 2))
    assertEquals(names(parked.leading(keys(a).iterator)), Seq("a0", "a1", "a2"))
    // A conversation that went on: its new pages are written, the old ones are there.
    val longer = a ++ tokens(130, from = 7)
    assertEquals(park(parked, keys(longer), "a"), 5 -> Seq(3, 4))
    // Another conversation with the same beginning: the beginning is kept once.
    val sibling = a.take(128) ++ tokens(128, from = 3)
    assertEquals(park(parked, keys(sibling), "b"), 4 -> Seq(2, 3))
    assertEquals(names(parked.leading(keys(sibling).iterator)), Seq("a0", "a1", "b2", "b3"))
    assertEquals(parked.use.pages, 7L)
    assertEquals(parked.use.bytes, 7 * PageBytes)
    assertEquals(parked.use.parked, 7L * Rows)
    assertEquals(host.live.size, 7)
    // A prompt that parts from the conversation gets the pages before it parts.
    assertEquals(names(parked.leading(keys(a.take(100) ++ tokens(100, from = 9)).iterator)), Seq("a0"))
    assertEquals(parked.leading(keys(a, salt = "other").iterator), IndexedSeq.empty)
    parked.close()
    assertEquals(host.live.size, 0)
    assertEquals(parked.use.bytes, 0L)
  }

  test("bringing a cache back to park it can park another conversation with the same first page") {
    SlidingWindowFixture.modelFile(44, everywhere = true, trained = 4 * Rows) { file =>
      val reclaim = new java.util.concurrent.atomic.AtomicReference[() => Unit](() => fail("unexpected shortage"))
      val backend = new CpuBackend:
        override private[scallama] def stowKv(cache: KvCache, rows: Int): Option[Spilled[KvLayout, KvCache]] =
          Some(new Spilled[KvLayout, KvCache]:
            def bytes = 1L
            def back(size: KvLayout): KvCache =
              reclaim.get().apply()
              cache
            def close() = ())
      Using.resource(backend) { cpu =>
        val model = Transformer(cpu, file, maxBatch = Rows)
        val host = Host(PageBytes)
        val via = new KvParking[model.backend.KvCache]:
          type Page = ParkedStoreSuite.this.Page
          val pageBytes = PageBytes
          val budget = 5 * PageBytes
          def allocate() = host.allocate(pageBytes)
          def free(page: Page) = host.free(page)
          def short = 0L
          def out(cache: model.backend.KvCache, page: Int, to: Page): Unit = to.written += page.toString: Unit
          def in(cache: model.backend.KvCache, page: Int, from: Page): Unit = fail("unexpected restore")
        val parking = PageParking[model.type](ParkedRows[model.type](model)(via), "model")
        def conversation(seed: Int) =
          val text = Input.tokens(SlidingWindowFixture.tokens(Rows, 1) ++ SlidingWindowFixture.tokens(2 * Rows, seed))
          parking.arrives("", text.take(2 * Rows))
          parking.arrives("", text)
          val slot = model.newSession(4 * Rows)
          slot.eval(text): Unit
          slot
        val (one, two) = (conversation(2), conversation(3))
        assert(one.capacity.stow())
        reclaim.set(() => parking.park(two))
        parking.park(one)
        // All its pages are now present, so parking the same slot needs no cache.
        assert(one.capacity.stow())
        parking.park(one)
        assertEquals(one.reservedPositions, 0)
        val use = parking.use
        parking.close()
        Seq(one, two).foreach(_.close())
        assertEquals(host.live.size, 0)
        assertEquals((use.pages, use.parked, host.made.length), (5L, 5L * Rows, 5))
      }
    }
  }

  test("the chain used longest ago makes room, from its last page") {
    val (parked, host) = store(pages = 6)
    val (a, b, c) = (tokens(192, from = 1), tokens(192, from = 2), tokens(192, from = 3))
    park(parked, keys(a), "a")
    park(parked, keys(b), "b")
    // a is used again: b is now the one used longest ago.
    assertEquals(parked.leading(keys(a).iterator).length, 3)
    assertEquals(park(parked, keys(c).take(2), "c"), 2 -> Seq(0, 1))
    assertEquals(names(parked.leading(keys(b).iterator)), Seq("b0"))
    assertEquals(parked.leading(keys(a).iterator).length, 3)
    assertEquals(parked.use.evicted, 2L)
    // The memory of pages that made room is written again: the host gave six pages in all.
    assertEquals(host.made.length, 6)
    assertEquals(parked.use.bytes, 6 * PageBytes)
    // A page that others hang on is never the one to go: after everything else of b and c, a's tail.
    park(parked, keys(tokens(256, from = 4)), "d")
    assertEquals(parked.leading(keys(b).iterator), IndexedSeq.empty)
    assertEquals(parked.leading(keys(c).iterator), IndexedSeq.empty)
    assertEquals(names(parked.leading(keys(a).iterator)), Seq("a0", "a1"))
  }

  test("a chain longer than the budget is kept from its beginning, and never makes room for itself") {
    val (parked, host) = store(pages = 3)
    val a = tokens(64 * 5)
    assertEquals(park(parked, keys(a), "a"), 3 -> Seq(0, 1, 2))
    assertEquals(park(parked, keys(a), "a"), 3 -> Seq.empty)
    assertEquals(names(parked.leading(keys(a).iterator)), Seq("a0", "a1", "a2"))
    assertEquals(host.made.length, 3)
    assertEquals(parked.use.evicted, 0L)
  }

  test("parking another conversation preserves the incoming pages, including shared ancestors") {
    val incoming = keys(tokens(2 * Rows))
    val (one, _) = store(pages = 1)
    park(one, incoming, "a")
    assertEquals(one.park(keys(tokens(Rows, 1)), besides = incoming.take(1))((_, _) => fail("overwrote the hit")), 0)
    assertEquals(names(one.leading(incoming.iterator)), Seq("a0"))
    assertEquals(one.use.evicted, 0L)

    val (three, _) = store(pages = 3)
    park(three, incoming, "a")
    park(three, keys(tokens(Rows, 1)), "b")
    val sibling = keys(tokens(Rows) ++ tokens(2 * Rows, 2))
    assertEquals(three.park(sibling, besides = incoming)((_, page) => page.written += "sibling"), 2)
    assertEquals(names(three.leading(sibling.iterator)), Seq("a0", "sibling"))
    assertEquals(names(three.leading(incoming.iterator)), Seq("a0", "a1"))
    assertEquals(three.use.evicted, 1L)
  }

  test("a restored prefix ends on both a page and a complete pass") {
    // With 96-token passes, cutting 320 tokens once gives 288, whose last page is partial.
    val pass = (n: Int) => n / 96 * 96
    val natural = Parking.RestoreLimit.FixedFrom(96, pass)
    assertEquals(Parking.wholePages(5, natural.boundary(192, sibling = true)), 3)
    assertEquals(Parking.wholePages(5, natural.boundary(64, sibling = true)), 5)
    assertEquals(Parking.wholePages(5, natural.boundary(192, sibling = false)), 5)
    assertEquals(Parking.wholePages(1, Parking.RestoreLimit.Fixed(pass).boundary(64, sibling = false)), 0)
  }

  test("with a budget of less than a page nothing is parked and nothing is asked of the host") {
    val (parked, host) = store(pages = 0)
    assertEquals(park(parked, keys(tokens(200)), "a"), 0 -> Seq.empty)
    assertEquals(parked.leading(keys(tokens(200)).iterator), IndexedSeq.empty)
    assertEquals(host.made.length, 0)
    assertEquals(parked.use, ParkedUse())
  }

  test("a host that is short of memory gets it back first: unused pages, then the pages used longest ago") {
    val (parked, host) = store(pages = 8)
    val (a, b) = (tokens(256, from = 1), tokens(256, from = 2))
    park(parked, keys(a), "a")
    park(parked, keys(b), "b")
    assertEquals(parked.relieve(), 0L)
    assertEquals(host.live.size, 8)
    host.missing.set(2 * PageBytes + 1)
    assertEquals(parked.relieve(), 3 * PageBytes)
    assertEquals(host.live.size, 5)
    assertEquals(names(parked.leading(keys(a).iterator)), Seq("a0"))
    assertEquals(parked.leading(keys(b).iterator).length, 4)
    // A host that gives no memory: what is parked now takes the place of what was used longest ago.
    host.missing.set(0)
    host.willing.set(false)
    assertEquals(park(parked, keys(tokens(128, from = 3)), "c"), 2 -> Seq(0, 1))
    assertEquals(host.live.size, 5)
    assertEquals(parked.leading(keys(a).iterator), IndexedSeq.empty)
    assertEquals(names(parked.leading(keys(b).iterator)), Seq("b0", "b1", "b2"))
    // Short of more than the store has, it gives all it has.
    host.missing.set(100 * PageBytes)
    assertEquals(parked.relieve(), 5 * PageBytes)
    assertEquals(host.live.size, 0)
    assertEquals(parked.use.pages, 0L)
    // And with nothing to make room, a host that gives none leaves a conversation unparked.
    assertEquals(park(parked, keys(tokens(128, from = 5)), "d"), 0 -> Seq.empty)
  }

  test("pages keep the schedule under which they were written until eviction") {
    val (parked, _) = store(pages = 8)
    val a = tokens(256)
    park(parked, keys(a), "a", fixed = 2)
    assertEquals(parked.fixedLeading(keys(a).iterator), 2)
    assertEquals(names(parked.leading(keys(a).iterator, fixedOnly = true)), Seq("a0", "a1"))
    assertEquals(parked.leading(keys(a).iterator).length, 4)
    // What is there keeps what it was written as.
    park(parked, keys(a), "a", fixed = 4)
    assertEquals(parked.fixedLeading(keys(a).iterator), 2)
    assertEquals(parked.giveBack(4 * PageBytes), 4 * PageBytes)
    park(parked, keys(a), "a", fixed = 0)
    assertEquals(parked.leading(keys(a).iterator, fixedOnly = true), IndexedSeq.empty)
    assertEquals(parked.leading(keys(a).iterator).length, 4)
  }

  test("a page that could not be written is not kept, and its memory serves the next") {
    val (parked, host) = store(pages = 4)
    val a = tokens(256)
    val failure = intercept[IllegalStateException] {
      parked.park(keys(a)) { (page, memory) =>
        if page == 2 then throw IllegalStateException("no copy")
        memory.written += s"a$page"
      }
    }
    assertEquals(failure.getMessage, "no copy")
    assertEquals(names(parked.leading(keys(a).iterator)), Seq("a0", "a1"))
    assertEquals(parked.use.parked, 2L * Rows)
    assertEquals(parked.use.bytes, 3 * PageBytes)
    assertEquals(park(parked, keys(a), "a"), 4 -> Seq(2, 3))
    assertEquals(parked.use.parked, 4L * Rows)
    assertEquals(host.made.length, 4)
  }

  test("the next page takes memory from the host while the budget has room and no page left any") {
    val (parked, host) = store(pages = 3)
    assert(parked.fresh)
    // A page that could not be written leaves its memory, which the next page takes before the host is asked.
    intercept[IllegalStateException](parked.park(keys(tokens(64)))((_, _) => throw IllegalStateException("no copy")))
    assert(!parked.fresh)
    assertEquals(park(parked, keys(tokens(128)), "a"), 2 -> Seq(0, 1))
    assertEquals(host.made.length, 2)
    assert(parked.fresh)
    // The budget is used: the next page takes what the page used longest ago has.
    assertEquals(park(parked, keys(tokens(64, from = 7)), "b"), 1 -> Seq(0))
    assert(!parked.fresh)
    assertEquals(host.made.length, 3)
  }

  test("a conversation has come back once a later prompt went on from where one of its prompts ended") {
    val (parked, host) = store(pages = 4)
    val first = tokens(200)
    val answered = first ++ tokens(100, from = 3)
    parked.arrived(keys(first))
    // A prompt that was asked once: nothing says that it returns, with its answer or without.
    assert(!parked.cameBack(keys(first)) && !parked.cameBack(keys(answered)))
    // The same prompt again does not go on from it, and neither does one that parts before its last whole page.
    val other = first.take(128) ++ tokens(300, from = 9)
    Seq(first, other).foreach(prompt => parked.arrived(keys(prompt)))
    assert(!parked.cameBack(keys(answered)) && !parked.cameBack(keys(other)))
    // The next turn: the prompt, its answer and a question. The conversation has come back, however it goes on.
    val second = answered ++ tokens(50, from = 5)
    parked.arrived(keys(second))
    assert(parked.cameBack(keys(second)) && parked.cameBack(keys(answered)))
    assert(parked.cameBack(keys(second ++ tokens(70, from = 5))))
    // What has only its beginning is not that conversation, nor is the same under another salt.
    assert(!parked.cameBack(keys(first)) && !parked.cameBack(keys(other)))
    assert(!parked.cameBack(keys(first ++ tokens(100, from = 9))))
    assert(!parked.cameBack(keys(second, salt = "other")))
    // A prompt of less than a page ends nowhere, whatever goes on from it.
    val short = tokens(40, from = 11)
    Seq(short, short ++ tokens(200, from = 2)).foreach(prompt => parked.arrived(keys(prompt)))
    assert(!parked.cameBack(keys(short ++ tokens(200, from = 2))))
    // What arrives takes no memory of the host.
    assertEquals(host.made.length, 0)
    assertEquals(parked.use, ParkedUse(budget = 4 * PageBytes))
  }

  test("prompts that go on differently from one beginning are not a conversation, the first of them at most") {
    val (parked, _) = store(pages = 4)
    // A system prompt of more than three pages, and questions of a few tokens: each ends in the pages they share.
    val system = tokens(210)
    def asked(n: Int, length: Int = 20) = system ++ tokens(length, from = 20 + n)
    (1 to 3).foreach(n => parked.arrived(keys(asked(n))))
    assert((1 to 3).forall(n => !parked.cameBack(keys(asked(n) ++ tokens(300, from = n)))))
    // A long one goes on from where the short ones ended: the store takes its word, as it would a next turn's.
    val (long, longer) = (asked(4, length = 400), asked(5, length = 400))
    parked.arrived(keys(long))
    assert(parked.cameBack(keys(long)))
    // Another goes on differently: what they went on from is a beginning they share.
    parked.arrived(keys(longer))
    assert(!parked.cameBack(keys(long)) && !parked.cameBack(keys(longer)))
    Seq(asked(6, length = 400), asked(7)).foreach(prompt => parked.arrived(keys(prompt)))
    assert((1 to 7).forall(n => !parked.cameBack(keys(asked(n, length = 400)))))
    // A conversation among them is still found, from where its own prompts ended.
    val turns = Seq(long, long ++ tokens(150, from = 3))
    turns.foreach(turn => parked.arrived(keys(turn)))
    assert(parked.cameBack(keys(turns.last)) && !parked.cameBack(keys(longer)))
  }

  test("the ends of prompts used longest ago are forgotten first, and one that came back counts as used") {
    val (parked, _) = store(pages = 4)
    def prompt(n: Int) = Input.tokens(Array.tabulate(Rows)(i => if i == 0 then n % 50000 else n / 50000 + i))
    val (kept, lost) = (tokens(200) ++ tokens(70, from = 3), tokens(200, from = 7) ++ tokens(70, from = 3))
    Seq(kept.take(200), lost.take(200), kept, lost).foreach(turn => parked.arrived(keys(turn)))
    assert(parked.cameBack(keys(kept)) && parked.cameBack(keys(lost)))
    // As many prompts asked once as the store remembers ends, with one conversation going on among them.
    for n <- 0 until ParkedStore.Ends do
      parked.arrived(keys(prompt(n)))
      if n % 1000 == 0 then assert(parked.cameBack(keys(kept)), n)
    assert(parked.cameBack(keys(kept)))
    assert(!parked.cameBack(keys(lost)))
  }

  test("lookups, hits and the tokens brought back are counted") {
    val (parked, _) = store(pages = 4)
    parked.asked(0)
    parked.asked(128)
    parked.asked(64)
    assertEquals(parked.use.copy(bytes = 0, pages = 0), ParkedUse(budget = 4 * PageBytes, lookups = 3, hits = 2, restored = 192))
  }

  test("memory taken ahead is used before the host is asked, and goes back where the budget has no place for it any more") {
    val (kept, host) = store(pages = 4)
    val early = mutable.ArrayBuffer.empty[Int]
    def ahead(give: Int)(pages: Int): Seq[Page] =
      early += pages
      Seq.fill(give)(host.allocate(PageBytes).get)
    kept.stock(2)(ahead(give = 0))
    kept.stock(2)(ahead(give = 2))
    assert(!kept.fresh)
    val made = host.made.length
    assertEquals(park(kept, keys(tokens(128)), "a"), (2, Seq(0, 1)))
    assertEquals(host.made.length, made)
    // Two pages are kept, two have a place yet, and three were under way.
    kept.stock(100)(ahead(give = 3))
    assertEquals((early.toSeq, host.live.size, kept.use.bytes), (Seq(2, 2, 2), 4, 4 * PageBytes))
    kept.stock(100)(ahead(give = 0))
    assertEquals(early.last, 0)
  }

  test("no page of a state has the key of a page of rows, whatever the tokens are") {
    val seed = ParkedStore.seed("model", "")
    for behind <- 0 until Rows; page <- 0 to 3 do
      val rest = tokens(behind, from = 7).toIndexedSeq
      val state = ParkedStore.state(seed, rest, 4).get
      // A page of rows whose tokens are the number of the state's page and what comes behind the last whole page.
      val alike = (Input.token(page) +: rest) ++ tokens(Rows)
      assert(!state.contains(keys(alike.take(Rows).toArray).head), s"$behind inputs, page $page")
      assertEquals(state.distinct.length, 4)
    // What is behind the last whole page is told apart by its length too.
    assert(ParkedStore.state(seed, IndexedSeq(Input.token(0)), 1) != ParkedStore.state(seed, IndexedSeq.fill(2)(Input.token(0)), 1))
  }
