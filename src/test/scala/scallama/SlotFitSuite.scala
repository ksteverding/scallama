package scallama

import scallama.SlotFit.{Asked, Choice, Sizes}
import scallama.model.SessionCache

/** The rule for slots and context on every card from 4 to 96 GB, with made-up sizes of three
  * kinds of model: no model is loaded.
  */
class SlotFitSuite extends munit.FunSuite:
  private val gb = 1000L * 1000 * 1000
  private val mib = 1L << 20

  /** A cache of so many bytes a position, of which the layers with a window keep `windowed` no longer than their window. */
  private def cache(row: Long, windowed: Long = 0, window: Int = 1024)(positions: Int, slots: Int): Long =
    slots * (row * positions + windowed * Math.min(positions, window))

  // 5 GB of weights, 40 kB a position (float16), 131,072 positions.
  private val small = Sizes(5 * gb, 0, 0, 131072, cache(40000))
  // 15 GB of weights and activations, 7 kB a position and 60 kB in windows (8-bit), a million positions.
  private val tight = Sizes(15 * gb, 0, 0, 1048576, cache(7000, 60000))
  // 2.5 GB of dense weights, experts of 15.5 GB of which a layer has 0.33 GB, 24 kB a position, 262,144 positions.
  private val mixture = Sizes(2500 * mib, 330 * mib, 15500 * mib - 330 * mib, 262144, cache(24000))
  private val models = Seq("small dense" -> small, "barely fitting dense" -> tight, "mixture of experts" -> mixture)

  /** Cards from 4 to 96 GB in steps of 64 MiB, and around each whole GB to the byte. */
  private val cards: Seq[Long] =
    ((4 * gb to 96 * gb by 64 * mib) ++ (4L to 96L).flatMap(n => Seq(n * gb - 1, n * gb, n * gb + 1))).sorted.distinct
  private val asks = Seq(Asked()) ++ (1 to 8).map(n => Asked(slots = Some(n)))

  test("a larger card never chooses a shorter context, and gives up no slot it had") {
    for (name, sizes) <- models; asked <- asks do
      val chosen = cards.map(SlotFit.choose(_, sizes, asked))
      chosen.sliding(2).zip(cards.iterator).foreach {
        case (Seq(less, more), free) => assert(more.context >= less.context && more.slots == less.slots, clues(name, asked, free, less, more))
        case _ => ()
      }
      // Where slots may be given up for an agent's prompt: never fewer slots, and no shorter context with as many.
      cards.map(SlotFit.forAgents(_, sizes, asked)).sliding(2).zip(cards.iterator).foreach {
        case (Seq(less, more), free) =>
          assert(more.slots > less.slots || (more.slots == less.slots && more.context >= less.context), clues(name, asked, free, less, more))
        case _ => ()
      }
  }

  test("the caches of all slots, full, fit beside the weights, a layer's experts and the scratch, or the choice says it is short") {
    for (name, sizes) <- models; asked <- asks; free <- cards do
      val chosen = SlotFit.choose(free, sizes, asked)
      val beside = free - sizes.fixed - sizes.stage
      val scratch = Math.min(beside / 2, SlotFit.Scratch)
      val needed = sizes.fixed + sizes.stage + sizes.cache(chosen.context, chosen.slots) + scratch
      assertEquals(chosen.short, needed > free, clues(name, asked, free, chosen))
      // Short only with the least a context has: nothing longer was chosen in vain.
      if chosen.short then assertEquals(chosen.context, SessionCache.First, clues(name, asked, free))
      // And nothing longer would have fitted.
      else if chosen.context < sizes.trained then
        val longer = sizes.cache(chosen.context + scallama.backend.Footprint.Step, chosen.slots)
        assert(sizes.fixed + sizes.stage + longer + scratch > free, clues(name, asked, free, chosen))
  }

  test("a context and a number of slots that were named are kept, whatever the card") {
    for (name, sizes) <- models; free <- cards.grouped(16).map(_.head); context <- Seq(1, 512, 4096, 13500, 40960, sizes.trained); slots <- Seq(1, 2, 4, 6, 32) do
      for choose <- Seq(SlotFit.choose, SlotFit.forAgents) do
        val both = choose(free, sizes, Asked(Some(context), Some(slots)))
        assertEquals((both.slots, both.context), (slots, context), clues(name, free))
        assertEquals(choose(free, sizes, Asked(context = Some(context))).context, context, clues(name, free))
        assertEquals(choose(free, sizes, Asked(context = Some(context))).slots, SlotFit.Slots, clues(name, free))
        assertEquals(choose(free, sizes, Asked(slots = Some(slots))).slots, slots, clues(name, free))
  }

  test("experts that give way shorten no context, and a card that holds them all beside full slots does not have them lend") {
    for free <- cards; asked <- asks do
      val chosen = SlotFit.choose(free, mixture, asked)
      val without = SlotFit.choose(free, mixture.copy(lendable = 0), asked)
      assertEquals(chosen.context, without.context, clues(free, asked))
      val whole = mixture.fixed + mixture.stage + mixture.lendable + mixture.cache(chosen.context, chosen.slots) + SlotFit.Scratch
      if whole <= free then assert(!chosen.lends, clues(free, asked, chosen))
      if chosen.short then assert(chosen.lends, clues(free, asked, chosen))
    // The case of `TODO.md`: 24 GB takes no less than 16 GB.
    assert(SlotFit.choose(24 * gb, mixture).context >= SlotFit.choose(16 * gb, mixture).context)
    assert(!SlotFit.choose(96 * gb, mixture).lends)
  }

  test("an agent's first prompt fits wherever some number of slots on that card holds it, and four slots stay where they hold it") {
    val goal = SlotFit.AgentPrompt
    for (name, sizes) <- models; free <- cards do
      val best = (1 to SlotFit.Slots).map(n => SlotFit.choose(free, sizes, Asked(slots = Some(n)))).filter(c => !c.short && c.context >= goal)
      val chosen = SlotFit.forAgents(free, sizes)
      if best.nonEmpty then
        assert(!chosen.short && chosen.context >= goal, clues(name, free, chosen))
        assertEquals(chosen.slots, best.map(_.slots).max, clues(name, free))
      else assertEquals(chosen, SlotFit.choose(free, sizes, Asked(slots = Some(1))), clues(name, free))
      val four = SlotFit.choose(free, sizes)
      if !four.short && four.context >= goal then assertEquals(chosen, four, clues(name, free))
  }

  test("the caches have all that is free but the scratch, and half of it at the least") {
    assertEquals(SlotFit.room(-1), 0L)
    assertEquals(SlotFit.room(0), 0L)
    assertEquals(SlotFit.room(1000), 500L)
    assertEquals(SlotFit.room(2 * SlotFit.Scratch), SlotFit.Scratch)
    assertEquals(SlotFit.room(10 * SlotFit.Scratch), 9 * SlotFit.Scratch)
    (0L to 8 * gb by 16 * mib).sliding(2).foreach { case Seq(a, b) => assert(SlotFit.room(b) >= SlotFit.room(a)); case _ => () }
    // What came to the card behind the weights and stays there leaves as the scratch does: the caches have that much less, and half at the least.
    assertEquals(SlotFit.room(10 * SlotFit.Scratch, parts = SlotFit.Scratch), 8 * SlotFit.Scratch)
    assertEquals(SlotFit.room(10 * SlotFit.Scratch, parts = 7 * SlotFit.Scratch), 5 * SlotFit.Scratch)
    assertEquals(SlotFit.room(10 * SlotFit.Scratch, parts = -1), 9 * SlotFit.Scratch)
    for free <- 0L to 8 * gb by 256 * mib; Seq(less, more) <- (0L to 4 * gb by 128 * mib).sliding(2) do
      assert(SlotFit.room(free, more) <= SlotFit.room(free, less) && SlotFit.room(free, more) >= free / 2, clues(free, less, more))
    // A model of fewer positions than a context begins with has them all.
    assertEquals(SlotFit.choose(1, small.copy(trained = 2048)), Choice(4, 2048, short = true, lends = false))
    assertEquals(SlotFit.choose(96 * gb, small).context, small.trained)
  }

  test("the sweep, for the record: what four slots get on 8, 12, 16, 24 and 32 GB") {
    def row(sizes: Sizes) = Seq(8, 12, 16, 24, 32).map(n => SlotFit.choose(n * gb, sizes).context)
    assertEquals(row(small), Seq(9216, 33536, 58624, 108544, 131072))
    assertEquals(row(tight), Seq(4096, 4096, 8960, 254976, 540672))
    assertEquals(row(mixture), Seq(35584, 77056, 118784, 202240, 262144))
    // Slots given up for an agent's prompt: the dense model that barely fits a card of 16 GB, and the small one on 8 GB.
    assertEquals(SlotFit.forAgents(16 * gb, tight), Choice(2, 26880, short = false, lends = false))
    assertEquals(SlotFit.forAgents(8 * gb, small), Choice(2, 18688, short = false, lends = false))
    assertEquals(SlotFit.forAgents(16 * gb, mixture), SlotFit.choose(16 * gb, mixture))
  }
