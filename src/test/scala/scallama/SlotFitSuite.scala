package scallama

import scallama.backend.Footprint
import scallama.model.SessionCache

/** The longest context of each slot on every card from 4 to 96 GB, with made-up sizes of three
  * kinds of model: no model is loaded.
  */
class SlotFitSuite extends munit.FunSuite:
  private val gb = 1000L * 1000 * 1000
  private val mib = 1L << 20
  private val slotCounts = 1 to 8

  /** @param held    bytes that stay on the card: the weights, and one layer's experts
    * @param trained the most positions the model takes
    * @param cache   bytes of the caches of so many positions in each of so many slots
    */
  private case class Model(name: String, held: Long, trained: Int, cache: (Int, Int) => Long):
    def room(free: Long): Long = SlotFit.room(free - held)
    def context(free: Long, slots: Int = EngineOptions.DefaultServerSlots): Int = SlotFit.longest(trained, slots, room(free))(cache)

  /** A cache of so many bytes a position, of which the layers with a window keep `windowed` no longer than their window. */
  private def cache(row: Long, windowed: Long = 0, window: Int = 1024)(positions: Int, slots: Int): Long =
    slots * (row * positions + windowed * Math.min(positions, window))

  // 40 kB a position (float16).
  private val small = Model("small dense", 5 * gb, 131072, cache(40000))
  // Weights and activations, 7 kB a position and 60 kB in windows (8-bit), a million positions.
  private val tight = Model("barely fitting dense", 15 * gb, 1048576, cache(7000, 60000))
  // 2.5 GB of dense weights, a layer's experts of 0.33 GB, 24 kB a position.
  private val mixture = Model("mixture of experts", 2830 * mib, 262144, cache(24000))
  private val models = Seq(small, tight, mixture)

  /** Cards from 4 to 96 GB in steps of 64 MiB, and around each whole GB to the byte. */
  private val cards: Seq[Long] =
    ((4 * gb to 96 * gb by 64 * mib) ++ (4L to 96L).flatMap(n => Seq(n * gb - 1, n * gb, n * gb + 1))).sorted.distinct

  test("a larger card never gets a shorter context") {
    for model <- models; slots <- slotCounts do
      val contexts = cards.map(model.context(_, slots))
      for ((less, more), free) <- contexts.zip(contexts.tail).zip(cards) do assert(more >= less, clues(model.name, slots, free, less, more))
  }

  test("the full caches of all slots fit beside what stays and the scratch, and nothing longer would have fitted") {
    for model <- models; slots <- slotCounts; free <- cards do
      val context = model.context(free, slots)
      val fits = model.cache(context, slots) <= model.room(free)
      // Only the least a context has is given without the room for it.
      assert(fits || context == SessionCache.First, clues(model.name, slots, free, context))
      if fits && context < model.trained then
        assert(model.cache(context + Footprint.Step, slots) > model.room(free), clues(model.name, slots, free, context))
  }

  test("the caches have all that is free but the scratch, and half of it at the least") {
    val scratch = Footprint.ScratchReserve
    assertEquals(SlotFit.room(-1), 0L)
    assertEquals(SlotFit.room(0), 0L)
    assertEquals(SlotFit.room(1000), 500L)
    assertEquals(SlotFit.room(2 * scratch), scratch)
    assertEquals(SlotFit.room(10 * scratch), 9 * scratch)
    (0L to 8 * gb by 16 * mib).sliding(2).foreach { case Seq(a, b) => assert(SlotFit.room(b) >= SlotFit.room(a)); case _ => () }
    // What came to the card behind the weights and stays there leaves as the scratch does: the caches have that much less, and half at the least.
    assertEquals(SlotFit.room(10 * scratch, parts = scratch), 8 * scratch)
    assertEquals(SlotFit.room(10 * scratch, parts = 7 * scratch), 5 * scratch)
    assertEquals(SlotFit.room(10 * scratch, parts = -1), 9 * scratch)
    for free <- 0L to 8 * gb by 256 * mib; Seq(less, more) <- (0L to 4 * gb by 128 * mib).sliding(2) do
      assert(SlotFit.room(free, more) <= SlotFit.room(free, less) && SlotFit.room(free, more) >= free / 2, clues(free, less, more))
  }

  test("a model of fewer positions than a context begins with has them all") {
    assertEquals(small.copy(trained = 2048).context(1), 2048)
    assertEquals(small.context(96 * gb), small.trained)
  }

  test("the sweep, for the record: what four slots get on 8, 12, 16, 24 and 32 GB") {
    def row(model: Model) = Seq(8, 12, 16, 24, 32).map(n => model.context(n * gb, slots = 4))
    assertEquals(row(small), Seq(9216, 33536, 58624, 108544, 131072))
    assertEquals(row(tight), Seq(4096, 4096, 8960, 254976, 540672))
    assertEquals(row(mixture), Seq(35584, 77056, 118784, 202240, 262144))
  }
