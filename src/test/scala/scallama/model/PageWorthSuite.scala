package scallama.model

import scallama.backend.{KvLayout, KvPool}

/** What pages are worth between passes, and the choice by it: scores add up with the passes
  * just past weighing most, a page scored for the first time counts as if scored so all
  * along, the out pages worth most come back into the slots of the pool pages worth least
  * while they are worth more, and the pages worth least leave first, the oldest among equals.
  */
class PageWorthSuite extends munit.FunSuite:
  private val layout = KvLayout.dense(1000, Seq(4, 4))

  /** A pool of three slots in both layers, slot `j` holding page `j`. */
  private def pool: KvPool = KvPool.inPlace(layout, 2, 3)

  test("scores add up, the passes just past weighing most") {
    val worth = PageWorth(2)
    worth.add(IArray(Array(1f, 2f), Array.emptyFloatArray))
    assertEqualsDouble(worth(0, 0), 1 / (1 - PageWorth.Decay), 1e-9) // as if scored so all along
    assertEqualsDouble(worth(0, 1), 2 / (1 - PageWorth.Decay), 1e-9)
    assertEqualsDouble(worth(1, 0), 0.0, 0.0) // never scored
    worth.add(IArray(Array(0f, 2f, 3f), Array.emptyFloatArray))
    assertEqualsDouble(worth(0, 0), PageWorth.Decay / (1 - PageWorth.Decay), 1e-9)
    assertEqualsDouble(worth(0, 1), PageWorth.Decay * 2 / (1 - PageWorth.Decay) + 2, 1e-9)
    assertEqualsDouble(worth(0, 2), 3 / (1 - PageWorth.Decay), 1e-9) // page 2 scored first now
  }

  test("the latest pass alone chooses: what earlier ones gave a page does not hold it") {
    val worth = PageWorth(2)
    worth.add(IArray(Array(0f, 0f, 0f, 10f, 0f), Array.emptyFloatArray))
    worth.add(IArray(Array(1f, 1f, 1f, 0f, 6f), Array.emptyFloatArray))
    assertEquals(worth.swaps(pool, 0, 5, _ => true), Seq(PageWorth.Swap(4, 0)))
  }

  test("the out pages worth most come back in place of the pool pages worth least") {
    val worth = PageWorth(2)
    // Layer 0: pool pages 0,1,2 worth 5,1,3; out pages 3,4,5 worth 4,0.5,6.
    worth.add(IArray(Array(5f, 1f, 3f, 4f, 0.5f, 6f), Array.emptyFloatArray))
    val swaps = worth.swaps(pool, 0, 6, _ => true)
    // 6 for the page worth 1, 4 for the page worth 3; page 4 (0.5) is worth less than all.
    assertEquals(swaps, Seq(PageWorth.Swap(5, 1), PageWorth.Swap(3, 2)))
    assertEquals(worth.swaps(pool, 0, 6, _ => true, most = 1), Seq(PageWorth.Swap(5, 1)))
    // Only pages that are out come back.
    assertEquals(worth.swaps(pool, 0, 6, _ != 5), Seq(PageWorth.Swap(3, 1)))
    // A layer of equal worth everywhere keeps its pages.
    worth.add(IArray(Array.emptyFloatArray, Array(1f, 1f, 1f, 1f, 1f, 1f)))
    assertEquals(worth.swaps(pool, 1, 6, _ => true), Seq.empty)
  }

  test("the pages worth least leave first, the oldest among equals and before any score") {
    val worth = PageWorth(2)
    val held = pool
    held.place(0, 1, 7) // slot 1 of layer 0 holds page 7 now
    assertEquals(worth.leaving(held, 0, 2), Seq(0, 2)) // pages 0 and 2: the oldest
    worth.add(IArray(Array(4f, 9f, 2f, 0f, 0f, 0f, 0f, 1f), Array.emptyFloatArray))
    assertEquals(worth.leaving(held, 0, 2), Seq(1, 2)) // page 7 worth 1, page 2 worth 2
    assertEquals(worth.leaving(held, 1, 3), Seq(0, 1, 2))
  }

  test("a layer's scores added alone, as inside a pass, are what the passes give it") {
    val (alone, all) = (PageWorth(2), PageWorth(2))
    alone.add(1, Array(1f, 2f))
    all.add(IArray(Array.emptyFloatArray, Array(1f, 2f)))
    alone.add(1, Array(3f, 0f, 1f))
    all.add(IArray(Array.emptyFloatArray, Array(3f, 0f, 1f)))
    for page <- 0 until 3 do assertEqualsDouble(alone(1, page), all(1, page), 0.0)
    assertEqualsDouble(alone(1, 0), PageWorth.Decay / (1 - PageWorth.Decay) + 3, 1e-9)
    assertEqualsDouble(alone(0, 0), 0.0, 0.0) // the other layer is untouched
  }

  test("the choice is what sorting every page by its worth would give, ties to the oldest") {
    val random = scala.util.Random(7)
    val big = KvLayout.dense(10000, Seq(4, 4))
    for round <- 0 until 50 do
      val worth = PageWorth(2)
      val (slots, pages) = (1 + random.nextInt(12), 30)
      val held = KvPool.inPlace(big, 2, slots)
      // Some slots hold later pages; worths from a few values, so that many are equal.
      for slot <- 0 until slots if random.nextBoolean() do
        val page = slots + random.nextInt(pages - slots)
        if held.slotOf(0, page).isEmpty then held.place(0, slot, page)
      worth.add(IArray(Array.fill(pages)(random.nextInt(4).toFloat), Array.emptyFloatArray))
      val out = (page: Int) => page % 5 != 3
      val least = (0 until slots).sortBy(slot => (worth(0, held.page(0, slot)), held.page(0, slot)))
      val coming = (0 until pages).filter(page => held.slotOf(0, page).isEmpty && out(page)).sortBy(page => (-worth(0, page), page))
      for most <- Seq(1, 4, 16) do
        val sorted = least.zip(coming).take(most).takeWhile((slot, page) => worth(0, page) > worth(0, held.page(0, slot)))
          .map((slot, page) => PageWorth.Swap(page, slot))
        assertEquals(worth.swaps(held, 0, pages, out, most), sorted, s"round $round, most $most")
        assertEquals(worth.leaving(held, 0, most), least.take(most), s"round $round, most $most")
  }
