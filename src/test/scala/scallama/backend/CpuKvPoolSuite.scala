package scallama.backend

import scallama.Fixtures

/** A cache of the CPU backend that is given a pool of pages answers the same attention: a pool
  * lies wholly behind every query, so whichever slot a page is in, the query sees all of it.
  */
class CpuKvPoolSuite extends munit.FunSuite:
  private val (heads, kvHeads, headDim) = (4, 2, 8)
  private val width                     = kvHeads * headDim
  private val positions                 = 280
  private val (first, pages)            = (3, 4)
  private val layout = KvLayout.windowed(positions, Vector(width, width, width),
    Vector(Int.MaxValue, 7, Int.MaxValue))(_ => 8)
  private val (keys, values) = (Fixtures.randomVector(positions * width, 11),
    Fixtures.randomVector(positions * width, 12))
  private val queries = Fixtures.randomVector(5 * heads * headDim, 10)
  private val backend = CpuBackend()

  /** A plain cache with every position stored; the ring of the windowed layer takes its rows in
    * passes of at most 8, which it was sized for.
    */
  private def filled(): backend.KvCache =
    val cache = backend.kvCache(layout)
    for from <- 0 until positions by 8 do
      val n = Math.min(8, positions - from)
      val (k, v) = (backend.alloc(n * width), backend.alloc(n * width))
      backend.write(k, keys.slice(from * width, (from + n) * width), n * width)
      backend.write(v, values.slice(from * width, (from + n) * width), n * width)
      for l <- layout.layers.indices do backend.kvStore(cache, l, Span(0, n, from), k, v)
    cache

  /** What the queries at the end get from `cache` at `layer`, with the layer's window. */
  private def seen(cache: backend.KvCache, layer: Int): List[Float] =
    val window = if layer == 1 then 7 else Int.MaxValue
    val (q, out) = (backend.alloc(queries.length), backend.alloc(queries.length))
    backend.write(q, queries, queries.length)
    backend.attention(q, cache, layer, Span(0, 5, positions - 5), heads, kvHeads,
      headDim, 0.35f, window, out)
    val got = new Array[Float](queries.length)
    backend.read(out, 0, got)
    got.toList

  private def close(a: List[Float], b: List[Float], within: Float): Unit =
    assert(a.lazyZip(b).forall((x, y) => Math.abs(x - y) <= within), s"$a\n$b")

  test("every page in place: attention is what it is without a pool") {
    assert(layout.pooled(0) && layout.pooled(2) && !layout.pooled(1))
    val pool  = KvPool.inPlace(layout, first, pages)
    assertEquals(pool.until, 259) // 3 first rows and 4 pages of 64
    val cache = filled()
    val plain = (0 until 3).map(l => seen(cache, l))
    backend.poolKv(cache, Some(pool))
    for l <- 0 until 3 do assertEquals(seen(cache, l), plain(l), s"layer $l")
  }

  test("pages in any order: the same attention up to the order of a sum") {
    val (inOrder, moved) = (filled(), filled())
    val pool = KvPool.inPlace(layout, first, pages)
    /** How layer `l` permutes its pages among the slots: reversed, or one slot around. */
    def turn(l: Int, j: Int): Int = if l == 0 then pages - 1 - j else (j + 1) % pages
    for l <- Seq(0, 2); plane <- Seq(moved.k(l), moved.v(l)) do
      val was = plane.clone()
      for j <- 0 until pages do
        val (page, slot) = (pool.rows(turn(l, j)).start * width, pool.rows(j).start * width)
        System.arraycopy(was, page, plane, slot, KvPool.Rows * width)
      for j <- 0 until pages do pool.place(l, j, pages + j) // a page beyond the pool stands in
      for j <- 0 until pages do pool.place(l, j, turn(l, j))
    backend.poolKv(moved, Some(pool))
    assertEquals((0 until pages).map(pool.page(0, _)).toList, List(3, 2, 1, 0))
    assertEquals((0 until pages).map(pool.page(2, _)).toList, List(1, 2, 3, 0))
    assert(!moved.k(0).sameElements(inOrder.k(0)) && moved.k(1).sameElements(inOrder.k(1)))
    backend.poolKv(inOrder, Some(KvPool.inPlace(layout, first, pages)))
    for l <- 0 until 3 do close(seen(inOrder, l), seen(moved, l), 1e-5f)
  }

  test("a query inside the pool is refused, a windowed layer's is not") {
    val cache = filled()
    backend.poolKv(cache, Some(KvPool.inPlace(layout, first, pages)))
    val (q, out) = (backend.alloc(heads * headDim), backend.alloc(heads * headDim))
    backend.write(q, Fixtures.randomVector(heads * headDim, 13), heads * headDim)
    intercept[IllegalArgumentException](backend.attention(q, cache, 0, Span(0, 1, 100),
      heads, kvHeads, headDim, 0.35f, Int.MaxValue, out))
    backend.attention(q, cache, 1, Span(0, 1, 100), heads, kvHeads, headDim, 0.35f, 7, out)
  }

  test("a pool is cut behind only, and can be taken away") {
    val cache = filled()
    backend.poolKv(cache, Some(KvPool.inPlace(layout, first, pages)))
    intercept[IllegalArgumentException](backend.cutKv(cache, 100, 5, positions)) // inside the pool
    backend.poolKv(cache, None)
    backend.cutKv(cache, 100, 5, positions)
    val twoLayers = KvPool.inPlace(KvLayout.dense(positions, Seq(width, width)), first, pages)
    intercept[IllegalArgumentException](backend.poolKv(cache, Some(twoLayers))) // not three layers
    val further = KvLayout.windowed(positions * 2, Vector(width, width, width),
      Vector(Int.MaxValue, 7, Int.MaxValue))(_ => 8)
    val beyond = KvPool.inPlace(further, 100, pages) // 356 rows, past this cache's 280
    intercept[IllegalArgumentException](backend.poolKv(cache, Some(beyond)))
  }

  private val mixed = KvLayout.dense(256, Seq(4, 0, 2)) // layers 0 and 2 hold keys, 1 borrows

  test("only a layer that holds keys of its own without a window is pooled") {
    assert(mixed.pooled(0))
    assert(!mixed.pooled(1)) // a layer of width 0 borrows another's keys
    val windowed = KvLayout.windowed(256, Vector(4, 4), Vector(128, Int.MaxValue))(_ => 1)
    assert(!windowed.pooled(0)) // a ring holds the newest rows only
    assert(windowed.pooled(1))
  }

  test("an in-place pool holds, per pooled layer, the page written in each slot") {
    val pool = KvPool.inPlace(mixed, 32, 3)
    assertEquals(pool.from, 32)
    assertEquals(pool.pages, 3)
    assertEquals(pool.until, 32 + 3 * KvPool.Rows)
    assertEquals(pool.layers, 3)
    assertEquals(pool.rows(1), (32 + KvPool.Rows).until(32 + 2 * KvPool.Rows))
    for l <- 0 until 3 do assertEquals(pool.pooled(l), l != 1)
    for l <- Seq(0, 2); j <- 0 until 3 do assertEquals(pool.page(l, j), j)
    assert(pool.inPlace)
  }

  test("a page that comes back takes the slot of one that goes, per layer") {
    val pool = KvPool.inPlace(mixed, 32, 3)
    pool.place(0, 0, 5) // page 5 is out; it comes back into slot 0
    assertEquals(pool.slotOf(0, 5), Some(0))
    assertEquals(pool.slotOf(0, 0), None) // the page that was in slot 0 is gone
    assertEquals(pool.slotOf(2, 5), None) // the other pooled layers keep their pages
    pool.place(2, 1, 1) // a page may already be in the slot it is placed in
    assert(!pool.inPlace)
  }

  test("a pool refuses what does not hold") {
    val pool = KvPool.inPlace(mixed, 0, 2)
    intercept[IllegalArgumentException](pool.place(0, 0, 1)) // page 1 is in slot 1
    intercept[IllegalArgumentException](pool.place(0, 2, 0)) // a slot out of range
    intercept[IllegalArgumentException](pool.place(1, 0, 0)) // a layer that is not pooled
    intercept[IllegalArgumentException](pool.page(1, 0))
    intercept[IllegalArgumentException](KvPool.inPlace(mixed, 0, 0)) // no slot
    intercept[IllegalArgumentException](KvPool.inPlace(mixed, 128, 3)) // past the end
    val rings = KvLayout.windowed(256, Vector(4), Vector(128))(_ => 1)
    intercept[IllegalArgumentException](KvPool.inPlace(rings, 0, 1)) // nothing pooled
  }
