package scallama.backend

import scallama.{CardSuite, Fixtures, sumOf}
import scallama.cuda.CudaBackend
import scallama.model.{Input, SlidingWindowFixture, Transformer}
import scala.util.Using

/** The page layout and the vectors the paging checks read: three layers, the middle one
  * windowed, and the same keys, values and queries on every run.
  */
private[scallama] object KvOutFixture:
  val (heads, kvHeads, headDim) = (4, 2, 8)
  val width = kvHeads * headDim
  val positions = 400
  val (first, pages) = (3, 4)
  val layout = KvLayout.windowed(positions, Vector(width, width, width), Vector(Int.MaxValue, 7, Int.MaxValue))(_ => 8)
  val until = KvPool.inPlace(layout, first, pages).until // 259: 3 first rows and 4 pages of 64
  val newest = positions - until - 2 * KvPool.Rows // 13 rows behind pages 4,5
  val keys = Fixtures.randomVector(positions * width, 11)
  val values = Fixtures.randomVector(positions * width, 12)
  val queries = Fixtures.randomVector(5 * heads * headDim, 10)

  /** The first row of page `page` of the fixture: `page` pages behind the first rows. */
  def pageRow(page: Int): Int = first + page * KvPool.Rows

/** Pages that leave a pooled cache and come back, on the processor and, where there is a
  * card, on the device: what comes back is what left, the pool is told, and attention sees
  * the pages the slots hold — bit for bit the same as over a plain cache that holds the
  * same rows in the same order.
  */
abstract class KvOutTests(format: KvCacheType) extends CardSuite:
  import KvOutFixture.*

  /** A pool in place, made anew for each use: its tables change as pages come and go. */
  private def inPlace: KvPool = KvPool.inPlace(layout, first, pages)

  /** Runs `test` on the processor and, where there is a card, on the device: `within` is
    * what the backend's fingerprints may differ from the means of the keys by — nothing on
    * the processor, where they agree to the bit; on the device the keys and the
    * fingerprints are rounded to half floats — and `pageBytes` is one page's host bytes as
    * the backend stores them.
    */
  private def onBoth(test: (Backend, Float, Long) => Unit): Unit =
    if format == KvCacheType.Q8 then
      // The keys are stored in 8 bits: their means differ from the floats' by a step at most.
      val page = 2L * KvPool.Rows * KvCacheType.q8RowBytes(width)
      test(CpuBackend(kvCacheType = format), 2e-2f, page)
      if Fixtures.hasCuda then Using.resource(CudaBackend(kvCacheType = format))(test(_, 2e-2f, page))
    else
      test(CpuBackend(kvCacheType = format), 0f, 2L * KvPool.Rows * width * 4)
      if Fixtures.hasCuda then Using.resource(CudaBackend(kvCacheType = format))(test(_, 2e-3f, 2L * KvPool.Rows * width * 2))

  /** A cache with no pool that holds `segments` — (rows, at, from): `rows` rows of the
    * fixture, read from its row `from`, stored at row `at` — one after another, in passes
    * of at most 8 rows, which the windowed layer's ring was sized for.
    */
  private def plain(backend: Backend, segments: Seq[(Int, Int, Int)]): backend.KvCache =
    val cache = backend.kvCache(layout)
    for (rows, at, from) <- segments; piece <- 0 until rows by 8 do
      val n = Math.min(8, rows - piece)
      val (k, v) = (backend.alloc(n * width), backend.alloc(n * width))
      backend.write(k, keys.slice((from + piece) * width, (from + piece + n) * width), n * width)
      backend.write(v, values.slice((from + piece) * width, (from + piece + n) * width), n * width)
      for l <- layout.layers.indices do backend.kvStore(cache, l, Span(0, n, at + piece), k, v)
    cache

  /** A plain cache with every position stored. */
  private def filled(backend: Backend): backend.KvCache = plain(backend, Seq((positions, 0, 0)))

  /** What the queries at `pos0` get from `cache` at `layer`, with the layer's window. */
  private def seenAt(backend: Backend, cache: backend.KvCache, layer: Int, pos0: Int): List[Float] =
    val window = if layer == 1 then 7 else Int.MaxValue
    val (q, out) = (backend.alloc(queries.length), backend.alloc(queries.length))
    backend.write(q, queries, queries.length)
    backend.attention(q, cache, layer, Span(0, 5, pos0), heads, kvHeads, headDim, 0.35f, window, out)
    val got = new Array[Float](queries.length)
    backend.read(out, 0, got)
    got.toList

  /** What the queries at the end get from `cache` at `layer`. */
  private def seen(backend: Backend, cache: backend.KvCache, layer: Int): List[Float] =
    seenAt(backend, cache, layer, positions - 5)

  /** The mean of the fixture's keys of page `page`, by eighth, summed as
    * `KvOut.fingerprint` sums, so the two agree to the bit.
    */
  private def means(page: Int): Array[Float] =
    val per = KvPool.Rows / KvOut.Eighths
    Array.tabulate(KvOut.Eighths * width) { at =>
      val (eighth, element) = (at / width, at % width)
      (sumOf(per)(r => keys((first + page * KvPool.Rows + eighth * per + r) * width + element).toDouble) / KvOut.Eighths).toFloat
    }

  /** The cache of the paging tests: filled, pooled, pages 0 and 1 out, the rows `until` and
    * `until + 64` of the newest rows down into slots 0,1 as pages 4,5, and the rows behind
    * the pool cut away.
    */
  private def paged(backend: Backend): (backend.KvCache, KvOut[backend.KvCache, backend.Buf], KvPool) =
    val (cache, pool) = (filled(backend), inPlace)
    backend.poolKv(cache, Some(pool))
    val out = backend.outKv(layout)
    for l <- Seq(0, 2) do
      out.pageOut(cache, l, 0)
      out.pageOut(cache, l, 1)
      out.pageDown(cache, l, until, 0, 4)
      out.pageDown(cache, l, until + KvPool.Rows, 1, 5)
    backend.cutKv(cache, until, positions - until - newest, positions)
    (cache, out, pool)

  /** The plain cache that holds what the paged one holds once its pool has settled: the
    * first rows, pages 4,5, `second`, `third` in the order of the pool's slots, and the
    * newest rows the cut left.
    */
  private def holding(backend: Backend, second: Int, third: Int): backend.KvCache =
    plain(backend, Seq((first, 0, 0),
      (KvPool.Rows, first, pageRow(4)), (KvPool.Rows, first + KvPool.Rows, pageRow(5)),
      (KvPool.Rows, first + 2 * KvPool.Rows, pageRow(second)),
      (KvPool.Rows, first + 3 * KvPool.Rows, pageRow(third)),
      (newest, until, positions - newest)))

  /** What the queries at the newest rows get from the cache of `paged(backend)` at every
    * layer, once its pool has settled and once pages 2 and 3 of layers 0 and 2 have
    * exchanged through host memory.
    */
  private def pagedAndExchanged(backend: Backend): (Seq[List[Float]], Seq[List[Float]]) =
    val (cache, out, _) = paged(backend)
    val settled = (0 until 3).map(l => seenAt(backend, cache, l, until + 8))
    for l <- Seq(0, 2) do
      out.pageOut(cache, l, 2)
      out.pageIn(cache, l, 0, 2) // page 0 over slot 2; page 2 is out and unheld
      out.pageOut(cache, l, 3)
      out.pageIn(cache, l, 2, 3) // page 2 into slot 3
      out.pageIn(cache, l, 3, 2) // page 3 into slot 2: the two have exchanged
    out.close()
    (settled, (0 until 3).map(l => seenAt(backend, cache, l, until + 8)))

  private def close(a: List[Float], b: List[Float], within: Float): Unit =
    assert(a.lazyZip(b).forall((x, y) => Math.abs(x - y) <= within), s"$a\n$b")

  test("a page's fingerprint is the mean of its keys by eighth") {
    onBoth { (backend, within, _) =>
      val cache = filled(backend)
      backend.poolKv(cache, Some(inPlace))
      val out = backend.outKv(layout)
      for (l, page) <- Seq((0, 0), (0, 1), (2, 0), (2, 1)) do
        out.pageOut(cache, l, page) // slot j holds page j while the pool is in place
        assertEquals(out.fingerprint(l, page).length, KvOut.Eighths * width)
        val marks = means(page)
        if within == 0f then assert(out.fingerprint(l, page).sameElements(marks), s"layer $l page $page")
        else close(out.fingerprint(l, page).toList, marks.toList, within)
      out.close()
    }
  }

  test("a page that leaves and comes back to its slot changes nothing") {
    onBoth { (backend, _, pageBytes) =>
      val cache = filled(backend)
      backend.poolKv(cache, Some(inPlace))
      val unpaged = (0 until 3).map(seen(backend, cache, _))
      val out = backend.outKv(layout)
      for l <- Seq(0, 2) do
        out.pageOut(cache, l, 1)
        out.pageIn(cache, l, 1, 1) // back where it left
      val hosted = out.hostBytes
      assert(out.out(0, 1) && out.out(2, 1)) // the page stays out
      assertEquals(hosted, 2 * pageBytes) // two layers, one page each
      out.pageIn(cache, 0, 1, 1) // coming back keeps the host copy
      assertEquals(out.hostBytes, hosted)
      for l <- 0 until 3 do assertEquals(seen(backend, cache, l), unpaged(l), s"layer $l")
      out.close()
    }
  }

  test("the newest pages come down, and the cut leaves what a plain cache holds") {
    onBoth { (backend, _, _) =>
      val (cache, out, pool) = paged(backend)
      assertEquals((0 until pages).map(pool.page(0, _)).toList, List(4, 5, 2, 3))
      assertEquals((0 until pages).map(pool.page(2, _)).toList, List(4, 5, 2, 3))
      val expected = holding(backend, 2, 3)
      for l <- Seq(0, 2) do assertEquals(seenAt(backend, cache, l, until + 8), seenAt(backend, expected, l, until + 8), s"layer $l")
      val cut = filled(backend) // the windowed layer, cut the same way, holds the same ring rows
      backend.cutKv(cut, until, positions - until - newest, positions)
      assertEquals(seenAt(backend, cache, 1, until + 8), seenAt(backend, cut, 1, until + 8))
      out.close()
    }
  }

  test("a page comes back over another page, wherever the pool has room") {
    onBoth { (backend, _, _) =>
      val (cache, out, pool) = paged(backend)
      for l <- Seq(0, 2) do
        out.pageOut(cache, l, 2)
        out.pageIn(cache, l, 0, 2) // page 0 over slot 2, whose page 2 has just left
      assertEquals((0 until pages).map(pool.page(0, _)).toList, List(4, 5, 0, 3))
      val expected = holding(backend, 0, 3)
      for l <- Seq(0, 2) do assertEquals(seenAt(backend, cache, l, until + 8), seenAt(backend, expected, l, until + 8), s"layer $l")
      out.close()
    }
  }

  test("two pages exchange through host memory") {
    onBoth { (backend, _, _) =>
      val (cache, out, pool) = paged(backend)
      for l <- Seq(0, 2) do
        out.pageOut(cache, l, 2)
        out.pageIn(cache, l, 0, 2) // page 0 over slot 2; page 2 is out and unheld
        out.pageOut(cache, l, 3)
        out.pageIn(cache, l, 2, 3) // page 2 into slot 3
        out.pageIn(cache, l, 3, 2) // page 3 into slot 2: the two have exchanged
      assertEquals((0 until pages).map(pool.page(0, _)).toList, List(4, 5, 3, 2))
      val expected = holding(backend, 3, 2) // the pages, in the order the pool's slots hold them
      for l <- Seq(0, 2) do assertEquals(seenAt(backend, cache, l, until + 8), seenAt(backend, expected, l, until + 8), s"layer $l")
      out.close()
    }
  }

  test("a page is written to host memory once") {
    onBoth { (backend, _, pageBytes) =>
      val cache = filled(backend)
      backend.poolKv(cache, Some(inPlace))
      val out = backend.outKv(layout)
      assertEquals(out.hostBytes, 0L)
      out.pageOut(cache, 0, 0)
      assertEquals(out.hostBytes, pageBytes)
      out.pageOut(cache, 0, 0) // a page that is out already is not written again
      assertEquals(out.hostBytes, pageBytes)
      out.close()
      assertEquals(out.hostBytes, 0L)
    }
  }

  test("refusals") {
    onBoth { (backend, _, _) =>
      val cache = filled(backend)
      backend.poolKv(cache, Some(inPlace))
      val out = backend.outKv(layout)
      out.pageOut(cache, 0, 0) // page 0 out; slot 0 keeps it
      intercept[IllegalArgumentException](out.pageIn(cache, 0, 2, 0)) // page 2 is not out
      intercept[IllegalArgumentException](out.pageIn(cache, 0, 0, 2)) // slot 2 holds a page that is not out
      intercept[IllegalArgumentException](out.pageDown(cache, 0, until, 2, 6)) // over a live page
      intercept[IllegalArgumentException](out.pageDown(cache, 0, first, 0, 7)) // rows inside the pool
      intercept[IllegalArgumentException](out.pageDown(cache, 0, positions - 32, 0, 7)) // past the end
      intercept[IllegalArgumentException](out.pageOut(cache, 0, pages)) // no such slot
      intercept[IllegalArgumentException](out.pageOut(cache, 1, 0)) // layer 1 holds no pool
      intercept[IllegalArgumentException](out.pageOut(filled(backend), 0, 0)) // a cache without a pool
      out.close()
    }
  }

  test("a page refused for a slot because it is in another leaves the slot and the table as they were") {
    onBoth { (backend, _, _) =>
      val pool = inPlace
      val cache = filled(backend)
      backend.poolKv(cache, Some(pool))
      val out = backend.outKv(layout)
      out.pageOut(cache, 0, 0)
      out.pageOut(cache, 0, 1) // pages 0 and 1 out, each still in its own slot
      val before = seen(backend, cache, 0)
      intercept[IllegalArgumentException](out.pageIn(cache, 0, 0, 1)) // page 0 is in slot 0 already
      intercept[IllegalArgumentException](out.pageDown(cache, 0, until, 1, 0)) // nor may the newest rows come in as page 0
      assertEquals(seen(backend, cache, 0), before)
      assertEquals((pool.page(0, 0), pool.page(0, 1)), (0, 1))
      out.close()
    }
  }

  test("the device attends over the paged and exchanged cache as the processor does") {
    val (settledCpu, exchangedCpu) = pagedAndExchanged(CpuBackend(kvCacheType = format))
    if Fixtures.hasCuda then Using.resource(CudaBackend(kvCacheType = format)) { backend =>
      val (settled, exchanged) = pagedAndExchanged(backend)
      for (onDevice, onProcessor) <- settled.zip(settledCpu) do close(onDevice, onProcessor, 2e-2f)
      for (onDevice, onProcessor) <- exchanged.zip(exchangedCpu) do close(onDevice, onProcessor, 2e-2f)
    }
  }

  test("a negative page number is refused before anything is written on the device") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(kvCacheType = format)) { backend =>
      val cache = filled(backend)
      backend.poolKv(cache, Some(inPlace))
      val out = backend.outKv(layout)
      try
        intercept[IllegalArgumentException](out.markRows(cache, 0, until, -1))
        assertEquals(out.marked(0), 0)
      finally out.close()
    }
  }

  test("a layer's sums read after more pages were marked give those pages nothing, on the processor as on the device") {
    val backends = Seq[() => Backend](() => CpuBackend(kvCacheType = format)) ++ Option.when(Fixtures.hasCuda)(() => CudaBackend(kvCacheType = format))
    for open <- backends do Using.resource(open()) { backend =>
      val cache = filled(backend)
      backend.poolKv(cache, Some(inPlace))
      val out = backend.outKv(layout)
      try
        for l <- Seq(0, 2) do out.markRows(cache, l, until, 0)
        val q = backend.alloc(queries.length)
        backend.write(q, queries, queries.length)
        for l <- Seq(0, 2) do out.score(q, l, 0, 1, heads, kvHeads, headDim, 0.35f)
        // Layer 0 now has more pages marked than its sums were made for when it was scored.
        for page <- 1 to 4 do out.markRows(cache, 0, until, page)
        val first = out.scored(0).getOrElse(fail("layer 0 was scored"))
        val other = out.scored(2).getOrElse(fail("layer 2 was scored"))
        assert(other(0) != 0f, "layer 2's page was given something")
        assertEquals(first.length, 5, s"${backend.name}: a sum for every page marked")
        assertEquals(first.drop(1).toSeq, Seq.fill(4)(0f), "the pages marked after the score were given nothing")
      finally out.close()
    }
  }

  test("choosingFrom accepts only multiples of Scored with at least two pieces") {
    assertEquals(KvOut.choosingFrom(Some("4")), 16)
    assertEquals(KvOut.choosingFrom(Some("8")), 8)
    assertEquals(KvOut.choosingFrom(Some("10")), 16)
    assertEquals(KvOut.choosingFrom(None), 16)
    KvOut.choosing(100)
  }

  if format == KvCacheType.Native then test("exact CUDA scores float fingerprints and restores the stored page") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(exact = true, kvCacheType = format)) { backend =>
      val cache = filled(backend)
      backend.poolKv(cache, Some(inPlace))
      Using.resource(backend.outKv(layout)) { out =>
        val before = seen(backend, cache, 0)
        val fingerprints = Vector.tabulate(2)(means)
        for page <- fingerprints.indices do
          out.pageOut(cache, 0, page)
          assertEquals(out.fingerprint(0, page).toList, fingerprints(page).toList)
        assertEquals(out.hostBytes, 2L * 2 * KvPool.Rows * width * 4)
        val q = backend.alloc(queries.length)
        backend.write(q, queries, queries.length)
        out.score(q, 0, 0, 5, heads, kvHeads, headDim, 0.35f)
        val expected = KvOut.pageScores(queries, 5, heads, kvHeads, headDim, 0.35f, fingerprints)
        val scores = out.scored(0).getOrElse(fail("layer 0 was scored"))
        assertEquals(scores.length, expected.length)
        close(scores.toList, expected.toList, 1e-4f)

        out.pageDown(cache, 0, until, 0, 4)
        out.pageOut(cache, 0, 0)
        out.pageIn(cache, 0, 0, 0)
        assertEquals(seen(backend, cache, 0), before)
      }
    }
  }

class KvOutSuite extends KvOutTests(KvCacheType.Native):
  test("letting go of a CPU page releases its fingerprint") {
    Using.resource(CpuBackend()) { backend =>
      val layout = KvLayout.dense(2 * KvPool.Rows, Seq(8))
      val cache = backend.kvCache(layout)
      val pool = KvPool.inPlace(layout, 0, 1)
      backend.poolKv(cache, Some(pool))
      Using.resource(backend.outKv(layout)) { out =>
        out.pageOut(cache, 0, 0)
        out.pageDown(cache, 0, pool.until, 0, 1)
        out.letGo(1)
        assert(!out.out(0, 0))
        assertEquals(out.marked(0), 2)
        intercept[IllegalArgumentException](out.fingerprint(0, 0))
      }
    }
  }

  test("a forgotten resident page cannot be hosted again") {
    Using.resource(CpuBackend()) { backend =>
      val layout = KvLayout.dense(2 * KvPool.Rows, Seq(8))
      val cache = backend.kvCache(layout)
      val pool = KvPool.inPlace(layout, 0, 2)
      backend.poolKv(cache, Some(pool))
      Using.resource(backend.outKv(layout)) { out =>
        out.pageOut(cache, 0, 0)
        assert(out.out(0, 0))
        out.letGo(1)
        assert(!out.out(0, 0))
        val bytes = out.hostBytes
        try out.pageOut(cache, 0, 0)
        catch case _: IllegalArgumentException => ()
        assert(!out.out(0, 0), "an expired page has a host copy again")
        assertEquals(out.hostBytes, bytes)
      }
    }
  }

  test("a failed second descent leaves the full pooled cache available for retry") {
    val context = 3 * KvPool.Rows
    val failure = IllegalStateException("injected second descent failure")
    var descents = 0
    var original = Option.empty[(CpuBackend.Kv, Int, Array[Float], Array[Float])]
    val backend = new CpuBackend():
      override def outKv(layout: KvLayout): KvOut[KvCache, Buf] =
        val delegate = super.outKv(layout)
        new KvOut[KvCache, Buf]:
          export delegate.{close, fingerprint, hostBytes, kept, letGo, mark, marked, markRows, out, pageIn, pageOut, scored}
          def score(q: Buf, layer: Int, row0: Int, rows: Int, heads: Int, kvHeads: Int, headDim: Int, scale: Float, cap: Option[Float]): Unit =
            delegate.score(q, layer, row0, rows, heads, kvHeads, headDim, scale, cap)
          def pageDown(cache: KvCache, layer: Int, row: Int, slot: Int, page: Int): Unit =
            descents += 1
            if descents == 1 then original = Some((cache, layer, cache.k(layer).clone(), cache.v(layer).clone()))
            if descents == 2 then throw failure
            delegate.pageDown(cache, layer, row, slot, page)

    Using.resource(backend) { _ =>
      SlidingWindowFixture.modelFile(42, everywhere = true, trained = 2 * context) { file =>
        val model = Transformer(backend, file, maxBatch = 8)
        val session = model.newSession(context, paged = false, first = context, cuts = true, pages = true)
        try
          session.eval(Input.tokens(SlidingWindowFixture.tokens(context, 1))): Unit
          session.makePool(1, context)
          val pool = session.pool.get
          val next = Array(Input.token(3))
          assert(intercept[IllegalStateException](session.eval(next)) eq failure)
          assertEquals(session.position, context)
          assertEquals(session.cutAway, 0)
          val (cache, layer, keys, values) = original.get
          assertEquals(pool.page(layer, 0), 0, "the first descent was left in the pool")
          assert(cache.k(layer).sameElements(keys) && cache.v(layer).sameElements(values))
          session.eval(next): Unit
          assertEquals(session.position, context + 1)
        finally session.release()
      }
    }
  }

/** The same with the 8-bit cache. */
class KvOutQ8Suite extends KvOutTests(KvCacheType.Q8)
