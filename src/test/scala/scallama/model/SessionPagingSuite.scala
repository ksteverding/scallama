package scallama.model

import scallama.CardSuite
import scallama.backend.{CpuBackend, CpuQ8Kv, KvCacheType, KvLayout, KvOut, KvPool, Span}
import scallama.cuda.CudaError
import java.lang.reflect.{InvocationTargetException, Proxy}
import scala.util.{Try, Using}

/** A sequence that goes on beyond what its cache holds pages its oldest pages of the newest
  * rows into the pool's slots, and the pages the pool held leave for host memory: nothing is
  * turned, every row keeps the position it was written at, and every page that leaves is out
  * with the fingerprint of its keys. What a pooled layer holds after each pass, by rows:
  *  - its first rows in place, at the positions they were written;
  *  - its pool's slots, each holding the rows of the page the pool says it holds;
  *  - its newest rows behind them, moved down by what was taken out, at their positions.
  * A ring holds the newest rows it has room for, each where its new row says.
  */
abstract class SessionPagingTests(format: KvCacheType) extends CardSuite:
  private val backend        = CpuBackend(kvCacheType = format)
  private val width          = 4
  private val context        = 600
  private val (head, pages)  = (3, 4)
  private val layout = (n: Int) =>
    KvLayout.windowed(n, Vector(width, width, width), Vector(Int.MaxValue, 7, Int.MaxValue))(_ => 8)

  /** How far the first rows were turned, in all: under a pool, only beyond the trained length. */
  private var turned = 0
  private val turn: TurnFirst[backend.KvCache] = (_, _, rows, by, _) =>
    assertEquals(rows, head, "the first rows are turned, and only they")
    turned += by

  /** A cache of a sequence that goes on, never enlarged, its first rows its task; where
    * `pooling`, it makes its pool by itself, and `trained` is what the model was trained for.
    */
  private def session(pooling: Boolean = false, trained: Int = Int.MaxValue): SessionCache[backend.type] =
    turned = 0
    val made = new SessionCache[backend.type](backend, layout, context, paged = false, first = context, pooling, trained)(Some(turn))
    made.keep(head)
    made

  /** The keys of `n` rows of layer `l` at positions `at until at + n`: each says its position. */
  private def keys(l: Int, at: Int, n: Int): Array[Float] =
    Array.tabulate(n * width)(i => (at + i / width) + l / 10f)

  /** The values of the same rows: each says minus its position. */
  private def values(l: Int, at: Int, n: Int): Array[Float] =
    Array.tabulate(n * width)(i => -(at + i / width).toFloat)

  /** Stores `n` rows of every layer at positions `at until at + n`, each at the row of its
    * position, in a pass the ring was sized for.
    */
  private def store(sc: SessionCache[backend.type], at: Int, n: Int): Unit =
    for l <- layout(context).layers.indices do
      backend.kvStore(sc.cache, l, Span(0, n, sc.row(at)), keys(l, at, n), values(l, at, n))

  /** Stores positions `from until until` in passes of at most 8 rows, asking for room for
    * each pass first, and says every promise of the cache after each pass where it has a pool.
    */
  private def walk(sc: SessionCache[backend.type], from: Int, until: Int): Unit =
    for at <- from until until by 8 do
      val n = math.min(8, until - at)
      assert(sc.room(at + n, at), s"room for $n rows at position $at")
      store(sc, at, n)
      if sc.pool.isDefined then checked(sc, at + n)

  /** Says that row `row` of layer `l` holds `position`: its keys and values say it. */
  private def rowSays(sc: SessionCache[backend.type], l: Int, row: Int, position: Int): Unit =
    val (k, v) = (stored(sc.cache, l, keys = true, row), stored(sc.cache, l, keys = false, row))
    assertEquals(k.toList, asStored(keys(l, position, 1), 1).toList, s"layer $l row $row says position $position")
    assertEquals(v.toList, asStored(values(l, position, 1), 1).toList, s"layer $l row $row says position $position")

  /** `n` rows as the cache gives them back: as they are, or packed in 8 bits and read again. */
  private def asStored(rows: Array[Float], n: Int): Array[Float] =
    if format == KvCacheType.Q8 then CpuQ8Kv.floats(CpuQ8Kv.packed(rows, n, width), 0, n, width) else rows

  /** Row `row` of layer `l` of `cache`, its keys or its values, as attention reads them. */
  private def stored(cache: backend.KvCache, l: Int, keys: Boolean, row: Int): Array[Float] =
    cache.packed.fold(java.util.Arrays.copyOfRange(if keys then cache.k(l) else cache.v(l), row * width, (row + 1) * width))(
      packed => CpuQ8Kv.floats(if keys then packed.k(l) else packed.v(l), row, 1, width))

  /** Says every promise of a cache with a pool that has written `written` positions: the
    * first rows were turned only by the pages let go beyond the horizon, rows were taken out
    * in whole pages only, and every row and every page is where its position says — the
    * pages the pool no longer holds out, with the fingerprint of their keys, but those let go.
    */
  private def checked(sc: SessionCache[backend.type], written: Int): Unit =
    val (gone, pool, out) = (sc.cutAway, sc.pool.get, sc.out.get)
    assertEquals(turned, out.kept * KvPool.Rows, "the first rows are turned by the pages let go")
    assert(gone % KvPool.Rows == 0, s"$gone rows were taken out, not whole pages")
    assert(pool.until + gone <= written, s"rows behind the pool at ${pool.until + gone} of $written written")
    for l <- 0 until pool.layers if pool.pooled(l) do
      for p <- 0 until head do rowSays(sc, l, p, p) // the first rows, never turned
      for slot <- 0 until pool.pages; rr <- 0 until KvPool.Rows do // each slot: the page it holds
        val page = pool.page(l, slot)
        rowSays(sc, l, pool.from + slot * KvPool.Rows + rr, pool.from + page * KvPool.Rows + rr)
      for p <- pool.until + gone until written do rowSays(sc, l, sc.row(p), p) // the newest rows
      for page <- 0 until out.kept do
        assert(pool.slotOf(l, page).isEmpty && !out.out(l, page), s"page $page of layer $l was let go")
      for page <- out.kept until (pool.until + gone - pool.from) / KvPool.Rows do // every page behind the pool
        if pool.slotOf(l, page).isEmpty then
          assert(out.out(l, page), s"page $page of layer $l is neither in the pool nor out")
          val expected = KvOut.fingerprint(asStored(keys(l, pool.from + page * KvPool.Rows, KvPool.Rows), KvPool.Rows), width)
          assert(out.fingerprint(l, page).sameElements(expected), s"page $page of layer $l")
    for (ring, l) <- layout(context).layers.zipWithIndex if ring.width > 0 && ring.capacity < context do
      // A ring that has gone round holds the rows its window sees, each where its new row
      // says; older ones it may have lost to a wind back, after which they are not seen.
      val newest = written - (ring.window - 1)
      for p <- newest until written do rowSays(sc, l, ring.slot(sc.row(p)), p)

  test("a sequence that goes on beyond its cache pages out, and nothing is lost") {
    val sc = session()
    walk(sc, 0, 300)
    assert(turned == 0)
    sc.makePool(pages, 300) // 3 first rows, 4 pages of them, and 38 rows behind
    walk(sc, 300, 1400)
    assert(turned == 0 && sc.pool.isDefined)
    // The cache was full at the least three times over, and every paging took whole pages.
    assert(sc.cutAway >= 3 * KvPool.Rows, s"${sc.cutAway} rows were taken out")
    assert(sc.out.get.hostBytes > 0, "pages are out beyond the cache")
    // Winding back into the newest rows keeps the pool, and the sequence goes on from there.
    assertEquals(sc.windBack(1390).position, 1390)
    assert(sc.pool.isDefined)
    walk(sc, 1390, 1430)
    assert(turned == 0 && sc.pool.isDefined)
  }

  test("winding back before the pool's pages begins anew") {
    val sc = session()
    walk(sc, 0, 300)
    sc.makePool(pages, 300)
    walk(sc, 300, 800)
    val out = sc.out.get
    assert(out.hostBytes > 0, "pages are out beyond the cache")
    assertEquals(sc.windBack(200).position, 0)
    assert(sc.pool.isEmpty && sc.out.isEmpty && sc.cutAway == 0)
    assert(out.hostBytes == 0, "the pages the pool held out are closed")
    assert(turned == 0)
  }

  test("release closes the pages the pool holds out") {
    val sc = session()
    walk(sc, 0, 300)
    sc.makePool(pages, 300)
    walk(sc, 300, 800)
    val out = sc.out.get
    assert(out.hostBytes > 0)
    sc.release()
    assert(out.hostBytes == 0 && sc.pool.isEmpty && sc.out.isEmpty)
  }

  test("queries that look for the oldest keys bring the oldest pages back into the pool") {
    val sc = session()
    walk(sc, 0, 300)
    sc.makePool(pages, 300)
    walk(sc, 300, 700)
    val pool = sc.pool.get
    // Nothing was scored, so the oldest pages left first.
    for l <- Seq(0, 2) do assert(pool.slotOf(l, 0).isEmpty && sc.out.get.out(l, 0), s"page 0 of layer $l left first")
    // Queries against every key, which say their positions: the smallest keys score most.
    val scoring = sc.scoring.getOrElse(fail("pages are out, and the passes score them"))
    for l <- Seq(0, 2) do scoring.score(Array.fill(width)(-0.05f), l, 0, 1, 1, 1, width, 1f)
    walk(sc, 700, 708) // the choice is made before the pass, and every row is where it says
    for l <- Seq(0, 2) do
      assert(pool.slotOf(l, 0).isDefined, s"page 0 of layer $l came back: ${(0 until pool.pages).map(pool.page(l, _))}")
      assertEquals((0 until pool.pages).map(pool.page(l, _)).sorted, (0 until pool.pages).sorted, "the oldest pages, as many as fit")
    // With nothing scored since, nothing moves.
    val before = (0 until pool.pages).map(pool.page(0, _))
    walk(sc, 708, 716)
    assertEquals((0 until pool.pages).map(pool.page(0, _)), before)
  }

  test("the rows of a pass that look for the oldest keys bring the oldest pages back inside it, a layer at a time") {
    val sc = session()
    walk(sc, 0, 300)
    sc.makePool(pages, 300)
    walk(sc, 300, 700)
    val pool = sc.pool.get
    for l <- Seq(0, 2) do assert(pool.slotOf(l, 0).isEmpty, s"page 0 of layer $l left first")
    val inside = sc.choosing.getOrElse(fail("pages are out, and a pass chooses them"))
    // Layer 0 chooses as its attention is about to come: page 0 is back before any room is
    // asked for, and layer 2, not yet come to, keeps its pages.
    val layer2 = (0 until pool.pages).map(pool.page(2, _))
    inside.out.score(Array.fill(3 * width)(-0.05f), 0, 0, 3, 1, 1, width, 1f)
    inside.choose(0)
    assert(pool.slotOf(0, 0).isDefined, s"page 0 of layer 0 came back: ${(0 until pool.pages).map(pool.page(0, _))}")
    assertEquals((0 until pool.pages).map(pool.page(2, _)), layer2)
    // What layer 0 scored was read by its choice: between passes nothing moves again.
    val layer0 = (0 until pool.pages).map(pool.page(0, _))
    inside.choose(2) // nothing scored in layer 2: nothing changes
    assertEquals((0 until pool.pages).map(pool.page(2, _)), layer2)
    walk(sc, 700, 708) // every row where it says
    assertEquals((0 until pool.pages).map(pool.page(0, _)), layer0)
    assertEquals((0 until pool.pages).map(pool.page(2, _)), layer2)
  }

  test("a sequence that would forget makes its pool by itself, and nothing it wrote is lost") {
    val forgets = session()
    assert(forgets.plan(5000).isDefined, "without a pool a long prompt is read at its ends")
    walk(forgets, 0, 700)
    assert(forgets.pool.isEmpty && turned > 0, "without a pool the oldest rows are forgotten")
    val sc = session(pooling = true)
    assert(sc.plan(5000).isEmpty, "a sequence that keeps its pages reads the whole prompt")
    walk(sc, 0, 1400) // every promise of the pool after every pass once it is made
    val pool = sc.pool.getOrElse(fail("the cache was full, and the sequence made a pool"))
    assertEquals(pool.from, head)
    assert(pool.pages >= 4 && sc.cutAway >= 3 * KvPool.Rows && turned == 0, s"${pool.pages} pages, ${sc.cutAway} rows out")
    assert(sc.passRoom(1400, 1) <= context - pool.until, "a pass fits behind the pool")
  }

  test("a pool made by itself is not a page too large when the pass is not a multiple of 64") {
    // A pool a page too large turned the prompt away when needed rows were not a multiple of 64.
    for needed <- 151 to 330 if needed % 64 != 0 do
      val sc = session(pooling = true)
      walk(sc, 0, context)
      assert(sc.room(context + needed, context), s"room for a pass of $needed rows beyond a full cache")
  }

  test("beyond the trained length, pages farther back are let go and the first rows turned to stand before the oldest that can come back") {
    val sc = session(pooling = true, trained = context)
    for at <- 0 until 2400 by 8 do
      walk(sc, at, at + 8) // every promise, and the turn by the pages let go
      for out <- sc.out do
        val end = at + 8
        // The first rows, turned to stand before the oldest page kept, are within `trained` of
        // the pass's last row, and no page that could still be is let go.
        assert(out.kept * KvPool.Rows >= end - context && (out.kept == 0 || (out.kept - 1) * KvPool.Rows < end - context), s"${out.kept} pages let go at $end")
        val pool = sc.pool.get
        for l <- 0 until pool.layers if pool.pooled(l); slot <- 0 until pool.pages do
          assert(pool.page(l, slot) >= out.kept, s"slot $slot of layer $l holds a page let go at $end")
    assert(sc.out.exists(_.kept > 10), s"${sc.out.map(_.kept)} pages let go")
  }

  test("a pass as long as the sequence allows always finds room behind a pool, a ring beside it") {
    // Rings sized for passes of up to 256 rows, as a model's are for its batch.
    val wide = (n: Int) => KvLayout.windowed(n, Vector(width, width, width), Vector(Int.MaxValue, 7, Int.MaxValue))(_ => 256)
    val sc   = new SessionCache[backend.type](backend, wide, context, paged = false, first = context, pooling = true)(Some(turn))
    sc.keep(head)
    // Passes as long as `passRoom` gives, at most 256: the rows behind the pool are paged in
    // whole pages and what the ring sees stays behind them, so each pass of that length fits.
    val end = Iterator.iterate(0) { at =>
      val n = math.min(256, sc.passRoom(at, 5000 - at))
      assert(n > 0 && sc.room(at + n, at), s"room for a pass of $n rows at position $at")
      // The last rows of a prompt are its question. They choose the pages in a pass of their own.
      val left = 5000 - at - n
      assert(sc.cutAway == 0 || n <= SessionCache.PromptTail || left >= SessionCache.PromptTail, s"$n rows at position $at leave $left")
      for l <- wide(context).layers.indices do backend.kvStore(sc.cache, l, Span(0, n, sc.row(at)), keys(l, at, n), values(l, at, n))
      at + n
    }.dropWhile(_ < 5000).next()
    assert(sc.pool.isDefined && sc.cutAway > 0 && end == 5000, s"${sc.cutAway} rows out at $end")
  }

  test("where the pages out would take more host memory than they may, the oldest are let go and the sequence goes on") {
    val budget = 40L * 2 * KvPool.Rows * width * 4 // 40 pages of keys and values of a layer, in floats
    val sc = new SessionCache[backend.type](backend, layout, context, paged = false, first = context, pooling = true, host = budget)(Some(turn))
    turned = 0
    sc.keep(head)
    walk(sc, 0, 4000) // every promise after every pass, the first rows turned by what was let go
    val out = sc.out.getOrElse(fail("the sequence made a pool"))
    assert(out.kept > 0, "pages were let go for host memory")
    // Each layer of two holds out what it may and an eighth more at the most before it lets go.
    assert(out.hostBytes <= budget + budget / 8, s"${out.hostBytes} bytes out of $budget")
  }

class SessionPagingSuite extends SessionPagingTests(KvCacheType.Native):
  test("growth keeps the requested pass and a refused growth cuts only at block boundaries") {
    Using.resource(CpuBackend()) { cpu =>
      val written = 512
      val layout = (n: Int) => KvLayout.windowed(n, Vector(1, 1), Vector(Int.MaxValue, 129))(_ => 256)
      for pooled <- Seq(false, true) do
        val cache = new SessionCache[cpu.type](cpu, layout, context = 2048, paged = false, first = 1,
          mayAllocate = Some(_.positions <= written), blockBoundary = at => at <= 352 || at >= 448)(Some((_, _, _, _, _) => ()))
        try
          val first = 256
          assertEquals(first.min(cache.passRoom(0, first)), first)
          for at <- 0 until written by first do
            assert(cache.room(at + first, at))
            val rows = Array.tabulate(first)(i => (at + i).toFloat)
            for layer <- 0 until 2 do cpu.kvStore(cache.cache, layer, Span(0, first, at), rows, rows)
          cache.keep(128)
          if pooled then cache.makePool(2, written)
          // The ring must keep [384, 512). A plain cut can end at 352, a whole page at 320.
          val take = first.min(cache.passRoom(written, first))
          assertEquals(take, if pooled then 64 else 224)
          assert(cache.room(written + take, written))
          assertEquals(cache.cutAway, take)
        finally cache.release()
    }
  }

  test("a pass admitted after cache growth fits the original pool's slots") {
    Using.resource(CpuBackend(kvCacheType = KvCacheType.Native)) { cpu =>
      val first = 2 * KvPool.Rows
      val context = 4 * first
      val layout = (positions: Int) => KvLayout.dense(positions, Seq(1))
      val cache = new SessionCache[cpu.type](cpu, layout, context, paged = false, first = first)(Some((_, _, _, _, _) => ()))
      try
        def store(at: Int, n: Int): Unit =
          val rows = Array.tabulate(n)(i => (at + i).toFloat)
          cpu.kvStore(cache.cache, 0, Span(0, n, at), rows, rows)
        store(0, first)
        cache.makePool(1, first)
        assert(cache.room(context, first))
        store(first, context - first)
        val take = context.min(cache.passRoom(context, context))
        assert(take > 0 && cache.room(context.toLong + take, context), s"room for $take rows with one pool slot")
      finally cache.release()
    }
  }

  test("a pass admitted without a pool fits when cache growth is refused") {
    Using.resource(CpuBackend(kvCacheType = KvCacheType.Native)) { cpu =>
      val context = 16384
      val written = 4096
      val pending = 4096
      val width = 4
      val layout = (positions: Int) => KvLayout.dense(positions, Seq(width))
      val cache = new SessionCache[cpu.type](cpu, layout, context, paged = false, first = written,
        mayAllocate = Some(l => l.positions <= written))(Some((_, _, _, _, _) => ()))
      try
        cache.keep(written + pending)
        val rows = Array.fill(written * width)(1f)
        cpu.kvStore(cache.cache, 0, Span(0, written, 0), rows, rows)

        val take = pending.min(cache.passRoom(written, pending))
        assert(take > 0 && cache.room(written.toLong + take, written), s"room for an admitted pass of $take rows")
      finally cache.release()
    }
  }

  private def watching(out: KvOut[CpuBackend.Kv, Array[Float]])(
      before: (String, Array[AnyRef]) => Unit): KvOut[CpuBackend.Kv, Array[Float]] =
    val api = classOf[KvOut[?, ?]]
    Proxy.newProxyInstance(api.getClassLoader, Array(api), (_, method, args) =>
      val arguments = Option(args).getOrElse(Array.empty[AnyRef])
      before(method.getName, arguments)
      try method.invoke(out, arguments*)
      catch case error: InvocationTargetException => throw error.getCause
    ).asInstanceOf[KvOut[CpuBackend.Kv, Array[Float]]]

  test("only a clean allocation shortage permits forgetting after pool setup fails") {
    val context = 320
    val layout = (positions: Int) => KvLayout.dense(positions, Seq(4))
    val shortage = CudaError("injected fingerprint allocation", outOfMemory = true)
    val fault = IllegalStateException("injected fingerprint failure")
    val outcomes = Seq((shortage, false), (fault, false), (shortage, true)).map { (markFailure, failDetach) =>
      var closed = false
      val backend = new CpuBackend():
        override def outKv(layout: KvLayout): KvOut[KvCache, Buf] =
          watching(super.outKv(layout)) { (call, _) =>
            if call == "mark" then throw markFailure
            if call == "close" then closed = true
          }

        override def poolKv(cache: KvCache, pool: Option[KvPool]): Unit =
          super.poolKv(cache, pool)
          if failDetach && pool.isEmpty then throw IllegalStateException("injected detach failure")

      Using.resource(backend) { cpu =>
        val cache = new SessionCache[cpu.type](cpu, layout, context, paged = false, first = context,
          pooling = true)(Some((_, _, _, _, _) => ()))
        try
          cpu.kvStore(cache.cache, 0, Span(0, context, 0), Array.fill(context * 4)(1f), Array.fill(context * 4)(2f))
          val room = Try(cache.room(context + 1, context))
          (room.toOption, closed, cache.cutAway > 0)
        finally cache.release()
      }
    }
    assertEquals(outcomes, Seq((Option(true), true, true), (None, true, false), (None, true, false)))
  }

  test("host pressure evicts a stale pool page without allocating a host copy") {
    val context = 320
    val width = 4
    val layout = (positions: Int) => KvLayout.dense(positions, Seq(width))
    var installed = Option.empty[KvPool]
    val backend = new CpuBackend():
      override def outKv(layout: KvLayout): KvOut[KvCache, Buf] =
        val out = super.outKv(layout)
        watching(out) { (call, arguments) =>
          if call == "pageOut" then
            val layer = arguments(1).asInstanceOf[Int]
            val slot = arguments(2).asInstanceOf[Int]
            if installed.get.page(layer, slot) == 0 && !out.out(layer, 0) then
              throw CudaError("injected pinned-memory exhaustion", outOfMemory = true)
        }
    Using.resource(backend) { cpu =>
      val onePage = 2L * KvPool.Rows * width * 4
      val cache = new SessionCache[cpu.type](cpu, layout, context, paged = false, first = context,
        host = onePage - 1)(Some((_, _, _, _, _) => ()))
      try
        val keys = Array.tabulate(context * width)(_.toFloat)
        cpu.kvStore(cache.cache, 0, Span(0, context, 0), keys, keys.map(-_))
        cache.makePool(2, context)
        installed = cache.pool
        // Page 1 leaves for page 2, exceeding the budget while page 0 still has no host copy.
        cache.worth.get.add(0, Array(10f, 0f))
        assert(cache.room(context + 1, context))
        val pool = cache.pool.get
        assert(pool.slotOf(0, 0).isEmpty && pool.slotOf(0, 1).isDefined)
        assert(!cache.out.get.out(0, 0))
      finally cache.release()
    }
  }

/** The same with the 8-bit cache. */
class SessionPagingQ8Suite extends SessionPagingTests(KvCacheType.Q8)
