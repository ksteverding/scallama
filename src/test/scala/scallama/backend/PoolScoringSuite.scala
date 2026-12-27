package scallama.backend

import scallama.Fixtures
import scallama.cuda.CudaBackend
import scallama.model.{Input, SlidingWindowFixture, Transformer}
import scala.util.{Try, Using}

/** The pages of a pool scored against the queries of a pass, on the processor and, where there
  * is a card, on the device: every page of the pool has a fingerprint, the scores are the
  * rule of `KvOut.shares` for those fingerprints, they add up until they are read and begin
  * anew when they are, and a page whose keys match the queries best scores most.
  */
abstract class PoolScoringTests(format: KvCacheType) extends munit.FunSuite:
  // The default 30 s are too short on slow cards: 34 to 48 s on a GTX 1650 and a Tesla P100 (11 Dec).
  override val munitTimeout = scala.concurrent.duration.Duration(5, "min")
  private val (heads, kvHeads, headDim) = (4, 2, 8)
  private val width                     = kvHeads * headDim
  private val positions                 = 400
  private val (first, pages)            = (3, 4)
  private val scale                     = 0.35f
  private val layout = KvLayout.windowed(positions, Vector(width, width, width),
    Vector(Int.MaxValue, 7, Int.MaxValue))(_ => 8)
  private val until  = KvPool.inPlace(layout, first, pages).until // 259: 3 first rows and 4 pages
  private val (keys, values) = (Fixtures.randomVector(positions * width, 21),
    Fixtures.randomVector(positions * width, 22))
  private val rows    = 5
  private val queries = Fixtures.randomVector(rows * heads * headDim, 23, 3f)

  /** Runs `test` on the processor and, where there is a card, on the device, with how far the
    * device's sums in floats may be from the rule's in double precision.
    */
  private def onBoth(test: (Backend, Double) => Unit): Unit =
    test(CpuBackend(kvCacheType = format), 1e-6)
    if Fixtures.hasCuda then Using.resource(CudaBackend(kvCacheType = format))(test(_, 1e-4))

  /** A cache with every position stored and a pool in place, each of its pages marked, and in
    * the layers it pools pages 0 and 1 out and the two oldest pages of the newest rows down
    * in their slots as pages 4 and 5: six pages marked, 0 to 5.
    */
  private def pooled(backend: Backend): (backend.KvCache, KvOut[backend.KvCache, backend.Buf]) =
    val cache = backend.kvCache(layout)
    for piece <- 0 until positions by 8 do
      val n = Math.min(8, positions - piece)
      val (k, v) = (backend.alloc(n * width), backend.alloc(n * width))
      backend.write(k, keys.slice(piece * width, (piece + n) * width), n * width)
      backend.write(v, values.slice(piece * width, (piece + n) * width), n * width)
      for l <- layout.layers.indices do backend.kvStore(cache, l, Span(0, n, piece), k, v)
    val pool = KvPool.inPlace(layout, first, pages)
    backend.poolKv(cache, Some(pool))
    val out = backend.outKv(layout)
    for l <- Seq(0, 2) do
      for slot <- 0 until pages do out.mark(cache, l, slot)
      out.pageOut(cache, l, 0)
      out.pageOut(cache, l, 1)
      out.pageDown(cache, l, until, 0, 4)
      out.pageDown(cache, l, until + KvPool.Rows, 1, 5)
    (cache, out)

  /** Places row data on the backend. */
  protected def placed(backend: Backend, q: Array[Float]): backend.Buf =
    val buf = backend.alloc(q.length)
    backend.write(buf, q, q.length)
    buf

  protected def withMarkedCardPages(pages: Int, key: Array[Float])
      (check: (CudaBackend, KvOut[CudaBackend.DevKv, CudaBackend.DevBuf]) => Unit): Unit =
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(kvCacheType = format)) { backend =>
      val positions = pages * KvPool.Rows
      val layout = KvLayout.dense(positions, Seq(key.length))
      val cache = backend.kvCache(layout)
      val stored = placed(backend, Array.tabulate(positions * key.length)(i => key(i % key.length)))
      backend.kvStore(cache, 0, Span(0, positions, 0), stored, stored)
      backend.poolKv(cache, Some(KvPool.inPlace(layout, 0, pages)))
      Using.resource(backend.outKv(layout)) { out =>
        for slot <- 0 until pages do out.mark(cache, 0, slot)
        check(backend, out)
      }
    }

  private def near(got: Array[Float], want: Array[Float], within: Double): Unit =
    assertEquals(got.length, want.length)
    for i <- got.indices do
      assert(Math.abs(got(i) - want(i)) <= within * Math.max(1.0, Math.abs(want(i))), s"page $i: ${got.toList} against ${want.toList}")

  test("every page of the pool has a fingerprint, and pages are marked in order") {
    onBoth { (backend, _) =>
      val (_, out) = pooled(backend)
      for l <- Seq(0, 2) do
        assertEquals(out.marked(l), 6)
        for page <- 0 until 6 do assertEquals(out.fingerprint(l, page).length, KvOut.Eighths * width)
      assertEquals(out.marked(1), 0) // the windowed layer is not pooled
      out.close()
    }
  }

  test("the same query favours different pages in layers zero and two") {
    onBoth { (backend, within) =>
      val cache = backend.kvCache(layout)
      val count = pages * KvPool.Rows
      val v = placed(backend, new Array[Float](count * width))
      for l <- Seq(0, 2) do
        // Page l has keys of 127 (unit Q8 scale), every other page has zeros.
        val k = Array.tabulate(count * width)(i => if i / width / KvPool.Rows == l then 127f else 0f)
        backend.kvStore(cache, l, Span(0, count, first), placed(backend, k), v)
      backend.poolKv(cache, Some(KvPool.inPlace(layout, first, pages)))
      Using.resource(backend.outKv(layout)) { out =>
        val q = placed(backend, Array.fill(heads * headDim)(1f / headDim))
        for l <- Seq(0, 2) do
          for slot <- 0 until pages do out.mark(cache, l, slot)
          out.score(q, l, 0, 1, heads, kvHeads, headDim, 1f / 127f)
        val scored = out.scored().getOrElse(fail("nothing scored"))
        for l <- Seq(0, 2) do
          val share = heads / (Math.E + pages - 1)
          near(scored(l), Array.tabulate(pages)(p => (if p == l then share * Math.E else share).toFloat), within)
          assertEquals(scored(l).indices.maxBy(scored(l)(_)), l)
      }
    }
  }

  test("the scores are the rule's for the fingerprints, add up until read, and begin anew") {
    onBoth { (backend, within) =>
      val (_, out) = pooled(backend)
      assertEquals(out.scored(), None)
      val q = placed(backend, queries)
      for l <- 0 until 3 do out.score(q, l, 1, 3, heads, kvHeads, headDim, scale) // rows 1 to 3
      out.score(q, 0, 4, 1, heads, kvHeads, headDim, scale) // and row 4 at layer 0
      val scored = out.scored().getOrElse(fail("nothing scored"))
      assertEquals(scored(1).length, 0) // the windowed layer is not scored
      for l <- Seq(0, 2) do
        val marks = (0 until 6).map(out.fingerprint(l, _))
        val rule  = KvOut.shares(queries.slice(heads * headDim, 4 * heads * headDim), 3, heads, kvHeads, headDim, scale, marks)
        val more  = KvOut.shares(queries.slice(4 * heads * headDim, 5 * heads * headDim), 1, heads, kvHeads, headDim, scale, marks)
        near(scored(l), if l == 0 then rule.lazyZip(more).map(_ + _) else rule, within)
        // Every query gives its whole share to the pages: one for each row and head.
        assertEqualsDouble(scored(l).map(_.toDouble).sum, (if l == 0 then 4 else 3) * heads, 1e-4)
      assertEquals(out.scored(), None)
      out.score(q, 2, 0, 1, heads, kvHeads, headDim, scale)
      val again = out.scored().getOrElse(fail("nothing scored"))
      near(again(2), KvOut.shares(queries.take(heads * headDim), 1, heads, kvHeads, headDim, scale, (0 until 6).map(out.fingerprint(2, _))), within)
      assertEquals(again(0).length, 0)
      out.close()
    }
  }

  test("a layer's sums are read alone, as a pass chooses inside it, and the others are kept") {
    onBoth { (backend, within) =>
      val (_, out) = pooled(backend)
      assertEquals(out.scored(0), None)
      val q = placed(backend, queries)
      for l <- 0 until 3 do out.score(q, l, 0, 2, heads, kvHeads, headDim, scale)
      val marks = (l: Int) => (0 until 6).map(out.fingerprint(l, _))
      val rule  = (l: Int) => KvOut.shares(queries.take(2 * heads * headDim), 2, heads, kvHeads, headDim, scale, marks(l))
      near(out.scored(2).getOrElse(fail("layer 2 was scored")), rule(2), within)
      assertEquals(out.scored(2), None) // read: begun anew
      assertEquals(out.scored(1), None) // the windowed layer is not scored
      out.score(q, 2, 4, 1, heads, kvHeads, headDim, scale)
      val rest = out.scored().getOrElse(fail("layers 0 and 2 were scored"))
      near(rest(0), rule(0), within) // layer 0's sums were kept
      near(rest(2), KvOut.shares(queries.slice(4 * heads * headDim, 5 * heads * headDim), 1, heads, kvHeads, headDim, scale, marks(2)), within)
      assertEquals(out.scored(0), None)
      out.close()
    }
  }

  test("the rows that score inside a pass: all of a short stretch, pieces spread over a long one") {
    assertEquals(KvOut.choosing(1), Seq(KvOut.ChosenRows(0, 1)))
    assertEquals(KvOut.choosing(KvOut.Choosing), Seq(KvOut.ChosenRows(0, KvOut.Choosing)))
    for n <- Seq(KvOut.Choosing + 1, 100, 1024) do
      val pieces = KvOut.choosing(n)
      assertEquals(pieces.map(_.count).sum, KvOut.Choosing)
      assertEquals(pieces.head.first, 0)
      assertEquals(pieces.last.first + pieces.last.count, n) // the last rows of the stretch
      for (a, b) <- pieces.zip(pieces.tail) do assert(a.first + a.count <= b.first, s"$pieces overlap for $n rows")
  }

  test("the page whose keys the queries match best scores most") {
    onBoth { (backend, _) =>
      val (_, out) = pooled(backend)
      // Queries along the mean key of page 3's second eighth, in every head of a key head.
      for l <- Seq(0, 2) do
        val target = out.fingerprint(l, 3).slice(width, 2 * width)
        val q = Array.tabulate(heads * headDim)(i => 40f * target((i / headDim) / (heads / kvHeads) * headDim + i % headDim))
        out.score(placed(backend, q), l, 0, 1, heads, kvHeads, headDim, scale)
        val scored = out.scored().getOrElse(fail("nothing scored"))(l)
        assertEquals(scored.indices.maxBy(scored(_)), 3, scored.toList)
      out.close()
    }
  }

  test("a model's soft cap bends the estimate's scores as it bends attention's, alike on the processor and the card") {
    val cap = 2f // of the size of these scores: three times a standard normal by eight components, scaled by 0.35
    def both(test: (Backend, Double) => Unit): Unit =
      test(CpuBackend(kvCacheType = format), 1e-6)
      if Fixtures.hasCuda then Using.resource(CudaBackend(kvCacheType = format, scoreCap = Some(cap)))(test(_, 1e-4))
    both { (backend, within) =>
      val (_, out) = pooled(backend)
      val q = placed(backend, queries)
      for l <- Seq(0, 2) do out.score(q, l, 0, rows, heads, kvHeads, headDim, scale, Some(cap))
      val scored = out.scored().getOrElse(fail("nothing scored"))
      for l <- Seq(0, 2) do
        val marks  = (0 until 6).map(out.fingerprint(l, _))
        val capped = KvOut.shares(queries, rows, heads, kvHeads, headDim, scale, marks, Some(cap))
        val plain  = KvOut.shares(queries, rows, heads, kvHeads, headDim, scale, marks)
        near(scored(l), capped, within)
        assert(capped.lazyZip(plain).map((a, b) => Math.abs(a - b)).max > 0.01, "the scores of this fixture are too small to show a cap")
      out.close()
    }
  }

  test("the rule with a cap: every scaled product is bent before the softmax") {
    val marks = IndexedSeq(Array.fill(KvOut.Eighths * 2)(0f), Array.tabulate(KvOut.Eighths * 2)(i => if i == 0 then 1f else 0f))
    val shares = KvOut.shares(Array(40f, 0f), 1, 1, 1, 2, 1f, marks, Some(3f))
    // Fifteen eighths at exp(0) and one at exp(3 tanh(40 / 3)), which is exp(3) to six places.
    val top = Math.exp(3 * Math.tanh(40.0 / 3))
    assertEqualsDouble(shares(1).toDouble, (7 + top) / (15 + top), 1e-6)
  }

  test("the rule: a query's share is a softmax over every eighth of every page") {
    val (h, kv, d) = (2, 1, 2)
    val marks = IndexedSeq(Array.fill(KvOut.Eighths * d)(0f), Array.tabulate(KvOut.Eighths * d)(i => if i == 0 then 1f else 0f))
    val shares = KvOut.shares(Array(2f, 0f, 0f, 0f), 1, h, kv, d, 1f, marks)
    // Head 0: fifteen eighths at exp(0) and one at exp(2); head 1: all sixteen alike.
    val e2 = Math.exp(2.0)
    assertEqualsDouble(shares(0).toDouble, 8 / (15 + e2) + 0.5, 1e-6)
    assertEqualsDouble(shares(1).toDouble, (7 + e2) / (15 + e2) + 0.5, 1e-6)
    assertEquals(KvOut.shares(Array(1f, 1f), 1, 1, 1, 2, 1f, IndexedSeq.empty).length, 0)
  }

class PoolScoringSuite extends PoolScoringTests(KvCacheType.Native):
  test("a CUDA session continues past its cache with either pool scoring shape limit exceeded") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val context = 4 * KvPool.Rows
    val failures = Seq(2 -> 36, 65 -> 128).flatMap { (heads, width) =>
      SlidingWindowFixture.modelFile(61, everywhere = true, trained = 2 * context, family = "llama",
        attentionShape = Some(heads -> width)) { file =>
        Using.resource(CudaBackend(kvCacheType = KvCacheType.Native, attentionBy = Some("rows"))) { backend =>
          val model = Transformer(backend, file, maxBatch = 16)
          val session = model.newSession(context, paged = false, first = context, cuts = true, pages = true)
          try
            val prompt = Input.tokens(SlidingWindowFixture.tokens(context, 0))
            assert(session.eval(prompt).forall(_.isFinite), s"prefill for $heads heads of width $width")
            assert(session.room(1) && session.cutAway > 0, s"room for $heads heads of width $width")
            Try(session.eval(Input.tokens(Array(1)))).fold(
              error => Some(s"$heads heads of width $width: $error"),
              logits => Option.when(session.position != context + 1 || !logits.forall(_.isFinite))(
                s"$heads heads of width $width: expected a finite next pass at position ${context + 1}"),
            )
          finally session.release()
        }
      }
    }
    assert(failures.isEmpty, failures.mkString("\n"))
  }

  test("equal large finite page scores share one query equally") {
    val key = Array(4096f, 0f, 0f, 0f, 0f, 0f, 0f, 0f)
    withMarkedCardPages(2, key) { (backend, out) =>
      out.score(placed(backend, key), 0, 0, 1, 1, 1, key.length, 1f)
      val shares = out.scored(0).getOrElse(fail("nothing scored"))
      assertEquals(shares.length, 2)
      shares.foreach(share => assertEqualsDouble(share.toDouble, 0.5, 1e-6))
      assertEqualsDouble(shares.map(_.toDouble).sum, 1.0, 1e-6)
    }
  }

/** The same with the 8-bit cache. */
class PoolScoringQ8Suite extends PoolScoringTests(KvCacheType.Q8):
  test("a finite decoded Q8 page mean gives a finite fingerprint and share") {
    val key = Array.tabulate(32)(i => if i == 0 then 65504f else 0f)
    val query = Array.tabulate(key.length)(i => if i == 0 then 1f else 0f)
    withMarkedCardPages(1, key) { (backend, out) =>
      val means = out.fingerprint(0, 0).grouped(key.length).map(_(0)).toList
      out.score(placed(backend, query), 0, 0, 1, 1, 1, key.length, 1f)
      val shares = out.scored(0).getOrElse(fail("nothing scored")).toList
      val mean = 516f * 127f // The rounded Q8 scale times the stored code in every row.
      // Allow one FP16 spacing at this magnitude for the stored mean.
      assert(means.length == KvOut.Eighths && means.forall(m => math.abs(m - mean) <= 32f) &&
        shares.length == 1 && math.abs(shares.head - 1f) <= 1e-6f, s"means $means, shares $shares")
    }
  }

  test("infinite positive or negative page scores stay finite and share equally") {
    val key = Array.tabulate(32)(i => if i == 0 then 4096f else 0f)
    withMarkedCardPages(2, key) { (backend, out) =>
      for qVal <- Seq(1e36f, -1e36f) do
        val query = Array.tabulate(key.length)(i => if i == 0 then qVal else 0f)
        out.score(placed(backend, query), 0, 0, 1, 1, 1, key.length, 1f)
        val shares = out.scored(0).getOrElse(fail("nothing scored"))
        assertEquals(shares.length, 2)
        shares.foreach(share => assert(share.isFinite && math.abs(share - 0.5f) < 1e-5f, clues(qVal, shares.toSeq)))
    }
  }
