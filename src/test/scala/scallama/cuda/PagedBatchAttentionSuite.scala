package scallama.cuda

import scallama.Fixtures
import scallama.backend.{Closing, Heads, KvLayout, PagedAttentionUse, RopePairing, Span}
import scala.util.{Try, Using}

/** The kernel for batches reads a paged cache through the table of its pages, and what it
  * computes is, bit for bit, what it computes on the same rows in a cache in one piece: the
  * sums keep their order, whatever page a row lies in. Held for one sequence that decodes,
  * for several at different positions in one launch, and for the rows of a prompt.
  *
  * Equal bits say nothing of a defect the two share: that the kernel is right on a cache in
  * one piece is `BackendSuite`'s to hold, against the processor. (A fetch of the wide kernel
  * that took values for keys passed here and failed there.)
  */
class PagedBatchAttentionSuite extends munit.FunSuite:
  /** Sequences with the same history twice: in pages and in a cache in one piece. */
  private class Twins(b: CudaBackend, heads: Int, kvHeads: Int, dim: Int, capacity: Int, count: Int):
    private val width      = kvHeads * dim
    private val queryWidth = heads * dim
    private val layer      = 2
    // A layer of odd width before it and one behind: the layer begins inside a page and a cache.
    private val layout = KvLayout.dense(capacity, Seq(33, 0, width, 7))
    private val paged  = Vector.fill(count)(b.pagedKvCache(layout))
    private val whole  = Vector.fill(count)(b.kvCache(layout))
    private val freq   = Array.tabulate(dim / 2)(i => math.pow(10000, -2.0 * i / dim))
    private val scale  = (1.0 / math.sqrt(dim)).toFloat

    private def upload(values: Array[Float]): b.Buf =
      val buf = b.alloc(values.length)
      b.write(buf, values, values.length)
      buf

    /** Positions 0 until `end` of sequence `slot`, the same in both caches. */
    def fill(slot: Int, end: Int, seed: Int): Unit =
      if end > 0 then
        val span = Span(1, end, 0)
        val k    = upload(Fixtures.randomVector((end + 2) * width, seed))
        val v    = upload(Fixtures.randomVector((end + 2) * width, seed + 1))
        b.prepareKvAppend(paged(slot), 0, end)
        for cache <- Seq(paged(slot), whole(slot)) do b.kvStore(cache, layer, span, k, v)

    /** One pass of `runs` (a sequence and its rows) on the pages and on the caches in one
      * piece, each as one call of the backend. The results have to be the same bits; rows
      * of no run stay as they were. Returns how the pages were read.
      */
    def same(runs: Seq[(Int, Span)], window: Int = Int.MaxValue): PagedAttentionUse =
      val spans   = runs.map(_(1))
      val rows    = spans.map(s => s.row0 + s.n).max + 2
      val guard   = -1735f
      val queries = Fixtures.randomVector(rows * queryWidth, 89)
      val keys    = Fixtures.randomVector(rows * width, 115)
      val values  = Fixtures.randomVector(rows * width, 149)
      def result(caches: Seq[b.KvCache]): Array[Float] =
        val (q, k, v) = (upload(queries), upload(keys), upload(values))
        val a         = Array.fill(queries.length)(guard)
        val out       = upload(a)
        val together  = runs.map { (slot, span) =>
          b.prepareKvAppend(caches(slot), span.pos0, span.pos0 + span.n)
          b.Sequence(caches(slot), span, None)
        }
        b.attend(q, k, v, out, layer, together, heads, kvHeads, dim, freq, RopePairing.SplitHalf, None, None, None, 1e-6f, scale, window)
        b.read(out, 0, a)
        a
      val expected = result(whole)
      val before   = b.pagedAttentionUsage
      val actual   = result(paged)
      val after    = b.pagedAttentionUsage
      val active   = spans.flatMap(s => s.row0 until s.row0 + s.n).toSet
      for row <- 0 until rows; h <- 0 until heads do
        val at  = row * queryWidth + h * dim
        val got = actual.slice(at, at + dim)
        if active(row) then
          val ref = expected.slice(at, at + dim)
          assert(ref.forall(_.isFinite) && ref.exists(_ != guard), clues(dim, heads, row, h, runs, window))
          assert(java.util.Arrays.equals(got, ref), clues(dim, heads, row, h, runs, window, Fixtures.relativeError(got, ref)))
        else assert(got.forall(_ == guard), clues(row, runs))
      PagedAttentionUse(after.directRows - before.directRows, after.gatheredRows - before.gatheredRows, after.batches - before.batches)

  /** Whether the device has the kernel for batches (`attention.cu`: compute capability 8.0 on). */
  private lazy val hasBatchKernel = Using.resource(new Driver())(_.hasAsyncCopies)

  // Heads of 64, 80, 96 and 128 have the kernel for batches, of 256 and 512 the one for wide heads;
  // one, two, three and five query heads to a key head.
  private val shapes = Seq((4, 2, 64), (4, 2, 72), (4, 2, 80), (4, 4, 96), (6, 2, 128), (10, 2, 128), (4, 2, 256), (2, 1, 512))

  for (heads, kvHeads, dim) <- shapes do
    test(s"$heads heads on $kvHeads of $dim: one sequence and several decode through their pages, bit for bit as in one piece") {
      assume(Fixtures.hasCuda, "needs CUDA")
      assume(hasBatchKernel, "needs the kernel for batches")
      Using.resource(CudaBackend(attentionBy = Some("kernel"))) { b =>
        // Before, on and behind the borders of pages, a few pages and many (slices).
        val ends  = Vector(0, 62, 63, 64, 65, 700, 4095)
        val twins = new Twins(b, heads, kvHeads, dim, capacity = 4100, count = ends.size)
        for (end, slot) <- ends.zipWithIndex do twins.fill(slot, end, 11 * slot)
        // One sequence: through its table once its rows lie in more than one page.
        for (end, slot) <- ends.zipWithIndex do
          val crosses = end >= 64
          assertEquals(twins.same(Seq(slot -> Span(1, 1, end))), PagedAttentionUse(if crosses then 1L else 0L, 0L, 0L), clues(end))
        // All of them in one launch, one row each, in both orders, a token further each time.
        for step <- 1 to 2 do
          val order = if step == 1 then ends.indices else ends.indices.reverse
          val runs  = order.zipWithIndex.map((slot, i) => slot -> Span(i + 2, 1, ends(slot) + step))
          assertEquals(twins.same(runs), PagedAttentionUse(ends.size.toLong, 0L, 1L))
        // A window that begins inside a page, for one and for two.
        assertEquals(twins.same(Seq(5 -> Span(1, 1, 703)), window = 100), PagedAttentionUse(1L, 0L, 0L))
        assertEquals(twins.same(Seq(5 -> Span(1, 1, 704), 6 -> Span(2, 1, 4098)), window = 300), PagedAttentionUse(2L, 0L, 1L))
      }
    }

    test(s"$heads heads on $kvHeads of $dim: the rows of a prompt are read through its pages, bit for bit as in one piece") {
      assume(Fixtures.hasCuda, "needs CUDA")
      assume(hasBatchKernel, "needs the kernel for batches")
      Using.resource(CudaBackend(attentionBy = Some("kernel"))) { b =>
        val twins = new Twins(b, heads, kvHeads, dim, capacity = 1200, count = 2)
        twins.fill(0, 50, 31)
        twins.fill(1, 600, 71)
        // Rows that end in the first page are read where they lie; the others through the table.
        assertEquals(twins.same(Seq(0 -> Span(1, 10, 50))), PagedAttentionUse(0L, 0L, 0L))
        assertEquals(twins.same(Seq(0 -> Span(1, 40, 60))), PagedAttentionUse(40L, 0L, 0L))
        assertEquals(twins.same(Seq(1 -> Span(3, 200, 600))), PagedAttentionUse(200L, 0L, 0L))
        assertEquals(twins.same(Seq(1 -> Span(1, 70, 800)), window = 90), PagedAttentionUse(70L, 0L, 0L))
        // Rows that see each other (an image), and a prompt beside a row of another sequence.
        assertEquals(twins.same(Seq(1 -> Span(1, 33, 870, causal = false))), PagedAttentionUse(33L, 0L, 0L))
        assertEquals(twins.same(Seq(0 -> Span(1, 17, 100), 1 -> Span(18, 1, 903))), PagedAttentionUse(18L, 0L, 0L))
      }
    }

  test("one paged decode row reads directly for every plan cell unless products are forced") {
    import AttentionPlan.Way
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val blas = Try(Cublas(driver)).toOption
      assume(blas.isDefined, "needs cuBLAS")
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, Kept.byDefault, memory)
      try
        val shape = Heads(4, 2, 64, 256)
        val positions = 193
        val width = shape.kvHeads * shape.headDim
        val caches = CacheStorage(driver, memory, kernels, exact = false, q8 = false, direct = true)
        val paged = caches.paged(KvLayout.dense(positions, Seq(width)))
        def zeros(size: Int) =
          val ptr = memory.alloc(size * 4L)
          driver.zero(ptr, size * 4L)
          CudaBackend.DevBuf(ptr)
        val history = zeros(positions * width)
        paged.paging.get.table.prepare(0, positions)
        caches.store(paged, 0, Span(0, positions, 0), history, history)
        val query = zeros(shape.heads * shape.headDim)
        val out = zeros(shape.heads * shape.headDim)
        val store = Remembered(Kept(None), "test device")
        def check(cell: Way, forced: Option[Way], direct: Boolean): Unit =
          store(AttentionPlan.key(shape, positions, 1)) = s"1:$positions:${cell.name}"
          val by = Attention(driver, memory, kernels, false, blas, 9, only = forced, remembered = Some(store))
          by.calibrate(Seq(shape), positions, 1)
          assertEquals(by.plan(shape).flatMap(_.way(1, positions)), Some(cell))
          val route = forced.fold(cell.described)(way => s"${way.described} (forced)")
          assertEquals(by.describe, Seq(s"attention, 4 heads on 2 of 64, window of 256: $route"))
          val pages = PagedAttention(driver, memory, kernels, by, caches, mode = None, rowAttention = true,
            q8 = false, kept = None, device = "test device", preparation = None)
          val before = pages.usage
          caches.attendSingle(query, out, paged, 0, Span(0, 1, positions - 1), shape, 0.125f, by, pages)
          driver.synchronize()
          val after = pages.usage
          assertEquals(after.directRows - before.directRows, if direct then 1L else 0L, clues(cell, forced))
          assertEquals(after.gatheredRows - before.gatheredRows, if direct then 0L else 1L, clues(cell, forced))
        for cell <- Way.values do check(cell, None, direct = true)
        check(Way.Rows, Some(Way.Products), direct = false)
        // A forced way applies only where it exists: cards before 8.0 lack the kernel for batches.
        if hasBatchKernel then check(Way.Products, Some(Way.Kernel), direct = true)
      finally Closing.inOrder(() => blas.foreach(_.close()), () => kernels.unload(), () => memory.release())
    }
  }

  test("as the engine chooses, a sequence decodes with pages by the kernel it decodes by without") {
    assume(Fixtures.hasCuda, "needs CUDA")
    // Nothing measured: one row goes row by row with and without pages; several take the
    // kernel for batches where the device has it.
    Using.resource(CudaBackend()) { b =>
      val twins = new Twins(b, heads = 6, kvHeads = 2, dim = 128, capacity = 1200, count = 3)
      for slot <- 0 until 3 do twins.fill(slot, 300 + 200 * slot, 7 + slot)
      assertEquals(twins.same(Seq(1 -> Span(1, 1, 500))), PagedAttentionUse(1L, 0L, 0L))
      if hasBatchKernel then
        assertEquals(twins.same(Seq(0 -> Span(1, 1, 300), 1 -> Span(2, 1, 501), 2 -> Span(3, 1, 700))), PagedAttentionUse(3L, 0L, 1L))
        assertEquals(twins.same(Seq(2 -> Span(1, 64, 701))), PagedAttentionUse(64L, 0L, 0L))
    }
  }
