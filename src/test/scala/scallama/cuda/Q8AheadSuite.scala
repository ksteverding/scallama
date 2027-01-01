package scallama.cuda

import scallama.{CardSuite, Fixtures}
import scallama.backend.{EarlyLaunches, KvCacheType, KvLayout, KvPages, RopePairing, Span}

/** Steps of sequences whose caches are 8 bits, given to the device ahead of the host's walk
  * (`CudaBackend.launchEarly`): what comes out is what comes out walked launch by launch, bit for
  * bit, across the steps at which attention takes more slices; and a pass that gathers the rows
  * into scratch, which grows with them, is never given ahead. The same for 8-bit caches in
  * shared pages, including page changes with and without physical page addresses.
  */
class Q8AheadSuite extends CardSuite:
  private val positions = 512

  /** What attention returns at each of `steps` steps of sequences that begin with `lengths`
    * rows, a row stored at every step, and at one more read of each after them; with it how
    * many passes were given ahead and how many of those were walked again.
    */
  private def stepped(b: CudaBackend, d: Int, heads: Int, kvHeads: Int, lengths: Seq[Int], steps: Int, paged: Boolean = false, rewind: Boolean = false): (Seq[Seq[Float]], (Long, Long)) =
    val (width, n)  = (kvHeads * d, lengths.length)
    val frequencies = Array.tabulate(d / 2)(i => Math.pow(10000.0, -2.0 * i / d))
    def attended(at: Seq[Int], seed: Int, caches: Seq[b.KvCache], q: b.Buf, k: b.Buf, v: b.Buf, out: b.Buf): Seq[Float] =
      b.write(q, Fixtures.randomVector(n * heads * d, seed, 3f), n * heads * d)
      b.write(k, Fixtures.randomVector(n * width, seed + 1000), n * width)
      b.write(v, Fixtures.randomVector(n * width, seed + 2000), n * width)
      val sequences = caches.indices.map(i => b.Sequence(caches(i), Span(i, 1, at(i)), None))
      b.attend(q, k, v, out, 0, sequences, heads, kvHeads, d, frequencies, RopePairing.SplitHalf, None, None, None, 1e-6f, (1 / math.sqrt(d)).toFloat, Int.MaxValue)
      val result = new Array[Float](n * heads * d)
      b.read(out, 0, result)
      result.toSeq
    val caches = lengths.zipWithIndex.map { (length, i) =>
      val cache  = if paged then b.pagedKvCache(KvLayout.dense(positions, Seq(width))) else b.kvCache(positions, Seq(width))
      b.prepareKvAppend(cache, 0, length)
      val (k, v) = (b.alloc(length * width), b.alloc(length * width))
      b.write(k, Fixtures.randomVector(length * width, 300 + 2 * i), length * width)
      b.write(v, Fixtures.randomVector(length * width, 301 + 2 * i), length * width)
      b.kvStore(cache, 0, Span(0, length, 0), k, v)
      cache
    }
    val (q, k, v, out) = (b.alloc(n * heads * d), b.alloc(n * width), b.alloc(n * width), b.alloc(n * heads * d))
    def walk(from: Int, seed: Int) = (from until steps).map { step =>
      val at = lengths.map(_ + step)
      // A page is made before the pass that writes its first row, as a session does.
      for (cache, row) <- caches.zip(at) do b.prepareKvAppend(cache, row, row + 1)
      b.launchEarly("steps over 8 bits", caches.zip(at), () => ())(attended(at, seed + step, caches, q, k, v, out))
    }
    // Allocate multi-slot scratch outside the first counted pass. The
    // first step will write these same keys and values again.
    if paged && n > 1 then
      for (cache, row) <- caches.zip(lengths) do b.prepareKvAppend(cache, row, row + 1)
      val _ = attended(lengths, 400, caches, q, k, v, out)
    val during = walk(0, 400)
    // Hold the first complete page while the first slot takes a different
    // branch from inside it. The first new write must take a private copy.
    val branch = if !rewind then Nil else
      val held = b.pagedKvCache(KvLayout.dense(positions, Seq(width)))
      b.shareKvPrefix(caches.head, held, KvPages.BlockSize)
      for (cache, length) <- caches.zip(lengths) do b.truncateKv(cache, length + 2)
      walk(2, 800)
    // Every row the steps stored is read once more, by a pass of its own.
    for (cache, length) <- caches.zip(lengths) do b.prepareKvAppend(cache, length + steps, length + steps + 1)
    val after = attended(lengths.map(_ + steps), 399, caches, q, k, v, out)
    val seen = b.foreseenPasses.getOrElse(EarlyLaunches(0L, 0L))
    (during ++ branch :+ after, (seen.launched, seen.repeated))

  private def both(way: Option[String])(run: CudaBackend => (Seq[Seq[Float]], (Long, Long))): ((Seq[Seq[Float]], (Long, Long)), (Seq[Seq[Float]], (Long, Long))) =
    val ahead  = CudaBackend(kvCacheType = KvCacheType.Q8, attentionBy = way)
    val walked = CudaBackend(kvCacheType = KvCacheType.Q8, attentionBy = way, foresight = false)
    try (run(ahead), run(walked))
    finally
      ahead.close()
      walked.close()

  // 41 to 240 positions are read: 2 slices from the 65th of a head of 128 (the 129th of 64, the
  // 33rd of 256), 4 from the 193rd (the 97th of 256), 8 where a device takes so many.
  for (d, heads, kvHeads) <- Seq((128, 8, 2), (96, 8, 2), (80, 8, 2), (64, 8, 2), (256, 4, 2)) do
    test(s"steps over an 8-bit cache of heads of $d are given ahead, with the walked result bit for bit, across the steps that take more slices") {
      assume(Fixtures.hasCuda, "needs CUDA")
      val steps                                     = 200
      val ((early, (ahead, missed)), (plain, none)) = both(None)(stepped(_, d, heads, kvHeads, Seq(40), steps))
      assertEquals(none, (0L, 0L))
      for ((a, w), step) <- early.zip(plain).zipWithIndex do assertEquals(a, w, clues(d, step))
      // A change of the slices has one pass walked again and three more walked before the
      // next is ahead: at most three changes on the way, so most of the passes are ahead.
      assert(missed >= 1 && missed <= 3, clues(d, ahead, missed))
      assert(ahead >= steps - 3 - 4 * (missed + 1), clues(d, ahead, missed))
    }

  test("steps of three sequences over 8-bit caches are given ahead, with the walked result bit for bit") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val ((early, (ahead, _)), (plain, _)) = both(None)(stepped(_, 128, 8, 2, Seq(3, 50, 120), 90))
    for ((a, w), step) <- early.zip(plain).zipWithIndex do assertEquals(a, w, clues(step))
    assert(ahead >= 45, clues(ahead))
  }

  // 41 to 240 positions in pages of 64: a page begins at the 65th, 129th and 193rd row, and
  // each has three passes walked; the slices change as they do in one piece.
  for (d, heads, kvHeads) <- Seq((128, 8, 2), (96, 8, 2), (80, 8, 2), (64, 8, 2), (256, 4, 2)) do
    test(s"steps over 8-bit pages of heads of $d are given ahead, with the bits of walked steps and of the cache in one piece") {
      assume(Fixtures.hasCuda, "needs CUDA")
      assume(sys.env.get("SCALLAMA_PAGED_ATTENTION").forall(_.isEmpty) && sys.env.get("SCALLAMA_Q8_ATTENTION").forall(_.isEmpty), "the engine's own route")
      val steps                                     = 200
      val ((early, (ahead, missed)), (plain, none)) = both(None)(stepped(_, d, heads, kvHeads, Seq(40), steps, paged = true))
      val ((whole, (inOnePiece, _)), _)             = both(None)(stepped(_, d, heads, kvHeads, Seq(40), steps))
      assertEquals(none, (0L, 0L))
      for (((a, w), o), step) <- early.zip(plain).zip(whole).zipWithIndex do
        assertEquals(a, w, clues(d, step, "ahead against walked"))
        assertEquals(a, o, clues(d, step, "pages against one piece"))
      assert(missed <= 3, clues(d, ahead, missed))
      assert(ahead >= inOnePiece - 3 * 4, clues(d, ahead, missed, inOnePiece))
    }

  test("steps of three sequences over 8-bit pages are given ahead in one launch a layer, with the bits of walked steps and of caches in one piece") {
    assume(Fixtures.hasCuda, "needs CUDA")
    assume(sys.env.get("SCALLAMA_PAGED_ATTENTION").forall(_.isEmpty) && sys.env.get("SCALLAMA_Q8_ATTENTION").forall(_.isEmpty), "the engine's own route")
    val ((early, (ahead, _)), (plain, _)) = both(None)(stepped(_, 128, 8, 2, Seq(3, 50, 120), 90, paged = true))
    val ((whole, _), _)                   = both(None)(stepped(_, 128, 8, 2, Seq(3, 50, 120), 90))
    for (((a, w), o), step) <- early.zip(plain).zip(whole).zipWithIndex do
      assertEquals(a, w, clues(step, "ahead against walked"))
      assertEquals(a, o, clues(step, "pages against one piece"))
    // Pages begin at 64 (twice), 128 and 192. An allocation can still interrupt replay.
    assert(ahead >= 45, clues(ahead))
  }

  test("the device cannot run ahead of preparing a writable row") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val b = CudaBackend(kvCacheType = KvCacheType.Q8, pagedAttentionBy = Some("direct"))
    try
      val x = b.alloc(1)
      b.write(x, Array(2f), 1)
      val layout = KvLayout.dense(positions, Seq(128))
      val page = KvPages.BlockSize
      for shared <- Seq(false, true) do
        val cache = b.pagedKvCache(layout)
        val other = b.pagedKvCache(layout)
        val first = if shared then page - 5 else page - 4
        b.prepareKvAppend(cache, 0, page)
        // Exercise the graph guard with a harmless launch. A real batched
        // store here would dereference a missing page or overwrite a shared one.
        def step(pos: Int) =
          b.launchEarly("guard", Seq(cache -> pos), () => ())(b.scale(x, 1f, 1))
        val before = b.foreseenPasses.get.launched
        (first until first + 4).foreach(step)
        assertEquals(b.foreseenPasses.get, EarlyLaunches(before + 1L, 0L))
        if shared then b.shareKvPrefix(cache, other, page)
        step(first + 4)
        assertEquals(b.foreseenPasses.get, EarlyLaunches(before + 1L, 0L), clues(shared))
    finally b.close()
  }

  test("only table-based page writes can replay across staggered page changes") {
    assume(Fixtures.hasCuda, "needs CUDA")
    // The longest slot stays on the same slice count. The others change pages at steps 5 and 8.
    val lengths = Seq(59, 120, 170)
    def run(way: String, ahead: Boolean, rewind: Boolean = false) =
      val backend = CudaBackend(kvCacheType = KvCacheType.Q8, attentionBy = Some("rows"), pagedAttentionBy = Some("direct"),
        pagedPrepareBy = Some(way), foresight = ahead)
      try
        backend.arena.pagePool.reserve(2L * KvPages.BlockSize * KvCacheType.q8RowBytes(2 * 128), positions, lengths.size)
        stepped(backend, 128, 8, 2, lengths, 16, paged = true, rewind = rewind)
      finally backend.close()
    val (reference, _) = run("batched", false)
    for (way, replayed) <- Seq("per-slot" -> 7L, "batched" -> 13L) do
      val (actual, counts) = run(way, true)
      assertEquals(counts, (replayed, 0L), clues(way))
      actual.lazyZip(reference).foreach((a, b) => assertEquals(a, b, clues(way)))
    val (rewound, replay) = run("batched", true, rewind = true)
    assertEquals(replay, (24L, 0L))
    val (walked, _) = run("batched", false, rewind = true)
    assertEquals(rewound, walked)
  }

  test("a pass that gathers 8-bit pages (the kernel of a block a query head, with nothing measured) is never given ahead") {
    assume(Fixtures.hasCuda, "needs CUDA")
    assume(sys.env.get("SCALLAMA_PAGED_ATTENTION").forall(_.isEmpty), "the engine's own route")
    // Heads of 32, 60 to 99 rows: the slot gathers from the 65th row on, and is ahead before it.
    val ((early, (ahead, missed)), (plain, _)) = both(None)(stepped(_, 32, 8, 2, Seq(60), 40, paged = true))
    for ((a, w), step) <- early.zip(plain).zipWithIndex do assertEquals(a, w, clues(step))
    assert(ahead <= 4 && missed <= 1, clues(ahead, missed))
  }

  test("a pass that gathers 8-bit rows into scratch is never given ahead") {
    assume(Fixtures.hasCuda, "needs CUDA")
    // 41 to 140 rows are gathered: the scratch grows at the 65th and the 129th.
    val ((early, counts), (plain, _)) = both(Some("products"))(stepped(_, 128, 8, 2, Seq(40), 100))
    assertEquals(counts, (0L, 0L))
    for ((a, w), step) <- early.zip(plain).zipWithIndex do assertEquals(a, w, clues(step))
  }

  test("a shared page cannot be overwritten by a batched store between graph launches") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val b = CudaBackend(kvCacheType = KvCacheType.Q8, pagedAttentionBy = Some("direct"), pagedPrepareBy = Some("batched"))
    try
      val (d, n) = (128, 3)
      val page = KvPages.BlockSize
      val layout = KvLayout.dense(positions, Seq(d))
      val caches = Seq.fill(n)(b.pagedKvCache(layout))
      val held = b.pagedKvCache(layout)
      val zeros = b.alloc(page * d)
      b.write(zeros, new Array[Float](page * d), page * d)
      for cache <- caches do
        b.prepareKvAppend(cache, 0, page)
        b.kvStore(cache, 0, Span(0, page, 0), zeros, zeros)
      val (q, k, v, out) = (b.alloc(n * 2 * d), b.alloc(n * d), b.alloc(n * d), b.alloc(n * 2 * d))
      val frequencies = Array.tabulate(d / 2)(i => Math.pow(10000.0, -2.0 * i / d))
      def store(position: Int): Unit =
        b.write(q, Fixtures.randomVector(n * 2 * d, position), n * 2 * d)
        b.write(k, Fixtures.randomVector(n * d, position + 100), n * d)
        b.write(v, Fixtures.randomVector(n * d, position + 200), n * d)
        val rows = caches.indices.map(i => b.Sequence(caches(i), Span(i, 1, position), None))
        b.attend(q, k, v, out, 0, rows, 2, 1, d, frequencies, RopePairing.SplitHalf, None, None, None, 1e-6f, 0.1f, Int.MaxValue)
      def step(position: Int): Unit =
        b.launchEarly("batched page", caches.map(_ -> position), () => ())(store(position))
      store(page - 6)
      (page - 5 until page - 1).foreach(step)
      assertEquals(b.foreseenPasses.get, EarlyLaunches(1L, 0L))

      // The donor's table still points to the same storage. It now has two owners.
      b.shareKvPrefix(caches.head, held, page)
      def contents(cache: b.KvCache): Array[Int] =
        val first = cache.paging.get.table(0)
        val words = new Array[Int]((first.bytes / 4).toInt)
        b.setup.driver.download(first.base, words)
        words
      val before = contents(held)
      try intercept[IllegalArgumentException](step(page - 1))
      finally assert(before.sameElements(contents(held)), "the other session's packed keys or values changed")
      b.prepareKvAppend(caches.head, page - 1, page)
      step(page - 1)
      assert(before.sameElements(contents(held)))
      assert(!before.sameElements(contents(caches.head)))
    finally b.close()
  }
