package scallama.cuda

import scallama.Fixtures
import scallama.backend.{CpuBackend, KvCacheType, KvLayout, PagedAttentionUse, RopePairing, Span}
import scala.util.Using

class DirectPagedAttentionSuite extends munit.FunSuite:
  // The default 30 s are too short on slow cards: 34 to 48 s on a GTX 1650 and a Tesla P100 (11 Dec).
  override val munitTimeout = scala.concurrent.duration.Duration(5, "min")
  private class Slots(b: CudaBackend, dim: Int, capacity: Int, count: Int, bitwise: Boolean, heads: Int = 4, kvHeads: Int = 2):
    private val width = kvHeads * dim
    private val queryWidth = heads * dim
    private val layer = 2
    // Both planes have an offset to the layer and a tail beyond it.
    private val layout = KvLayout.dense(capacity, Seq(33, 0, width, 7))
    private val paged = Vector.fill(count)(b.pagedKvCache(layout))
    private val dense = Vector.fill(count)(b.kvCache(layout))
    private val freq = Array.tabulate(dim / 2)(i => math.pow(10000, -2.0 * i / dim))
    private val scale = (1.0 / math.sqrt(dim)).toFloat

    private def upload(values: Array[Float]): b.Buf =
      val buf = b.alloc(values.length)
      b.write(buf, values, values.length)
      buf

    private def store(caches: Seq[b.KvCache], span: Span, keys: Array[Float], values: Array[Float]): Unit =
      val (k, v) = (upload(keys), upload(values))
      for cache <- caches do
        b.prepareKvAppend(cache, span.pos0, span.pos0 + span.n)
        b.kvStore(cache, layer, span, k, v)

    private def history(caches: Seq[b.KvCache], from: Int, end: Int, seed: Int): Unit =
      if end > from then
        val span = Span(1, end - from, from)
        val size = (span.n + 2) * width
        store(caches, span, Fixtures.randomVector(size, seed), Fixtures.randomVector(size, seed + 1))

    def fill(slot: Int, from: Int, end: Int, seed: Int): Unit =
      history(Seq(paged(slot), dense(slot)), from, end, seed)

    private def queries(size: Int) = Fixtures.randomVector(size, 89)

    def checkLongWindow(): Unit =
      val last = Span(1, 1, 60001)
      val window = 59963
      val past = Span(0, last.pos0 + 1, 0)
      val keys = Fixtures.randomVector(past.n * width, 57)
      val values = Fixtures.randomVector(keys.length, 58)
      // A score of zero and a large, exactly representable Q8 value make the final row count for every head.
      java.util.Arrays.fill(keys, last.pos0 * width, keys.length, 0f)
      java.util.Arrays.fill(values, last.pos0 * width, values.length, 127f * 256f)
      store(Seq(paged.head, dense.head), past, keys, values)
      val got = check(Seq(0 -> last), window, direct = true, readOnly = true)
      // Dense and paged Q8 on the card share the loop over the visible positions.
      Using.resource(CpuBackend(KvCacheType.Q8)) { cpu =>
        val cache = cpu.kvCache(layout)
        cpu.kvStore(cache, layer, past, keys, values)
        val expected = cpu.alloc(got.length)
        cpu.attention(queries(got.length), cache, layer, last, heads, kvHeads, dim, scale, window, expected)
        for h <- 0 until heads do
          val at = last.row0 * queryWidth + h * dim
          val error = Fixtures.relativeError(got.slice(at, at + dim), expected.slice(at, at + dim))
          assert(error < 5e-5, clues(h, error))
      }

    def reset(slot: Int): Unit = b.truncateKv(paged(slot), 0)

    // The dense oracle owns a separate copy of the source's deterministic history.
    def branch(source: Int, target: Int, prefix: Int, keep: Int, seed: Int): Unit =
      b.shareKvPrefix(paged(source), paged(target), prefix)
      history(Seq(dense(target)), 0, prefix, seed)
      b.truncateKv(paged(target), keep)

    def check(runs: Seq[(Int, Span)], window: Int, direct: Boolean, readOnly: Boolean = false): Array[Float] =
      val spans = runs.map(_._2)
      val rows = spans.map(s => s.row0 + s.n).max + 2
      val guard = -1735f
      val input = queries(rows * queryWidth)
      val keys = Fixtures.randomVector(rows * width, 115)
      val values = Fixtures.randomVector(rows * width, 149)
      def result(caches: Seq[b.KvCache], together: Boolean): Array[Float] =
        val (q, k, v) = (upload(input), upload(keys), upload(values))
        val a = Array.fill(input.length)(guard)
        val out = upload(a)
        val seqs = runs.map { (slot, span) =>
          if !readOnly then b.prepareKvAppend(caches(slot), span.pos0, span.pos0 + span.n)
          b.Sequence(caches(slot), span, None)
        }
        if readOnly then
          for s <- seqs do b.attention(q, s.cache, layer, s.span, heads, kvHeads, dim, scale, window, out)
        else
          for group <- (if together then Seq(seqs) else seqs.map(Seq(_))) do
            b.attend(q, k, v, out, layer, group, heads, kvHeads, dim, freq, RopePairing.SplitHalf,
              None, None, None, 1e-6f, scale, window)
        b.read(out, 0, a)
        a

      val expected = result(dense, together = false)
      val before = b.pagedAttentionUsage
      val actual = result(paged, together = true)
      val after = b.pagedAttentionUsage
      val used = PagedAttentionUse(after.directRows - before.directRows, after.gatheredRows - before.gatheredRows, after.batches - before.batches)
      val cross = spans.filter { s =>
        val first = (s.pos0 + 1 - window).max(0)
        first / 64 != (s.pos0 + s.n - 1) / 64
      }.map(_.n).sum
      val wanted = if direct then PagedAttentionUse(spans.map(_.n).sum.toLong, 0L, if runs.size > 1 then 1L else 0L)
                   else PagedAttentionUse(0L, cross.toLong, 0L)
      assertEquals(used, wanted, clues(dim, runs, window))
      val active = spans.flatMap(s => s.row0 until s.row0 + s.n).toSet
      for row <- 0 until rows do
        if active(row) then
          for h <- 0 until heads do
            val at = row * queryWidth + h * dim
            val got = actual.slice(at, at + dim)
            val ref = expected.slice(at, at + dim)
            assert(ref.forall(_.isFinite), clues(dim, row, h, runs, window))
            if bitwise || readOnly then assert(java.util.Arrays.equals(got, ref), clues(dim, row, h, runs, window))
            else
              val error = Fixtures.relativeError(got, ref)
              assert(error < 2e-4, clues(dim, row, h, runs, window, error))
        else assert(actual.slice(row * queryWidth, (row + 1) * queryWidth).forall(_ == guard), clues(row, runs))
      actual

  for (format, exact, way) <- Seq(
      (KvCacheType.Auto, false, "direct"), (KvCacheType.Auto, false, "gather"),
      (KvCacheType.Q8, false, "direct"), (KvCacheType.Q8, false, "gather"), (KvCacheType.Auto, true, "direct"),
    ) do
    test(s"$format exact=$exact forced $way reads distinct and shared page tables against each dense slot") {
      assume(Fixtures.hasCuda, "needs CUDA")
      Using.resource(CudaBackend(exact = exact, kvCacheType = format, attentionBy = Some("rows"), pagedAttentionBy = Some(way))) { b =>
        val direct = !exact && way == "direct"
        val bitwise = exact || format == KvCacheType.Q8
        val offsets = Vector(0, 62, 63, 64, 4095)
        // With 4100 positions the preceding 33-wide layer needs padding for FP16 vector loads.
        val slots = new Slots(b, dim = 64, capacity = 4100, count = offsets.size, bitwise = bitwise)
        for (pos, slot) <- offsets.zipWithIndex do slots.fill(slot, 0, pos, 11 * slot)
        // The short slot has empty slices while its neighbour crosses its 64th page.
        for step <- 0 to 1 do
          val order = if step == 0 then offsets.indices else offsets.indices.reverse
          val runs = order.zipWithIndex.map((s, i) => s -> Span(i + 2, 1, offsets(s) + step))
          slots.check(runs, Int.MaxValue, direct)
        slots.check(Seq(0 -> Span(1, 1, 2), 1 -> Span(2, 1, 63)), window = 1, direct = direct)
        slots.check(Seq(3 -> Span(3, 1, 65)), window = 7, direct = direct, readOnly = true)
        slots.check(Seq(3 -> Span(2, 3, 66)), window = 67, direct = false)
        // Each singleton ends on the first row of page four. Move its lower mask edge
        // across the 32/64-key slice thresholds and leave different final slice lengths.
        for reach <- Seq(31, 32, 33, 63, 64, 65, 129, 193) do
          slots.check(Seq(4 -> Span(2, 1, 192)), reach, direct, readOnly = true)

        // Repeat identical descriptors after replacing the branch's page table, including
        // a write into a shared page. The source still reads that part of its original page.
        slots.reset(0)
        slots.reset(1)
        slots.fill(0, 0, 131, 51)
        slots.fill(1, 0, 125, 93)
        val runs = Seq(1 -> Span(2, 1, 125), 0 -> Span(3, 1, 131))
        slots.check(runs, window = 67, direct = direct)
        slots.branch(0, 1, prefix = 128, keep = 112, seed = 51)
        slots.fill(1, 112, 125, 183)
        slots.check(runs, window = 67, direct = direct)
        slots.reset(0)
        slots.fill(0, 0, 131, 237)
        slots.check(runs, window = 67, direct = direct)

        // Odd GQA heads cross Q8 block boundaries. The tail belongs to the current head.
        val odd = new Slots(b, dim = 33, capacity = 80, count = 2, bitwise = bitwise)
        for i <- 0 until 2 do odd.fill(i, 0, 65 + i, 13 + i)
        odd.check(Seq(1 -> Span(1, 1, 66), 0 -> Span(2, 1, 65)), Int.MaxValue, direct = false)

        // A 64-key row writes its answer directly while its 1,031-key neighbour needs a merge.
        if direct && format == KvCacheType.Q8 then
          // Heads of 80, 96, 128, 256 and 512 are read a key head at a time.
          for (dim, heads, kvHeads) <- Seq((32, 4, 2), (80, 4, 2), (80, 15, 3), (96, 4, 2), (96, 3, 3), (128, 4, 2), (128, 6, 2), (128, 10, 2), (128, 32, 2), (256, 4, 2), (512, 4, 2)) do
            val wide = new Slots(b, dim, capacity = 1100, count = 2, bitwise = true, heads = heads, kvHeads = kvHeads)
            wide.fill(0, 0, 63, 31)
            wide.fill(1, 0, 1030, 71)
            wide.check(Seq(0 -> Span(1, 1, 63), 1 -> Span(2, 1, 1030)), Int.MaxValue, direct = true)
          // A block keeps the addresses of 32 pages at hand and takes the next ones every 30
          // (`Q8Pages::near`): 60,000 positions in the 24 slices of 48 multiprocessors are 40
          // pages a slice (fewer on a card with more of them, where the slices are shorter).
          // Read whole, and through a window that begins inside a page.
          val long = new Slots(b, dim = 128, capacity = 60100, count = 1, bitwise = true, heads = 32)
          long.checkLongWindow()
          long.check(Seq(0 -> Span(1, 1, 60000)), Int.MaxValue, direct = true): Unit
      }
    }

  // With nothing measured and nothing forced: float16 pages, and 8-bit pages of the heads the
  // kernel of a key head reads, are read through their tables (the 8-bit ones with the bits of
  // the cache in one piece); 8-bit heads of 32, the kernel of a block a query head, gather.
  for (format, dim, direct) <- Seq(
      (KvCacheType.Auto, 64, true), (KvCacheType.Q8, 64, true), (KvCacheType.Q8, 80, true), (KvCacheType.Q8, 96, true),
      (KvCacheType.Q8, 128, true), (KvCacheType.Q8, 256, true), (KvCacheType.Q8, 512, true),
      (KvCacheType.Q8, 32, false),
    ) do
    test(s"with nothing measured $format pages of heads of $dim are ${if direct then "read through their tables" else "gathered"}, one slot as several") {
      assume(sys.env.get("SCALLAMA_PAGED_ATTENTION").forall(_.isEmpty), "requires automatic paged attention")
      assume(sys.env.get("SCALLAMA_Q8_ATTENTION").forall(_.isEmpty), "requires the engine's own 8-bit kernel")
      assume(Fixtures.hasCuda, "needs CUDA")
      Using.resource(CudaBackend(kvCacheType = format, attentionBy = Some("rows"))) { b =>
        val slots = new Slots(b, dim = dim, capacity = 1100, count = 3, bitwise = format == KvCacheType.Q8)
        slots.fill(0, 0, 64, 19)
        slots.fill(1, 0, 65, 83)
        slots.fill(2, 0, 1030, 47)
        slots.check(Seq(0 -> Span(1, 1, 64), 1 -> Span(2, 1, 65)), window = 7, direct = direct)
        slots.check(Seq(0 -> Span(1, 1, 65)), window = 7, direct = direct)
        // A slot alone across seventeen pages, in several slices; then beside two short ones.
        slots.check(Seq(2 -> Span(1, 1, 1030)), Int.MaxValue, direct = direct)
        slots.check(Seq(1 -> Span(1, 1, 66), 2 -> Span(2, 1, 1031), 0 -> Span(3, 1, 66)), Int.MaxValue, direct = direct)
        // Within its first page a slot alone is read where it lies, with no table and no copy.
        val early = new Slots(b, dim = dim, capacity = 100, count = 1, bitwise = format == KvCacheType.Q8)
        early.fill(0, 0, 40, 23)
        early.check(Seq(0 -> Span(1, 1, 40)), Int.MaxValue, direct = false)
      }
    }

  test("measured Q8 of heads read a query head a block uses only the selected width and visible-history band") {
    assume(sys.env.get("SCALLAMA_PAGED_ATTENTION").forall(_.isEmpty), "requires automatic paged attention")
    assume(sys.env.get("SCALLAMA_Q8_ATTENTION").forall(_.isEmpty), "requires the engine's own 8-bit kernel")
    assume(!sys.env.get("SCALLAMA_POWER_LIMIT").exists(Set("throttled", "free")), "requires automatic power-limit detection")
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(kvCacheType = KvCacheType.Q8, attentionBy = Some("rows"))) { b =>
      val plan = b.pagedQ8Tuning.get
      val model = java.nio.file.Files.createTempFile("paged-model", ".gguf")
      try
        // Heads the kernel of a key head reads have nothing to choose: nothing is kept for them.
        // (Nor for a model that has such heads beside heads of 32: a trial holds every layer to one route.)
        assert(plan.settled(Seq(64, 128)) && plan.settled(Seq(64, 32)) && !plan.settled(Seq(32)) && !plan.settled(Seq.empty))
        plan.configure(model, Seq(scallama.backend.Heads(4, 2, 64, Int.MaxValue)), slots = 3, positions = 200)
        assert(!plan.select(2, 128, direct = true))
        plan.configure(model, Seq(scallama.backend.Heads(4, 2, 32, Int.MaxValue)), slots = 3, positions = 200)
        assert(plan.select(2, 128, direct = true))
        val slots = new Slots(b, dim = 32, capacity = 200, count = 3, bitwise = true)
        for i <- 0 until 3 do slots.fill(i, 0, 132, 13 + i)
        def check(positions: Seq[Int], direct: Boolean): Unit =
          slots.check(positions.zipWithIndex.map((pos, i) => i -> Span(i, 1, pos)), Int.MaxValue, direct): Unit
        check(Seq(64, 127), direct = true)
        check(Seq(63, 64), direct = false)
        check(Seq(127, 128), direct = false)
        check(Seq(127), direct = false)
        check(Seq(64, 71, 123), direct = false)
        assert(plan.select(2, 65, direct = false))
        check(Seq(64, 127), direct = false)
      finally java.nio.file.Files.delete(model)
    }
  }

  test("explicit route and power overrides bypass stored Q8 page measurements") {
    assume(Fixtures.hasCuda, "needs CUDA")
    for backend <- Seq(
      () => CudaBackend(kvCacheType = KvCacheType.Q8, pagedAttentionBy = Some("gather")),
      () => CudaBackend(kvCacheType = KvCacheType.Q8, pagedAttentionBy = Some("direct")),
      () => CudaBackend(kvCacheType = KvCacheType.Q8, attentionBy = Some("kernel")),
      () => CudaBackend(kvCacheType = KvCacheType.Q8, powerThrottled = Some(false)),
    ) do Using.resource(backend())(b => assert(b.pagedQ8Tuning.isEmpty))
  }

  test("repeated slots and mixed prefill/decode spans preserve sequential gathered results") {
    assume(Fixtures.hasCuda, "needs CUDA")
    for format <- Seq(KvCacheType.Auto, KvCacheType.Q8) do
      def run(way: String) =
        Using.resource(CudaBackend(kvCacheType = format, attentionBy = Some("rows"), pagedAttentionBy = Some(way))) { b =>
          val slots = new Slots(b, dim = 64, capacity = 72, count = 2, bitwise = true)
          slots.fill(0, 0, 64, 19)
          slots.fill(1, 0, 66, 83)
          // Row two overwrites the same position with different K/V. Row one must already have read it.
          val repeated = slots.check(Seq(0 -> Span(1, 1, 64), 0 -> Span(2, 1, 64)), window = 2, direct = false)
          val mixed = slots.check(Seq(1 -> Span(1, 2, 66), 0 -> Span(3, 1, 65)), Int.MaxValue, direct = false)
          Seq(repeated, mixed)
        }
      val direct = run("direct")
      val gathered = run("gather")
      for ((got, ref), kind) <- direct.zip(gathered).zip(Seq("repeated", "mixed")) do
        assert(java.util.Arrays.equals(got, ref), clues(format, kind))
  }

  test("forced row-by-row attention takes more rows than a launch grid is high") {
    assume(Fixtures.hasCuda, "needs CUDA")
    LongPromptAttention.check(rows = 65536, dim = 64, capacity = 65536)
  }

private[cuda] object LongPromptAttention extends munit.Assertions:
  def check(rows: Int, dim: Int, capacity: Int): Unit =
    Using.resource(CudaBackend(attentionBy = Some("rows"))) { b =>
      def upload(values: Array[Float]): b.Buf =
        val buf = b.alloc(values.length)
        b.write(buf, values, values.length)
        buf
      // Neighbouring keys give opposite scores. Queries vary across the eight-row launches.
      def query(row: Int) = (row % 17 - 8) / 8f
      def key(row: Int) = if row % 2 == 0 then 1f else -1f
      def value(row: Int) = (row * 127 % 251) / 256f
      val cache = b.kvCache(KvLayout.dense(capacity, Seq(dim)))
      val span = Span(0, rows, 0)
      val k = upload(Array.tabulate(rows * dim)(i => key(i / dim)))
      val v = upload(Array.tabulate(rows * dim)(i => value(i / dim)))
      b.kvStore(cache, 0, span, k, v)
      val q = upload(Array.tabulate(rows * dim)(i => if i % dim == 0 then query(i / dim) else 0f))
      for window <- Seq(1, 2) do
        val got = Array.fill(rows * dim)(Float.NaN)
        val out = upload(got)
        b.attention(q, cache, 0, span, 1, 1, dim, 1f, window, out)
        b.read(out, 0, got)
        for row <- 0 until rows do
          val expected = if row == 0 || window == 1 then value(row).toDouble else
            val previous = math.exp(-2 * query(row) * key(row))
            (value(row) + previous * value(row - 1)) / (1 + previous)
          assert((0 until dim).forall(i => math.abs(got(row * dim + i) - expected) < 1e-3), clues(window, row, expected, got(row * dim)))
    }
