package scallama.cuda

import scallama.{CardSuite, Fixtures, SoftCard}
import scallama.backend.{Backend, BlockChoice, CpuBackend, KvCacheType, KvLayout, Span}
import scala.concurrent.duration.Duration
import scala.util.{Random, Using}

/** Chosen-block attention at the limits of float, at Qwen4's geometry (16 query heads on 2 key
  * heads, blocks of 4, 512 chosen blocks): a finite query whose scores pass the float range, and
  * 2,048 finite values whose weighted sum does. The card's float pass gave NaN and infinity
  * there; `chosen_exact.cuh` redoes such a head in double, as the processor computes it. Widths
  * 256 (`attend_heads_*`) and 512 (`attend_chosen_*`), one row (8 or 32 parts and a merge) and
  * 17 rows (one part). Ordinary inputs must give what the float pass gave before, bit for bit.
  */
class ChosenExtremeSuite extends CardSuite:
  override val cardLimit: Duration = Duration(5, "min")

  private val (block, most) = (4, 512)

  /** Query heads on key heads, and the first position read: at 2,051 a row's own block is
    * finished with it, at 2,050 it reads an unfinished block besides the chosen ones.
    */
  private case class Shape(heads: Int = 16, kvHeads: Int = 2, pos0: Int = 2051)
  private given Shape = Shape()

  /** Sizes of a head and numbers of rows: one row at a time and several go different ways. */
  private val shapes = SoftCard.spread(3, for headDim <- Seq(256, 512); rows <- Seq(17, 1) yield (headDim, rows))

  /** What `attendChosen` writes for the last `rows` rows of a sequence ending at pos0 + rows - 1,
    * every row reading blocks 0 to 511 and its own unfinished block.
    */
  private def attend(b: Backend, headDim: Int, rows: Int, keys: Array[Float], values: Array[Float], q: Array[Float])(using shape: Shape): Array[Float] =
    import shape.*
    val positions = pos0 + rows
    val width = kvHeads * headDim
    val cache = b.kvCache(KvLayout.dense(positions, Seq(width)))
    val k = b.alloc(positions * width)
    val v = b.alloc(positions * width)
    b.write(k, keys, keys.length)
    b.write(v, values, values.length)
    b.kvStore(cache, 0, Span(0, positions, 0), k, v)
    val qb = b.alloc(positions * heads * headDim)
    b.write(qb, q, q.length)
    val chosen = Array.tabulate(positions * most)(i => (i % most).toFloat)
    val list = b.alloc(chosen.length)
    b.write(list, chosen, chosen.length)
    val out = b.alloc(positions * heads * headDim)
    b.attendChosen(qb, cache, 0, Span(pos0, rows, pos0), heads, kvHeads, headDim, 1f / Math.sqrt(headDim.toDouble).toFloat, list,
      BlockChoice(heads, headDim, most, block), out)
    val read = new Array[Float](rows * heads * headDim)
    b.read(out, pos0 * heads * headDim, read)
    read

  /** Component 0 of each key head: `first` in cell `from`, `second` in the next, `rest` elsewhere. */
  private def cells(headDim: Int, rows: Int, first: Float, second: Float, rest: Float = 0f, from: Int = 0)(using shape: Shape): Array[Float] =
    val width = shape.kvHeads * headDim
    Array.tabulate((shape.pos0 + rows) * width) { i =>
      val cell = i / width
      if i % headDim != 0 then 0f else if cell == from then first else if cell == from + 1 then second else rest
    }

  private def queries(headDim: Int, rows: Int, x: Float)(using shape: Shape): Array[Float] =
    Array.tabulate((shape.pos0 + rows) * shape.heads * headDim)(i => if i % headDim == 0 then x else 0f)

  private def check(card: CudaBackend, format: KvCacheType, what: String, headDim: Int, rows: Int,
      keys: Array[Float], values: Array[Float], q: Array[Float])(using Shape): Unit =
    val expected = Using.resource(CpuBackend(kvCacheType = format))(attend(_, headDim, rows, keys, values, q))
    val found = attend(card, headDim, rows, keys, values, q)
    assert(found.forall(java.lang.Float.isFinite), clues(what, format, headDim, rows, found.take(4).toSeq))
    val error = Fixtures.relativeError(found, expected)
    assert(error < 2e-5, clues(what, format, headDim, rows, error))

  /** The three caches the card reads: float16, float (`--exact`) and 8-bit. */
  private def cards(run: (CudaBackend, KvCacheType, String) => Unit): Unit =
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend())(run(_, KvCacheType.Native, "float16"))
    Using.resource(CudaBackend(exact = true))(run(_, KvCacheType.Native, "float"))
    Using.resource(CudaBackend(kvCacheType = KvCacheType.Q8))(run(_, KvCacheType.Q8, "8-bit"))

  test("a finite query whose scores pass the float range reads the processor's answer in every chosen kernel") {
    cards { (card, format, _) =>
      for (headDim, rows) <- shapes do
        check(card, format, "large query", headDim, rows,
          cells(headDim, rows, 64f, 128f), cells(headDim, rows, 3f, 7f), queries(headDim, rows, Float.MaxValue))
    }
  }

  test("all scores can overflow negatively while the best key still has a finite value") {
    cards { (card, format, _) =>
      for (dim, rows) <- shapes do
        check(card, format, "negative scores", dim, rows, cells(dim, rows, -64f, -128f, -128f),
          cells(dim, rows, 3f, 7f), queries(dim, rows, Float.MaxValue))
    }
  }

  test("a dot that overflows negatively before cancellation can still win against finite scores") {
    cards { (card, format, _) =>
      for (dim, rows) <- shapes do
        // Keep the six products in one lane. Shared heads scale the query before the dot.
        val factor = if dim == 256 then 16f else 1f
        val k = cells(dim, rows, 0f, 0f)
        val q = queries(dim, rows, 0f)
        for (x, j) <- Seq(-0.75f, -0.5f, 0.5f, 0.5f, 0.5f, 0.5f).zipWithIndex do
          for h <- 0 until summon[Shape].kvHeads do k(h * dim + 32 * j) = x * factor
          for offset <- q.indices by dim do q(offset + 32 * j) = Float.MaxValue
        check(card, format, "negative partial dot", dim, rows, k, cells(dim, rows, 3f, 0f), q)
    }
  }

  test("a negative overflow outside the first lane, tile or slice can still win against finite scores") {
    cards { (card, format, _) =>
      // Cell 5 is lane 5 of the first tile, cell 40 is tile 1, cell 300 is in a later slice.
      for dim <- Seq(256, 512); at <- Seq(5, 40, 300) do
        val factor = if dim == 256 then 16f else 1f
        val width = summon[Shape].kvHeads * dim
        val k = cells(dim, 1, 0f, 0f)
        val q = queries(dim, 1, 0f)
        for (x, j) <- Seq(-0.75f, -0.5f, 0.5f, 0.5f, 0.5f, 0.5f).zipWithIndex do
          for h <- 0 until summon[Shape].kvHeads do k(at * width + h * dim + 32 * j) = x * factor
          for offset <- q.indices by dim do q(offset + 32 * j) = Float.MaxValue
        check(card, format, s"negative partial dot at cell $at", dim, 1, k, cells(dim, 1, 3f, 0f, from = at), q)
    }
  }

  test("a key head shared by 64 query heads repeats the heads past the 32nd too") {
    given Shape = Shape(heads = 64, kvHeads = 1)
    cards { (card, format, _) =>
      for rows <- Seq(1, 17) do
        check(card, format, "64 heads on one key head", 32, rows,
          cells(32, rows, 64f, 128f), cells(32, rows, 3f, 7f), queries(32, rows, Float.MaxValue))
    }
  }

  test("a retry across two mask words leaves the ordinary heads of the same key untouched") {
    given Shape = Shape(heads = 64, kvHeads = 1)
    val dim = 32
    val k = cells(dim, 1, -64f, -128f, -128f)
    val v = cells(dim, 1, 3f, 7f)
    val normal = Array.tabulate((summon[Shape].pos0 + 1) * 64 * dim) { i =>
      val head = (i / dim) % 64
      if i % dim == 0 then 0.02f * (head + 1) else 0f
    }
    val mixed = normal.clone()
    val changed = Set(31, 32, 63)
    for h <- changed do mixed((summon[Shape].pos0 * 64 + h) * dim) = Float.MaxValue
    cards { (card, _, cache) =>
      val before = attend(card, dim, 1, k, v, normal)
      val after = attend(card, dim, 1, k, v, mixed)
      for h <- 0 until 64 do
        if changed(h) then assertEqualsDouble(after(h * dim).toDouble, 3.0, 0.001, clues(cache, h))
        else
          val from = h * dim
          val differing = (0 until dim).find { i =>
            java.lang.Float.floatToRawIntBits(after(from + i)) != java.lang.Float.floatToRawIntBits(before(from + i))
          }
          assertEquals(differing, None, clues(cache, h, differing.map(i => (after(from + i), before(from + i)))))
    }
  }

  test("the repeat reads a row's unfinished block, and the merge finds a repeated part that is not the first") {
    cards { (card, format, _) =>
      for headDim <- Seq(256, 512) do
        locally:
          given Shape = Shape(pos0 = 2050)
          // Cells 2,048 and 2,049 are in the unfinished block of the row at 2,050.
          check(card, format, "unfinished block", headDim, 1,
            cells(headDim, 1, 64f, 128f, from = 2048), cells(headDim, 1, 3f, 7f, from = 2048), queries(headDim, 1, Float.MaxValue))
        // The scores pass the float range in the last part only.
        check(card, format, "last part", headDim, 1,
          cells(headDim, 1, 64f, 128f, from = 2040), cells(headDim, 1, 3f, 7f, from = 2040), queries(headDim, 1, Float.MaxValue))
    }
  }

  test("a tiny probability times a large float value survives scoring, tile rescaling and merging") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(exact = true)) { card =>
      for (dim, rows) <- shapes do
        val high = 110f * Math.sqrt(dim.toDouble).toFloat
        val q = queries(dim, rows, 1f)
        val v = cells(dim, rows, 0f, Float.MaxValue)
        // A single high score tests the weight within a tile. Raising every score
        // from a tile or slice boundary on leaves only the rescaling factor tiny.
        for start <- Seq(0, 32, 1024) do
          val k = cells(dim, rows, high, 0f, from = start)
          if start > 0 then
            for i <- start * summon[Shape].kvHeads * dim until k.length by dim do k(i) = high
          check(card, KvCacheType.Native, s"score gap of 110 at cell $start", dim, rows, k, v, q)
    }
  }

  test("a subnormal weight in a float cache reads the processor's answer") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(exact = true)) { card =>
      // exp(-100) is subnormal, 3.720e-44; rounding it to float gives about 1.7% error.
      for (dim, rows) <- shapes do
        val high = 100f * Math.sqrt(dim.toDouble).toFloat
        check(card, KvCacheType.Native, s"score gap of 100 at cell 0", dim, rows,
          cells(dim, rows, high, 0f), cells(dim, rows, 0f, Float.MaxValue), queries(dim, rows, 1f))
    }
  }

  test("a subnormal tile rescaling factor in a float cache reads the processor's answer") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(exact = true)) { card =>
      val dim = 256
      val high = 100f * Math.sqrt(dim.toDouble).toFloat
      val width = summon[Shape].kvHeads * dim
      for rows <- Seq(1, 17) do
        val positions = summon[Shape].pos0 + rows
        val k = cells(dim, rows, 0f, 0f)
        for cell <- 32 until positions; h <- 0 until summon[Shape].kvHeads do k(cell * width + h * dim) = high
        check(card, KvCacheType.Native, s"score gap of 100 from tile 1, $rows rows", dim, rows, k,
          cells(dim, rows, Float.MaxValue, 0f), queries(dim, rows, 1f))
    }
  }

  test("a subnormal merge factor across slices survives in every cache") {
    cards { (card, format, cache) =>
      val dim = 256
      val high = 100f * Math.sqrt(dim.toDouble).toFloat
      val width = summon[Shape].kvHeads * dim
      val positions = summon[Shape].pos0 + 1
      val k = cells(dim, 1, 0f, 0f)
      val v = Array.tabulate(positions * width) { i =>
        if i / width < 1024 && i % dim == 0 then 65504f else 0f
      }
      for cell <- 1024 until 2048; h <- 0 until summon[Shape].kvHeads do k(cell * width + h * dim) = high
      val q = queries(dim, 1, 1f)
      val expected = Using.resource(CpuBackend(kvCacheType = format))(attend(_, dim, 1, k, v, q))
      val found = attend(card, dim, 1, k, v, q)
      assert(found.forall(java.lang.Float.isFinite), clues(cache, found.take(4).toSeq))
      val scale = expected.iterator.map(x => Math.abs(x.toDouble)).max
      assert(scale > 1e-40, clues(cache, scale))
      val error = found.indices.iterator.map(i => Math.abs(found(i).toDouble - expected(i).toDouble)).max / scale
      assert(error < 2e-5, clues(cache, error, scale, found.take(4).toSeq, expected.take(4).toSeq))
    }
  }

  test("2,048 finite values whose weighted sum passes the float range read the processor's answer from a float cache") {
    // A float16 or 8-bit cache cannot hold 10^36: only `--exact` stores it.
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(exact = true)) { card =>
      for (headDim, rows) <- shapes do
        check(card, KvCacheType.Native, "large values", headDim, rows,
          new Array[Float]((2051 + rows) * 2 * headDim), cells(headDim, rows, 1e36f, 1e36f, 1e36f),
          new Array[Float]((2051 + rows) * 16 * headDim))
    }
  }

  test("a query, key or value that is not finite keeps the float pass's result") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(exact = true)) { card =>
      for (headDim, rows) <- shapes do
        val found = attend(card, headDim, rows, cells(headDim, rows, 64f, 128f), cells(headDim, rows, 3f, Float.NaN),
          queries(headDim, rows, 1f))
        assert(found.exists(_.isNaN), clues(headDim, rows))
    }
  }

  /** FNV-1a over the bits of every result of an ordinary random input, per format, width and
    * rows, as the float pass of 14 December 2026 (before chosen_exact.cuh) gave them on a card
    * of compute capability 8.6 (RTX A4000). The RTX 4090 gave the same bits before
    * the negative overflow fix. Other cards may have their own rounding.
    */
  private val ordinary = Seq(
    "float16 256 1 990ef63b", "float16 256 17 7b700dfb", "float16 512 1 947e1458", "float16 512 17 01141889",
    "float 256 1 2f0a88ac", "float 256 17 668f6bfb", "float 512 1 db9632da", "float 512 17 513982cb",
    "8-bit 256 1 a7368bcc", "8-bit 256 17 069173c3", "8-bit 512 1 73c908c7", "8-bit 512 17 659ae295")
  private val before = Map((8, 6) -> ordinary, (8, 9) -> ordinary)

  test("ordinary inputs read the same bits as the float pass gave before") {
    assume(!SoftCard.present, SoftCard.Reason)
    assume(Fixtures.hasCuda, "needs CUDA")
    val random = Random(2051)
    val inputs = for headDim <- Seq(256, 512); rows <- Seq(1, 17) yield
      def gaussian(n: Int) = Array.fill(n)(random.nextGaussian().toFloat)
      (headDim, rows, gaussian((2051 + rows) * 2 * headDim), gaussian((2051 + rows) * 2 * headDim),
        gaussian((2051 + rows) * 16 * headDim))
    val hashes = Seq.newBuilder[String]
    cards { (card, _, cache) =>
      for (headDim, rows, k, v, q) <- inputs do
        val bits = attend(card, headDim, rows, k, v, q).foldLeft(0x811c9dc5)((h, x) => (h ^ java.lang.Float.floatToRawIntBits(x)) * 0x01000193)
        hashes += f"$cache $headDim $rows ${bits}%08x"
    }
    val capability = Using.resource(CudaBackend())(_.setup.driver.target.capability)
    val recorded = before.get(capability).filter(_.nonEmpty)
    val quoted = hashes.result().map(h => s"\"$h\"").mkString(", ")
    if recorded.isEmpty then println(s"ChosenExtremeSuite, compute capability $capability: $quoted")
    assume(recorded.nonEmpty, s"no record of the float pass for compute capability $capability")
    assertEquals(hashes.result(), recorded.get)
  }

  /** FNV-1a over the bits of an ordinary f32 result with a tail tile (`all = 2,051`, three
    * slices of 65 cells), as the float pass gave them on a card of compute capability 8.6 (RTX A4000).
    */
  private val tail = Map((8, 6) -> "e5a14945")

  test("ordinary input with a tail tile keeps the float pass's bits") {
    assume(!SoftCard.present, SoftCard.Reason)
    assume(Fixtures.hasCuda, "needs CUDA")
    given Shape = Shape(pos0 = 2050)
    val dim = 256
    val random = Random(2050)
    def gaussian(n: Int) = Array.fill(n)(random.nextGaussian().toFloat)
    val positions = summon[Shape].pos0 + 1
    val found = Using.resource(CudaBackend(exact = true)) { card =>
      attend(card, dim, 1, gaussian(positions * 2 * dim), gaussian(positions * 2 * dim), gaussian(positions * 16 * dim))
    }
    val bits = found.foldLeft(0x811c9dc5)((h, x) => (h ^ java.lang.Float.floatToRawIntBits(x)) * 0x01000193)
    val capability = Using.resource(CudaBackend())(_.setup.driver.target.capability)
    val recorded = tail.get(capability)
    val quoted = f"\"float $dim 1 tail ${bits}%08x\""
    if recorded.isEmpty then println(s"ChosenExtremeSuite tail tile, compute capability $capability: $quoted")
    assume(recorded.nonEmpty, s"no record of the float pass tail tile for compute capability $capability")
    assertEquals(f"${bits}%08x", recorded.get)
  }
