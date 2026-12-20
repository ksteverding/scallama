package scallama.cuda

import scallama.Fixtures
import scallama.backend.{Backend, BlockChoice, BlockTurn, CpuBackend, KvCacheType, KvLayout, MemorySize, RopePairing, Span}
import scala.concurrent.duration.Duration
import scala.util.Using

/** Chosen-block attention against the processor's arithmetic (`backend/CpuBlocks.scala`):
  * which blocks a row chooses, including ties, fewer blocks than `most`, a context shorter
  * than one block, a NaN score and a score whose float sum overflows but whose double sum
  * does not; and the attention over those blocks. The card is the backend under test.
  */
class ChosenBlocksSuite extends munit.FunSuite:
  override val munitTimeout: Duration = Duration(5, "min")

  private lazy val cuda = Option.when(Fixtures.hasCuda)(CudaBackend())
  override def afterAll(): Unit = cuda.foreach(_.close())
  private def gpu = { assume(cuda.isDefined, "no CUDA device"); cuda.get }

  /** @param dim      the indexer's head width
    * @param positions rows of the sequence, from position 0
    * @param rows     rows of the pass whose chosen blocks and attention are compared
    */
  private final case class Case(heads: Int, dim: Int, kvHeads: Int, headDim: Int, most: Int, block: Int,
      positions: Int, rows: Int, keys: Array[Float], queries: Array[Float], keyGain: Array[Float], queryGain: Array[Float],
      attentionKeys: Array[Float], attentionValues: Array[Float], attentionQueries: Array[Float]):
    val pos0: Int      = positions - rows
    val choice         = BlockChoice(heads, dim, most, block)
    val width: Int     = kvHeads * headDim
    val scale: Float   = 1f / Math.sqrt(headDim.toDouble).toFloat

  private def choose(b: Backend, c: Case): Array[Float] =
    val memory = b.memory(1, MemorySize(Math.multiplyExact(c.positions, c.dim), (c.positions / c.block) * c.dim))
    try
      val keys = b.alloc(Math.max(1, c.positions * c.dim))
      if c.keys.nonEmpty then b.write(keys, c.keys, c.keys.length)
      val queries = b.alloc(Math.max(1, c.positions * c.heads * c.dim))
      if c.queries.nonEmpty then b.write(queries, c.queries, c.queries.length)
      val chosen = b.alloc(Math.max(1, c.positions * c.most))
      if c.positions > 0 then b.write(chosen, Array.fill(c.positions * c.most)(-1f), c.positions * c.most)
      val keyGain   = b.weight(Fixtures.f32Tensor("keyGain", 1, c.dim, c.keyGain))
      val queryGain = b.weight(Fixtures.f32Tensor("queryGain", 1, c.dim, c.queryGain))
      // No turning: every row and block is at its place and the frequencies are zero.
      val turn = BlockTurn(new Array[Double](c.dim / 2), new Array[Double](c.dim / 2), RopePairing.SplitHalf)
      b.chooseBlocks(keys, queries, b.Continued(memory, Span(0, c.positions, 0)), 0, c.choice, keyGain, queryGain, 1e-6f, turn, chosen)
      val read = new Array[Float](c.positions * c.most)
      if read.nonEmpty then b.read(chosen, 0, read)
      read
    finally b.releaseMemory(memory)

  private def attend(b: Backend, c: Case, chosen: Array[Float]): Array[Float] =
    val cache = b.kvCache(KvLayout.dense(c.positions, Seq(c.width)))
    val k = b.alloc(c.positions * c.width)
    val v = b.alloc(c.positions * c.width)
    b.write(k, c.attentionKeys, c.attentionKeys.length)
    b.write(v, c.attentionValues, c.attentionValues.length)
    b.kvStore(cache, 0, Span(0, c.positions, 0), k, v)
    val q = b.alloc(c.positions * c.heads * c.headDim)
    b.write(q, c.attentionQueries, c.attentionQueries.length)
    val list = b.alloc(c.positions * c.most)
    b.write(list, chosen, chosen.length)
    val out = b.alloc(c.positions * c.heads * c.headDim)
    b.attendChosen(q, cache, 0, Span(c.pos0, c.rows, c.pos0), c.heads, c.kvHeads, c.headDim, c.scale, list, c.choice, out)
    val read = new Array[Float](c.rows * c.heads * c.headDim)
    b.read(out, c.pos0 * c.heads * c.headDim, read)
    read

  private def blocks(c: Case, chosen: Array[Float]): Seq[Seq[Int]] =
    chosen.grouped(c.most).map(_.iterator.filter(_ >= 0f).map(_.toInt).toVector).toVector

  private def sameChoice(c: Case, onCard: Array[Float], onProcessor: Array[Float]): Unit =
    for i <- onProcessor.indices do
      assertEquals(onCard(i), onProcessor(i), s"row ${i / c.most}, place ${i % c.most}")

  /** A case of random values rounded to float16 for the cache, as a card stores them. */
  private def random(seed: Long, heads: Int, dim: Int, kvHeads: Int, headDim: Int, most: Int, block: Int,
      positions: Int, rows: Int, keyScale: Float = 1f, queryScale: Float = 1f): Case =
    import Fixtures.randomVector
    def half(xs: Array[Float]): Array[Float] = xs.map(x => java.lang.Float.float16ToFloat(java.lang.Float.floatToFloat16(x)))
    Case(heads, dim, kvHeads, headDim, most, block, positions, rows,
      randomVector(positions * dim, seed, keyScale), randomVector(positions * heads * dim, seed + 1, queryScale),
      Array.fill(dim)(1f), Array.fill(dim)(1f),
      half(randomVector(positions * kvHeads * headDim, seed + 2)), half(randomVector(positions * kvHeads * headDim, seed + 3)),
      half(randomVector(positions * heads * headDim, seed + 4)))

  test("rows choose the blocks and read the attention the processor's arithmetic gives") {
    val c = random(1L, heads = 4, dim = 32, kvHeads = 2, headDim = 16, most = 8, block = 4, positions = 203, rows = 7)
    val onProcessor = choose(CpuBackend(), c)
    val onCard      = choose(gpu, c)
    sameChoice(c, onCard, onProcessor)
    val expected = attend(CpuBackend(), c, onProcessor)
    val found    = attend(gpu, c, onProcessor)
    val error    = Fixtures.relativeError(found, expected)
    assert(error < 2e-5, s"relative error $error")
  }

  test("chosen attention scores every cell of a tile at a head width below 256") {
    // Eight query heads on one key head at 128 values: four warps of the vectorized kernel
    // score sixteen of each tile's 32 cells unless the dot loops over the whole tile. A pass of
    // more than sixteen rows reads each row in one slice, so its tiles hold 32 cells.
    val c           = random(11L, heads = 8, dim = 32, kvHeads = 1, headDim = 128, most = 16, block = 4, positions = 80, rows = 17)
    val onProcessor = choose(CpuBackend(), c)
    val expected    = attend(CpuBackend(), c, onProcessor)
    val found       = attend(gpu, c, onProcessor)
    val error       = Fixtures.relativeError(found, expected)
    assert(error < 2e-5, s"relative error $error")
  }

  test("attention reads selected blocks in position order across warps and tiles") {
    val c = random(42L, heads = 1, dim = 2, kvHeads = 1, headDim = 8, most = 73, block = 1, positions = 1129, rows = 3)
    def check(score: Int => Float): Unit =
      val keys = Array.tabulate(c.positions * 2)(i => if i % 2 == 0 then score(i / 2) else 0f)
      val row  = c.copy(keys = keys, queries = Array.fill(c.positions * 2)(1f))
      val ids  = choose(gpu, row)
      sameChoice(row, ids, choose(CpuBackend(), row))
      val first = attend(gpu, row, ids)
      assert(first.forall(_.isFinite))
      assertEquals(attend(gpu, row, choose(gpu, row)).toSeq, first.toSeq)

    // Interleaved ties, then a tie spanning two tiles, then a NaN fill.
    check(b => if b % 25 == 11 then 1f else 0f)
    check(b => if b % 25 == 11 then 1f else if b >= 1014 then 0f else Float.NaN)
    check(b => if b % 25 == 11 then 1f else Float.NaN)
  }

  test("equal scores choose the earlier blocks, and a context shorter than a block leaves every place empty") {
    val zeros = random(2L, heads = 2, dim = 8, kvHeads = 1, headDim = 8, most = 8, block = 4, positions = 37, rows = 5)
    val tied  = zeros.copy(queries = Array.fill(zeros.positions * zeros.heads * zeros.dim)(0f))
    val (theirs, mine) = (choose(CpuBackend(), tied), choose(gpu, tied))
    sameChoice(tied, mine, theirs)
    assertEquals(blocks(tied, mine), (0 until tied.positions).map(row => (0 until Math.min((row + 1) / 4, 8)).toVector))

    val short = random(3L, heads = 2, dim = 8, kvHeads = 1, headDim = 8, most = 8, block = 4, positions = 3, rows = 3)
    val shortProcessor = choose(CpuBackend(), short)
    val shortCard      = choose(gpu, short)
    assertEquals(shortProcessor.toSeq, Seq.fill(3 * 8)(-1f))
    sameChoice(short, shortCard, shortProcessor)
    val error = Fixtures.relativeError(attend(gpu, short, shortCard), attend(CpuBackend(), short, shortProcessor))
    assert(error < 2e-5, s"relative error $error")
  }

  test("an empty pass chooses nothing, on the processor and on the card") {
    val c = Case(heads = 2, dim = 8, kvHeads = 1, headDim = 8, most = 4, block = 4, positions = 0, rows = 0,
      Array.emptyFloatArray, Array.emptyFloatArray, Array.fill(8)(1f), Array.fill(8)(1f),
      Array.emptyFloatArray, Array.emptyFloatArray, Array.emptyFloatArray)
    assertEquals(choose(CpuBackend(), c).toSeq, Seq.empty)
    assertEquals(choose(gpu, c).toSeq, Seq.empty)
  }

  test("a pass of no rows reads no chosen blocks, on the processor and on the card") {
    val width = 8
    val scale = 1f / math.sqrt(width).toFloat
    def filled(b: Backend): (b.Buf, b.Buf) =
      val k = b.alloc(4 * width)
      val v = b.alloc(4 * width)
      b.write(k, Array.fill(4 * width)(0.25f), 4 * width)
      b.write(v, Array.fill(4 * width)(0.5f), 4 * width)
      (k, v)
    val cpu     = CpuBackend()
    val cpuKeys = filled(cpu)
    val cpuCache = cpu.kvCache(KvLayout.dense(4, Seq(width)))
    cpu.kvStore(cpuCache, 0, Span(0, 4, 0), cpuKeys(0), cpuKeys(1))
    val cpuOut = cpu.alloc(2 * width)
    cpu.write(cpuOut, Array.fill(2 * width)(Float.NaN), 2 * width)
    cpu.attendChosen(cpu.alloc(2 * width), cpuCache, 0, Span(0, 0, 0), 2, 1, width, scale, cpu.alloc(1), BlockChoice(2, width, 4, 4), cpuOut)
    assert(cpuOut.forall(_.isNaN), cpuOut.toSeq)
    val card  = gpu
    val keys  = filled(card)
    val cache = card.kvCache(KvLayout.dense(4, Seq(width)))
    card.kvStore(cache, 0, Span(0, 4, 0), keys(0), keys(1))
    val out = card.alloc(2 * width)
    card.write(out, Array.fill(2 * width)(Float.NaN), 2 * width)
    card.attendChosen(card.alloc(2 * width), cache, 0, Span(0, 0, 0), 2, 1, width, scale, card.alloc(1), BlockChoice(2, width, 4, 4), out)
    val read = new Array[Float](2 * width)
    card.read(out, 0, read)
    assert(read.forall(_.isNaN), read.toSeq)
    assertEquals(CudaStreams.scorePieces(Span(0, 0, 0), 4), Seq.empty)
  }

  test("a block mean whose float sum overflows is computed in double, as on the processor") {
    // Block 5's raw keys are 1e38 in every value: four of them overflow the card's float sum to
    // +Inf before any gain, where the processor's double mean is 1e38. With the fallback the
    // block's key normalizes to 1 and it scores; without one the key is NaN and chosen last.
    val dim = 8
    val keys = new Array[Float](40 * dim)
    for m <- 0 until 4; d <- 0 until dim do keys((5 * 4 + m) * dim + d) = 1e38f
    val queries = Array.tabulate(40 * dim)(i => Array(2f, 2f, 2f, 2f, 0f, 0f, 0f, 0f)(i % dim))
    val c = Case(heads = 1, dim = dim, kvHeads = 1, headDim = 8, most = 4, block = 4, positions = 40, rows = 1,
      keys, queries, Array.fill(dim)(1f), Array.fill(dim)(1f),
      Array.fill(40 * dim)(0.25f), Array.fill(40 * dim)(0.5f), Array.fill(40 * 8)(0.125f))
    val theirs = choose(CpuBackend(), c)
    val mine   = choose(gpu, c)
    sameChoice(c, mine, theirs)
    assertEquals(blocks(c, mine)(39), Seq(0, 1, 2, 5))
  }

  test("a NaN indexer score is chosen last, as the processor chooses it") {
    // Block 0's key is NaN; every query is zero, so every other score is 0 and the best
    // `most` blocks are 1 to most. A card that turned NaN into 0 would choose 0 to most-1.
    val base = random(4L, heads = 2, dim = 8, kvHeads = 1, headDim = 8, most = 4, block = 4, positions = 40, rows = 3)
    for r <- 0 until base.block; d <- 0 until base.dim do base.keys(r * base.dim + d) = Float.NaN
    val c    = base.copy(queries = Array.fill(base.positions * base.heads * base.dim)(0f))
    val theirs = choose(CpuBackend(), c)
    val mine   = choose(gpu, c)
    sameChoice(c, mine, theirs)
    assertEquals(blocks(c, mine)(39), Seq(1, 2, 3, 4))
  }

  test("a NaN indexer score is chosen last on the four-head float path too") {
    // Four heads of eight values take the float4 path. Block 0's keys are NaN and every query
    // is zero, so its four dots are NaN; a path that fmaxf-clamped them would choose block 0.
    val base = random(7L, heads = 4, dim = 8, kvHeads = 1, headDim = 8, most = 4, block = 4, positions = 40, rows = 1)
    for r <- 0 until base.block; d <- 0 until base.dim do base.keys(r * base.dim + d) = Float.NaN
    val c      = base.copy(queries = Array.fill(base.positions * base.heads * base.dim)(0f))
    val theirs = choose(CpuBackend(), c)
    val mine   = choose(gpu, c)
    sameChoice(c, mine, theirs)
    assertEquals(blocks(c, mine)(39), Seq(1, 2, 3, 4))
  }

  test("fewer finite scores than places leaves the places to NaN-scored blocks in block order") {
    // Block 9 scores zero and outranks blocks 0 to 8, which all score
    // NaN. Keep the earliest of those to fill the remaining places.
    val base = random(8L, heads = 2, dim = 8, kvHeads = 1, headDim = 8, most = 4, block = 4, positions = 40, rows = 3)
    for b <- 0 until 9; r <- 0 until 4; d <- 0 until base.dim do base.keys((b * 4 + r) * base.dim + d) = Float.NaN
    val c      = base.copy(queries = Array.fill(base.positions * base.heads * base.dim)(0f))
    val theirs = choose(CpuBackend(), c)
    val mine   = choose(gpu, c)
    sameChoice(c, mine, theirs)
    assertEquals(blocks(c, mine)(30), Seq(0, 1, 2, 3))
    assertEquals(blocks(c, mine)(39), Seq(0, 1, 2, 9))
  }

  test("a per-head dot that overflows to minus infinity is scored by its double sum, on both score paths") {
    // Head 0 of block 5 scores -5.12e38 + 3.2e38 + 3.2e38: the card's float sum is -Inf, which
    // fmaxf turned into 0 before the finite check, while the processor's double sum is +1.28e38
    // and ranks block 5 highest. Heads 1 to 3 are zero on the four-head path.
    val dim = 12
    val rms = math.sqrt(8.0 / dim + 1e-6)
    def rawKey(d: Int)    = if d == 0 || d == 1 || d >= 4 then 1.0 else 0.0
    def rawQuery(d: Int)  = if d < 2 then -1.0 else if d < 4 then 0.0 else 1.0
    def keyTarget(d: Int) = if d < 2 then 1.6e19 else if d < 4 then 0.0 else 1e19
    def qTarget(d: Int)   = if d < 2 then -1.6e19 else if d < 4 then 0.0 else 0.8e19
    val keys  = new Array[Float](40 * dim)
    for m <- 0 until 4; d <- 0 until dim do keys((5 * 4 + m) * dim + d) = rawKey(d).toFloat
    val keyGain   = Array.tabulate(dim)(d => if rawKey(d) == 0.0 then 1f else (keyTarget(d) * rms / rawKey(d)).toFloat)
    val queryGain = Array.tabulate(dim)(d => if rawQuery(d) == 0.0 then 1f else (qTarget(d) * rms / rawQuery(d)).toFloat)
    for heads <- Seq(1, 4) do
      val base    = random(6L, heads = heads, dim = dim, kvHeads = 1, headDim = 8, most = 4, block = 4, positions = 40, rows = 1)
      val queries = Array.tabulate(40 * heads * dim)(i => if (i / dim) % heads == 0 then rawQuery(i % dim).toFloat else 0f)
      val c       = base.copy(keys = keys, queries = queries, keyGain = keyGain, queryGain = queryGain)
      val theirs  = choose(CpuBackend(), c)
      val mine    = choose(gpu, c)
      sameChoice(c, mine, theirs)
      assertEquals(blocks(c, mine)(39), Seq(0, 1, 2, 5), s"heads $heads")
  }

  test("a score whose float sum overflows is chosen by its double sum, as on the processor") {
    // One indexer head of eight values. The query's first four values are 2, 2, -2, -2 and the
    // key's 2, 2, 2, 6 (turned to length one, then multiplied by a gain of about 1e19): the
    // card's float dot adds 2.5e38 twice, overflows to inf, and would score the block inf,
    // where the processor's double sum is -5e38 and its score 0. Every other block has score
    // 0, so the card must choose the earlier blocks as the processor does.
    val dim = 8
    val keys = new Array[Float](40 * dim)
    for b <- 0 until 10; m <- 0 until 4; d <- 0 until dim do keys((b * 4 + m) * dim + d) = if b == 5 then (if d < 4 then Array(2f, 2f, 2f, 6f)(d) else 0f) else 0f
    val queries = Array.tabulate(40 * dim)(i => Array(2f, 2f, -2f, -2f, 0f, 0f, 0f, 0f)(i % dim))
    val gain = Array.fill(dim)(1.94e19f)
    val c = Case(heads = 1, dim = dim, kvHeads = 1, headDim = 8, most = 4, block = 4, positions = 40, rows = 1,
      keys, queries, Array.fill(dim)(1.12e19f), gain,
      Array.fill(40 * dim)(0.25f), Array.fill(40 * dim)(0.5f), Array.fill(40 * 8)(0.125f))
    val theirs = choose(CpuBackend(), c)
    val mine   = choose(gpu, c)
    sameChoice(c, mine, theirs)
    assertEquals(blocks(c, mine)(39), Seq(0, 1, 2, 3))
  }

  test("under --exact a chosen-block pass reads float cache rows with attend_heads_f32 and matches the processor") {
    assume(Fixtures.hasCuda, "needs CUDA")
    assertEquals(CudaStreams.chosenEntry(shared = true, packed = false, exact = true), "attend_heads_f32")
    assertEquals(CudaStreams.chosenEntry(shared = true, packed = false, exact = false), "attend_heads_vec")
    assertEquals(CudaStreams.chosenEntry(shared = true, packed = true, exact = true), "attend_heads_q8")
    assertEquals(CudaStreams.chosenEntry(shared = false, packed = false, exact = true), "attend_chosen_f32")
    val c = random(12L, heads = 4, dim = 32, kvHeads = 2, headDim = 16, most = 8, block = 4, positions = 203, rows = 7)
    assert(CudaStreams.sharesKeys(c.heads, c.kvHeads, c.headDim))
    val onProcessor = choose(CpuBackend(), c)
    val expected    = attend(CpuBackend(), c, onProcessor)
    Using.resource(CudaBackend(exact = true)) { exactBackend =>
      val error = Fixtures.relativeError(attend(exactBackend, c, onProcessor), expected)
      assert(error < 2e-5, s"relative error $error")
    }
  }

  test("chosen blocks read every cache format when query heads cannot share a key tile") {
    assume(Fixtures.hasCuda, "needs CUDA")
    def compare(card: CudaBackend, format: KvCacheType): Unit =
      val cpu = CpuBackend(kvCacheType = format)
      // A tile of 32 keys of width 512 exceeds a block's shared memory.
      // At 70 the second head begins inside a 32-value group. The row ends in a partial group.
      for width <- Seq(512, 70); n <- Seq(1, 17) do
        val c = random(37L, heads = 8, dim = 32, kvHeads = 2, headDim = width, most = 9, block = 4, positions = 79, rows = n)
        assert(!CudaStreams.sharesKeys(c.heads, c.kvHeads, c.headDim))
        val blocks = choose(cpu, c)
        val error = Fixtures.relativeError(attend(card, c, blocks), attend(cpu, c, blocks))
        assert(error < 2e-5, clues(format, width, n, error))
    compare(gpu, KvCacheType.Native)
    Using.resource(CudaBackend(exact = true))(compare(_, KvCacheType.Native))
    Using.resource(CudaBackend(kvCacheType = KvCacheType.Q8))(compare(_, KvCacheType.Q8))
  }
