package scallama.cuda

import scallama.{CardSuite, Fixtures, sumOf, withValue}
import scallama.Fixtures.upload
import scallama.backend.{BlockChoice, CpuBackend, KvCacheType, KvLayout, MemorySize, Span}
import scallama.cuda.CudaBackend.DevBuf
import scala.util.Using

class NemoAttentionSuite extends CardSuite:
  // A cold start compiles both the backend's kernels and the separate attention module.
  override def beforeAll(): Unit =
    if Fixtures.hasCuda then
      Using.resource(CudaBackend(exact = true)) { card =>
        val _ = card.setup.kernels.load("nemo_attention.cu")
      }

  private final case class Shape(heads: Int, headDim: Int, indexHeads: Int, indexDim: Int, most: Int)

  private def read(card: CudaBackend, buf: DevBuf, length: Int): Array[Float] =
    val xs = new Array[Float](length)
    card.read(buf, 0, xs)
    xs

  // Plain signed dots and a full sort in double. The processor's chosen-block
  // attention can then use the same IDs with one position per block.
  private def positions(shape: Shape, row: Int, visible: Int, keys: Array[Float], queries: Array[Float], weights: Array[Float]): Array[Int] =
    import shape.{indexDim, indexHeads, most}
    if visible <= most then Array.range(0, visible)
    else
      val scale = 1.0 / Math.sqrt(indexHeads.toDouble * indexDim)
      val scores = Array.tabulate(visible) { t =>
        sumOf(indexHeads) { h =>
          val at = row * indexHeads + h
          val dot = sumOf(indexDim)(d => queries(at * indexDim + d).toDouble * keys(t * indexDim + d))
          weights(at) * scale * Math.max(0.0, dot)
        }
      }
      Array.range(0, visible).sortBy(t => (-scores(t), t)).take(most).sorted

  // Use the selected set only. No index score enters this softmax.
  private def referenceHead(q: Array[Float], at: Int, ids: Array[Int], keys: Array[Float], values: Array[Float],
      dim: Int, scale: Double, out: Array[Float]): Unit =
    val logits = ids.map(t => sumOf(dim)(d => q(at + d).toDouble * keys(t * dim + d)) * scale)
    val peak = logits.max
    val weights = logits.map(s => math.exp(s - peak))
    val mass = weights.sum
    for d <- 0 until dim do
      val total = sumOf(ids.length)(i => weights(i) * values(ids(i) * dim + d))
      out(at + d) = (total / mass).toFloat

  private def compare(shape: Shape, spans: Seq[(Int, Span)], prefix: Int, exact: Boolean = true): Unit =
    assume(Fixtures.hasCuda, "needs CUDA")
    def cached(n: Int, seed: Long): Array[Float] =
      val values = Fixtures.randomVector(n, seed)
      if exact then values else values.map(x => java.lang.Float.float16ToFloat(java.lang.Float.floatToFloat16(x)))
    Using.resources(CudaBackend(exact = exact, kvCacheType = KvCacheType.Native), CpuBackend()) { (card, cpu) =>
      import shape.*
      val rows = spans.map((_, span) => span.row0 + span.n).max
      val capacity = spans.map((_, span) => span.pos0 + span.n).max
      val sequences = spans.map(_._1).max + 1
      val layout = KvLayout.dense(capacity, Seq(headDim))
      val cache = Seq.fill(sequences)(card.kvCache(layout))
      val reference = Seq.fill(sequences)(cpu.kvCache(layout))
      val index = Seq.fill(sequences)(card.memory(2, MemorySize(0, capacity * indexDim)))
      val cpuIndex = Seq.fill(sequences)(cpu.memory(2, MemorySize(0, capacity * indexDim)))
      def plane(s: Int) = DevBuf(index(s).inputs + index(s).inputBytes)
      val history = Seq.fill(sequences)(new Array[Float](capacity * indexDim))
      val keyRows = Seq.fill(sequences)(new Array[Float](capacity * headDim))
      val valueRows = Seq.fill(sequences)(new Array[Float](capacity * headDim))
      val attention = card.nemoOps.get
      val choice = BlockChoice(indexHeads, indexDim, most, block = 1)
      val scale = (1.0 / Math.sqrt(headDim.toDouble)).toFloat
      if prefix > 0 then
        for s <- index.indices do
          val span = Span(0, prefix, 0)
          val k = cached(prefix * headDim, 31L + s)
          val v = cached(prefix * headDim, 37L + s)
          val i = Fixtures.randomVector(prefix * indexDim, 41L + s)
          System.arraycopy(k, 0, keyRows(s), 0, k.length)
          System.arraycopy(v, 0, valueRows(s), 0, v.length)
          cpu.kvStore(reference(s), 0, span, k, v)
          card.kvStore(cache(s), 0, span, upload(card, k), upload(card, v))
          System.arraycopy(i, 0, history(s), 0, i.length)
          cpu.write(cpuIndex(s).inputs(1), i, i.length)
          card.write(plane(s), i, i.length)

      val q = Fixtures.randomVector(rows * heads * headDim, 1L)
      val k = cached(rows * headDim, 2L)
      val v = cached(rows * headDim, 3L)
      val keys = Fixtures.randomVector(rows * indexDim, 4L)
      val queries = Fixtures.randomVector(rows * indexHeads * indexDim, 5L)
      val weights = Fixtures.randomVector(rows * indexHeads, 6L)
      // A tie over the whole prefix excludes the last row's own token.
      java.util.Arrays.fill(weights, (rows - 1) * indexHeads, rows * indexHeads, 0f)
      // The first sparse pair reads the same positions. Later pairs can differ.
      if !exact && prefix >= most && rows >= 2 then java.util.Arrays.fill(weights, 0, 2 * indexHeads, 0f)
      val (dq, dk, dv) = (upload(card, q), upload(card, k), upload(card, v))
      val (di, du, dw) = (upload(card, keys), upload(card, queries), upload(card, weights))
      val chosen = card.alloc(rows * most)
      val out = card.alloc(q.length)
      val expectedIds = Array.fill(rows * most)(-1f)
      val cpuIds = expectedIds.clone()
      val expected = new Array[Float](q.length)
      val processor = new Array[Float](q.length)
      for (s, span) <- spans do
        System.arraycopy(k, span.row0 * headDim, keyRows(s), span.pos0 * headDim, span.n * headDim)
        System.arraycopy(v, span.row0 * headDim, valueRows(s), span.pos0 * headDim, span.n * headDim)
        System.arraycopy(keys, span.row0 * indexDim, history(s), span.pos0 * indexDim, span.n * indexDim)
        for r <- 0 until span.n do
          val row = span.row0 + r
          val best = positions(shape, row, span.pos0 + r + 1, history(s), queries, weights)
          for h <- 0 until heads do
            referenceHead(q, (row * heads + h) * headDim, best, keyRows(s), valueRows(s), headDim, scale, expected)
          best.indices.foreach(j => expectedIds(row * most + j) = best(j).toFloat)
        cpu.kvStore(reference(s), 0, span, k, v)
        cpu.nemoOps.get.choose(keys, queries, weights, cpuIndex(s), span, 1, choice, cpuIds)
        cpu.attendChosen(q, reference(s), 0, span, heads, 1, headDim, scale, cpuIds, choice, processor)
        // Force several pieces even for a short prompt.
        CudaStreams.scoreBytes.withValue(java.lang.Long.valueOf(4L * capacity * 3)) {
          attention.choose(di, du, dw, index(s), span, 1, choice, chosen)
        }
        card.kvStore(cache(s), 0, span, dk, dv)
        card.attendChosen(dq, cache(s), 0, span, heads, 1, headDim, scale, chosen, choice, out)
        val stored = (span.pos0 + span.n) * indexDim
        assert(read(card, plane(s), stored).sameElements(history(s).take(stored)), clues(s, span))

      assertEquals(cpuIds.toSeq, expectedIds.toSeq)
      assertEquals(processor.toSeq, expected.toSeq)
      val actualIds = read(card, chosen, expectedIds.length)
      val mismatch = actualIds.indices.find(i => actualIds(i) != expectedIds(i))
      assertEquals(mismatch, None, clues(shape, mismatch.map(i => (i / most, i % most, actualIds(i), expectedIds(i)))))
      val actual = read(card, out, expected.length)
      val error = Fixtures.relativeError(actual, expected)
      assert(error < 2e-5, clues(shape, error))
    }

  test("causal pieces of two sequences append every index key, including short prefixes, and rewind independently") {
    val runs = Seq(0 -> Span(0, 5, 0), 1 -> Span(5, 3, 0), 0 -> Span(8, 17, 5), 1 -> Span(25, 13, 3),
      0 -> Span(38, 1, 22), 1 -> Span(39, 1, 16), 0 -> Span(40, 3, 10))
    compare(Shape(3, 11, 3, 5, 7), runs, prefix = 0)
  }

  test("16 heads share the selected positions at 2047, 2048 and 2049 visible tokens and in a one-row decode") {
    compare(Shape(16, 256, 4, 128, 2048), Seq(0 -> Span(0, 3, 2046), 0 -> Span(3, 1, 2049)), prefix = 2046)
  }

  test("negative scores, ties across tiles, nearly equal dots, overflow and NaNs have a stable order") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(exact = true)) { card =>
      val choice = BlockChoice(heads = 1, dim = 2, most = 3, block = 1)
      def select(pairs: Seq[(Float, Float)], weight: Float, q: Float = 1f): Seq[Float] =
        val keys = pairs.flatMap((a, b) => Seq(a, b)).toArray
        val index = card.memory(1, MemorySize(0, keys.length))
        card.write(DevBuf(index.inputs), keys, keys.length)
        val ids = card.alloc(3)
        card.nemoOps.get.choose(upload(card, keys.takeRight(2)), upload(card, Array(q, 1f)), upload(card, Array(weight)),
          index, Span(0, 1, pairs.length - 1), 0, choice, ids)
        read(card, ids, 3).toSeq
      val negative = Seq.tabulate(1043)(t => (if t == 788 then 0.5f else if t % 263 == 5 then 1f else 9f) -> 0f)
      assertEquals(select(negative, -1f), Seq(5f, 268f, 788f))
      assertEquals(select(Seq.tabulate(4)(t => 1073741824f -> t.toFloat), 1f), Seq(1f, 2f, 3f))
      assertEquals(select(Seq.tabulate(4)(t => (4f + t.toFloat) -> 0f), 1f, Float.MaxValue), Seq(1f, 2f, 3f))
      assertEquals(select(Seq(Float.NaN -> 0f, 2f -> 0f, Float.NaN -> 0f, -1f -> 0f), 1f), Seq(0f, 1f, 3f))
    }
  }

  test("a small term between cancelling products survives in the main attention score") {
    assume(Fixtures.hasCuda, "needs CUDA")
    for exact <- Seq(true, false) do
      Using.resource(CudaBackend(exact = exact, kvCacheType = KvCacheType.Native)) { card =>
        val choice = BlockChoice(heads = 1, dim = 1, most = 2, block = 1)
        val cache = card.kvCache(KvLayout.dense(2, Seq(256)))
        val q = new Array[Float](512)
        val k = new Array[Float](512)
        val v = new Array[Float](512)
        for d <- Seq(0, 32, 64) do q(256 + d) = 16384f
        k(0) = 32768f
        k(32) = 1f / 1024
        k(64) = -32768f
        v(0) = 1f
        val chosen = upload(card, Array(0f, -1f, 0f, 1f))
        val out = card.alloc(512)
        val span = Span(0, 2, 0)
        card.kvStore(cache, 0, span, upload(card, k), upload(card, v))
        card.attendChosen(upload(card, q), cache, 0, span, 1, 1, 256, 1f / 16, chosen, choice, out)
        val got = read(card, out, 512)
        val score = sumOf(256)(i => q(256 + i).toDouble * k(i)) / 16
        assertEqualsDouble(got(256), 1 / (1 + math.exp(-score)), 1e-6, clues(exact))
        val prefix = card.alloc(4)
        card.nemoOps.get.prefix(span, choice, prefix)
        card.attendChosen(upload(card, q), cache, 0, span, 1, 1, 256, 1f / 16, prefix, choice, out)
        assertEquals(read(card, out, 512).toSeq, got.toSeq)
      }
  }

  test("the signed scores at the cutoff include the inverse square root of the full index width") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CudaBackend(exact = true), java.lang.foreign.Arena.ofConfined()) { (card, arena) =>
      val score = card.setup.kernels.load("nemo_attention.cu").kernel("nemo_scores")
      val queries = upload(card, Array(1f, 0f, 0f, 1f))
      val keys = upload(card, Array(-1f, 1f, 1f, 1f, 2f, 1f, 3f, -2f, 4f, 1f))
      val weights = upload(card, Array(-2f, 1f))
      val scores = card.arena.alloc(5 * 8L)
      score.launch(1, 1, 128)(queries.ptr, keys.ptr, weights.ptr, scores, 0, 4, 2, 2, 2, 5)
      val raw = arena.allocate(5 * 8L, 8)
      card.setup.driver.download(scores, raw)
      val decoded = raw.toArray(java.lang.foreign.ValueLayout.JAVA_LONG).map { key =>
        java.lang.Double.longBitsToDouble(if key < 0 then key ^ Long.MinValue else ~key)
      }
      assertEquals(decoded.toSeq, Seq(0.5, -0.5, -1.5, -3.0, -3.5))
    }
  }

  test("a NemoChonk load includes the attention module before the first pass") {
    import java.nio.file.{Files, StandardCopyOption}
    import scallama.gguf.GgufFile
    import scallama.model.{DenseRequest, ModelConfig}
    val path = Files.createTempFile("nemochonk", ".gguf")
    try
      Using.resource(getClass.getResourceAsStream("/nemochonk/tiny.gguf"))(Files.copy(_, path, StandardCopyOption.REPLACE_EXISTING))
      Using.resource(GgufFile.open(path)) { file =>
        val request = DenseRequest(file, ModelConfig.fromGguf(file), 4, 32, 1)
        val entries = DenseEntries(request, packed = false, None, gather = false, None)
        val files = entries.layers(exact = false, wide = false)
        assert(files.contains(NemoAttention.Source))
        // The fixture's experts are F32, which have no product for pairs of rows.
        assert(!files.exists(_.file == "expert_pairs.cu"), files)
      }
    finally Files.deleteIfExists(path): Unit
  }

  test("the fast scan and the fast tiles each take only what their kernels are written for") {
    val choice = BlockChoice(heads = 4, dim = 128, most = 2048, block = 1)
    assert(NemoAttention.estimates(exact = false, choice))
    assert(!NemoAttention.estimates(exact = true, choice))
    for c <- Seq(choice.copy(heads = 3), choice.copy(dim = 127), choice.copy(most = 1)) do assert(!NemoAttention.estimates(exact = false, c), c)
    val tiles = NemoAttention.Tiles(heads = 16, dim = 256, most = 2048)
    assert(tiles.fits(1f / 16))
    assert(!tiles.fits(1f / 8), "the scale is part of the kernel")
    for t <- Seq(tiles.copy(heads = 8), tiles.copy(dim = 128), tiles.copy(most = 2049)) do assert(!t.fits(1f / 16), t)
  }

  test("the partial sums are bounded however long the prompt is") {
    val tiles = NemoAttention.Tiles(heads = 16, dim = 256, most = 2048)
    assertEquals(tiles.prefix(Span(17, 9, 2046)), 2)
    assertEquals(tiles.prefix(Span(0, 4, 2048)), 0)
    assertEquals(tiles.prefix(Span(0, 512, 0)), 512)
    assertEquals(tiles.count, 128)
    assertEquals(tiles.bytes(512), 8L * 128 * 16 * 260 * 4)
    assertEquals(tiles.copy(most = 33).count, 3)
  }

  test("native attention crosses the full prefix, then decodes with a nonzero row offset") {
    compare(Shape(16, 256, 4, 128, 2048), Seq(0 -> Span(0, 3, 2046), 0 -> Span(3, 1, 2049)), prefix = 2046, exact = false)
  }

  test("native attention shares identical lists and handles differing lists, partial tiles and odd pieces") {
    compare(Shape(16, 256, 4, 128, 33), Seq(0 -> Span(0, 11, 70)), prefix = 70, exact = false)
  }

  test("the fast selector resolves ties spanning the shared buffer and differences smaller than one float ULP") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(kvCacheType = KvCacheType.Native)) { card =>
      val most = 2048
      val choice = BlockChoice(heads = 4, dim = 128, most = most, block = 1)
      val ids = card.alloc(most)
      def select(count: Int, weight: Float, last: Float, first: Float = 2f): Seq[Float] =
        val keys = new Array[Float](count * 128)
        for t <- 0 until count do keys(t * 128) = if t < most - 1 then first else 1f
        keys((count - 1) * 128 + 1) = last
        val q = Array.tabulate(512)(i => if i < 2 then 1f else 0f)
        val index = card.memory(1, MemorySize(0, keys.length))
        card.write(DevBuf(index.inputs), keys, keys.length)
        card.nemoOps.get.choose(upload(card, keys.takeRight(128)), upload(card, q), upload(card, Array(weight, 0f, 0f, 0f)),
          index, Span(0, 1, count - 1), 0, choice, ids)
        read(card, ids, most).toSeq

      val high = (0 until most - 1).map(_.toFloat)
      for count <- Seq(4095, 4096) do
        assertEquals(select(count, 1f, Math.scalb(1f, -25)), high :+ (count - 1).toFloat)
      assertEquals(select(4097, 0f, 0f), high :+ 2047f)
      assertEquals(select(4097, -1f, 0f), (2047 until 4095).map(_.toFloat))
      assertEquals(select(4097, Float.MinPositiveValue, 1f), high :+ 4096f)
      assertEquals(select(4097, 1f, Float.NaN, Float.MaxValue), high :+ 2047f)
    }
  }

  test("a small logit between cancelling products survives when large values amplify its weight") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(kvCacheType = KvCacheType.Native)) { card =>
      val cache = card.kvCache(KvLayout.dense(3, Seq(256)))
      val q = new Array[Float](4096)
      val k = new Array[Float](512)
      val v = new Array[Float](512)
      for i <- 0 until 32 do
        q(i) = 32f
        q(i + 32) = Math.scalb(1f, -20)
        q(i + 64) = 32f
        k(i) = 32f
        k(i + 32) = 32f
        k(i + 64) = -32f
      v(0) = 1024f
      v(256) = -1024f
      card.kvStore(cache, 0, Span(0, 2, 0), upload(card, k), upload(card, v))
      val out = card.alloc(q.length)
      val choice = BlockChoice(heads = 4, dim = 128, most = 2, block = 1)
      card.attendChosen(upload(card, q), cache, 0, Span(0, 1, 2), 16, 1, 256, 1f / 16, upload(card, Array(0f, 1f)), choice, out)
      val score = sumOf(256)(i => q(i).toDouble * k(i)) / 16
      assertEqualsDouble(read(card, out, q.length)(0), 1024 * math.tanh(score / 2), 1e-6)
    }
  }
