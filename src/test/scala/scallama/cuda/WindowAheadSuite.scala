package scallama.cuda

import scallama.Fixtures
import scallama.backend.{KvCacheType, KvLayout, RopePairing, Span}
import scala.util.Using

class WindowAheadSuite extends munit.FunSuite:
  private val steps = 171
  private val dim = 64
  private val heads = 2
  private val windows = Vector(37, Int.MaxValue, 60)
  private val layout = KvLayout.windowed(steps, windows.map(_ => dim), windows)(_ => 13)
  private val frequencies = Array.tabulate(dim / 2)(i => math.pow(10000, -2.0 * i / dim))

  // The first layer wraps after 49 tokens. The others have different strides
  // and share its allocation, so a predicted write across a seam would change them.
  private def run(b: CudaBackend, slots: Int): (Seq[Seq[Float]], Long) =
    val caches = Vector.fill(slots)(b.kvCache(layout))
    val (q, k, v, out) = (b.alloc(slots * heads * dim), b.alloc(slots * dim), b.alloc(slots * dim), b.alloc(slots * heads * dim))
    val result = new Array[Float](slots * heads * dim)
    def write(at: Int): Unit =
      b.write(q, Fixtures.randomVector(slots * heads * dim, 10 * at + 7), slots * heads * dim)
      b.write(k, Fixtures.randomVector(slots * dim, 10 * at + 8), slots * dim)
      b.write(v, Fixtures.randomVector(slots * dim, 10 * at + 9), slots * dim)
    // Rewind across a seam, while the whole next window is still present.
    // For two sequences only one reaches the seam on the first walk.
    val positions = (0 until 52) ++ (layout.rewindFloor(52) until steps)
    val rows = positions.zipWithIndex.map { (at, pass) =>
      val offsets = caches.indices.map(i => if i == 0 || at < 8 then at else at - 5)
      val before = b.foreseenPasses.get
      val history = b.foreseen("rings", caches.zip(offsets), () => ()) {
        write(pass)
        val sequences = caches.indices.map(i => b.Sequence(caches(i), Span(i, 1, offsets(i)), None))
        for layer <- windows.indices do
          b.attend(q, k, v, out, layer, sequences, heads, 1, dim, frequencies, RopePairing.SplitHalf,
            None, None, None, 1e-6f, 0.125f, windows(layer))
          b.copy(out, 0, q, 0, result.length)
        b.read(q, 0, result)
        result.toVector
      }
      val seam = offsets.exists(p => p > 0 && layout.layers.exists(l => p % l.capacity == 0))
      if seam then assertEquals(b.foreseenPasses.get.launched, before.launched, clues(offsets))
      // The first visible key wraps independently of the write. Its
      // physical address can change discontinuously within a prediction.
      val readSeam = offsets.exists(p => layout.layers.exists(l => p >= l.capacity && l.slot(p + 1 - l.window) == 0))
      if readSeam then assertEquals(b.foreseenPasses.get.repeated, before.repeated, clues(offsets))
      history
    }
    (rows, b.foreseenPasses.get.launched)

  for way <- Seq("rows", "kernel") do
    test(s"$way reads exactly the visible window across turns and prompt chunks") {
      assume(Fixtures.hasCuda, "needs CUDA")
      Using.resource(CudaBackend(kvCacheType = KvCacheType.Native, attentionBy = Some(way))) { b =>
        val window = 37
        // 80-wide heads take the striped fallback for rows. 19 queries split
        // into chunks. With just one query the ring is exactly the window.
        for d <- Seq(64, 80); n <- Seq(1, 19) do
          val ring = KvLayout.windowed(384, Vector(d), Vector(window))(_ => n)
          val capacity = ring.layers.head.capacity
          val cache = b.kvCache(ring)
          def upload(values: Array[Float]): b.Buf =
            val buf = b.alloc(values.length)
            b.write(buf, values, values.length)
            buf
          val keys = upload(new Array[Float](capacity * d))
          val width = heads * d
          val q = upload(new Array[Float]((n + 2) * width))
          val out = b.alloc((n + 2) * width)
          for end <- Seq(2 * capacity + 5, 3 * capacity, 4 * capacity + window) do
            val start = end - capacity
            val values = upload(Array.tabulate(capacity * d)(i => (start + i / d + 1).toFloat))
            b.kvStore(cache, 0, Span(0, capacity, start), keys, values)
            for text <- Seq(false, true) if !text || way == "kernel" do
              val span = Span(2, n, end - n, causal = !text, textEnd = Option.when(text)(end))
              b.attention(q, cache, 0, span, heads, 1, d, 0.125f, window, out)
              val actual = new Array[Float](n * width)
              b.read(out, 2 * width, actual)
              // All scores are zero. The result is the average physical
              // value of the visible logical positions, numbered from one.
              for row <- 0 until n do
                val expected = (span.firstKey(row, window) + 1 + span.untilKey(row, window)) * 0.5f
                val error = (0 until width).map(i => Math.abs(actual(row * width + i) - expected)).max
                // Products store the weights in half precision: 19 keys of weight 1/19 sum to 1.00021.
                assert(error < (0.02f max 1e-3f * expected), clues(d, n, end, text, row, expected, error))
      }
    }

  test("a direct read cannot request rows that have already been overwritten") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(kvCacheType = KvCacheType.Native, attentionBy = Some("rows"))) { b =>
      val cache = b.kvCache(layout)
      val q = b.alloc(heads * dim)
      val out = b.alloc(heads * dim)
      val end = layout.layers.head.capacity
      val failure = intercept[IllegalArgumentException] {
        b.attention(q, cache, 0, Span(0, 1, end), heads, 1, dim, 0.125f, Int.MaxValue, out)
      }
      assert(failure.getMessage.contains(s"needs ${end + 1} cached rows"))
    }
  }

  for (format, exact, way) <- Seq(
      (KvCacheType.Native, false, "rows"), (KvCacheType.Native, false, "kernel"),
      (KvCacheType.Native, true, "rows"), (KvCacheType.Q8, false, "rows"),
  ) do
    test(s"$format, exact=$exact, $way replays between the write seams of every slot and layer") {
      assume(Fixtures.hasCuda, "needs CUDA")
      assume(!sys.env.get("SCALLAMA_FORESIGHT").contains("0"), "requires graph replay")
      def stepped(early: Boolean) = Using.resource(CudaBackend(exact = exact, kvCacheType = format, foresight = early, attentionBy = Some(way))) { b =>
        Seq(1, 2).map { slots =>
          val before = b.foreseenPasses.get.launched
          val (answers, ahead) = run(b, slots)
          (answers, ahead - before)
        }
      }
      for ((early, count), (plain, none)) <- stepped(true).zip(stepped(false)) do
        assertEquals(none, 0L)
        for ((a, e), pos) <- early.zip(plain).zipWithIndex do assertEquals(a, e, clues(pos))
        // With replay stopping at the first wrap there would be at most 58.
        // A float32 cache still gathers rows, which interrupts replay.
        assert(count >= (if exact then 24 else 75), clues(count))
    }
