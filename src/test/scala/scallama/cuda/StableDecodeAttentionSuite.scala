package scallama.cuda

import scallama.Fixtures
import scallama.backend.{KvLayout, RopePairing, Span}
import scala.util.Using

class StableDecodeAttentionSuite extends munit.FunSuite:
  test("forced row attention writes both decode rows when only the batch kernel supports the head width") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val (heads, kvHeads, dim) = (4, 2, 80)
    Using.resource(CudaBackend(attentionBy = Some("rows"))) { gpu =>
      def upload(values: Array[Float]): gpu.Buf =
        val buf = gpu.alloc(values.length)
        gpu.write(buf, values, values.length)
        buf
      val width = kvHeads * dim
      val layout = KvLayout.dense(8, Seq(width))
      val lanes = Vector.tabulate(2)(i => gpu.Sequence(gpu.kvCache(layout), Span(i, 1, 0), None))
      val q = upload(new Array[Float](2 * heads * dim))
      val k = upload(new Array[Float](2 * width))
      val v = upload(Array.tabulate(2 * width)(i => 1f + i / width))
      val got = Array.fill(2 * heads * dim)(Float.NaN)
      val out = upload(got)
      gpu.attend(q, k, v, out, 0, lanes, heads, kvHeads, dim, Array.fill(dim / 2)(1.0), RopePairing.SplitHalf,
        None, None, None, 1e-6f, 1f, Int.MaxValue)
      gpu.read(out, 0, got)
      // At position zero each query sees exactly its own value.
      assertEquals(got.indices.find(i => got(i) != 1f + i / (heads * dim)), None)
    }
  }

  test("under a forced products route, independent decode rows read their caches by products") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val (heads, kvHeads, dim) = (16, 8, 128)
    val width = kvHeads * dim
    val frequencies = Array.tabulate(dim / 2)(i => math.pow(1000000.0, -2.0 * i / dim))
    val positions = Vector(65, 89)
    Using.resource(CudaBackend(attentionBy = Some("products"))) { gpu =>
      def upload(values: Array[Float]): gpu.Buf =
        val buf = gpu.alloc(values.length)
        gpu.write(buf, values, values.length)
        buf
      val layout = KvLayout.dense(positions.max + 1, Seq(width))
      def evaluate(together: Boolean): Array[Int] =
        val lanes = positions.zipWithIndex.map { (pos, i) =>
          val cache = gpu.kvCache(layout)
          gpu.kvStore(cache, 0, Span(0, pos, 0), upload(Fixtures.randomVector(pos * width, 51 + i)), upload(Fixtures.randomVector(pos * width, 81 + i)))
          gpu.Sequence(cache, Span(i, 1, pos), None)
        }
        val n = lanes.size
        val q = upload(Fixtures.randomVector(n * heads * dim, 27))
        val k = upload(Fixtures.randomVector(n * width, 29))
        val v = upload(Fixtures.randomVector(n * width, 31))
        val out = upload(Array.fill(n * heads * dim)(Float.NaN))
        def attend(sequences: Seq[gpu.Sequence]): Unit =
          gpu.attend(q, k, v, out, 0, sequences, heads, kvHeads, dim, frequencies, RopePairing.SplitHalf,
            None, None, None, 1e-6f, (1.0 / math.sqrt(dim)).toFloat, Int.MaxValue)
        // Outside stable decoding: consecutive single rows are eligible for the joint read.
        if together then attend(lanes) else lanes.foreach(s => attend(Seq(s)))
        val result = new Array[Float](n * heads * dim)
        gpu.read(out, 0, result)
        result.map(java.lang.Float.floatToRawIntBits)
      val isolated = evaluate(false)
      val joined = evaluate(true)
      assertEquals(joined.indices.find(i => joined(i) != isolated(i)), None)
    }
  }

  test("joint query and KV preparation with stable attention preserves each sequence's FP16 decode row") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val heads = 16
    val kvHeads = 8
    val dim = 128
    val width = kvHeads * dim
    val frequencies = Array.tabulate(dim / 2)(i => math.pow(1000000.0, -2.0 * i / dim))
    for route <- Seq("kernel", "rows") do
      Using.resource(CudaBackend(attentionBy = Some(route))) { gpu =>
        def upload(values: Array[Float]): gpu.Buf =
          val buf = gpu.alloc(values.length)
          gpu.write(buf, values, values.length)
          buf
        val gain = gpu.weight(Fixtures.f32Tensor("gain", 1, dim, Array.tabulate(dim)(i => 1f + (i % 7) / 20f)))
        for positions <- Seq(Vector(65, 89), Vector(260, 106, 599)) do
          val layout = KvLayout.dense(positions.max + 1, Seq(width))
          def evaluate(together: Boolean): Array[Int] =
            val lanes = positions.zipWithIndex.map { (pos, i) =>
              val cache = gpu.kvCache(layout)
              val keys = upload(Fixtures.randomVector(pos * width, 51 + i))
              val values = upload(Fixtures.randomVector(pos * width, 81 + i))
              gpu.kvStore(cache, 0, Span(0, pos, 0), keys, values)
              gpu.Sequence(cache, Span(i, 1, pos), None)
            }
            val n = lanes.size
            val q = upload(Fixtures.randomVector(n * heads * dim, 27))
            val k = upload(Fixtures.randomVector(n * width, 29))
            val v = upload(Fixtures.randomVector(n * width, 31))
            val out = upload(Array.fill(n * heads * dim)(Float.NaN))
            def attend(sequences: Seq[gpu.Sequence]): Unit =
              gpu.attend(q, k, v, out, 0, sequences, heads, kvHeads, dim, frequencies, RopePairing.SplitHalf,
                Some(gain), Some(gain), None, 1e-6f, (1.0 / math.sqrt(dim)).toFloat, Int.MaxValue)
            gpu.stableDecode {
              if together then attend(lanes) else lanes.foreach(s => attend(Seq(s)))
            }
            val result = new Array[Float](n * heads * dim)
            gpu.read(out, 0, result)
            assert(result.forall(_.isFinite))
            result.map(java.lang.Float.floatToRawIntBits)
          val isolated = evaluate(false)
          val joined = evaluate(true)
          assertEquals(joined.indices.find(i => joined(i) != isolated(i)), None, clues(route, positions))
      }
  }

  test("a value beyond float16 range after a causal edge does not reach an earlier row through batched products") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val (heads, kvHeads, dim) = (2, 1, 128)
    val width = kvHeads * dim
    val frequencies = Array.tabulate(dim / 2)(i => math.pow(10000.0, -2.0 * i / dim))
    Using.resource(CudaBackend(attentionBy = Some("products"))) { gpu =>
      def upload(values: Array[Float]): gpu.Buf =
        val buf = gpu.alloc(values.length)
        gpu.write(buf, values, values.length)
        buf
      val cache = gpu.kvCache(KvLayout.dense(8, Seq(width)))
      val q = upload(Fixtures.randomVector(2 * heads * dim, 27))
      val k = upload(Fixtures.randomVector(2 * width, 29))
      // The first row's values are all one; one value of the second row is beyond 65,504.
      val v = upload(Array.tabulate(2 * width)(i => if i == width then 70000f else 1f))
      val out = upload(Array.fill(2 * heads * dim)(Float.NaN))
      gpu.attend(q, k, v, out, 0, Seq(gpu.Sequence(cache, Span(0, 2, 0), None)), heads, kvHeads, dim, frequencies,
        RopePairing.SplitHalf, None, None, None, 1e-6f, (1.0 / math.sqrt(dim)).toFloat, Int.MaxValue)
      val first = new Array[Float](heads * dim)
      gpu.read(out, 0, first)
      // The first row sees only its own position, so it returns its own values.
      assert(first.forall(x => math.abs(x - 1f) < 1e-3), clues(first.take(4).toSeq))
    }
  }

  test("queries beyond float16 range stay finite in fused attention across padded chunks") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val frequencies = Array.tabulate(256)(i => math.pow(10000.0, -2.0 * i / 512))
    Using.resource(CudaBackend(attentionBy = Some("kernel"))) { gpu =>
      def upload(values: Array[Float]): gpu.Buf =
        val buf = gpu.alloc(values.length)
        gpu.write(buf, values, values.length)
        buf
      for dim <- Seq(64, 128, 256, 512) do
        val (heads, kvHeads) = (2, 1)
        val width = kvHeads * dim
        val cache = gpu.kvCache(KvLayout.dense(8, Seq(width)))
        // Scaled query component exceeds FP16 max (65,504); remaining chunk keys are zero-padded.
        val q = upload(Array.tabulate(2 * heads * dim)(i => if i % dim == 0 then 1e6f else 0f))
        val k = upload(Array.fill(2 * width)(0f))
        val v = upload(Array.fill(2 * width)(1f))
        val out = upload(Array.fill(2 * heads * dim)(Float.NaN))
        gpu.attend(q, k, v, out, 0, Seq(gpu.Sequence(cache, Span(0, 2, 0), None)), heads, kvHeads, dim, frequencies.take(dim / 2),
          RopePairing.SplitHalf, None, None, None, 1e-6f, 1f, Int.MaxValue)
        val got = new Array[Float](2 * heads * dim)
        gpu.read(out, 0, got)
        assert(got.forall(x => x.isFinite && math.abs(x - 1f) < 1e-3), clues(dim, got.take(4).toSeq))
    }
  }

  test("encoder values beyond float16 range do not turn padded positions into NaN") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend()) { gpu =>
      def upload(values: Array[Float]): gpu.Buf =
        val buf = gpu.alloc(values.length)
        gpu.write(buf, values, values.length)
        buf
      for dim <- Seq(32, 64) do
        val n = 5 // not a multiple of CHUNK (32), so the tile contains zero-padded weights
        val q = upload(Array.fill(n * dim)(0f))
        val k = upload(Array.fill(n * dim)(0f))
        val v = upload(Array.tabulate(n * dim)(i => if i == 0 then 70000f else 1f))
        val out = upload(Array.fill(n * dim)(Float.NaN))
        gpu.encoderAttention(q, k, v, Seq(Span(0, n, 0, causal = false)), 1, dim, 1f, out)
        val got = new Array[Float](n * dim)
        gpu.read(out, 0, got)
        assert(got.forall(_.isFinite), clues(dim, got.take(4).toSeq))
    }
  }

  test("infinite attention scores stay finite across FP16 attention routes") {
    assume(Fixtures.hasCuda, "needs CUDA")
    for (route, dim) <- Seq("rows" -> 128, "rows" -> 48, "products" -> 128) do
      Using.resource(CudaBackend(attentionBy = Some(route))) { gpu =>
        def upload(values: Array[Float]): gpu.Buf =
          val buf = gpu.alloc(values.length)
          gpu.write(buf, values, values.length)
          buf
        val (heads, kvHeads, n) = (2, 1, 70) // crosses ONCE_MAXP (64) to exercise attention_merge too
        val width = kvHeads * dim
        val cache = gpu.kvCache(KvLayout.dense(n, Seq(width)))
        val k = upload(Array.tabulate(n * width)(i => if i / width == n - 1 then 65504f else 0f))
        val v = upload(Array.tabulate(n * width)(i => if i / width == n - 1 then 3f else 1f))
        gpu.kvStore(cache, 0, Span(0, n, 0), k, v)
        val q = upload(Array.fill(heads * dim)(1e35f))
        val out = upload(Array.fill(heads * dim)(Float.NaN))
        gpu.attention(q, cache, 0, Span(0, 1, n - 1), heads, kvHeads, dim, 1f, Int.MaxValue, out)
        val got = new Array[Float](heads * dim)
        gpu.read(out, 0, got)
        assert(got.forall(x => x.isFinite && math.abs(x - 3f) < 1e-2), clues(route, dim, got.take(4).toSeq))
      }
  }

  test("80- and 96-wide heads match the CPU reference in fused and row-by-row routes, plain and paged") {
    assume(Fixtures.hasCuda, "needs CUDA")
    import scallama.backend.CpuBackend
    val cpu = CpuBackend()
    for (heads, kvHeads, dim, route) <- Seq((4, 2, 80, "kernel"), (4, 4, 96, "kernel"), (4, 4, 96, "rows"), (8, 2, 96, "rows")) do
      val (pos0, n, window) = (70, if route == "kernel" then 35 else 1, 90)
      val width = kvHeads * dim
      val historyK = Fixtures.randomVector((pos0 + n) * width, 31 + dim)
      val historyV = Fixtures.randomVector((pos0 + n) * width, 41 + dim)
      val queries = Fixtures.randomVector(n * heads * dim, 51 + dim)
      val scale = (1.0 / math.sqrt(dim)).toFloat
      val cpuCache = cpu.kvCache(KvLayout.dense(pos0 + n, Seq(width)))
      cpu.kvStore(cpuCache, 0, Span(0, pos0 + n, 0), historyK, historyV)
      val expected = new Array[Float](n * heads * dim)
      cpu.attention(queries, cpuCache, 0, Span(0, n, pos0), heads, kvHeads, dim, scale, window, expected)

      Using.resource(CudaBackend(attentionBy = Some(route))) { gpu =>
        def upload(values: Array[Float]): gpu.Buf =
          val buf = gpu.alloc(values.length)
          gpu.write(buf, values, values.length)
          buf
        for paged <- Seq(false, true) do
          val layout = KvLayout.dense(pos0 + n, Seq(width))
          val cache = if paged then gpu.pagedKvCache(layout) else gpu.kvCache(layout)
          if paged then gpu.prepareKvAppend(cache, 0, pos0 + n)
          gpu.kvStore(cache, 0, Span(0, pos0 + n, 0), upload(historyK), upload(historyV))
          val out = upload(Array.fill(n * heads * dim)(Float.NaN))
          gpu.attention(upload(queries), cache, 0, Span(0, n, pos0), heads, kvHeads, dim, scale, window, out)
          val got = new Array[Float](n * heads * dim)
          gpu.read(out, 0, got)
          val err = Fixtures.relativeError(got, expected)
          assert(err < 2e-3, clues(heads, kvHeads, dim, route, paged, err))
      }
  }

  test("negative-max queries with zero keys and negative-infinite scores stay finite across FP16 routes") {
    assume(Fixtures.hasCuda, "needs CUDA")
    // Single-slice zero-key dot with -Float.MaxValue must stay finite (0 beats -MaxValue).
    Using.resource(CudaBackend(attentionBy = Some("rows"))) { gpu =>
      def upload(values: Array[Float]): gpu.Buf =
        val buf = gpu.alloc(values.length)
        gpu.write(buf, values, values.length)
        buf
      val (dim, n) = (64, 4)
      val cache = gpu.kvCache(KvLayout.dense(n, Seq(dim)))
      val k = upload(Array.tabulate(n * dim)(i => if i == 0 then 0f else if i % dim == 0 then 1f else 0f))
      val v = upload(Array.tabulate(n * dim)(i => if i / dim == 0 then 2f else 5f))
      gpu.kvStore(cache, 0, Span(0, n, 0), k, v)
      val q = upload(Array.tabulate(dim)(i => if i == 0 then -Float.MaxValue else 0f))
      val out = upload(Array.fill(dim)(Float.NaN))
      gpu.attention(q, cache, 0, Span(0, 1, n - 1), 1, 1, dim, 1f, Int.MaxValue, out)
      val got = new Array[Float](dim)
      gpu.read(out, 0, got)
      assert(got.forall(x => x.isFinite && math.abs(x - 2f) < 1e-3), clues(got.take(4).toSeq))
    }
    // All-(-Inf) scores across multiple slices and routes return the uniform mean without NaN.
    for (route, dim) <- Seq("rows" -> 64, "rows" -> 48, "products" -> 64) do
      Using.resource(CudaBackend(attentionBy = Some(route))) { gpu =>
        def upload(values: Array[Float]): gpu.Buf =
          val buf = gpu.alloc(values.length)
          gpu.write(buf, values, values.length)
          buf
        val n = 70
        val cache = gpu.kvCache(KvLayout.dense(n, Seq(dim)))
        val k = upload(Array.tabulate(n * dim)(i => if i % dim == 0 then 2f else 0f))
        val v = upload(Array.fill(n * dim)(1f))
        gpu.kvStore(cache, 0, Span(0, n, 0), k, v)
        val q = upload(Array.tabulate(dim)(i => if i == 0 then -Float.MaxValue else 0f))
        val out = upload(Array.fill(dim)(Float.NaN))
        gpu.attention(q, cache, 0, Span(0, 1, n - 1), 1, 1, dim, 1f, Int.MaxValue, out)
        val got = new Array[Float](dim)
        gpu.read(out, 0, got)
        assert(got.forall(x => x.isFinite && math.abs(x - 1f) < 1e-3), clues(route, dim, got.take(4).toSeq))
      }
  }

  test("striped attention keeps the reduction order when other query rows join the pass") {
    assume(Fixtures.hasCuda, "needs CUDA")
    import java.lang.Float.{float16ToFloat, floatToFloat16}
    val heads = 4
    val kvHeads = 2
    val start = 8
    val batch = 8
    Using.resources(CudaBackend(attentionBy = Some("rows")), scallama.backend.CpuBackend()) { (gpu, cpu) =>
      def upload(data: Array[Float]): gpu.Buf =
        val buf = gpu.alloc(data.length)
        gpu.write(buf, data, data.length)
        buf
      for dim <- Seq(48, 1, 7, 15, 16, 31, 32, 33, 80, 641, 1024) do
        val width = kvHeads * dim
        val count = start + batch
        val cache = gpu.kvCache(KvLayout.dense(count, Seq(width)))
        val reference = cpu.kvCache(count, Seq(width))
        def halves(seed: Long) = Fixtures.randomVector(count * width, seed).map(x => float16ToFloat(floatToFloat16(x)))
        val k = halves(17)
        val v = halves(31)
        gpu.kvStore(cache, 0, Span(0, count, 0), upload(k), upload(v))
        cpu.kvStore(reference, 0, Span(0, count, 0), k, v)
        val queries = Fixtures.randomVector(batch * heads * dim, 47)
        val q = upload(queries)
        val out = gpu.alloc(queries.length)
        val scale = (1.0 / Math.sqrt(dim)).toFloat
        def run(n: Int, window: Int): Array[Float] =
          val result = Array.fill(n * heads * dim)(Float.NaN)
          gpu.write(out, result, result.length)
          gpu.attention(q, cache, 0, Span(0, n, start), heads, kvHeads, dim, scale, window, out)
          gpu.read(out, 0, result)
          result
        for window <- Seq(Int.MaxValue, 5) do
          val expected = new Array[Float](queries.length)
          cpu.attention(queries, reference, 0, Span(0, batch, start), heads, kvHeads, dim, scale, window, expected)
          val all = run(batch, window)
          assert(Fixtures.relativeError(all, expected) < 2e-5, clues(dim, window))
          assert(java.util.Arrays.equals(run(1, window), all.take(heads * dim)), clues(dim, window))
    }
  }

  test("striped attention replays across eight-position boundaries without a miss") {
    assume(Fixtures.hasCuda, "needs CUDA")
    assume(!sys.env.get("SCALLAMA_FORESIGHT").contains("0"), "requires graph replay")
    val dim = 48
    val n = 97
    val window = 33
    Using.resource(CudaBackend(attentionBy = Some("rows"), foresight = true)) { gpu =>
      val cache = gpu.kvCache(n, Seq(dim))
      val zero = gpu.alloc(n * dim)
      val values = gpu.alloc(n * dim)
      val out = gpu.alloc(dim)
      gpu.write(zero, new Array[Float](n * dim), n * dim)
      gpu.write(values, Array.tabulate(n * dim)(i => (i / dim).toFloat), n * dim)
      gpu.kvStore(cache, 0, Span(0, n, 0), zero, values)
      val result = new Array[Float](dim)
      for pos <- 0 until n do
        gpu.foreseen("striped", Seq(cache -> pos), () => ()) {
          gpu.attention(zero, cache, 0, Span(0, 1, pos), 1, 1, dim, 1f, window, out)
          gpu.read(out, 0, result)
        }
        val first = (pos + 1 - window).max(0)
        assertEqualsDouble(result.head, (pos + first) / 2.0, 1e-5, clues(pos))
      val seen = gpu.foreseenPasses.get
      assert(seen.launched > n / 2, clues(seen.launched))
      assertEquals(seen.repeated, 0L)
    }
  }
