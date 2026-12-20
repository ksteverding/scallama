package scallama.cuda

import scala.concurrent.duration.*
import scala.util.Using
import scallama.Fixtures
import scallama.backend.{KvCacheType, KvLayout, RopePairing, Span}

/** Each head has a constant real score. The expected result uses this score and the actual
  * number of visible keys. It exposes a missing sink, one sink per slice, a wrong head,
  * or a ring using physical positions in place of logical positions. Q8 blocks have scale one.
  */
class GptOssSinkSuite extends munit.FunSuite:
  override val munitTimeout = 10.minutes
  for (format, exact, way) <- Seq((KvCacheType.Native, true, "rows"), (KvCacheType.Native, false, "rows"),
      (KvCacheType.Native, false, "kernel"), (KvCacheType.Native, false, "products"),
      (KvCacheType.Q8, false, "rows"), (KvCacheType.Q8, false, "products")) do
    test(s"per-head attention sinks with $format exact=$exact and $way attention") {
      assume(Fixtures.hasCuda, "requires CUDA")
      Using.resource(CudaBackend(exact = exact, kvCacheType = format, attentionBy = Some(way), pagedAttentionBy = Some("direct"))) { b =>
        def upload(values: Array[Float]) =
          val buf = b.alloc(values.length)
          b.write(buf, values, values.length)
          buf
        val sinks = Array(Float.NegativeInfinity, Math.log(71).toFloat, Math.log(1031).toFloat, Float.PositiveInfinity,
          1f, 5f, 9f, 12f)
        val bias = b.weight(Fixtures.f32Tensor("sinks", 1, sinks.length, sinks))
        val history = 2081
        val batch = 13
        val heads = sinks.length
        for dim <- Kernels.Q8HeadDims.toVector.sorted; layoutName <- Seq("dense", "paged", "ring") do
          val window = if layoutName == "ring" then 71 else Int.MaxValue
          val layout = KvLayout.windowed(history + batch, Vector(dim), Vector(window))(_ => batch)
          val cache = if layoutName == "paged" then b.pagedKvCache(layout) else b.kvCache(layout)
          def value(pos: Int, col: Int): Float = if col % 32 == 0 then 127f else ((pos * 7 + col * 3) % 203 - 101).toFloat
          val keys = upload(Array.tabulate((history + batch) * dim)(i => if i % 32 == 0 then 127f else 1f))
          val values = upload(Array.tabulate((history + batch) * dim)(i => value(i / dim, i % dim)))
          for pos <- 0 until history by batch do
            val take = (history - pos).min(batch)
            b.prepareKvAppend(cache, pos, pos + take)
            b.kvStore(cache, 0, Span(pos, take, pos), keys, values)
          // An actual shared prefix makes the second sequence read another slot's pages.
          val active = if layoutName == "paged" then
            val branch = b.pagedKvCache(layout)
            val shared = history / 64 * 64
            b.shareKvPrefix(cache, branch, shared)
            b.prepareKvAppend(branch, shared, history)
            b.kvStore(branch, 0, Span(shared, history - shared, shared), keys, values)
            branch
          else cache
          def score(h: Int) = 2f * (h - 2) + 1f
          val queries = upload(Array.tabulate(batch * heads * dim)(i => if i % dim == 1 then 8f * score(i / dim % heads) else 0f))
          val out = b.alloc(batch * heads * dim)
          b.prepareKvAppend(active, history, history + batch)
          b.kvStore(active, 0, Span(history, batch, history), keys, values)
          for n <- Seq(1, 3, batch) do
            b.attention(queries, active, 0, Span(0, n, history), heads, 1, dim, 0.125f, window, out, Some(bias))
            val got = new Array[Float](n * heads * dim)
            b.read(out, 0, got)
            for t <- 0 until n; h <- 0 until heads do
              val end = history + t + 1
              val start = (end - window).max(0)
              val divisor = end - start + Math.exp(sinks(h).toDouble - score(h))
              for d <- Seq(0, 1, dim - 1) do
                val expected = (start until end).iterator.map(p => value(p, d).toDouble).sum / divisor
                // The native batched product rounds its softmax weights to float16 for cuBLAS.
                assertEqualsDouble(got((t * heads + h) * dim + d), expected, if exact then 0.0002 else 0.12,
                  s"$layoutName $dim row=$t head=$h lane=$d")
      }
    }

  test("two sequences at different positions include each head's sink in a batched decode") {
    assume(Fixtures.hasCuda, "requires CUDA")
    for (format, way) <- Seq((KvCacheType.Native, "rows"), (KvCacheType.Native, "kernel"), (KvCacheType.Q8, "rows")) do
      Using.resource(CudaBackend(kvCacheType = format, attentionBy = Some(way), pagedAttentionBy = Some("direct"))) { b =>
        val counts = Vector(73, 2081)
        val levels = Vector(13f, 71f)
        val sinks = Array(Float.NegativeInfinity, Math.log(128).toFloat, Math.log(2048).toFloat, Float.PositiveInfinity)
        val w = b.weight(Fixtures.f32Tensor("sinks", 1, sinks.length, sinks))
        def upload(xs: Array[Float]) =
          val result = b.alloc(xs.length)
          b.write(result, xs, xs.length)
          result
        for paged <- Seq(false, true); dim <- Seq(32, 64, 256) do
          val heads = sinks.length
          val layout = KvLayout.dense(counts.max, Vector(dim))
          val slots = counts.map(_ => if paged then b.pagedKvCache(layout) else b.kvCache(layout))
          def value(slot: Int, i: Int) = if i % 32 == 0 then 127f else levels(slot)
          for slot <- slots.indices do
            val length = counts(slot) - 1
            b.prepareKvAppend(slots(slot), 0, counts(slot))
            b.kvStore(slots(slot), 0, Span(0, length, 0), upload(new Array[Float](length * dim)),
              upload(Array.tabulate(length * dim)(i => value(slot, i))))
          val runs = slots.indices.map(slot => b.Sequence(slots(slot), Span(slot, 1, counts(slot) - 1), None))
          val size = slots.size * heads * dim
          val out = b.alloc(size)
          b.attend(upload(new Array[Float](size)), upload(new Array[Float](slots.size * dim)),
            upload(Array.tabulate(slots.size * dim)(i => value(i / dim, i % dim))), out, 0, runs, heads, 1, dim,
            Array.fill(dim / 2)(1.0), RopePairing.SplitHalf, None, None, None, 1e-6f, 1f, Int.MaxValue, Some(w))
          val got = new Array[Float](size)
          b.read(out, 0, got)
          for slot <- slots.indices; h <- sinks.indices do
            val expected = levels(slot) * counts(slot) / (counts(slot) + Math.exp(sinks(h).toDouble))
            assertEqualsDouble(got((slot * heads + h) * dim + 1), expected, 0.01, clues(format, way, paged, dim, slot, h))
          slots.foreach(b.releaseKv)
      }
  }

  test("infinite scores share the mass of a positive infinite sink and ignore a disabled sink") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val dim = 128
    val keys = 2049
    val sinks = Array(Float.NegativeInfinity, Float.PositiveInfinity, 0f, 0f)
    val heads = sinks.length
    for (cacheType, exact) <- Seq((KvCacheType.Native, true), (KvCacheType.Native, false), (KvCacheType.Q8, false)) do
      Using.resource(CudaBackend(exact = exact, kvCacheType = cacheType, attentionBy = Some("rows"))) { b =>
        def upload(data: Array[Float]) =
          val buf = b.alloc(data.length)
          b.write(buf, data, data.length)
          buf
        val bias = b.weight(Fixtures.f32Tensor("sinks", 1, heads, sinks))
        // A true positive infinity ties the sink. In the other heads only the FP32 dot overflows.
        val query = Array(-1e37f, Float.PositiveInfinity, -1e37f, 1e37f)
        val q = upload(Array.tabulate(heads * dim)(i => query(i / dim)))
        val k = upload(Array.fill(keys * dim)(127f))
        val v = upload(Array.fill(keys * dim)(254f))
        val out = b.alloc(heads * dim)
        val cache = b.kvCache(KvLayout.windowed(keys, Vector(dim), Vector(Int.MaxValue))(_ => keys))
        b.kvStore(cache, 0, Span(0, keys, 0), k, v)
        for n <- Seq(1, 129, keys) do
          b.attention(q, cache, 0, Span(0, 1, n - 1), heads, 1, dim, 1f, Int.MaxValue, out, Some(bias))
          val got = new Array[Float](heads * dim)
          b.read(out, 0, got)
          val expected = Array(254.0, 254.0 * n / (n + 1), 0.0, 254.0)
          for h <- sinks.indices do
            assertEqualsDouble(got(h * dim), expected(h), 0.0001, clues(cacheType, exact, h, n))
      }
  }
