package scallama.cuda

import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import scallama.{Fixtures, MadeUpGguf}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.{AxisPositions, Backend, CpuBackend, KvCacheType, KvLayout, KvOut, RopePairing, Rotation, Span}
import scallama.model.{Input, Transformer}
import scala.collection.mutable.ArrayBuffer
import scala.util.Using

class CudaPagedKvSuite extends CudaKvFixture:
  for (format, exact) <- Seq((KvCacheType.Auto, true), (KvCacheType.Auto, false), (KvCacheType.Q8, false)) do
    test(s"CUDA $format exact=$exact shares whole pages, isolates rewrites and matches dense attention") {
      assume(Fixtures.hasCuda, "needs CUDA")
      Using.resource(CudaBackend(exact = exact, kvCacheType = format, attentionBy = Some("rows"))) { b =>
        val widths = Vector(32, 0, 48)
        val layout = KvLayout.dense(192, widths)
        val pageBytes = 2L * 64 * (if format == KvCacheType.Q8 then 34 + 68 else widths.sum * (if exact then 4 else 2))
        val source = b.pagedKvCache(layout)
        val branch = b.pagedKvCache(layout)
        val original = b.kvCache(layout)
        val rewritten = b.kvCache(layout)
        val slots = Seq(source, branch, source)
        def upload(a: Array[Float]): b.Buf =
          val buf = b.alloc(a.length)
          b.write(buf, a, a.length)
          buf

        def store(caches: Seq[b.KvCache], from: Int, end: Int, seed: Int): Unit =
          val span = Span(2, end - from, from)
          caches.foreach(b.prepareKvAppend(_, from, end))
          for layer <- Seq(0, 2) do
            val size = (span.row0 + span.n) * widths(layer)
            val k = upload(Fixtures.randomVector(size, seed + layer))
            val v = upload(Fixtures.randomVector(size, seed + layer + 1))
            caches.foreach(b.kvStore(_, layer, span, k, v))

        def compare(cache: b.KvCache, reference: b.KvCache, position: Int, rows: Int): Unit =
          for layer <- Seq(0, 2) do
            val dim = widths(layer)
            val heads = 2
            val span = Span(1, rows, position)
            val elems = (rows + 2) * heads * dim
            val q = upload(Fixtures.randomVector(elems, position + layer))
            def result(c: b.KvCache) =
              val a = Array.fill(elems)(-17f)
              val out = upload(a)
              b.attention(q, c, layer, span, heads, 1, dim, 0.17f, Int.MaxValue, out)
              b.read(out, 0, a)
              a
            val expected = result(reference)
            val actual = result(cache)
            assert(actual.sameElements(expected), clues(layer, span, Fixtures.relativeError(actual, expected)))

        assert(b.supportsPagedKv)
        assertEquals(b.physicalKvBytes(slots), 0L)
        intercept[IllegalArgumentException](b.pagedKvCache(KvLayout.windowed(192, widths, Vector.fill(3)(8))(_ => 1)))
        store(Seq(source, original, rewritten), 0, 133, 17)
        assertEquals(b.physicalKvBytes(slots), 3 * pageBytes)
        compare(source, original, 59, 1)  // a direct view within the first page
        compare(source, original, 62, 6)  // prefill across two pages
        compare(source, original, 132, 1) // supported and unsupported direct Q8 head widths
        b.prepareKvAppend(branch, 0, 1)
        b.shareKvPrefix(source, branch, 128)
        val row = upload(Fixtures.randomVector(widths.head * 2, 407))
        // Neither a borrowed page nor a spare row of the final page is writable.
        intercept[IllegalArgumentException](b.kvStore(source, 0, Span(0, 2, 127), row, row))
        intercept[IllegalArgumentException](b.kvStore(source, 0, Span(0, 1, 133), row, row))
        compare(branch, original, 127, 1)
        assertEquals(b.physicalKvBytes(slots), 3 * pageBytes)
        assertEquals(b.physicalKvBytes(slots ++ Seq(original, original)), 6 * pageBytes)
        compare(branch, original, 127, 1) // upload the shared mapping before it is replaced
        b.truncateKv(branch, 70)
        store(Seq(branch, rewritten), 70, 76, 123)
        assertEquals(b.physicalKvBytes(slots), 4 * pageBytes)
        compare(branch, rewritten, 70, 6)
        compare(source, original, 75, 1)
        b.truncateKv(source, 0)
        assertEquals(b.physicalKvBytes(slots), 2 * pageBytes)
        compare(branch, rewritten, 75, 1)
        b.truncateKv(branch, 0)
        assertEquals(b.physicalKvBytes(slots), 0L)
      }
    }

    test(s"CUDA $format exact=$exact matches dense fused prefill and multi-sequence decode over a page boundary") {
      assume(Fixtures.hasCuda, "needs CUDA")
      Using.resource(CudaBackend(exact = exact, kvCacheType = format, attentionBy = Some("rows"))) { b =>
        val heads = 4
        val kvHeads = 2
        val dim = 32
        val width = kvHeads * dim
        val layout = KvLayout.dense(192, Seq(16, width))
        val paged = Vector.fill(2)(b.pagedKvCache(layout))
        val dense = Vector.fill(2)(b.kvCache(layout))
        val frequencies = Array.tabulate(dim / 2)(i => Math.pow(10000.0, -2.0 * i / dim))
        val norm = Some(b.weight(Fixtures.f32Tensor("gain", 1, dim, Array.tabulate(dim)(i => 1f + i * 0.01f))))
        def upload(a: Array[Float]): b.Buf =
          val buf = b.alloc(a.length)
          b.write(buf, a, a.length)
          buf

        val spans = Vector(Span(1, 4, 62), Span(5, 3, 63))
        for ((span, i), (cache, ref)) <- spans.zipWithIndex.zip(paged.zip(dense)) do
          val k = upload(Fixtures.randomVector(span.pos0 * width, 22 + i))
          val v = upload(Fixtures.randomVector(span.pos0 * width, 51 + i))
          b.prepareKvAppend(cache, 0, span.pos0)
          Seq(cache, ref).foreach(b.kvStore(_, 1, Span(0, span.pos0, 0), k, v))

        def compare(pass: Seq[Span], multiaxis: Boolean): Unit =
          val rows = pass.last.row0 + pass.last.n + 1
          val q = Fixtures.randomVector(rows * heads * dim, 51)
          val k = Fixtures.randomVector(rows * width, 94)
          val v = Fixtures.randomVector(rows * width, 142)
          val axes = Array.tabulate(dim / 2)(i => i % 3)
          val places = pass.map(s => Option.when(multiaxis)(AxisPositions(Array.tabulate(3 * s.n)(i => 7 * i + s.pos0), axes)))
          def result(caches: Seq[b.KvCache], together: Boolean) =
            val seqs = caches.indices.map { i =>
              val span = pass(i)
              b.prepareKvAppend(caches(i), span.pos0, span.pos0 + span.n)
              b.Sequence(caches(i), span, places(i))
            }
            val (queries, keys, values) = (upload(q), upload(k), upload(v))
            val a = Array.fill(q.length)(-11f)
            val out = upload(a)
            for group <- (if together then Seq(seqs) else seqs.map(Seq(_))) do
              b.attend(queries, keys, values, out, 1, group, heads, kvHeads, dim, frequencies, RopePairing.SplitHalf,
                norm, norm, norm, 1e-6f, 0.14f, Int.MaxValue)
            b.read(out, 0, a)
            a
          val expected = result(dense, together = false)
          val actual = result(paged, together = true)
          assert(actual.sameElements(expected), clues(pass, Fixtures.relativeError(actual, expected)))

        compare(spans, multiaxis = true)
        compare(spans.zipWithIndex.map((s, i) => Span(1 + i, 1, s.pos0 + s.n)), multiaxis = false)

        // An unreserved second span must be rejected before even the first is written.
        val held = b.pagedKvCache(layout)
        b.shareKvPrefix(paged.last, held, 64)
        def firstPage(): Array[Int] =
          val page = paged.head.paging.get.table(0)
          val words = new Array[Int]((page.bytes / 4).toInt)
          b.setup.driver.download(page.base, words)
          words
        val before = firstPage()
        val rows = paged.indices.map(i => b.Sequence(paged(i), Span(i, 1, 63), None))
        val q = upload(Fixtures.randomVector(2 * heads * dim, 111))
        val k = upload(Fixtures.randomVector(2 * width, 222))
        val v = upload(Fixtures.randomVector(2 * width, 333))
        intercept[IllegalArgumentException] {
          b.attend(q, k, v, b.alloc(2 * heads * dim), 1, rows, heads, kvHeads, dim, frequencies,
            RopePairing.SplitHalf, norm, norm, norm, 1e-6f, 0.14f, Int.MaxValue)
        }
        assert(before.sameElements(firstPage()), "the earlier sequence changed before rejection")
      }
    }

    test(s"CUDA $format exact=$exact preserves the unpaired scalar of odd-width heads in dense and paged attention") {
      assume(Fixtures.hasCuda, "needs CUDA")
      val dim = 33
      val heads = 2
      val span = Span(1, 65, 0)
      val layout = KvLayout.dense(96, Seq(dim))
      val freq = Array.fill(dim / 2)(0.125)
      val gain = Fixtures.f32Tensor("gain", 1, dim, Array.tabulate(dim)(d => if d == dim - 1 then 1.5f else 1f))
      // The paired component rotates. The final component dominates the RMS norm and scores,
      // and its sign distinguishes different rows of K and V.
      def projection(count: Int, tail: Float, period: Int): Array[Float] =
        Array.tabulate((span.row0 + span.n) * count * dim) { i =>
          if i % dim == 0 then 1f
          else if i % dim != dim - 1 then 0f
          else if (i / dim) % period == 0 then -tail else tail
        }

      def run(b: Backend, paged: Boolean): (Array[Float], Array[Float]) =
        def upload(a: Array[Float]): b.Buf =
          val buf = b.alloc(a.length)
          b.write(buf, a, a.length)
          buf
        val cache = if paged then b.pagedKvCache(layout) else b.kvCache(layout)
        b.prepareKvAppend(cache, 0, span.n)
        val zeros = upload(new Array[Float](span.n * dim))
        b.kvStore(cache, 0, Span(0, span.n, 0), zeros, zeros)
        val q = upload(projection(heads, 2f, 2))
        val k = upload(projection(1, 3f, 3))
        val v = upload(projection(1, 4f, 3))
        val norm = Some(b.weight(gain))
        val out = b.alloc((span.row0 + span.n) * heads * dim)
        b.attend(q, k, v, out, 0, Seq(b.Sequence(cache, span, None)), heads, 1, dim, freq, RopePairing.SplitHalf,
          norm, norm, norm, 1e-6f, 0.05f, Int.MaxValue)
        def read(buf: b.Buf): Array[Float] =
          val a = new Array[Float](span.n * heads * dim)
          b.read(buf, span.row0 * heads * dim, a)
          a
        (read(q), read(out))

      val (refQ, refOut) = Using.resource(CpuBackend(format))(run(_, paged = false))
      assert(math.abs(refOut(dim - 1)) > 1f) // The first causal row reads only its own value.
      Using.resource(CudaBackend(exact = exact, kvCacheType = format, attentionBy = Some("rows"))) { b =>
        for paged <- Seq(false, true) do
          val (q, out) = run(b, paged)
          val queryError = Fixtures.relativeError(q, refQ)
          val outputError = Fixtures.relativeError(out, refOut)
          assert(queryError < 2e-5, clues(paged, queryError))
          assert(outputError < (if exact then 2e-5 else 2e-3), clues(paged, outputError))
      }
    }

  test("paged descriptors follow projection rows across slots and page boundaries") {
    val spans = Seq(91L -> Span(3, 1, 15), 73L -> Span(4, 3, 63), 45L -> Span(7, 2, 130))
    def eligible(rows: Seq[(Long, Span)], absent: Long = 0L, different: IndexedSeq[Long] = Vector(0L, 256L, 512L)) =
      PagedAttention.independent(rows)(id => Option.unless(id == absent)(id), id => if id == 45L then different else Vector(0L, 256L, 512L))(1)
    assert(eligible(spans))
    assert(!eligible(spans, absent = 73L))
    assert(!eligible(spans, different = Vector(0L, 128L, 512L)))
    assert(!eligible(spans, different = Vector(0L, 256L, 768L)))
    assert(PagedAttention.canWrite(false, false, 48))
    assert(PagedAttention.canWrite(false, true, 96))
    assert(!PagedAttention.canWrite(false, true, 48))
    assert(!PagedAttention.canWrite(false, true, 544))
    assert(!PagedAttention.canWrite(true, false, 64))
    assertEquals(PagedAttention.positions(spans)(identity), Seq(91L -> 15L, 73L -> 63L, 73L -> 64L, 73L -> 65L, 45L -> 130L, 45L -> 131L))
    assert(!eligible(spans.updated(2, 91L -> Span(7, 2, 16))))
    for row <- Seq(6, 8) do assert(!eligible(spans.updated(2, 45L -> Span(row, 2, 130))))
  }

  test("paged preparation chooses the shorter launch sequence and keeps per-slot preparation on a tie") {
    def batched(spans: Span*): Boolean = PagedAttention.batches(None, spans.size, spans)
    assert(!batched(Span(0, 1, 91)))
    assert(!batched(Span(0, 1, 91), Span(1, 1, 0)))
    assert(batched(Span(0, 1, 91), Span(1, 1, 0), Span(2, 1, 128)))
    assert(!batched(Span(0, 128, 0)))
    assert(batched(Span(0, 128, 1)))
    assert(batched(Span(0, 2, 63), Span(2, 1, 4)))
    assert(PagedAttention.batches(Some(PagedAttention.Preparation.Batched), 1, fail("forced")))
    assert(!PagedAttention.batches(Some(PagedAttention.Preparation.PerSlot), 8, fail("forced")))
  }

  for format <- Seq(KvCacheType.Native, KvCacheType.Q8); preparation <- PagedAttention.Preparation.values do
    test(s"$format forced ${preparation.name} page writes match per-slot bytes and dense attention for 1, 2, 3, 4 and 8 slots") {
      assume(Fixtures.hasCuda, "needs CUDA")
      val way = if format == KvCacheType.Q8 then "rows" else "kernel"
      Using.resource(CudaBackend(kvCacheType = format, attentionBy = Some(way), pagedPrepareBy = Some(preparation.name))) { b =>
        val (dim, heads, kvHeads) = (64, 4, 2)
        val width = dim * kvHeads
        val stride = if format == KvCacheType.Q8 then KvCacheType.q8RowBytes(width) else width * 2L
        val layout = KvLayout.dense(192, Seq(32, width))
        val freq = Array.tabulate(dim / 2)(i => math.pow(10000, -2.0 * i / dim))
        def gain(seed: Int) = Some(b.weight(Fixtures.f32Tensor("gain", 1, dim, Fixtures.randomVector(dim, seed))))
        val (gainQ, gainK, gainV) = (gain(71), gain(72), gain(73))
        def upload(a: Array[Float]): b.Buf =
          val buf = b.alloc(a.length)
          b.write(buf, a, a.length)
          buf
        def bits(buf: b.Buf, words: Int): Vector[Int] =
          val data = new Array[Float](words)
          b.read(buf, 0, data)
          data.iterator.map(java.lang.Float.floatToRawIntBits).toVector

        // Read the stored words directly, including every Q8 scale and code.
        def plane(cache: b.KvCache, end: Int, values: Boolean): Vector[Int] =
          (0 until end by 64).toVector.flatMap { first =>
            val page = cache.paging.get.table(first / 64).base
            val start = cache.offsets(1) + (if values then cache.offsets.last else 0L)
            bits(CudaBackend.DevBuf(page + start), ((end - first).min(64) * stride / 4).toInt)
          }

        val donor = b.pagedKvCache(layout)
        val history = Span(0, 128, 0)
        val oldK = upload(Fixtures.randomVector(history.n * width, 11))
        val oldV = upload(Fixtures.randomVector(history.n * width, 12))
        b.prepareKvAppend(donor, 0, history.n)
        b.prepareQueries(oldK, history, kvHeads, dim, gainK, 1e-6f, Rotation(freq, RopePairing.SplitHalf))
        b.rmsNorm(oldV, gainV.get, history.n * kvHeads, dim, 1e-6f, oldV)
        b.kvStore(donor, 1, history, oldK, oldV)
        val before = Seq(false, true).map(plane(donor, history.n, _))

        for count <- Seq(1, 2, 3, 4, 8) do
          val starts = Vector.tabulate(count)(slot => 126 - 5 * slot)
          def borrowers() = starts.map { pos =>
            val cache = b.pagedKvCache(layout)
            b.shareKvPrefix(donor, cache, history.n)
            b.truncateKv(cache, pos)
            cache
          }
          val (paged, reference) = (borrowers(), borrowers())
          val dense = starts.map { _ =>
            val cache = b.kvCache(layout)
            b.kvStore(cache, 1, history, oldK, oldV)
            cache
          }

          def compare(spans: Seq[Span]): Unit =
            val rows = spans.last.row0 + spans.last.n + 1
            val query = Fixtures.randomVector(rows * heads * dim, 41)
            val k = upload(Fixtures.randomVector(rows * width, 42))
            val v = upload(Fixtures.randomVector(rows * width, 43))
            def result(caches: Seq[b.KvCache], perSlot: Boolean) =
              val q = upload(query)
              val out = upload(Array.fill(query.length)(-19f))
              val sequences = caches.zip(spans).map { (cache, span) =>
                b.prepareKvAppend(cache, span.pos0, span.pos0 + span.n)
                // The existing per-slot kernel takes explicit rotary positions. Give
                // every axis the absolute text position, so the rotation is identical.
                val axes = Option.when(perSlot)(AxisPositions(Array.tabulate(3 * span.n)(i => span.pos0 + i / 3), Array.fill(dim / 2)(0)))
                b.Sequence(cache, span, axes)
              }
              for group <- (if perSlot then sequences.map(Seq(_)) else Seq(sequences)) do
                b.attend(q, k, v, out, 1, group, heads, kvHeads, dim, freq, RopePairing.SplitHalf,
                  gainQ, gainK, gainV, 1e-6f, 0.125f, Int.MaxValue)
              (bits(q, query.length), bits(out, query.length))
            val (wantQueries, _) = result(reference, perSlot = true)
            val (_, wantAttention) = result(dense, perSlot = false)
            val (queries, attention) = result(paged, perSlot = false)
            assert(queries == wantQueries, clues(count, spans, "queries"))
            assert(attention == wantAttention, clues(count, spans, "attention"))
            for ((cache, ref), span) <- paged.zip(reference).zip(spans) do
              assert(cache.paging.get.table(0) eq donor.paging.get.table(0))
              assert(cache.paging.get.table(1) ne donor.paging.get.table(1))
              for values <- Seq(false, true) do
                val end = span.pos0 + span.n
                assert(plane(cache, end, values) == plane(ref, end, values), clues(count, span, values))
            assert(Seq(false, true).map(plane(donor, history.n, _)) == before, clues(count, spans, "donor"))

          val prefill = starts.zipWithIndex.map((pos, i) => Span(1 + 3 * i, 3, pos))
          compare(prefill)
          compare(prefill.zipWithIndex.map((s, i) => Span(1 + i, 1, s.pos0 + s.n)))
          (paged ++ reference ++ dense).foreach(b.releaseKv)
      }
    }

  test("a page that fails to come down halfway leaves its slot holding what the pool says it holds") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = true, Kept.byDefault, memory)
      try
        val storage = CacheStorage(driver, memory, kernels, exact = true, q8 = false, direct = false)
        val (positions, width) = (400, 16)
        val layout = KvLayout.dense(positions, Seq(width))
        val cache = storage.allocate(layout)
        val keys = Array.tabulate(positions * width)(i => (i + 1).toFloat)
        val values = keys.map(-_)
        driver.upload(cache.k, keys, keys.length)
        driver.upload(cache.v, values, values.length)
        val pool = scallama.backend.KvPool.inPlace(layout, 3, 4)
        storage.pool(cache, Some(pool))
        val out = storage.out(layout)
        try
          out.pageOut(cache, 0, 0) // page 0 is out, and slot 0 still holds it
          def checkSlot(page: Int, from: Int): Unit =
            assertEquals(pool.page(0, 0), page)
            val got = new Array[Float](scallama.backend.KvPool.Rows * width)
            for (plane, source) <- Seq(cache.k -> keys, cache.v -> values) do
              driver.download(plane + cache.offsets(0) + pool.from * width * 4L, got)
              assertEquals(got.toSeq, source.slice(from * width, from * width + got.length).toSeq)
          checkSlot(0, pool.from)
          // The keys come down before the driver refuses the values.
          failingCopy(driver, call = 2) { out.pageDown(cache, 0, pool.until, 0, 4) }
          checkSlot(0, pool.from)
          out.pageDown(cache, 0, pool.until, 0, 4)
          checkSlot(4, pool.until)
        finally out.close()
        storage.release(cache)
      finally
        kernels.unload()
        memory.release()
    }
  }

  test("CUDA continuation accepts a head shape unsupported by the pool scorer") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val (context, headWidth, width, vocab) = (256, 10, 20, 8)
    val metadata = Seq("general.architecture" -> Meta.Str("llama")) ++ Seq(
      "embedding_length" -> width, "feed_forward_length" -> width, "block_count" -> 1,
      "attention.head_count" -> 2, "attention.head_count_kv" -> 1, "context_length" -> (2 * context),
    ).map((key, value) => s"llama.$key" -> Meta.Num(value))
    val tensors = Seq(Tensor("token_embd.weight", Seq(vocab, width)), Tensor("output_norm.weight", Seq(width))) ++
      Seq("attn_norm", "ffn_norm").map(name => Tensor(s"blk.0.$name.weight", Seq(width))) ++
      Seq("attn_k", "attn_v").map(name => Tensor(s"blk.0.$name.weight", Seq(headWidth, width))) ++
      Seq("attn_q", "attn_output", "ffn_gate", "ffn_up", "ffn_down").map(name => Tensor(s"blk.0.$name.weight", Seq(width, width)))
    MadeUpGguf.withFile(metadata, tensors) { file =>
      Using.resource(CudaBackend(kvCacheType = KvCacheType.Native, attentionBy = Some("rows"), foresight = false)) { b =>
        val model = Transformer(b, file, maxBatch = 16)
        val session = model.newSession(context, paged = false, first = context, cuts = true, pages = true)
        try
          assert(session.eval(Input.tokens(Array.fill(context)(0))).forall(_.isFinite))
          val next = session.eval(Input.tokens(Array(1)))
          assertEquals(session.position, context + 1)
          assert(session.cutAway > 0)
          assertEquals(next.length, vocab)
          assert(next.forall(_.isFinite))
        finally session.release()
      }
    }
  }

  test("closing out pages frees pinned memory even when the copy stream reports a failure") {
    withOutPages(width = 16, driver => driver) { (driver, cache, out) =>
      val pinned = ArrayBuffer.empty[MemorySegment]
      var freed = 0
      var injected = false
      Using.resources(watchPinned(driver)(segment => (pinned += segment): Unit),
        filterDriverResult(driver, "memFreeHost") { result =>
          if result == 0 then freed += 1
          result
        }) { (_, _) =>
        try
          out.pageOut(cache, 0, 0)
          assertEquals(pinned.size, 1)
          // Synchronize the real stream before reporting a one-shot error. No copy is pending.
          Using.resource(filterDriverResult(driver, "streamSync") { result =>
            if result == 0 && !injected then
              injected = true
              1 // CUDA_ERROR_INVALID_VALUE
            else result
          })(_ => intercept[CudaError](out.close()))
          assert(injected)
          assertEquals(freed, pinned.size, "the first close releases the pinned page storage")
          assertEquals(out.marked(0), 0)
          out.close()
          assertEquals(freed, pinned.size)
        finally
          if !injected then out.close()
          // Beside.close destroyed the stream even when it threw, so do not close it again.
          else if freed == 0 then pinned.foreach(driver.freePinned)
      }
    }
  }

  test("retrying page out after fingerprint OOM reuses the pinned room") {
    var rejectFingerprint = false
    val shortage = CudaError("injected fingerprint allocation OOM", outOfMemory = true)
    def faultable(driver: Driver): DeviceBlocks = new DeviceBlocks:
      def memory = driver.memory
      def alloc(bytes: Long): DevPtr = if rejectFingerprint then throw shortage else driver.alloc(bytes)
      def free(ptr: DevPtr): Unit = driver.free(ptr)
      def synchronize(): Unit = driver.synchronize()
      def upload(dst: DevPtr, src: Array[Long] | Array[Int] | Array[Double]): Unit = driver.upload(dst, src)

    // Two of these pages fit exactly in one pinned block. A lost reservation needs a second live block.
    withOutPages(width = 32768, faultable) { (driver, cache, out) =>
      var liveBlocks = 0
      Using.resources(watchPinned(driver)(_ => liveBlocks += 1),
        filterDriverResult(driver, "memFreeHost") { result =>
          if result == 0 then liveBlocks -= 1
          result
        }, out) { (_, _, pages) =>
        rejectFingerprint = true
        try assert(intercept[CudaError](pages.pageOut(cache, 0, 0)) eq shortage)
        finally rejectFingerprint = false
        assert(!pages.out(0, 0))
        pages.pageOut(cache, 0, 0)
        pages.pageOut(cache, 0, 1)
        assert(pages.out(0, 0) && pages.out(0, 1))
        assertEquals(liveBlocks, 1)
      }
    }
  }

  test("score_pages reads oversized queries directly and scorePages splits them into two rows and one") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val (rows, heads, kvHeads, headDim, pages, scale) = (3, 64, 2, 128, 4, 0.25f)
    val group = heads / kvHeads
    assert(group * headDim <= CudaKvOut.PoolQueries)
    assert(rows * group * headDim > CudaKvOut.PoolQueries)
    assertEquals(CudaKvOut.scoreRowsPerBlock(heads, kvHeads, headDim), 2)
    val width = kvHeads * headDim
    val queries = Fixtures.randomVector(rows * heads * headDim, 501, 2f)
    val rawMarks = IndexedSeq.tabulate(pages)(p => Fixtures.randomVector(KvOut.Eighths * width, 600 + p, 2f))
    // Two neutral queries, then one aligned with the first eighth of the last page.
    val split = new Array[Float](queries.length)
    for h <- 0 until heads do
      Array.copy(rawMarks.last, h / group * headDim, split, (2 * heads + h) * headDim, headDim)
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, Kept.byDefault, memory)
      try
        val qPtr = memory.alloc(queries.length * 4L)
        val estPtr = memory.alloc(4L * rows * heads * pages)
        val zPtr = memory.alloc(8L * rows * heads)
        val worthPtr = memory.alloc(4L * pages)
        for half <- Seq(true, false) do
          val hostMarks =
            if half then rawMarks.map(_.map(x => java.lang.Float.float16ToFloat(java.lang.Float.floatToFloat16(x))))
            else rawMarks
          val marksPtr =
            if half then
              val halves = rawMarks.flatten.map(java.lang.Float.floatToFloat16).toArray
              val p = memory.alloc(halves.length * 2L)
              Using.resource(Arena.ofConfined())(scope => driver.upload(p, scope.allocateFrom(ValueLayout.JAVA_SHORT, halves*)))
              p
            else
              val flat = rawMarks.flatten.toArray
              val p = memory.alloc(flat.length * 4L)
              driver.upload(p, flat, flat.length)
              p
          def check(input: Array[Float]): Unit =
            val got = new Array[Float](pages)
            driver.download(worthPtr, got)
            val want = KvOut.shares(input, rows, heads, kvHeads, headDim, scale, hostMarks)
            for p <- 0 until pages do
              assert(got(p).isFinite && math.abs(got(p) - want(p)) <= 1e-4 * math.max(1.0, math.abs(want(p))),
                clues(half, p, got.toSeq, want.toSeq))
          driver.upload(qPtr, queries, queries.length)
          driver.zero(worthPtr, 4L * pages)
          val kernel = if half then kernels.poolScores(0) else kernels.poolScores(1)
          kernel.launch(kvHeads, Kernels.blocks(pages.toLong, 32), 32 * 8)(
            qPtr, marksPtr, estPtr, rows, heads, kvHeads, headDim, pages, scale)
          kernels.poolNormalizer.launch(rows * heads, 1, 256)(estPtr, zPtr, pages)
          kernels.poolSum.launch(Kernels.blocks(pages.toLong, 256), 1, 256)(estPtr, zPtr, worthPtr, rows * heads, pages)
          check(queries)

          driver.upload(qPtr, split, split.length)
          driver.zero(worthPtr, 4L * pages)
          kernels.scorePages(qPtr, marksPtr, half, estPtr, zPtr, worthPtr, rows, heads, kvHeads, headDim, pages, scale)
          check(split)
      finally
        kernels.unload()
        memory.release()
    }
  }
