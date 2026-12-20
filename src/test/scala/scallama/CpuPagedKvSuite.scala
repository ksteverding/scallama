package scallama

import scallama.backend.{CpuBackend, KvCacheType, KvLayout, Span}

class CpuPagedKvSuite extends munit.FunSuite:
  test("plain KV stores reject invalid positions before touching either plane") {
    val cpu = CpuBackend(KvCacheType.Native)
    val dense = cpu.kvCache(KvLayout.dense(4, Seq(2)))
    cpu.kvStore(dense, 0, Span(0, 4, 0), Array.fill(8)(1f), Array.fill(8)(2f))
    val before = (dense.k(0).toList, dense.v(0).toList)
    for span <- Seq(Span(0, 1, 4), Span(0, 1, -1), Span(0, 2, Int.MaxValue)) do
      val attempted = scala.util.Try(cpu.kvStore(dense, 0, span, Array.fill(4)(3f), Array.fill(4)(4f)))
      assertEquals((dense.k(0).toList, dense.v(0).toList), before, span.toString)
      assert(attempted.failed.toOption.exists(_.isInstanceOf[IllegalArgumentException]), attempted)

    val ring = cpu.kvCache(KvLayout.windowed(8, Vector(2), Vector(2))(_ => 2))
    cpu.kvStore(ring, 0, Span(0, 2, 2), Array(1f, 2f, 3f, 4f), Array(5f, 6f, 7f, 8f))
    assertEquals(ring.k(0).toList, List(3f, 4f, 0f, 0f, 1f, 2f))
    assertEquals(ring.v(0).toList, List(7f, 8f, 0f, 0f, 5f, 6f))
  }

  for format <- KvCacheType.values do
    test(s"$format allocates native 64-row pages on demand and counts their backing arrays once") {
      val cpu = CpuBackend(format)
      assert(cpu.supportsPagedKv)
      val layout = KvLayout.dense(129, Seq(0, 33, 65))
      val cache = cpu.pagedKvCache(layout)
      val sibling = cpu.pagedKvCache(layout)
      val caches = Seq(cache, sibling, cache)
      val pageBytes = 2L * 64 * (if format != KvCacheType.Q8 then 4 * (33 + 65) else 68 + 102)
      assertEquals(cpu.physicalKvBytes(caches), 0L)
      assert(cache.k.isEmpty && cache.v.isEmpty && cache.packed.isEmpty)
      cpu.prepareKvAppend(cache, 0, 1)
      val page = cache.paging.get.table(0)
      if format != KvCacheType.Q8 then
        assert(page.packed.isEmpty)
        for plane <- Seq(page.k, page.v) do assertEquals(plane.map(_.length).toList, List(0, 64 * 33, 64 * 65))
      else
        assert(page.k.isEmpty && page.v.isEmpty)
        val packed = page.packed.get
        for plane <- Seq(packed.k, packed.v) do assertEquals(plane.map(_.length).toList, List(0, 64 * 68, 64 * 102))
      cpu.prepareKvAppend(cache, 1, 64)
      assertEquals(cpu.physicalKvBytes(caches), pageBytes)
      cpu.prepareKvAppend(cache, 64, 129)
      assertEquals(cpu.physicalKvBytes(caches), 3 * pageBytes)
      cpu.prepareKvAppend(sibling, 0, 12)
      assertEquals(cpu.physicalKvBytes(caches), 4 * pageBytes)
      cpu.shareKvPrefix(cache, sibling, 128)
      assertEquals(cpu.physicalKvBytes(caches), 3 * pageBytes)
      cpu.truncateKv(cache, 0)
      assertEquals(cpu.physicalKvBytes(caches), 2 * pageBytes)
      cpu.truncateKv(sibling, 1)
      assertEquals(cpu.physicalKvBytes(caches), pageBytes)
      cpu.truncateKv(sibling, 0)
      assertEquals(cpu.physicalKvBytes(caches), 0L)
    }

    test(s"$format preserves dense attention across page boundaries, shared rewind and divergent appends") {
      val cpu = CpuBackend(format)
      val layout = KvLayout.dense(150, Seq(34, 0, 65))
      val source = cpu.pagedKvCache(layout)
      val target = cpu.pagedKvCache(layout)
      val sourceRef = cpu.kvCache(layout)
      val targetRef = cpu.kvCache(layout)

      def write(cache: cpu.KvCache, from: Int, end: Int, seed: Int): Unit =
        cpu.prepareKvAppend(cache, from, end)
        val span = Span(2, end - from, from)
        for layer <- Seq(0, 2) do
          val w = layout.layers(layer).width
          def inputs(salt: Int) = Array.tabulate((span.n + span.row0) * w) { i =>
            val pos = span.pos0 + i / w - span.row0
            Math.sin(pos * 0.7 + (i % w) * 0.2 + salt + seed).toFloat
          }
          cpu.kvStore(cache, layer, span, inputs(0), inputs(3))

      def check(cache: cpu.KvCache, reference: cpu.KvCache, pos: Int, rows: Int): Unit =
        for (layer, dim, kvHeads) <- Seq((0, 17, 2), (2, 65, 1)); causal <- Seq(true, false) do
          val span = Span(2, rows, pos, causal)
          val heads = 2 * kvHeads
          val q = Array.tabulate((span.row0 + rows + 1) * heads * dim)(i => Math.cos(i * 0.16).toFloat)
          def result(c: cpu.KvCache) =
            val out = Array.fill(q.length)(-99f)
            cpu.attention(q, c, layer, span, heads, kvHeads, dim, 0.2f, Int.MaxValue, out)
            out.toSeq
          assertEquals(result(cache), result(reference), clues(layer, span))

      write(source, 0, 138, 5)
      write(sourceRef, 0, 138, 5)
      check(source, sourceRef, 62, 5)
      check(source, sourceRef, 126, 5)
      cpu.shareKvPrefix(source, target, 128)
      write(targetRef, 0, 128, 5)
      assert(target.paging.get.table(0) eq source.paging.get.table(0))
      assert(target.paging.get.table(1) eq source.paging.get.table(1))
      cpu.truncateKv(target, 75)
      write(target, 75, 145, 11)
      write(targetRef, 75, 145, 11)
      assert(target.paging.get.table(0) eq source.paging.get.table(0))
      assert(target.paging.get.table(1) ne source.paging.get.table(1))
      check(target, targetRef, 74, 3)
      check(target, targetRef, 142, 3)
      check(source, sourceRef, 135, 3)
      write(source, 138, 150, 21)
      write(sourceRef, 138, 150, 21)
      check(source, sourceRef, 147, 3)
      check(target, targetRef, 142, 3)
      // Compare the packed bytes themselves, including tail codes and both planes of the copied page.
      for packed <- targetRef.packed; (page, i) <- target.paging.get.table.pages.zipWithIndex; layer <- Seq(0, 2) do
        val stride = KvCacheType.q8RowBytes(layout.layers(layer).width).toInt
        val start = 64 * i
        val count = (145 - start).min(64) * stride
        val actual = page.packed.get
        for (plane, ref) <- Seq(actual.k -> packed.k, actual.v -> packed.v) do
          assertEquals(plane(layer).take(count).toSeq, ref(layer).slice(start * stride, start * stride + count).toSeq)
    }

  test("prefix sharing rejects incompatible CPU row widths and formats before replacing the target") {
    val cpu = CpuBackend()
    val layout = KvLayout.dense(128, Seq(33))
    val source = cpu.pagedKvCache(layout)
    cpu.prepareKvAppend(source, 0, 64)
    for target <- Seq(cpu.pagedKvCache(KvLayout.dense(128, Seq(65))), CpuBackend(KvCacheType.Q8).pagedKvCache(layout)) do
      cpu.prepareKvAppend(target, 0, 64)
      val original = target.paging.get.table(0)
      intercept[IllegalArgumentException](cpu.shareKvPrefix(source, target, 64))
      assert(target.paging.get.table(0) eq original)
  }
