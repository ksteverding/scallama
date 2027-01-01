package scallama.cuda

import scala.concurrent.duration.*
import scala.util.Using
import scallama.{CardSuite, Fixtures, SoftCard}
import scallama.backend.{Closing, CpuBackend, Heads, KvCacheType, KvLayout, Span}

/** Tests the `D = 256` 16-row FP16 (`attend_batch_wide_d256`) and direct Q8-K
  * (`attend_q8k_d256`) prompt-batch kernels, wave-filling slice selection, and load-time
  * `AttentionPlan` selection against the processor's results.
  */
class WideBatchAttentionSuite extends CardSuite:
  // The processor computes what is compared: 310 s on 15 cores of an EPYC 7532 were too few.
  override val cardLimit = 20.minutes

  test("wide-batch block shapes fill 8 warps across GQA ratios") {
    assertEquals(WideBatch.block(group = 4, most = 8, rowTiles = 64), Attention.FusedBlock(4, 2))
    assertEquals(WideBatch.block(group = 8, most = 8, rowTiles = 64), Attention.FusedBlock(8, 1))
    assertEquals(WideBatch.block(group = 2, most = 8, rowTiles = 64), Attention.FusedBlock(2, 4))
    assertEquals(WideBatch.block(group = 1, most = 8, rowTiles = 64), Attention.FusedBlock(1, 8))
    assertEquals(WideBatch.block(group = 4, most = 8, rowTiles = 1), Attention.FusedBlock(4, 1))
  }

  test("wave-filling slices raise SM wave efficiency where blocks leave SMs idle") {
    // 128 blocks (16/4/256, n=1024, 4x2=8w, 1 blk/SM):
    // 80 SMs (RTX 4080 SUPER): 128/160 = 80% -> sl=3 gives 384/400 = 96%
    assertEquals(WideBatch.waveSlices(blocks = 128, resident = 1, reach = 8192, multiprocessors = 80, chunk = 64), 3)
    // 70 SMs (RTX PRO 4000 Blackwell): 128/140 = 91.4%, no multiplier in 1..5 beats it by >= 8 points
    assertEquals(WideBatch.waveSlices(blocks = 128, resident = 1, reach = 8192, multiprocessors = 70, chunk = 64), 1)
    // 48 SMs (RTX A4000): 128/144 = 88.9% -> sl=3 gives 384/384 = 100%
    assertEquals(WideBatch.waveSlices(blocks = 128, resident = 1, reach = 8192, multiprocessors = 48, chunk = 64), 3)
    // 128 SMs (RTX 4090): 128/128 = 100% -> sl=1
    assertEquals(WideBatch.waveSlices(blocks = 128, resident = 1, reach = 8192, multiprocessors = 128, chunk = 64), 1)
    // Short reach stays unsliced; budget cap bounds slices cleanly.
    assertEquals(WideBatch.waveSlices(blocks = 128, resident = 1, reach = 2048, multiprocessors = 80, chunk = 64), 1)
    assertEquals(WideBatch.waveSlices(blocks = 128, resident = 1, reach = 8192, multiprocessors = 80, chunk = 64, maxByBudget = 2), 1)
  }

  test("attention plans serialize, parse, describe, and select wide-batch routes with hysteresis") {
    import AttentionPlan.{Cell, Plan, Way}
    import WideBatch.{Choice, Route}
    val kernel = Plan(AttentionPlan.ReachLadder.map(Cell(1024, _, Way.Kernel)))
    val candidates = Seq(Choice(Route.Batch16, false), Choice(Route.Q8K, false), Choice(Route.Q8K, true))
    // Clearly faster candidate wins.
    val clock = CalibrationSuite.Clock()
    val picked = AttentionPlan.wideRoute(kernel, 1024, 16384, candidates, clock.timer) { c =>
      clock.launch(Some(c match
        case Choice(Route.Wide8, _)   => 10.0
        case Choice(Route.Batch16, _) => 8.5
        case Choice(Route.Q8K, false) => 5.8
        case Choice(Route.Q8K, true)  => 5.2))
    }
    assertEquals(picked, Some(Choice(Route.Q8K, true)))
    // Within 5% scatter keeps the old Wide8 path (None).
    val tied = AttentionPlan.wideRoute(kernel, 1024, 16384, candidates, clock.timer)(c => clock.launch(Some(if c.route == Route.Wide8 then 10.0 else 9.7)))
    assertEquals(tied, None)
    // Round-trip serialization and description.
    val withWide = kernel.copy(wide = picked)
    assertEquals(Plan.read(withWide.written), Some(withWide))
    assert(withWide.described.contains("wide batches 16-row Q8-K kernel, wave-sliced"), withWide.described)
    for broken <- Seq("1:256:kernel,wide:bogus:1", "1:256:kernel,wide:q8k:2", "1:256:kernel,wide:q8k:1,wide:batch16:0") do
      assertEquals(Plan.read(broken), None, broken)
  }

  test("a gathered block numbers the first of its 1024 preceding keys zero even after several wraps") {
    for p <- Seq(1025, 2048, 2049, 8192) do
      val span = Span(0, 5, p, causal = false, keyStart = p - 1024)
      val view = span.relativeTo(span.firstKey(0, Int.MaxValue))
      assertEquals(view, Span(0, 5, 1024, causal = false))
  }

  private def cpuReference(
      q: Array[Float], k: Array[Float], v: Array[Float], span: Span,
      heads: Int, kvHeads: Int, dim: Int, window: Int, sinks: Option[Array[Float]] = None, cap: Option[Float] = None,
      q8: Boolean = false,
  ): Array[Float] =
    val cpu = CpuBackend(kvCacheType = if q8 then KvCacheType.Q8 else KvCacheType.Native)
    val width = kvHeads * dim
    val rows = k.length / width
    val layout = KvLayout.dense(rows, Seq(width))
    val cache = cpu.kvCache(layout)
    cpu.kvStore(cache, 0, Span(0, rows, 0), Fixtures.upload(cpu, k), Fixtures.upload(cpu, v))
    val out = cpu.alloc(span.n * heads * dim)
    val sinkW = sinks.map(s => cpu.weight(Fixtures.f32Tensor("sinks", 1, s.length, s)))
    cpu.attention(Fixtures.upload(cpu, q), cache, 0, span, heads, kvHeads, dim, (1.0 / math.sqrt(dim)).toFloat, window, out, sinkW, cap)
    val res = new Array[Float](span.n * heads * dim)
    cpu.read(out, 0, res)
    res

  private def makeOutlier(n: Int, dim: Int, seed: Int, scale: Float): Array[Float] =
    val xs = Fixtures.randomVector(n, seed)
    Array.tabulate(n)(i => xs(i) * scale * (if (i % dim) % 37 == 5 then 12f else 1f))

  /** The bound of `Batch16` on the inputs with outliers, where float16 scores put the old kernel
    * itself 0.3% to 1.5% off the processor: `Batch16` rounds the same scores in another order and
    * was at 0.65 to 1.27 times the old kernel's error (RTX 4080 SUPER, 10 cases). A missing or a
    * wrong position is an error of another size. The kernel with Q8 keys has integer scores and
    * must not be worse than the old kernel at all (it was at 0.24 to 0.6 times its error).
    */
  private def sameAs(oldError: Double): Double = Math.max(2 * oldError, 2e-3)

  test("attend_batch_wide_d256 matches CPU across causal, window, prefix, centered, sinks, soft-cap, ring, paged and slices") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      assume(driver.hasAsyncCopies, "needs SM 8.0+")
      val (heads, kvHeads, dim) = (16, 4, 256)
      val width = kvHeads * dim
      val scale = (1.0 / math.sqrt(dim)).toFloat
      val sinksArr = Array.tabulate(heads)(h => if h == 0 then Float.NegativeInfinity else (h - 6).toFloat)

      for cap <- Seq(None, Some(50f)) do
        val memory = DeviceMemory(driver)
        val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory, scoreCap = cap)
        try
          val caches = CacheStorage(driver, memory, kernels, exact = false, q8 = false, direct = true)
          val store = MeasureStore(FileStore(None), "wide-batch16-test")
          def put(xs: Array[Float]) = { val p = memory.alloc(xs.length * 4L); driver.upload(p, xs, xs.length); CudaBackend.DevBuf(p) }
          val sinksPtr = put(sinksArr).ptr

          // Test 1: dense + paged, causal / sliding window / prefix / centered window, non-32-multiple n=73, sliced & unsliced
          val positions = 1280
          val n = 73
          val qArr = makeOutlier(n * heads * dim, dim, 7, 1f)
          val kArr = makeOutlier(positions * width, dim, 11, 1f)
          val vArr = Fixtures.randomVector(positions * width, 13)
          val layout = KvLayout.dense(positions, Seq(width))
          val whole = caches.allocate(layout)
          val paged = caches.paged(layout)
          paged.paging.get.table.prepare(0, positions)
          val (kDev, vDev) = (put(kArr), put(vArr))
          for c <- Seq(whole, paged) do caches.store(c, 0, Span(0, positions, 0), kDev, vDev)
          val qDev = put(qArr)
          val outDev = put(new Array[Float](n * heads * dim))

          val cases = Seq(
            ("causal",   Span(0, n, positions - n), Int.MaxValue, None),
            ("window",   Span(0, n, positions - n), 500,          None),
            ("prefix",   Span(0, n, 400, causal = false), Int.MaxValue, None),
            ("centered", Span(0, n, 400, causal = false, textEnd = Some(900)), 300, None),
            ("sinks",    Span(0, n, positions - n), Int.MaxValue, Some(sinksArr)),
          )
          for (label, span, window, sinkOpt) <- cases do
            val expected = cpuReference(qArr, kArr, vArr, span, heads, kvHeads, dim, window, sinkOpt, cap, q8 = false)
            val shape = Heads(heads, kvHeads, dim, window)
            // Existing attend_wide_d256 baseline on the same FP16 cache and outlier inputs
            store(AttentionPlan.key(shape, positions, n)) = s"$n:$positions:kernel"
            val baseAtt = Attention(driver, memory, kernels, exact = false, blas = None, fewRows = 9, remembered = Some(store))
            baseAtt.calibrate(Seq(shape), positions, n)
            driver.zero(outDev.ptr, n.toLong * heads * dim * 4L)
            caches.attend(qDev, outDev, whole, 0, span, shape, scale, baseAtt, if sinkOpt.isDefined then sinksPtr else DevPtr.Null)
            driver.synchronize()
            val baseGot = new Array[Float](n * heads * dim)
            driver.download(outDev.ptr, baseGot)
            val baseErr = Fixtures.relativeError(baseGot, expected)
            for sliced <- Seq(false, true); cache <- Seq(whole, paged) do
              store(AttentionPlan.key(shape, positions, n)) = s"$n:$positions:kernel,wide:batch16:${if sliced then 1 else 0}"
              val att = Attention(driver, memory, kernels, exact = false, blas = None, fewRows = 9, remembered = Some(store))
              att.calibrate(Seq(shape), positions, n)
              driver.zero(outDev.ptr, n.toLong * heads * dim * 4L)
              caches.attend(qDev, outDev, cache, 0, span, shape, scale, att, if sinkOpt.isDefined then sinksPtr else DevPtr.Null)
              driver.synchronize()
              val got = new Array[Float](n * heads * dim)
              driver.download(outDev.ptr, got)
              assert(got.forall(_.isFinite), clues(cap, label, sliced, cache.paging.isDefined))
              val err = Fixtures.relativeError(got, expected)
              assert(err <= sameAs(baseErr), clues(cap, label, sliced, cache.paging.isDefined, err, baseErr))

          // Test 2: wrapped ring cache (end > capacity)
          if cap.isEmpty then
            val capRing = 512
            val ringWin = 400
            val ringSpan = Span(0, 64, 650)
            val totalRows = ringSpan.pos0 + ringSpan.n
            val kRing = makeOutlier(totalRows * width, dim, 21, 0.5f)
            val vRing = Fixtures.randomVector(totalRows * width, 23)
            val qRing = makeOutlier(ringSpan.n * heads * dim, dim, 29, 0.5f)
            val ringLayout = KvLayout.windowed(totalRows, Vector(width), Vector(ringWin))(_ => capRing - ringWin)
            val ringCache = caches.allocate(ringLayout)
            val (krDev, vrDev) = (put(kRing), put(vRing))
            for pos <- 0 until totalRows by 64 do
              val cnt = Math.min(64, totalRows - pos)
              caches.store(ringCache, 0, Span(pos, cnt, pos), krDev, vrDev)
            val shape = Heads(heads, kvHeads, dim, ringWin)
            val qRingDev = put(qRing)
            val outRing = put(new Array[Float](ringSpan.n * heads * dim))
            store(AttentionPlan.key(shape, ringLayout.layers.head.capacity, ringSpan.n)) = s"${ringSpan.n}:${ringLayout.layers.head.capacity}:kernel"
            val baseAtt = Attention(driver, memory, kernels, exact = false, blas = None, fewRows = 9, remembered = Some(store))
            baseAtt.calibrate(Seq(shape), ringLayout.layers.head.capacity, ringSpan.n)
            caches.attend(qRingDev, outRing, ringCache, 0, ringSpan, shape, scale, baseAtt, DevPtr.Null)
            driver.synchronize()
            val baseRing = new Array[Float](ringSpan.n * heads * dim)
            driver.download(outRing.ptr, baseRing)
            store(AttentionPlan.key(shape, ringLayout.layers.head.capacity, ringSpan.n)) = s"${ringSpan.n}:${ringLayout.layers.head.capacity}:kernel,wide:batch16:0"
            val att = Attention(driver, memory, kernels, exact = false, blas = None, fewRows = 9, remembered = Some(store))
            att.calibrate(Seq(shape), ringLayout.layers.head.capacity, ringSpan.n)
            driver.zero(outRing.ptr, ringSpan.n.toLong * heads * dim * 4L)
            caches.attend(qRingDev, outRing, ringCache, 0, ringSpan, shape, scale, att, DevPtr.Null)
            driver.synchronize()
            val got = new Array[Float](ringSpan.n * heads * dim)
            driver.download(outRing.ptr, got)
            val expected = cpuReference(qRing, kRing, vRing, ringSpan, heads, kvHeads, dim, ringWin, None, None, q8 = false)
            assert(got.forall(_.isFinite))
            val err = Fixtures.relativeError(got, expected)
            val baseErr = Fixtures.relativeError(baseRing, expected)
            assert(err <= sameAs(baseErr), clues(err, baseErr))
        finally Closing.inOrder(() => kernels.unload(), () => memory.release())
    }
  }

  test("attend_q8k_d256 matches CPU as the old kernel does, with values of +-65000, sinks, soft-cap, ring and unaligned keys") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      assume(driver.hasAsyncCopies, "needs SM 8.0+")
      val (heads, kvHeads, dim) = (16, 4, 256)
      val width = kvHeads * dim
      val scale = (1.0 / math.sqrt(dim)).toFloat
      val sinksArr = Array.tabulate(heads)(h => if h == 0 then Float.NegativeInfinity else (h - 6).toFloat)

      for cap <- Seq(None, Some(50f)) do
        val memory = DeviceMemory(driver)
        val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory, scoreCap = cap)
        try
          val caches = CacheStorage(driver, memory, kernels, exact = false, q8 = true, direct = true)
          val store = MeasureStore(FileStore(None), "wide-q8k-test")
          def put(xs: Array[Float]) = { val p = memory.alloc(xs.length * 4L); driver.upload(p, xs, xs.length); CudaBackend.DevBuf(p) }
          val sinksPtr = put(sinksArr).ptr
          val routes = Seq(WideBatch.Route.Q8K)

          val positions = 1280
          val n = 73
          val qArr = makeOutlier(n * heads * dim, dim, 31, 0.5f)
          val kArr = makeOutlier(positions * width, dim, 37, 0.5f)
          val vArr = Fixtures.randomVector(positions * width, 41)
          val layout = KvLayout.dense(positions, Seq(width))
          val whole = caches.allocate(layout)
          val paged = caches.paged(layout)
          paged.paging.get.table.prepare(0, positions)
          val (kDev, vDev) = (put(kArr), put(vArr))
          for c <- Seq(whole, paged) do caches.store(c, 0, Span(0, positions, 0), kDev, vDev)
          val qDev = put(qArr)
          val outDev = put(new Array[Float](n * heads * dim))

          val cases = Seq(
            ("causal",     Span(0, n, positions - n), Int.MaxValue, None),
            ("window-odd", Span(0, n, 700),           500,          None), // lowest = 201 (not divisible by 32)
            ("prefix",     Span(0, n, 400, causal = false), Int.MaxValue, None),
            ("block",      Span(0, n, 800, causal = false, keyStart = 531), Int.MaxValue, None),
            ("centered",   Span(0, n, 400, causal = false, textEnd = Some(900)), 300, None),
            ("sinks",      Span(0, n, positions - n), Int.MaxValue, Some(sinksArr)),
          )
          for (label, span, window, sinkOpt) <- cases do
            val expected = cpuReference(qArr, kArr, vArr, span, heads, kvHeads, dim, window, sinkOpt, cap, q8 = true)
            val shape = Heads(heads, kvHeads, dim, window)
            // Baseline attend_wide_d256 error on the same Q8 cache
            store(AttentionPlan.key(shape, positions, n)) = s"$n:$positions:kernel"
            val baseAtt = Attention(driver, memory, kernels, exact = false, blas = None, fewRows = 9, remembered = Some(store), q8 = true)
            baseAtt.calibrate(Seq(shape), positions, n)
            driver.zero(outDev.ptr, n.toLong * heads * dim * 4L)
            caches.attend(qDev, outDev, whole, 0, span, shape, scale, baseAtt, if sinkOpt.isDefined then sinksPtr else DevPtr.Null)
            driver.synchronize()
            val baseGot = new Array[Float](n * heads * dim)
            driver.download(outDev.ptr, baseGot)
            val baseErr = Fixtures.relativeError(baseGot, expected)

            for route <- routes; sliced <- Seq(false, true); cache <- Seq(whole, paged) do
              store(AttentionPlan.key(shape, positions, n)) = s"$n:$positions:kernel,wide:${route.name}:${if sliced then 1 else 0}"
              val att = Attention(driver, memory, kernels, exact = false, blas = None, fewRows = 9, remembered = Some(store), q8 = true)
              att.calibrate(Seq(shape), positions, n)
              assert(att.usesDirectQ8K(shape, span, 0), clues(route, label))
              driver.zero(outDev.ptr, n.toLong * heads * dim * 4L)
              caches.attend(qDev, outDev, cache, 0, span, shape, scale, att, if sinkOpt.isDefined then sinksPtr else DevPtr.Null)
              driver.synchronize()
              val got = new Array[Float](n * heads * dim)
              driver.download(outDev.ptr, got)
              assert(got.forall(_.isFinite), clues(cap, label, route, sliced, cache.paging.isDefined))
              val err = Fixtures.relativeError(got, expected)
              assert(err <= baseErr, clues(cap, label, route, sliced, cache.paging.isDefined, err, baseErr))

          if cap.isEmpty then
            // Values of +-65,000, the largest a float16 holds, with and without sinks
            val exPos = 512
            val exN = 64
            val exK = makeOutlier(exPos * width, dim, 51, 0.5f)
            val exV = Array.tabulate(exPos * width)(i => if ((i * 2654435761L) & 1L) == 0L then 65000f else -65000f)
            val exQ = makeOutlier(exN * heads * dim, dim, 53, 0.5f)
            val exLayout = KvLayout.dense(exPos, Seq(width))
            val exCache = caches.allocate(exLayout)
            caches.store(exCache, 0, Span(0, exPos, 0), put(exK), put(exV))
            val exSpan = Span(0, exN, exPos - exN)
            val exShape = Heads(heads, kvHeads, dim, Int.MaxValue)
            val exQDev = put(exQ)
            val exOut = put(new Array[Float](exN * heads * dim))
            for sinkOpt <- Seq(None, Some(sinksArr)) do
              val expected = cpuReference(exQ, exK, exV, exSpan, heads, kvHeads, dim, Int.MaxValue, sinkOpt, None, q8 = true)
              for route <- routes; sliced <- Seq(false, true) do
                store(AttentionPlan.key(exShape, exPos, exN)) = s"$exN:$exPos:kernel,wide:${route.name}:${if sliced then 1 else 0}"
                val att = Attention(driver, memory, kernels, exact = false, blas = None, fewRows = 9, remembered = Some(store), q8 = true)
                att.calibrate(Seq(exShape), exPos, exN)
                driver.zero(exOut.ptr, exN.toLong * heads * dim * 4L)
                caches.attend(exQDev, exOut, exCache, 0, exSpan, exShape, scale, att, if sinkOpt.isDefined then sinksPtr else DevPtr.Null)
                driver.synchronize()
                val got = new Array[Float](exN * heads * dim)
                driver.download(exOut.ptr, got)
                assert(got.forall(_.isFinite), clues("extreme V", route, sliced, sinkOpt.isDefined))
                val err = Fixtures.relativeError(got, expected)
                assert(err < 2e-3, clues("extreme V", route, sliced, sinkOpt.isDefined, err))

            // Ring-wrapped Q8 cache (seam straddling a 32-row chunk)
            val ringWin = 400
            val ringSpan = Span(0, 64, 650)
            val totalRows = ringSpan.pos0 + ringSpan.n
            val kRing = makeOutlier(totalRows * width, dim, 61, 0.5f)
            val vRing = Fixtures.randomVector(totalRows * width, 67)
            val qRing = makeOutlier(ringSpan.n * heads * dim, dim, 71, 0.5f)
            val ringLayout = KvLayout.windowed(totalRows, Vector(width), Vector(ringWin))(_ => 112)
            val ringCache = caches.allocate(ringLayout)
            val (krDev, vrDev) = (put(kRing), put(vRing))
            for pos <- 0 until totalRows by 64 do
              caches.store(ringCache, 0, Span(pos, Math.min(64, totalRows - pos), pos), krDev, vrDev)
            val ringShape = Heads(heads, kvHeads, dim, ringWin)
            val ringExpected = cpuReference(qRing, kRing, vRing, ringSpan, heads, kvHeads, dim, ringWin, None, None, q8 = true)
            val ringOut = put(new Array[Float](ringSpan.n * heads * dim))
            for route <- routes do
              store(AttentionPlan.key(ringShape, ringLayout.layers.head.capacity, ringSpan.n)) = s"${ringSpan.n}:${ringLayout.layers.head.capacity}:kernel,wide:${route.name}:0"
              val att = Attention(driver, memory, kernels, exact = false, blas = None, fewRows = 9, remembered = Some(store), q8 = true)
              att.calibrate(Seq(ringShape), ringLayout.layers.head.capacity, ringSpan.n)
              caches.attend(put(qRing), ringOut, ringCache, 0, ringSpan, ringShape, scale, att, DevPtr.Null)
              driver.synchronize()
              val got = new Array[Float](ringSpan.n * heads * dim)
              driver.download(ringOut.ptr, got)
              assert(got.forall(_.isFinite), clues("ring Q8", route))
              assert(Fixtures.relativeError(got, ringExpected) < 2e-3, clues("ring Q8", route, Fixtures.relativeError(got, ringExpected)))

            // Intentionally unaligned Q8 K pointer (+2 bytes) matches aligned pointer bit-for-bit
            val rowBytes = KvCacheType.q8RowBytes(width)
            val planeBytes = exPos * rowBytes
            val unalignedBuf = memory.alloc(planeBytes + 16L)
            val shiftedK = unalignedBuf + 2L
            driver.copy(shiftedK, exCache.k, planeBytes)
            val vHalf = memory.alloc(exPos.toLong * width * 2L)
            kernels.gatherQ8(exCache.v, vHalf, width, exPos)
            val counters = memory.alloc(Attention.SliceCounters * 4L)
            driver.zero(counters, Attention.SliceCounters * 4L)
            val partScratch = memory.scratch()
            val call = Attention.Call(exQDev.ptr, exOut.ptr, DevPtr.Null, vHalf, width, exPos, exSpan, heads, kvHeads, dim, scale, Int.MaxValue)
            for route <- routes do
              val kernel = kernels.wideBatch.q8k.get
              val alignedOut = new Array[Float](exN * heads * dim)
              val unalignedOut = new Array[Float](exN * heads * dim)
              WideBatch.launchQ8K(driver.multiprocessors, kernel, call, WideBatch.DirectQ8K(exCache.k, vHalf, 0, exPos), sliced = false, partScratch(_), counters)
              driver.synchronize()
              driver.download(exOut.ptr, alignedOut)
              driver.zero(exOut.ptr, exN.toLong * heads * dim * 4L)
              WideBatch.launchQ8K(driver.multiprocessors, kernel, call, WideBatch.DirectQ8K(shiftedK, vHalf, 0, exPos), sliced = false, partScratch(_), counters)
              driver.synchronize()
              driver.download(exOut.ptr, unalignedOut)
              assert(java.util.Arrays.equals(alignedOut, unalignedOut), clues("unaligned K", route))
        finally Closing.inOrder(() => kernels.unload(), () => memory.release())
    }
  }

  test("load-time calibration selects a D=256 wide-batch route on both Q8 and FP16 caches and matches CPU") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val (heads, kvHeads, dim, positions, n) = (16, 4, 256, 4096, 128)
    val width = kvHeads * dim
    val scale = (1.0 / math.sqrt(dim)).toFloat
    val qArr = makeOutlier(n * heads * dim, dim, 79, 0.5f)
    val kArr = makeOutlier(positions * width, dim, 83, 0.5f)
    val vArr = Fixtures.randomVector(positions * width, 89)
    val promptSpan = Span(0, n, positions - n)
    val decodeSpan = Span(0, 1, positions - 1)
    for format <- Seq(KvCacheType.Q8, KvCacheType.Native) do
      val expectedPrompt = cpuReference(qArr, kArr, vArr, promptSpan, heads, kvHeads, dim, Int.MaxValue, None, None, q8 = format == KvCacheType.Q8)
      val expectedDecode = cpuReference(qArr.take(heads * dim), kArr, vArr, decodeSpan, heads, kvHeads, dim, Int.MaxValue, None, None, q8 = format == KvCacheType.Q8)
      import scallama.withValue
      Using.resource(CudaBackend.trialStore.withValue(FileStore(None))(CudaBackend(kvCacheType = format))) { gpu =>
        val shape = Heads(heads, kvHeads, dim, Int.MaxValue)
        gpu.calibrateAttention(Seq(shape), positions, 1024)
        val cache = gpu.kvCache(KvLayout.dense(positions, Seq(width)))
        gpu.kvStore(cache, 0, Span(0, positions, 0), Fixtures.upload(gpu, kArr), Fixtures.upload(gpu, vArr))
        val outP = gpu.alloc(n * heads * dim)
        gpu.attention(Fixtures.upload(gpu, qArr), cache, 0, promptSpan, heads, kvHeads, dim, scale, Int.MaxValue, outP)
        val gotP = new Array[Float](n * heads * dim)
        gpu.read(outP, 0, gotP)
        assert(gotP.forall(_.isFinite), clues(format))
        assert(Fixtures.relativeError(gotP, expectedPrompt) < 5e-3, clues(format, Fixtures.relativeError(gotP, expectedPrompt)))

        val outD = gpu.alloc(heads * dim)
        gpu.attention(Fixtures.upload(gpu, qArr.take(heads * dim)), cache, 0, decodeSpan, heads, kvHeads, dim, scale, Int.MaxValue, outD)
        val gotD = new Array[Float](heads * dim)
        gpu.read(outD, 0, gotD)
        assert(gotD.forall(_.isFinite), clues(format, "decode"))
        assert(Fixtures.relativeError(gotD, expectedDecode) < 5e-3, clues(format, "decode", Fixtures.relativeError(gotD, expectedDecode)))
      }
  }

  /** A value in [-1, 1) by position, the same at every size of the input. */
  private val noiseTable = Fixtures.randomVector(1 << 20, 5)
  private def noise(i: Long, salt: Long): Float =
    val h = (i + 1) * 0x9E3779B97F4A7C15L + salt * 0xC2B2AE3D27D4EB4FL
    noiseTable(((h ^ (h >>> 29)) * 0xBF58476D1CE4E5B9L >>> 44).toInt)

  // The sums over a context must hold when no position stands out: with even weights each of
  // 32,768 positions adds 1/32,768 of the result, which a float16 sum loses (it was 13% off).
  // The software card would take an hour for them, and reads a quarter.
  private val long = if SoftCard.present then 8192 else 32768
  test(s"every wide kernel keeps the processor's result over $long positions, with even and with spread weights, a window and sinks") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      assume(driver.hasAsyncCopies, "needs SM 8.0+")
      val n = if SoftCard.present then 64 else 1024
      val (heads, kvHeads, dim, positions, piece) = (16, 4, 256, long, 4096)
      val width = kvHeads * dim
      val scale = (1.0 / math.sqrt(dim)).toFloat
      val span  = Span(0, n, positions - n)
      val reach = Math.min(positions, AttentionPlan.ReachLadder.last)
      // Rows of both halves of a warp's 16, of the first and the last block.
      val checked = Seq(0, 9, 15, 16, n / 2 - 12, n * 3 / 4 + 9, n - 2, n - 1)
      for format <- Seq(KvCacheType.Q8, KvCacheType.Native) do
        val q8      = format == KvCacheType.Q8
        val memory  = DeviceMemory(driver)
        val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
        try
          val caches   = CacheStorage(driver, memory, kernels, exact = false, q8 = q8, direct = true)
          val layout   = KvLayout.dense(positions, Seq(width))
          val cache    = caches.allocate(layout)
          val cpu      = CpuBackend(kvCacheType = format)
          val cpuCache = cpu.kvCache(layout)
          val (kDev, vDev) = (memory.alloc(piece * width * 4L), memory.alloc(piece * width * 4L))
          val (kCpu, vCpu) = (cpu.alloc(piece * width), cpu.alloc(piece * width))
          for at <- 0 until positions by piece do
            val k = Array.tabulate(piece * width)(i => noise(at.toLong * width + i, 1))
            // Each component of the values has a mean of its own over the positions, as a model's have.
            val v = Array.tabulate(piece * width)(i => noise(i % width, 77) + noise(at.toLong * width + i, 2))
            driver.upload(kDev, k, k.length); driver.upload(vDev, v, v.length)
            caches.store(cache, 0, Span(0, piece, at), CudaBackend.DevBuf(kDev), CudaBackend.DevBuf(vDev))
            cpu.write(kCpu, k, k.length); cpu.write(vCpu, v, v.length)
            cpu.kvStore(cpuCache, 0, Span(0, piece, at), kCpu, vCpu)
          val (qDev, outDev) = (memory.alloc(n * heads * dim * 4L), memory.alloc(n * heads * dim * 4L))
          val sinks    = Array.tabulate(heads)(h => if h == 0 then Float.NegativeInfinity else (h - 6).toFloat)
          val sinksDev = memory.alloc(heads * 4L)
          driver.upload(sinksDev, sinks, heads)
          val sinksCpu = cpu.weight(Fixtures.f32Tensor("sinks", 1, heads, sinks))
          val routes = "" +: (for
            route <- WideBatch.Route.values.toSeq if route != WideBatch.Route.Wide8 && (q8 || !route.directQ8K)
            sliced <- Seq(false, true)
          yield "," + WideBatch.Choice(route, sliced).written)
          // Scores of spread 0 give every position the same weight; of spread 8 a few positions nearly all of it.
          for (window, sunk, spreads) <- Seq((Int.MaxValue, false, SoftCard.spread(4, Seq(0f, 1f, 3f, 8f))), (long * 5 / 8 - 480, true, Seq(3f))) do
            val shape = Heads(heads, kvHeads, dim, window)
            val runs = routes.map { written =>
              val store = MeasureStore(FileStore(None), s"long $format$written")
              store(AttentionPlan.key(shape, reach, n)) = s"$n:$reach:kernel$written"
              val attention = Attention(driver, memory, kernels, exact = false, blas = None, fewRows = 9, remembered = Some(store), q8 = q8)
              attention.calibrate(Seq(shape), positions, n)
              assertEquals(attention.usesDirectQ8K(shape, span, 0), written.contains("q8k"), clues(format, written))
              written -> (() => caches.attend(CudaBackend.DevBuf(qDev), CudaBackend.DevBuf(outDev), cache, 0, span, shape, scale, attention, if sunk then sinksDev else DevPtr.Null))
            }
            for spread <- spreads do
              val q = Array.tabulate(n * heads * dim)(i => spread * noise(i, 3))
              driver.upload(qDev, q, q.length)
              val expected = checked.flatMap { row =>
                val one = cpu.alloc(heads * dim)
                cpu.write(one, q.slice(row * heads * dim, (row + 1) * heads * dim), heads * dim)
                val out = cpu.alloc(heads * dim)
                cpu.attention(one, cpuCache, 0, Span(0, 1, span.pos0 + row), heads, kvHeads, dim, scale, window, out, Option.when(sunk)(sinksCpu), None)
                val result = new Array[Float](heads * dim)
                cpu.read(out, 0, result)
                result
              }.toArray
              for (written, run) <- runs do
                driver.zero(outDev, n.toLong * heads * dim * 4L)
                run()
                driver.synchronize()
                val got = new Array[Float](n * heads * dim)
                driver.download(outDev, got)
                assert(got.forall(_.isFinite), clues(format, window, spread, written))
                val err = Fixtures.relativeError(checked.flatMap(row => got.slice(row * heads * dim, (row + 1) * heads * dim)).toArray, expected)
                assert(err < 2.5e-3, clues(format, window, spread, written, err))
        finally Closing.inOrder(() => kernels.unload(), () => memory.release())
    }
  }
