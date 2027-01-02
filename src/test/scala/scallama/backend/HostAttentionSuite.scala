package scallama.backend

import scallama.assertWaited
import java.util.Arrays
import java.util.concurrent.{Callable, CountDownLatch, ForkJoinPool, TimeUnit, TimeoutException}
import scala.util.{Random, Try, Using}

class HostAttentionSuite extends munit.FunSuite:
  test("a retry sees every ring overwrite during streamed preparation") {
    val n = 16
    val layer = KvLayer(32, n, 4)
    val caches = Array.fill(n)(new KvWrites {})
    KvWrites.track {
      CpuAttention.prepareRows(Span(0, n, n)) { part =>
        for i <- part.row0 until part.row0 + part.n do caches(i).writing(layer, n + i + 1)
      }
      assertEquals(caches.map(c => KvWrites.end(c, n * 2)).toList, (n + 1 to n * 2).toList)
    }
  }

  for format <- Seq(KvCacheType.Native, KvCacheType.Q8); group <- Seq(1, 2, 8) do
    test(s"$format grouped by $group agrees with scalar attention and repeats across batch widths") {
      check(format, group, trials = 24)
    }

  private def check(format: KvCacheType, group: Int, trials: Int): Unit =
    Using.resource(CpuBackend(format)) { cpu =>
      val rng = Random(9137 + group)
      for trial <- 0 until trials do
        val dim = Vector(1, 17, 32, 65, 128)(rng.nextInt(5))
        val kvHeads = 1 + rng.nextInt(3)
        val heads = group * kvHeads
        val width = kvHeads * dim
        val rows = if trial == 7 then 35 else if trial % 5 == 0 then 1 else 2 + rng.nextInt(16)
        val offset = rng.nextInt(4)
        // Cross a physical page, a 256-position work boundary and a full rotation.
        val boundary = if trial == 0 || trial == 7 then 1024 else if trial % 3 == 1 then 256 else 128
        val position = boundary - 3 + rng.nextInt(8)
        val end = position + rows + 7
        val storage = trial % 4 // dense, paged, pooled or a wrapped ring
        // A window of more than a page shows whether a row's sum is divided at the same keys alone and among others.
        val window = if storage == 2 || (storage != 3 && rng.nextBoolean()) then Int.MaxValue else 1 + rng.nextInt(if trial % 2 == 0 then 71 else 300)
        val layout = KvLayout.windowed(end, Vector(width), Vector(window))(_ => if storage == 3 then rows + 7 else end)
        val cache = if storage == 1 then cpu.pagedKvCache(layout) else cpu.kvCache(layout)
        cpu.prepareKvAppend(cache, 0, end)
        def plane(n: Int) = Array.fill(n)(rng.nextFloat() * 4 - 2)
        val mode = trial / 4 % 3
        val span = Span(offset, rows, position, causal = mode == 0, textEnd = Option.when(mode == 2)(end))
        val stored = if storage == 3 then span.untilKey(rows - 1, window) else end
        for p <- 0 until stored by 4 do
          val n = (stored - p).min(4)
          cpu.kvStore(cache, 0, Span(0, n, p), plane(n * width), plane(n * width))
        if storage == 2 then cpu.poolKv(cache, Some(KvPool.inPlace(layout, 3, 1)))
        val q = plane((offset + rows + 1) * heads * dim)
        val scale = (1 / Math.sqrt(dim)).toFloat
        val cap = Option.when(rng.nextBoolean())(0.5f + rng.nextFloat() * 4)
        val sinks = Option.when(rng.nextBoolean())(CpuBackend.Matrix(plane(heads), 1, heads))
        val old = Array.fill(q.length)(101f)
        val got = old.clone()
        ReferenceAttention(q, cache, 0, span, heads, kvHeads, dim, scale, window, old, sinks, cap)
        cpu.attention(q, cache, 0, span, heads, kvHeads, dim, scale, window, got, sinks, cap)
        val error = got.indices.iterator.map(i => Math.abs(old(i) - got(i))).max
        assert(error <= 2e-5f, clues(trial, span, dim, kvHeads, window, error))
        if mode != 1 then
          val singles = Array.fill(q.length)(101f)
          for row <- 0 until rows do
            val one = span.copy(row0 = offset + row, n = 1, pos0 = position + row)
            cpu.attention(q, cache, 0, one, heads, kvHeads, dim, scale, window, singles, sinks, cap)
          assert(Arrays.equals(got, singles), clues(trial, span))
    }

  test("a finite native mean survives overflow of the unnormalized page sum") {
    Using.resource(CpuBackend()) { cpu =>
      val n = 1031
      val cache = cpu.kvCache(n, Seq(2))
      val values = Array.tabulate(n * 2)(i => if i % 2 == 0 then Float.MaxValue else -Float.MaxValue)
      cpu.kvStore(cache, 0, Span(0, n, 0), new Array[Float](n * 2), values)
      val out = new Array[Float](2)
      cpu.attention(Array(1f, 1f), cache, 0, Span(0, 1, n - 1), 1, 1, 2, 1f, n, out)
      assertEquals(out.toList, List(Float.MaxValue, -Float.MaxValue))
    }
  }

  test("a retry keeps the summaries of a failed attention pass out of its output") {
    val _ = probe("failed-wave")
  }

  test("oversized bidirectional spans leave compact CPU history intact") {
    for start <- Seq(64, 32) do Using.resource(CpuBackend(KvCacheType.Native)) { cpu =>
      val window = 9
      val layout = KvLayout.windowed(96, Vector(1), Vector(window))(_ => 3)
      val cache = cpu.kvCache(layout)
      // Values that are not zero: a pass that cleared the history would show.
      val history = Array.tabulate(8)(i => i + 1f)
      cpu.kvStore(cache, 0, Span(0, 8, start - 8), history, history)
      val span = Span(0, 4, start, causal = false)
      val out = Array.fill(4)(-1f)
      val failed = Try {
        cpu.attend(new Array[Float](4), new Array[Float](4), Array(0f, 0f, 0f, 12f), out, 0,
          Seq(cpu.Sequence(cache, span, None)), 1, 1, 1, Array.empty[Double], RopePairing.SplitHalf,
          None, None, None, 1e-6f, 1f, window)
      }.failed.toOption
      val oldest = new Array[Float](1)
      cpu.attention(Array(0f), cache, 0, Span(0, 1, start - 8), 1, 1, 1, 1f, 1, oldest)
      assert(failed.exists(_.isInstanceOf[IllegalArgumentException]), clues(start, failed, out.toList, oldest(0)))
      assertEquals(oldest(0), history(0), clues(start))
    }
  }

  test("unequal scores keep the mean of identical finite extrema finite") {
    Using.resource(CpuBackend(KvCacheType.Native)) { cpu =>
      val cache = cpu.kvCache(5, Seq(1))
      cpu.kvStore(cache, 0, Span(0, 5, 0), Array(0f, -0.353f, -0.353f, -0.353f, -0.353f), Array.fill(5)(Float.MaxValue))
      val out = new Array[Float](1)
      cpu.attention(Array(1f), cache, 0, Span(0, 1, 4), 1, 1, 1, 1f, Int.MaxValue, out)
      assertEquals(out(0), Float.MaxValue)
    }
  }

  test("full pages retain representable contributions from weights below float range") {
    val expected = 255 * Math.exp(-104.0) * Float.MaxValue
    val results = Seq(HostAttentionSuite.underflowContribution().toDouble, probe("underflow").toDouble)
    assert(results.forall(x => Math.abs(x - expected) <= expected * 1e-5), clues(expected, results))
  }

  test("full pages keep the precision of a small probability before multiplying a large value") {
    val expected = 255 * Math.exp(-100.0) * Float.MaxValue
    val native = HostAttentionSuite.underflowContribution(-100f)
    assertEqualsDouble(native, expected, expected * 1e-5)
    assertEqualsDouble(probe("subnormal").toDouble, expected, expected * 1e-5)
  }

  test("finite key dots recover from intermediate overflow before softmax") {
    Using.resource(CpuBackend(KvCacheType.Native)) { cpu =>
      val max = Float.MaxValue
      val cache = cpu.kvCache(2, Seq(5))
      cpu.kvStore(cache, 0, Span(0, 2, 0), Array(max, max, 0f, 0f, -max, max, 0f, 0f, 0f, 0f),
        Array(1f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f))
      val out = new Array[Float](5)
      cpu.attention(Array.fill(5)(1f), cache, 0, Span(0, 1, 1), 1, 1, 5, 1f, Int.MaxValue, out)
      assertEquals(out(0), 0.5f)
    }
  }

  test("one encoder key keeps its value when the float score overflows") {
    Using.resource(CpuBackend()) { cpu =>
      val input = Array(Math.scalb(1f, 64))
      val out = new Array[Float](1)
      cpu.encoderAttention(input, input, Array(7f), Seq(Span(0, 1, 0)), 1, 1, 1f, out)
      assertEquals(out(0), 7f)
    }
  }

  test("incomplete query head groups are rejected before writing output") {
    Using.resource(CpuBackend(KvCacheType.Native)) { cpu =>
      val cache = cpu.kvCache(1, Seq(2))
      val span = Span(0, 1, 0)
      cpu.kvStore(cache, 0, span, Array(0f, 0f), Array(4f, 5f))
      val out = Array.fill(3)(-1f)
      val failed = Try(cpu.attention(Array(1f, 1f, 1f), cache, 0, span, 3, 2, 1, 1f, 1, out)).failed.toOption
      assert(failed.exists(_.isInstanceOf[IllegalArgumentException]), clues(failed, out.toList))
      assertEquals(out.toList, List(-1f, -1f, -1f))
    }
  }

  test("a stepped loop stops when the next index exceeds the Int range") {
    val start = Int.MaxValue - 1
    var visits = 0
    scallama.loop(start, Int.MaxValue, 2) { index =>
      assertEquals(index, start)
      visits += 1
      assertEquals(visits, 1)
    }
    assertEquals(visits, 1)
  }

  test("a finite partial page preserves the mean at Float.MaxValue") {
    Using.resource(CpuBackend(KvCacheType.Native)) { cpu =>
      val keys = Array(0f) ++ Array.fill(63)(-200f) ++ Array(-0.3f) ++ Array.fill(8)(-17.3f)
      val cache = cpu.kvCache(keys.length, Seq(1))
      cpu.kvStore(cache, 0, Span(0, keys.length, 0), keys, Array.fill(keys.length)(Float.MaxValue))
      val out = new Array[Float](1)
      cpu.attention(Array(1f), cache, 0, Span(0, 1, keys.length - 1), 1, 1, 1, 1f, Int.MaxValue, out)
      assertEquals(out(0), Float.MaxValue)
    }
  }

  test("capped full pages preserve the mean at Float.MaxValue") {
    Using.resource(CpuBackend(KvCacheType.Native)) { cpu =>
      val keys = Array(0f) ++ Array.fill(63)(-200f) ++ Array(-0.3f) ++ Array.fill(8)(-17.3f) ++ Array.fill(55)(-200f)
      val cache = cpu.kvCache(keys.length, Seq(1))
      cpu.kvStore(cache, 0, Span(0, keys.length, 0), keys, Array.fill(keys.length)(Float.MaxValue))
      val out = new Array[Float](1)
      cpu.attention(Array(1f), cache, 0, Span(0, 1, keys.length - 1), 1, 1, 1, 1f, Int.MaxValue, out,
        cap = Some(Float.MaxValue))
      assertEquals(out(0), Float.MaxValue)
    }
  }

  test("tile and combine failures join parked siblings without allocating to record the error") {
    assertEquals(probe("phase-failure", "-XX:-UseTLAB"), "ok")
  }

  test("scaling overflow preserves an exact tie between permuted keys") {
    Using.resource(CpuBackend(KvCacheType.Native)) { cpu =>
      val high = Math.scalb(1f, 127)
      val low = Math.scalb(1f, 103)
      val cache = cpu.kvCache(2, Seq(3))
      cpu.kvStore(cache, 0, Span(0, 2, 0), Array(high, low, low, low, low, high), Array(1f, 0f, 0f, 0f, 0f, 0f))
      val out = new Array[Float](3)
      cpu.attention(Array(1f, 1f, 1f), cache, 0, Span(0, 1, 1), 1, 1, 3, 2f, Int.MaxValue, out)
      assertEquals(out(0), 0.5f)
    }
  }

  test("scaling overflow preserves a tie with half-ULP dot terms") {
    Using.resource(CpuBackend(KvCacheType.Native)) { cpu =>
      val high = Math.scalb(1f, 127)
      val low = Math.scalb(1f, 74)
      val cache = cpu.kvCache(2, Seq(3))
      cpu.kvStore(cache, 0, Span(0, 2, 0), Array(high, low, low, low, low, high), Array(1f, 0f, 0f, 0f, 0f, 0f))
      val out = new Array[Float](3)
      cpu.attention(Array(1f, 1f, 1f), cache, 0, Span(0, 1, 1), 1, 1, 3, 2f, Int.MaxValue, out)
      assertEquals(out(0), 0.5f)
    }
  }

  test("tied scores get equal weight when only one float dot overflows") {
    Using.resource(CpuBackend(KvCacheType.Native)) { cpu =>
      val high = Math.scalb(1f, 127)
      val low = Math.scalb(1f, 74)
      val keys = Array(high, high, -high, low, low, high, -high, high, low, low)
      val values = Array(1f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f)
      for first <- Seq(0, 255) do
        val cache = cpu.kvCache(first + 2, Seq(5))
        cpu.kvStore(cache, 0, Span(0, 2, first), keys, values)
        val out = new Array[Float](5)
        cpu.attention(Array.fill(5)(1f), cache, 0, Span(0, 1, first + 1), 1, 1, 5, 1f, 2, out)
        assertEquals(out(0), 0.5f, clues(first))
    }
  }

  test("fused attention rejects incomplete head groups before changing the query or cache") {
    Using.resource(CpuBackend(KvCacheType.Native)) { cpu =>
      val cache = cpu.kvCache(1, Seq(2))
      val span = Span(0, 1, 0)
      cpu.kvStore(cache, 0, span, Array(1f, 2f), Array(4f, 5f))
      val q = Array(3f, 3f, 3f)
      intercept[IllegalArgumentException] {
        cpu.attend(q, Array(6f, 7f), Array(8f, 9f), new Array[Float](3), 0,
          Seq(cpu.Sequence(cache, span, None)), 3, 2, 1, Array.empty[Double], RopePairing.SplitHalf,
          Some(CpuBackend.Matrix(Array(1f), 1, 1)), None, None, 1e-6f, 1f, 1)
      }
      assertEquals(cache.k(0).toList, List(1f, 2f))
      assertEquals(cache.v(0).toList, List(4f, 5f))
      assertEquals(q.toList, List(3f, 3f, 3f))
    }
  }

  test("a full uncapped page preserves all eight query heads") {
    Using.resource(CpuBackend(KvCacheType.Native)) { cpu =>
      val n = 64
      val cache = cpu.kvCache(n, Seq(1))
      val keys = new Array[Float](n)
      val values = new Array[Float](n)
      keys(0) = 1f
      values(0) = 8f
      cpu.kvStore(cache, 0, Span(0, n, 0), keys, values)
      val q = Array.tabulate(8)(_.toFloat)
      val out = new Array[Float](q.length)
      cpu.attention(q, cache, 0, Span(0, 1, n - 1), q.length, 1, 1, 1f, Int.MaxValue, out)
      for h <- out.indices do
        val expected = 8.0 / (1 + (n - 1) * Math.exp(-q(h).toDouble))
        assert(Math.abs(out(h) - expected) < 2e-5, clues(h, expected, out(h)))
    }
  }

  test("full-page exponential stays within its weight bound through float underflow") {
    val seams = (0 to 150).flatMap { n =>
      val half = (-(n + 0.5) * Math.log(2)).toFloat
      Seq(Math.nextDown(half), half, Math.nextUp(half))
    }
    val deltas = Seq(0f, -0f, -104f, -Float.MaxValue, Float.NegativeInfinity) ++ seams ++
      (0 to 104 * 64).map(i => -i / 64f)
    for page <- deltas.grouped(64) do
      val weights = page.padTo(64, 0f).toArray
      AttentionVectors.weights(weights, 0, 64, 0f)
      for (x, i) <- page.zipWithIndex do
        val expected = Math.exp(x.toDouble)
        val error = Math.abs(weights(i) - expected)
        // Without a fused multiply-add the range reduction rounds n·ln 2 to a float (MulAdd).
        val bound = if scallama.MulAdd.Fused then 2e-6 else 6e-6
        assert(error <= bound * expected + Math.scalb(1.0, -150), clues(x, expected, weights(i)))
        assertEquals(weights(i), AttentionExp(x), clues(x))
  }

  private def probe(mode: String, options: String*): String =
    val builder = scallama.Fixtures.testJvm("scallama.backend.HostAttentionSuite", mode)
    options.foreach(option => builder.command().add(1, option))
    val child = builder.start()
    try
      assertWaited(child.waitFor(60, java.util.concurrent.TimeUnit.SECONDS), s"$mode probe timed out")
      val output = String(child.getInputStream.readAllBytes())
      assertEquals(child.exitValue(), 0, output)
      output.linesIterator.toList.last
    finally if child.isAlive then child.destroyForcibly(): Unit

  test("native and Q8 attention run when the vector module is unresolved") {
    assertEquals(probe("counted"), HostAttentionSuite.outputBits(1))
  }

  test("full pages give the same output bits in compiled and interpreted vector code") {
    assert(ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent)
    val compiled = HostAttentionSuite.outputBits(256)
    assertEquals(probe("interpreted", "-Xint", "--add-modules=jdk.incubator.vector"), compiled)
  }

object HostAttentionSuite:
  private def underflowContribution(score: Float = -104f): Float =
    Using.resource(CpuBackend(KvCacheType.Native)) { cpu =>
      val n = 256
      val cache = cpu.kvCache(n, Seq(1))
      val keys = Array.fill(n)(score)
      val values = Array.fill(n)(Float.MaxValue)
      keys(0) = 0f
      values(0) = 0f
      cpu.kvStore(cache, 0, Span(0, n, 0), keys, values)
      val out = new Array[Float](1)
      cpu.attention(Array(1f), cache, 0, Span(0, 1, n - 1), 1, 1, 1, 1f, Int.MaxValue, out)
      out(0)
    }

  /** Use the layout's layer lookup to pause a tile after it clears its summary. */
  private def beforeLayerRead(cache: CpuBackend.Kv)(read: => Unit): CpuBackend.Kv =
    val original = cache.layout.layers
    var armed = false
    val layers = new IndexedSeq[KvLayer]:
      def length: Int = original.length
      def apply(index: Int): KvLayer =
        if armed then read
        original(index)
    val constructor = classOf[KvLayout].getDeclaredConstructor(classOf[Int], classOf[IndexedSeq[?]])
    constructor.setAccessible(true)
    val layout = constructor.newInstance(Int.box(cache.layout.positions), layers)
    armed = true
    cache.copy(layout = layout)

  private def failedWave(): Unit =
    val parked = new CountDownLatch(1)
    val release = new CountDownLatch(1)
    val retryCleared = new CountDownLatch(2)
    val injected = new IllegalStateException("injected tile failure")
    def await(latch: CountDownLatch): Unit = require(latch.await(10, TimeUnit.SECONDS), "tile rendezvous timed out")
    Using.resources(CpuBackend(KvCacheType.Native), new ForkJoinPool(2), new ForkJoinPool(2)) { (cpu, firstPool, retryPool) =>
      val span = Span(0, 1, 0)
      val q = Array(0f, 0f)
      def cacheWith(value: Float): cpu.KvCache =
        val cache = cpu.kvCache(1, Seq(2))
        cpu.kvStore(cache, 0, span, q, Array.fill(2)(value))
        cache

      val old = cacheWith(99f)
      val fresh = cacheWith(7f)
      val first = firstPool.submit(new Callable[Unit]:
        def call(): Unit =
          val caller = Thread.currentThread()
          val failing = beforeLayerRead(old) {
            if Thread.currentThread() eq caller then
              await(parked)
              throw injected
            parked.countDown()
            await(release)
          }
          try
            cpu.attention(q, failing, 0, span, 2, 2, 1, 1f, 1, new Array[Float](2))
            throw new AssertionError("the injected tile did not fail")
          catch case error: IllegalStateException if error eq injected => ()
      )
      def finishFirst(): Unit =
        release.countDown()
        firstPool.shutdown()
        require(firstPool.awaitTermination(10, TimeUnit.SECONDS), "failed wave did not finish")

      try
        await(parked)
        val returnedWhileParked = try
          first.get(2, TimeUnit.SECONDS)
          true
        catch case _: TimeoutException => false

        val retry = if returnedWhileParked then beforeLayerRead(fresh) {
          // Both retry tiles have cleared their slots. Let the old tile finish before
          // either retry tile accumulates, so stale writes are visible in the result.
          retryCleared.countDown()
          await(retryCleared)
          finishFirst()
        } else
          finishFirst()
          first.get(10, TimeUnit.SECONDS)
          fresh
        val out = new Array[Float](2)
        retryPool.submit(new Callable[Unit]:
          def call(): Unit = cpu.attention(q, retry, 0, span, 2, 2, 1, 1f, 1, out)
        ).get(15, TimeUnit.SECONDS)
        assert(out.sameElements(Array(7f, 7f)), s"expected both retry values to be 7, got ${out.toList}")
      finally release.countDown()
    }

  private def parkedFailure(combining: Boolean): Unit =
    val parked = new CountDownLatch(1)
    val release = new CountDownLatch(1)
    val finished = new CountDownLatch(1)
    val injected = new OutOfMemoryError("injected attention failure")
    def park(): Unit =
      parked.countDown()
      require(release.await(10, TimeUnit.SECONDS), "sibling was never released")
      finished.countDown()

    Using.resources(CpuBackend(KvCacheType.Native), new ForkJoinPool(2)) { (cpu, pool) =>
      val cache = cpu.kvCache(1, Seq(2))
      // The first sink lookup throws. Its sibling retries the lazy initializer and parks.
      val sinks = Option.when(combining) {
        val first = new java.util.concurrent.atomic.AtomicBoolean(true)
        val values = () =>
          if first.getAndSet(false) then throw injected
          park()
          Array(0f, 0f)
        val ctor = classOf[CpuBackend.Matrix].getDeclaredConstructor(classOf[Function0[?]],
          classOf[Int], classOf[Int], classOf[Option[?]])
        ctor.setAccessible(true)
        ctor.newInstance(values, Int.box(1), Int.box(2), None)
      }
      val pass = pool.submit(new Callable[Unit]:
        def call(): Unit =
          val caller = Thread.currentThread()
          val tiles = if combining then cache else beforeLayerRead(cache) {
            if Thread.currentThread() eq caller then
              require(parked.await(10, TimeUnit.SECONDS), "tile sibling did not park")
              throw injected
            park()
          }
          try
            cpu.attention(Array(0f, 0f), tiles, 0, Span(0, 1, 0), 2, 2, 1, 1f, 1, new Array[Float](2), sinks)
            throw new AssertionError("attention swallowed the failure")
          catch case error: OutOfMemoryError if error eq injected =>
            require(finished.getCount == 0, "failure escaped before its sibling finished")
      )
      try
        require(parked.await(10, TimeUnit.SECONDS), "sibling did not park")
        try
          pass.get(250, TimeUnit.MILLISECONDS)
          throw new AssertionError("attention returned with a parked sibling")
        catch case _: TimeoutException => ()
      finally release.countDown()
      pass.get(10, TimeUnit.SECONDS)
    }

  private def phaseFailures(): Unit =
    import scala.jdk.CollectionConverters.*
    // Resolve the stream callbacks and the error path before measuring allocations.
    parkedFailure(combining = false)
    parkedFailure(combining = true)
    val file = java.nio.file.Files.createTempFile("attention-failure", ".jfr")
    try
      Using.resource(new jdk.jfr.Recording) { trace =>
        // With TLABs disabled the recorder sees even a single small wrapper allocation.
        trace.enable("jdk.ObjectAllocationOutsideTLAB").withStackTrace()
        trace.start()
        parkedFailure(combining = false)
        parkedFailure(combining = true)
        trace.stop()
        trace.dump(file)
      }
      Using.resource(new jdk.jfr.consumer.RecordingFile(file)) { events =>
        while events.hasMoreEvents do
          val event = events.readEvent()
          if event.getEventType.getName == "jdk.ObjectAllocationOutsideTLAB" && event.getStackTrace != null then
            val frames = event.getStackTrace.getFrames.asScala.iterator.map(_.getMethod)
            val site = frames.dropWhile(_.getType.getName.startsWith("scala.")).nextOption()
            require(!site.exists(m => m.getType.getName == CpuAttention.getClass.getName && m.getName.startsWith("joined$$anonfun")),
              s"attention allocated ${event.getClass("objectClass").getName} while recording a failure")
      }
    finally java.nio.file.Files.delete(file)

  // Each of the sixteen queries sees two full uncapped pages. Warm the normal JVM
  // on these same rows so an interpreter fallback cannot stand in for compiled code.
  private def outputBits(passes: Int): String =
    Using.resource(CpuBackend()) { cpu =>
      val random = Random(71023)
      def plane(n: Int) = Array.fill(n)(4 * random.nextFloat() - 2)
      val dim = 16
      val heads = 4
      val span = Span(0, 4, 124, causal = false)
      val cache = cpu.kvCache(128, Seq(dim))
      cpu.kvStore(cache, 0, Span(0, 128, 0), plane(128 * dim), plane(128 * dim))
      val queries = plane(span.n * heads * dim)
      val out = new Array[Float](queries.length)
      for _ <- 0 until passes do cpu.attention(queries, cache, 0, span, heads, 1, dim, 0.25f, Int.MaxValue, out)
      out.iterator.map(x => Integer.toHexString(java.lang.Float.floatToRawIntBits(x))).mkString(" ")
    }

  def main(args: Array[String]): Unit =
    val resolved = ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent
    require(resolved == args.sameElements(Array("interpreted")))
    args.headOption match
      case Some("underflow") => println(underflowContribution())
      case Some("subnormal") => println(underflowContribution(-100f))
      case Some("phase-failure") =>
        phaseFailures()
        println("ok")
      case Some("failed-wave") =>
        failedWave()
        println("ok")
      case _ =>
        if !resolved then
          val suite = new HostAttentionSuite
          new CpuBatchSuite().check()
          for format <- Seq(KvCacheType.Native, KvCacheType.Q8) do suite.check(format, 8, trials = 8)
        println(outputBits(1))
