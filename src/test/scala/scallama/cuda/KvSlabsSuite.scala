package scallama.cuda

import scallama.assertWaited
import scallama.{Engine, EngineOptions}
import scallama.backend.{EncoderLayout, ExpertLoad, Footprint, KvCacheType, KvPages, KvFormatNeeds, MemoryUse, PageAllocation}

class KvSlabsSuite extends munit.FunSuite with DeviceBlocksFixture:
  private class RefusesFirstFree extends Blocks():
    val refusal = CudaError("block still allocated")
    private var refused = false
    override def free(ptr: DevPtr): Unit =
      if !refused then
        refused = true
        throw refusal
      super.free(ptr)

  test("arena shutdown reclaims a granule probe after a refused free") {
    val driver = new RefusesFirstFree
    val arena = DeviceMemory(driver)
    try arena.granule: Unit
    catch case e: CudaError if e eq driver.refusal => ()
    finally arena.release()
    assert(driver.live.isEmpty)
  }

  test("the granule probe works without a mapping size") {
    val driver = new Blocks():
      override def allocationBytes(ptr: DevPtr): Option[Long] =
        throw CudaError("mapping size is unsupported")
    assertEquals(Fits.page(driver), granule)
  }

  test("a concurrent allocation does not make a fitting dedicated weight fail admission") {
    val allocationUnit = 64L * 1024
    val weight = 40 * mib + 768 * 1024
    val otherContext = 2 * mib
    val driver = new Blocks(weight + allocationUnit + otherContext):
      private var elsewhere = 0L

      override def memory: MemoryUse =
        val local = super.memory
        local.copy(free = local.free - elsewhere)

      override def alloc(bytes: Long): DevPtr =
        val charged = Math.ceilDiv(bytes, allocationUnit) * allocationUnit
        if charged > memory.free then throw CudaError("shortage", outOfMemory = true)
        val ptr = DevPtr(next)
        next += charged
        live(ptr) = charged
        // The first allocation is the probe. The other context keeps its block past the probe free.
        elsewhere = otherContext
        ptr

    val arena = DeviceMemory(driver)
    try
      val needs = Footprint(Seq(weight), 0, Nil, 1)
      assert(Fits(arena, needs, None).isEmpty)
      val placed = WeightSlabs(arena).place(weight + WeightUpload.Padding)
      assertEquals(driver.live.keySet.toSet, Set(placed))
    finally arena.release()
  }

  test("shutdown retries only blocks whose free did not complete") {
    val driver = new RefusesFirstFree
    val arena = DeviceMemory(driver)
    arena.alloc(granule)
    arena.alloc(granule)
    try arena.release()
    catch case e: CudaError if e eq driver.refusal => ()
    assert(driver.live.size <= 1)
    arena.release()
    assert(driver.live.isEmpty)
  }

  test("backend tables and weight placements stay live after state rollback") {
    val driver = new Blocks():
      override def upload(dst: DevPtr, src: Array[Long] | Array[Int] | Array[Double]): Unit = assert(live.contains(dst))
    val arena = DeviceMemory(driver)
    val slabs = WeightSlabs(arena)
    val frequencies = Array(1.0)
    try
      intercept[IllegalStateException] {
        arena.allocatingState {
          arena.table(frequencies)
          slabs.place(256)
          throw IllegalStateException("discard state")
        }
      }
      val table = arena.table(frequencies)
      val weight = slabs.place(256)
      val placed = driver.live.exists { (base, bytes) =>
        weight.address >= base.address && weight.address + 256 <= base.address + bytes
      }
      assertEquals((driver.live.contains(table), placed), (true, true))
    finally arena.release()
  }

  test("a separate decoder arena can grow KV immediately after an encoder pass") {
    for capacity <- Seq(fourGiB, 2 * fourGiB) do
      val driver = Blocks(capacity)
      val arena = DeviceMemory(driver)
      val shared = new EncoderMemory
      val decoder = DeviceMemory(driver, Some(shared))
      val weights = arena.alloc(capacity / 4)
      val operand = arena.scratch(replace = true)
      val workspace = EncoderWorkspace(arena, () => operand.discard(), Some(shared))
      val loan = shared.lend(workspace)
      assertEquals(workspace.budget, driver.memory.free / 2)
      workspace.use(EncoderLayout(7 * 8192, 7, 1024, 4096, false))(_ => operand(128 * mib))
      decoder.onShortage(() => fail("encoder scratch should be reclaimed before evicting a decoder slot"))
      val kv = decoder.alloc(3 * capacity / 4)
      assertEquals(driver.live.keySet.toSet, Set(weights, kv))
      loan.close()
      decoder.release()
      arena.release()
      assert(driver.live.isEmpty)
  }

  test("a shortage while growing scratch retries the identical layout after reclaiming operands") {
    val driver = Blocks()
    val arena = DeviceMemory(driver)
    val operand = arena.scratch(replace = true)
    val workspace = EncoderWorkspace(arena, () => operand.discard())
    operand(fourGiB - granule)
    val layout = EncoderLayout(8192, 1, 1024, 4096, false)
    assertEquals(workspace.use(layout)(_ => layout.rows), 8192)
    var attempts = 0
    intercept[CudaError](workspace.use(layout) { _ =>
      attempts += 1
      throw CudaError("persistent shortage", outOfMemory = true)
    })
    assertEquals(attempts, 2)
    assert(driver.live.isEmpty)
  }

  test("arena shutdown attempts every free even after a sticky synchronization or free error") {
    val driver = new Blocks():
      override def synchronize(): Unit = throw CudaError("synchronization failed")
      override def free(ptr: DevPtr): Unit =
        super.free(ptr)
        if live.nonEmpty then throw CudaError("free failed")
    val arena = DeviceMemory(driver)
    for _ <- 0 until 3 do arena.alloc(granule)
    intercept[CudaError](arena.release())
    assert(driver.live.isEmpty)
    arena.release()
  }

  test("a trial frees earlier allocations after a later allocation or upload fails") {
    val driver = Blocks()
    for failAlloc <- Seq(true, false) do
      intercept[RuntimeException](driver.temporary { alloc =>
        alloc(granule)
        if failAlloc then alloc(fourGiB) else throw IllegalStateException("trial upload failed")
      })
      assert(driver.live.isEmpty)
  }

  test("a released arena drops shortage callbacks while its owner is still held") {
    val arena = DeviceMemory(Blocks())
    val collected = new java.lang.ref.ReferenceQueue[() => Boolean]
    def attach() =
      val owned = new java.util.concurrent.atomic.AtomicBoolean(true)
      val callback: () => Boolean = () => owned.getAndSet(false)
      arena.onShortage(callback)
      new java.lang.ref.WeakReference(callback, collected)
    val callback = attach()
    assert(callback.get() != null)
    arena.release()
    // The callback is a closure over slot memory. Keep the arena strongly reachable
    // through collection so the assertion exercises its actual registration table.
    System.gc()
    assert(collected.remove(5000) eq callback)
    intercept[IllegalArgumentException](arena.onShortage(() => false))
    java.lang.ref.Reference.reachabilityFence(arena)
  }

  test("concurrent draft hints and page acquisitions see one frozen plan per geometry") {
    val arena = DeviceMemory(Blocks())
    assert(arena.granule > 0)
    val gate = new java.util.concurrent.CountDownLatch(1)
    val widths = (1L to 256L).map(_ * 1024)
    def plans() = widths.map(arena.pageAllocation)
    val workers = java.util.concurrent.Executors.newFixedThreadPool(4)
    try
      val hints = Vector.fill(4)(workers.submit(() => { gate.await(); plans() }))
      gate.countDown()
      val serving = widths.map { bytes =>
        val page = arena.pagePool.acquire(bytes)
        arena.pagePool.give(page)
        arena.pageAllocation(bytes)
      }
      hints.foreach(_.get().lazyZip(serving).foreach((hint, used) => assert(hint eq used)))
    finally
      workers.close()
      arena.release()
  }

  test("five 48-layer Q8 pages occupy one 16 MiB slab on a 4 GiB device") {
    val bytes = 2 * 64 * 48 * KvCacheType.q8RowBytes(512)
    val plan = KvSlabs(bytes, granule, fourGiB)
    assertEquals(plan, PageAllocation(bytes, 5, 16 * mib))
    assertEquals(plan.cache(32768, 4), 410 * 16 * mib)
    assertEquals(plan.cache(0, 4), 0L)
    assertEquals(plan.cache(65, 3), 2 * plan.slabBytes)
    for size <- Seq(small, bytes, granule + 16, 13 * mib / 8, 32 * mib + 16); free <- Seq(0L, 257 * mib, fourGiB) do
      val p = KvSlabs(size, granule, free)
      assert(p.slabBytes <= (free / 256).max(Math.ceilDiv(size, granule) * granule))
      assertEquals(p.slabBytes % granule, 0L)
      assertEquals(p.pagesPerSlab, p.slabBytes / size)
    assertEquals(KvSlabs(small, granule, fourGiB), PageAllocation(small, 8, granule))
    assertEquals(KvSlabs(granule, granule, fourGiB), PageAllocation.single(granule))
    assertEquals(KvSlabs(bytes, 1, fourGiB), PageAllocation.single(bytes))
    assertEquals(KvSlabs(0, granule, fourGiB), PageAllocation.single(0))
    intercept[ArithmeticException](plan.bytes(Long.MaxValue))
  }

  test("slots fill slabs together in the context choice, reserves, expert fit and load footprint") {
    val bytes = 2 * 64 * 48 * KvCacheType.q8RowBytes(512)
    val plan = KvSlabs(bytes, granule, fourGiB)
    val needs = Footprint(Nil, 0, Seq.fill(48)(Footprint.Cached(KvCacheType.q8RowBytes(512), Int.MaxValue)), 65)
    val paged = needs.withSharing(true).copy(sharedPages = Some(plan))
    assertEquals(paged.cache(65, 3), 32 * mib)
    assert(paged.refusal(MemoryUse(16 * mib - 1, fourGiB)).nonEmpty)
    assertEquals(paged.refusal(MemoryUse(16 * mib, fourGiB)), None)
    val full = plan.cache(8191, 4)
    val beginning = plan.cache(4096, 1)
    val budget = Engine.cacheBudget(8191, 4, Some(full * 2), needs.cache(_), Some(plan))
    assertEquals(budget, Engine.CacheBudget(full, 0, full - beginning))
    val capped = Engine.cacheBudget(8191, 4, Some(fourGiB / 8), needs.cache(_), Some(plan))
    assertEquals(capped.reserved, fourGiB / 16)
    assertEquals(capped.more + capped.reserved, full)
    val expert = 128 * mib
    val threshold = full + expert + Footprint.ScratchReserve
    assertEquals(ExpertCache.atLoad(expert, None, threshold, capped.reserved, capped.more), ExpertLoad.Fill(expert))
    assertEquals(ExpertCache.atLoad(expert, None, threshold - 1, capped.reserved, capped.more), ExpertLoad.Scratch)
    assertEquals(ExpertCache.atLoad(expert, None, full + expert - 1, capped.reserved, capped.more), ExpertLoad.Context)
    val options = EngineOptions(parallel = 4, contextAsFits = true)
    // The slots have what is free but the scratch, and half of it at the least (`SlotFit.room`).
    val beside = full + Footprint.ScratchReserve.min(full)
    assertEquals(Engine.slotContext(8192, options, Some(beside - 1), needs.cache(_), Some(plan)), 8192 - Footprint.Step)
    assertEquals(Engine.slotContext(8192, options, Some(beside), needs.cache(_), Some(plan)), 8192)
  }

  test("the format choice counts whole slabs for all slots, and the plain layout keeps its own cost") {
    val arena = DeviceMemory(Blocks())
    val bytes = 2 * 64 * 48 * KvCacheType.q8RowBytes(512)
    val native = Footprint(Nil, fourGiB - 48 * mib, Seq(Footprint.Cached(bytes / 128, Int.MaxValue)), 65)
    val packed = native.copy(layers = Seq(Footprint.Cached(bytes / 256, Int.MaxValue)))
    val plain = KvFormatNeeds(65, 3, native, packed, Set(128), None)
    val shared = plain.copy(native = native.withSharing(true), packed = packed.withSharing(true))
    assertEquals(Fits.choice(Some(plain), KvCacheType.Auto, arena).format, KvCacheType.Native)
    assertEquals(Fits.choice(Some(shared), KvCacheType.Auto, arena).format, KvCacheType.Q8)
  }

  test("automatic KV selection leaves room for the dedicated weight allocation") {
    val positions = 4096
    def needs(row: Long) =
      Footprint(Seq(40 * mib + 256), 0, Seq(Footprint.Cached(row, positions)), positions).withSharing(true)
    val wanted = KvFormatNeeds(positions, 1, needs(2048), needs(KvCacheType.q8RowBytes(1024)), Set(128), None)
    def format(free: Long) =
      val arena = DeviceMemory(Blocks(free))
      try Fits.choice(Some(wanted), KvCacheType.Auto, arena).format
      finally arena.release()
    // 42 MiB for the dedicated block, plus 16 MiB for both native KV planes.
    assertEquals(format(58 * mib), KvCacheType.Native)
    assertEquals(format(57 * mib), KvCacheType.Q8)
  }

  test("carve, return, reuse, drain only empty slabs and close with a live interior page") {
    val blocks = Blocks()
    val arena = DeviceMemory(blocks)
    val pool = arena.pagePool
    val pages = Vector.fill(9)(pool.acquire(small))
    assertEquals(blocks.live.size, 2)
    assertEquals(pages.take(8), Vector.tabulate(8)(i => pages.head + i * small))
    assert(pages.forall(_.address % 16 == 0))
    pool.give(pages(2))
    assert(!pool.drain())
    assertEquals(pool.acquire(small), pages(2))
    pages.dropRight(1).filterNot(_ == pages(3)).foreach(pool.give)
    pool.give(pages.last)
    assertEquals(pool.pooledBytes, granule)
    assert(pool.drain())
    assertEquals(blocks.live.keySet.toSet, Set(pages.head))
    arena.release()
    assert(blocks.live.isEmpty)
    pool.give(pages(3))
    assertEquals(pool.take(small), None)
    assert(!pool.drain())
    intercept[IllegalArgumentException](pool.acquire(small))
    intercept[IllegalArgumentException](pool.acquire(0))
  }

  test("empty slabs drain before history, and after history even when it reports no driver free") {
    val blocks = Blocks()
    val arena = DeviceMemory(blocks)
    val pool = arena.pagePool
    val busy = pool.acquire(small)
    val idle = pool.acquire(granule)
    pool.give(idle)
    var asked = 0
    arena.onShortage { () =>
      asked += 1
      assertEquals(blocks.live.keySet.toSet, Set(busy))
      pool.give(busy)
      false
    }
    val whole = arena.alloc(fourGiB)
    assertEquals(asked, 1)
    assertEquals(blocks.live.keySet.toSet, Set(whole))
    arena.release()
  }

  test("draining before history can satisfy a request, and empty slabs over the idle budget are released") {
    val blocks = Blocks(32 * mib)
    val arena = DeviceMemory(blocks)
    val pool = arena.pagePool
    val idle = pool.acquire(small)
    pool.give(idle)
    arena.onShortage(() => fail("idle memory suffices"))
    val whole = arena.alloc(32 * mib)
    arena.release(whole)
    val page = pool.acquire(small)
    val other = arena.alloc(28 * mib)
    pool.give(page)
    assertEquals(pool.pooledBytes, 0L)
    assertEquals(blocks.live.keySet.toSet, Set(other))
    arena.release()
  }

  test("a nested failed state gives back its slices and slabs, including leases it already returned") {
    val blocks = Blocks()
    val arena = DeviceMemory(blocks)
    val pool = arena.pagePool
    val old = pool.acquire(small)
    val idle = pool.acquire(granule)
    pool.give(idle)
    val before = blocks.live.toMap
    intercept[IllegalStateException] {
      arena.allocatingState {
        assertEquals(pool.acquire(granule), idle)
        val second = arena.allocatingState(pool.acquire(small))
        assertEquals(second, old + small)
        pool.give(second)
        Vector.fill(9)(pool.acquire(small))
        throw IllegalStateException("failed build")
      }
    }
    assertEquals(blocks.live.toMap, before)
    assertEquals(pool.pooledBytes, granule)
    assertEquals(pool.acquire(granule), idle)
    assertEquals(Vector.fill(7)(pool.acquire(small)).toSet, (1 to 7).map(i => old + i * small).toSet)
    assertEquals(blocks.live.toMap, before)
    arena.release()
  }

  test("rollback restores a previously idle slab even when the failed build used its admission budget") {
    val blocks = Blocks(32 * mib)
    val arena = DeviceMemory(blocks)
    val pool = arena.pagePool
    val page = pool.acquire(small)
    pool.give(page)
    intercept[IllegalStateException] {
      arena.allocatingState {
        assertEquals(pool.acquire(small), page)
        arena.alloc(28 * mib)
        pool.give(page)
        throw IllegalStateException("discard the state")
      }
    }
    assertEquals(pool.pooledBytes, granule)
    assertEquals(blocks.live.keySet.toSet, Set(page))
    arena.release()
  }

  test("a page reclaimed inside a live slab satisfies a shortage even if the slab allocation fails") {
    val blocks = Blocks(8 * mib)
    val arena = DeviceMemory(blocks)
    val pool = arena.pagePool
    val pages = Vector.fill(8)(pool.acquire(small))
    arena.alloc(6 * mib)
    arena.onShortage { () =>
      pool.give(pages(2))
      true
    }
    assertEquals(pool.acquire(small), pages(2))
    assertEquals(blocks.live.size, 2)
    arena.release()
  }

  test("an append that fails partway restores the old table and frees its newly opened slab") {
    val blocks = Blocks(8 * mib)
    val arena = DeviceMemory(blocks)
    val pool = arena.pagePool
    val table = KvPages[DevPtr](32 * 64, () => pool.acquire(small), pool.give, (_, _) => (), pool)
    table.prepare(0, 64)
    val before = table.pages
    val ballast = arena.alloc(4 * mib)
    val live = blocks.live.toMap
    intercept[CudaError](table.prepare(64, 17 * 64))
    assert(table.pages eq before)
    assertEquals(blocks.live.toMap, live)
    arena.release(ballast)
    table.prepare(64, 17 * 64)
    assertEquals(table.pages.head, before.head)
    assertEquals(table.pages.distinct.size, 17)
    arena.release()
  }

  test("bounded product scratch releases the last operand before growth and recovers from shortage") {
    val driver = Blocks(8 * granule)
    val memory = DeviceMemory(driver)
    val scratch = memory.scratch(replace = true)
    val small = scratch(4 * granule)
    assertEquals(scratch(1), small)
    val bigger = scratch(7 * granule)
    assertEquals(driver.live.keySet.toSet, Set(bigger))
    intercept[CudaError](scratch(9 * granule))
    assert(driver.live.isEmpty)
    assertEquals(scratch(0), DevPtr.Null)
    assert(scratch(1) != bigger)
    memory.release()
    assert(driver.live.isEmpty)
  }

  test("warm encoder passes reuse the allocation without synchronizing") {
    var syncs = 0
    val driver = new Blocks():
      override def synchronize(): Unit = syncs += 1
    val arena = DeviceMemory(driver)
    val workspace = EncoderWorkspace(arena, () => ())
    val layout = EncoderLayout(16, 1, 32, 64, false)
    val first = workspace.use(layout)(identity)
    assertEquals(workspace.use(layout)(identity), first)
    assertEquals(syncs, 0)
    arena.release()
  }

  test("a failed free after OOM is reported even when the next pass would succeed") {
    var attempts = 0
    val driver = new Blocks():
      override def free(ptr: DevPtr): Unit =
        if attempts == 1 then throw CudaError("cuMemFree: invalid value")
        super.free(ptr)
    val arena = DeviceMemory(driver)
    val workspace = EncoderWorkspace(arena, () => ())
    val error = intercept[RuntimeException](workspace.use(EncoderLayout(16, 1, 32, 64, false)) { _ =>
      attempts += 1
      if attempts == 1 then throw CudaError("pass shortage", outOfMemory = true)
    })
    assert(!scallama.DenseLoading.shortage(error))
    assert(error.getMessage.contains("cuMemFree"))
    assert(error.getSuppressed.exists(_.getMessage == "pass shortage"))
    assertEquals(attempts, 1)
    attempts += 1
    arena.release()
  }

  test("failed decoder attention calibration releases every trial operand including earlier sizes") {
    val driver = Blocks(4 * granule)
    val arena = DeviceMemory(driver)
    val scores = arena.scratch()
    val weights = arena.scratch()
    val held = arena.alloc(granule)
    val attempted = new java.util.concurrent.atomic.AtomicBoolean()
    val backend = new scallama.backend.CpuBackend():
      override def embeddingTrials[A](run: => A): A = arena.trialScratch(run)
      override def calibrateAttention(heads: Seq[scallama.backend.Heads], positions: Int, rows: Int): Unit =
        attempted.set(true)
        scores(granule)
        scores(granule * 2)
        weights(granule * 4): Unit
      override def kvCache(layout: scallama.backend.KvLayout): KvCache =
        assertEquals(driver.live.keySet.toSet, Set(held), "scratch must unwind before the first slot")
        super.kvCache(layout)
    scallama.model.SlidingWindowFixture.modelFile(55, family = "qwen3", everywhere = true, pooling = Some(3)) { file =>
      scala.util.Using.resource(new Engine("pooled", scallama.gguf.GgufFile.open(file.path), _ => None, None,
          EngineOptions(contextSize = 16), Some(() => backend))) { engine =>
        assert(attempted.get())
        assert(engine.embed("ab").isRight)
      }
    }
    assertEquals(driver.live.keySet.toSet, Set(held))
    assertEquals(scores.capacity, 0L)
    val serving = scores(granule)
    arena.trialScratch(scores(2 * granule))
    assertEquals(scores(granule), serving)
    assertEquals(driver.live.keySet.toSet, Set(held, serving))
    arena.release()
  }

  test("a shared device fault wakes an idle decoder and releases its backend") {
    val ordinal = -new java.security.SecureRandom().nextInt(1, Int.MaxValue)
    val stopped = new java.util.concurrent.CountDownLatch(1)
    val backend = new scallama.backend.CpuBackend():
      override def cudaOrdinal = Some(ordinal)
      override def close(): Unit =
        super.close()
        stopped.countDown()
    scallama.model.SlidingWindowFixture.modelFile(55, family = "qwen3", everywhere = true, pooling = Some(3)) { file =>
      scala.util.Using.resource(new Engine("decoder", scallama.gguf.GgufFile.open(file.path), _ => None, None,
          EngineOptions(contextSize = 16), Some(() => backend))) { engine =>
        CudaError.observed(ordinal, CudaError("sticky readback", terminal = true))
        assertWaited(stopped.await(3, java.util.concurrent.TimeUnit.SECONDS), "idle worker still owns its backend")
        assert(engine.nextTokenLogProbs(scallama.Prompt.Raw("a"), 1).left.exists(_.code == "device_unavailable"))
      }
    }
  }

  test("a decoder shortage waits for a live pass and keeps the reclaimed bytes through its retry") {
    import java.util.concurrent.{CompletableFuture, CountDownLatch, TimeUnit}
    val entered = new CountDownLatch(1)
    val finish = new CountDownLatch(1)
    val shortage = new CountDownLatch(1)
    val retrying = new CountDownLatch(1)
    val allocate = new CountDownLatch(1)
    val driver = new Blocks(2 * granule):
      override def alloc(bytes: Long): DevPtr =
        if bytes == 2 * granule then
          if memory.free < bytes then shortage.countDown()
          else
            retrying.countDown()
            require(allocate.await(5, TimeUnit.SECONDS))
        super.alloc(bytes)
    val shared = new EncoderMemory
    val encoder = DeviceMemory(driver)
    val decoder = DeviceMemory(driver, Some(shared))
    val workspace = EncoderWorkspace(encoder, () => (), Some(shared))
    val layout = EncoderLayout(16, 1, 32, 64, false)
    scala.util.Using.resources(shared.lend(workspace), java.util.concurrent.Executors.newVirtualThreadPerTaskExecutor()) { (_, workers) =>
      val pass = CompletableFuture.runAsync(() => workspace.use(layout) { ptr =>
        entered.countDown()
        require(finish.await(10, TimeUnit.SECONDS), "timed out waiting for finish")
        assert(driver.live.contains(ptr))
      }, workers)
      try
        require(entered.await(10, TimeUnit.SECONDS), "timed out waiting for entered")
        val kv = CompletableFuture.supplyAsync(() => decoder.alloc(2 * granule), workers)
        require(shortage.await(10, TimeUnit.SECONDS), "timed out waiting for shortage")
        finish.countDown()
        pass.get(5, TimeUnit.SECONDS)
        require(retrying.await(10, TimeUnit.SECONDS), "timed out waiting for retrying")
        // A queued pass observes the decoder allocation once the exclusive retry ends.
        val next = CompletableFuture.supplyAsync(() => workspace.budget, workers)
        allocate.countDown()
        assertEquals(next.get(5, TimeUnit.SECONDS), 0L)
        assertEquals(driver.live.keySet.toSet, Set(kv.get(5, TimeUnit.SECONDS)))
      finally
        finish.countDown()
        allocate.countDown()
    }
    decoder.release()
    encoder.release()
  }

  test("a shared pool can size cache slabs despite changes to available host memory") {
    val driver = new Blocks():
      override def integrated = true
      private val queries = java.util.concurrent.atomic.AtomicLong()
      override def memory: MemoryUse =
        val use = super.memory
        use.copy(free = use.free - queries.incrementAndGet() * 4096L)
    assertEquals(Fits.page(driver), granule)
    assert(driver.live.isEmpty)
    val full = new Blocks(mib):
      override def integrated = true
    assertEquals(Fits.page(full), 1L)
    assert(full.live.isEmpty)
  }

  test("optional granule probes propagate a lost context and release the probe") {
    val lost = CudaError("lost CUDA context", terminal = true)
    val driver = new Blocks():
      override def allocationBytes(ptr: DevPtr): Option[Long] = throw lost
    assert(intercept[CudaError](Fits.page(driver)) eq lost)
    assert(driver.live.isEmpty)
    val refused = new Blocks():
      override def alloc(bytes: Long): DevPtr = throw lost
    assert(intercept[CudaError](Fits.page(refused)) eq lost)
  }
