package scallama.cuda

import java.lang.foreign.{Arena, MemorySegment}
import java.lang.foreign.ValueLayout.JAVA_FLOAT
import java.util.concurrent.{ExecutionException, Executors}
import scallama.{CardSuite, Engine, Fixtures, Sizes}
import scallama.backend.{Activation, Backend, Closing, CpuBackend, ExpertLoad, Footprint, KvLayout, StartProgress}
import scallama.gguf.{GgmlType, TensorInfo}
import scala.collection.mutable
import scala.util.Using

class ExpertCacheSuite extends CardSuite:
  // The first CUDA probe compiles the backend's kernels. Keep it outside the timed tests.
  override def beforeAll(): Unit =
    val _ = Fixtures.hasCuda

  private val count = 68
  private val first = 0 until 64
  /** An expert has three numbers, and its slot ends on a whole load boundary. */
  private val bytes = Sizes.aligned(3L * JAVA_FLOAT.byteSize(), DevExperts.LoadBoundary)

  /** No layer here has down matrices that the card writes anew. */
  private def unneeded: Driver#Kernel = fail("a kernel was asked for")

  private def weights(start: Int): MemorySegment =
    MemorySegment.ofArray(Array.tabulate(count)(i => (start + i).toFloat))

  private def register(cache: ExpertCache, up: MemorySegment = weights(101)): DevExperts =
    def tensor(name: String, data: MemorySegment) = TensorInfo(name, IArray(count, 1, 1), GgmlType.F32, data)
    cache.register(tensor("gate", weights(1)), tensor("up", up), tensor("down", weights(201)))

  private def read(driver: Driver, entries: Map[Int, DevPtr]): Map[Int, Seq[Float]] =
    entries.map { (expert, ptr) =>
      val actual = new Array[Float](3)
      driver.download(ptr, actual)
      expert -> actual.toSeq
    }

  private def expected(experts: Seq[Int]): Map[Int, Seq[Float]] =
    experts.map(e => e -> Seq(e + 1f, e + 101f, e + 201f)).toMap

  private def withDevice(check: (Driver, DeviceMemory) => Unit): Unit =
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      try check(driver, memory)
      finally memory.release()
    }

  private def failsOnConfinedMatrix[A](run: => A): Unit =
    Using.resource(Executors.newSingleThreadExecutor()) { worker =>
      val failed = worker.submit(() => run)
      assert(intercept[ExecutionException](failed.get()).getCause.isInstanceOf[WrongThreadException])
    }

  test("shutdown drains workers before unmapping when synchronization and another cleanup fail") {
    val sync = CudaError("synchronize")
    val pinned = CudaError("pinned")
    val steps = mutable.ArrayBuffer.empty[String]
    val mapping = Arena.ofShared()
    val data = mapping.allocate(4)
    val cpu = Executors.newSingleThreadExecutor()
    val promotion = Executors.newSingleThreadExecutor()
    val release = new java.util.concurrent.CountDownLatch(1)
    def reader(): Int =
      release.await()
      data.get(java.lang.foreign.ValueLayout.JAVA_INT, 0)
    val readers = Seq(cpu, promotion).map(_.submit(() => reader()))
    val error = intercept[CudaError] {
      Closing.inOrder(() => throw sync, () => release.countDown(), cpu.close, () => throw pinned,
        promotion.close, () => { steps += "unmap"; mapping.close() })
    }
    assertEquals(error, sync)
    assert(error.getSuppressed.contains(pinned))
    assertEquals(readers.map(_.get()), Seq(0, 0))
    assertEquals(steps.toList, List("unmap"))
  }

  test("every future slot pays two rounded recurrent allocations in addition to the first slot") {
    val page = 65536L
    val planes = Seq(page + 1, 4L)
    val backend = new CpuBackend:
      override private[scallama] def allocationBytes(bytes: Long): Long = ExpertCache.rounded(bytes, page)
    Using.resource(backend) { b =>
      val later = b.recurrentBytes(planes, 31)
      assertEquals(later + b.recurrentBytes(planes, 1), 32 * 3 * page)
      assertEquals(b.recurrentBytes(planes, 0), 0L)
    }
  }

  test("failed pinned growth keeps the old allocation live through retry and releases each buffer once") {
    val freed = mutable.ArrayBuffer.empty[MemorySegment]
    var failGrowth = true
    val pinned = ExpertCache.PinnedBuffer(
      size =>
        if size == 24 && failGrowth then throw CudaError("pinned allocation failed")
        MemorySegment.ofArray(new Array[Byte](size.toInt)),
      segment => freed += segment,
    )
    val original = pinned(12)
    intercept[CudaError](pinned(24))
    assert(freed.isEmpty)
    assertEquals(pinned(12), original)
    failGrowth = false
    val grown = pinned(24)
    assertEquals(freed.toList, List(original))
    pinned.close()
    pinned.close()
    assertEquals(freed.toList, List(original, grown))
  }

  test("a release error during pinned growth leaves the replacement owned and retires the old address") {
    val allocated = mutable.ArrayBuffer.empty[MemorySegment]
    val released = mutable.ArrayBuffer.empty[MemorySegment]
    val error = CudaError("cuMemFreeHost failed")
    val pinned = ExpertCache.PinnedBuffer(
      size =>
        val segment = MemorySegment.ofArray(new Array[Byte](size.toInt))
        allocated += segment
        segment,
      segment =>
        released += segment
        if segment == allocated.head then throw error,
    )
    val original = pinned(12)
    assertEquals(intercept[CudaError](pinned(24)), error)
    assertEquals(allocated.size, 2)
    val replacement = allocated(1)
    assertEquals(pinned(24), replacement)
    assertEquals(allocated.size, 2)
    assertEquals(released.toList, List(original))
    pinned.close()
    pinned.close()
    assertEquals(released.toList, List(original, replacement))
  }

  test("on the 12 GiB card the capped reservation admits experts that crowd out a context of 131072") {
    val gib = 1L << 30
    val free = 10 * gib - gib / 4 // 10 GiB free before calibration, 9.75 at prefetch
    val payload = 3 * gib
    val bytes = (positions: Int) => positions * 65536L
    val kv = Engine.cacheBudget(131072, 1, Some(10 * gib), bytes)
    assertEquals(kv, Engine.CacheBudget(5 * gib, 3 * gib, 5 * gib))
    // Counting only the first quarter GiB beside the reservation used to admit all experts.
    assertEquals(ExpertCache.atLoad(payload, None, free, kv.reserved, bytes(4096)), ExpertLoad.Fill(payload))
    assertEquals(ExpertCache.atLoad(payload, None, free, kv.reserved, kv.more), ExpertLoad.Context)
    val exactFit = 8 * gib + payload + Footprint.ScratchReserve
    assertEquals(ExpertCache.atLoad(payload, None, exactFit, kv.reserved, kv.more), ExpertLoad.Fill(payload))
  }

  test("the remaining expert cap and live device memory must each cover the payload") {
    val payload = 100L
    val reserved = 50L
    val more = 25L
    val free = Footprint.ScratchReserve + reserved + more + payload
    assertEquals(ExpertCache.atLoad(payload, Some(payload), free, reserved, more), ExpertLoad.Fill(payload))
    assertEquals(ExpertCache.atLoad(payload, Some(payload - 1), free, reserved, more), ExpertLoad.CacheLimit)
    assertEquals(ExpertCache.atLoad(payload, Some(payload), free - 1, reserved, more), ExpertLoad.Scratch)
    assertEquals(ExpertCache.atLoad(payload, None, reserved + more + payload - 1, reserved, more), ExpertLoad.Context)
    assert(ExpertLoad.Scratch.line(8192).contains("fit, with too little memory left for scratch"))
  }

  test("one token can route through every pool when the full KV and a staging layer leave too little room") {
    val mib = 1L << 20
    val size = ExpertPools.Size(24 * mib, 128, 8)
    val free = 9 * (1L << 30) + 511 * mib
    assertEquals(ExpertPools.slots(Seq(size), 3L << 30, free, 8L << 30, None, 0L, 1L), Seq(8))
    val mixed = Seq(size, ExpertPools.Size(mib, 16, 2))
    val floor = (8 * 24 + 2) * mib
    assertEquals(ExpertPools.slots(mixed, 3L << 30, floor, 8L << 30, None, 0L, 1L), Seq(8, 2))
    for (live, cap) <- Seq((floor - 1, None), (floor, Some(floor - 1))) do
      val error = intercept[IllegalArgumentException](ExpertPools.slots(mixed, 3L << 30, live, 0, cap, 0L, 1L))
      assert(error.getMessage.contains(s"one token needs at least $floor bytes"), error.getMessage)
    assertEquals(ExpertPools.slots(Seq(size), 0L, 11 * size.bytes, 0L, Some(Long.MaxValue), 0L, 1L), Seq(11))
  }

  test("CUDA load fills the cache or leaves the first lookup room beside a KV that grows to its full size") {
    assume(Fixtures.hasCuda, "no CUDA device")
    for way <- Seq("fill", "decline", "by-use") do
      val declined = way != "fill"
      val forced = way == "by-use"
      Using.resource(CudaBackend(exact = true, expertsBy = Some(if forced then "by-use" else "host"))) { gpu =>
        val dim = 32
        val slotBytes = 3L * dim * dim * 4
        def matrices(name: String) =
          Fixtures.f32Tensor(name, count * dim, dim, Array.fill(count * dim * dim)(0.01f)).copy(shape = IArray(count, dim, dim))
        val set = gpu.experts(matrices("gate"), matrices("up"), matrices("down"), used = 2)
        val router = gpu.weight(Fixtures.f32Tensor("router", count, dim, Array.fill(count * dim)(0.1f)))
        val in = gpu.alloc(dim)
        val out = gpu.alloc(dim)
        gpu.write(in, Array.fill(dim)(1f), dim)
        val beginning = KvLayout.dense(64, Seq(64))
        val full = KvLayout.dense(32768, Seq(64))
        val kv = gpu.kvCache(beginning)
        val growth = gpu.kvCacheBytes(full) - gpu.kvCacheBytes(beginning)
        // Represent the other slots by a reservation, keeping the real allocations small.
        if declined then gpu.reserve(gpu.deviceMemory.get.free - Footprint.ScratchReserve - growth / 2)
        val choice = gpu.prefetchAtLoad(growth)
        if declined then
          assertEquals(choice, Some(if forced then ExpertLoad.ByRequest else ExpertLoad.Scratch))
          assertEquals(gpu.expertCache, None)
        else
          assertEquals(choice, Some(ExpertLoad.Fill(count * slotBytes)))
          assertEquals(gpu.expertCache.map(_.loaded), Some(count.toLong))
        gpu.expertFfn(in, 1, router, set, 2, Activation.Silu, out)
        assertEquals(gpu.expertCache.map(_.cachedBytes), Some((if declined then 2 else count) * slotBytes))
        val grown = gpu.grownKv(kv, Seq(full), rows = 0)
        assertEquals(grown.layout, Some(full))
        gpu.releaseKv(grown.cache)
      }
  }

  test("a cap below one token's experts reports the floor at load and first lookup") {
    withDevice { (driver, memory) =>
      val cap = bytes * first.size - 1
      val cache = ExpertCache(driver, memory, Some(cap), unneeded)
      try
        val set = register(cache)
        val decoded = DecodedWeights(memory, () => false)
        val message = cache.prefetch(0L, false, decoded, StartProgress.Silent).get.line(8192)
        val required = s"one token needs at least ${cap + 1} bytes"
        assert(message.contains(required) && message.contains(s"cap has $cap bytes left"), message)
        assert(intercept[IllegalArgumentException](cache.locate(set, Seq(0), true)).getMessage.contains(required))
        assertEquals(cache.usage, None)
      finally cache.close()
    }
  }

  test("a dense target lends decoded weights only when that admits the registered experts") {
    assume(Fixtures.ownDeviceMemory, Fixtures.SharedMemoryReason)
    withDevice { (driver, memory) =>
      val cache = ExpertCache(driver, memory, None, unneeded)
      try
        val block = 64L << 20
        val decoded = DecodedWeights(memory, () => !cache.registered, most = block)
        decoded.expect(block)
        assert(decoded.place(DevPtr(1L), block, _ => true).isDefined)
        register(cache)
        val free = memory.free
        val cannotFit = free + block
        assertEquals(cache.prefetch(cannotFit, false, decoded, StartProgress.Silent), Some(ExpertLoad.Context))
        assertEquals(decoded.heldBytes, block)
        val canLend = free - Footprint.ScratchReserve + block / 2
        assertEquals(cache.prefetch(canLend, false, decoded, StartProgress.Silent), Some(ExpertLoad.Fill(count * bytes)))
        assertEquals(decoded.heldBytes, 0L)
        assertEquals(cache.usage.map(_.loaded), Some(count.toLong))
      finally cache.close()
    }
  }

  test("explicit contexts release calibration operands before sizing the expert pool") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val budget = DeviceBudget()
    budget.withBackend { backend =>
      val cache = backend.setup.expertStore
      val _ = register(cache)
      val operand = backend.arena.scratch(replace = true)
      budget.leave(Footprint.ScratchReserve + count * bytes)
      val _ = operand(4096)
      assert(operand.capacity >= 4096)
      val choice = cache.prefetch(0L, false, backend.setup.decodedWeights, StartProgress.Silent)
      assertEquals(choice, Some(ExpertLoad.Fill(count * bytes)))
      assertEquals(operand.capacity, 0L)
    }
  }

  test("where every expert fits the card holds them and their table, and no memory for staging") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val budget = DeviceBudget()
    budget.withBackend { backend =>
      val cache = backend.setup.expertStore
      val _ = register(cache)
      assertEquals(cache.fits(0L), Some(ExpertLoad.Fill(count * bytes)))
      val before = budget.used
      cache.fill(_ => ())
      // The table has an address of eight bytes for each expert.
      assertEquals(budget.used - before, count * (bytes + 8L))
    }
  }

  test("where every expert fits they come at once and stay, and the layer has a table of where they are") {
    withDevice { (driver, memory) =>
      val cache = ExpertCache(driver, memory, Some(2 * count * bytes), unneeded)
      try
        val (one, other) = (register(cache), register(cache))
        assertEquals(cache.table(one), None)
        assertEquals(cache.fits(0L), Some(ExpertLoad.Fill(2 * count * bytes)))
        var told = 0L
        cache.fill(told += _)
        assertEquals(told, 2 * count * bytes)
        assertEquals(cache.fits(0L), None) // nothing is left to bring
        assertEquals(cache.usage.map(u => (u.loaded, u.staged, u.uploadedBytes)), Some((2L * count, 0L, 2 * count * bytes)))
        for set <- Seq(one, other) do
          val where     = cache.locate(set, 0 until count, replacing = true)
          val addresses = new Array[Int](2 * count)
          driver.download(cache.table(set).get, addresses)
          // The table has each expert's address, eight bytes each, the lower half first.
          assertEquals((0 until count).map(e => (addresses(2 * e) & 0xffffffffL) | addresses(2 * e + 1).toLong << 32), (0 until count).map(where(_).address))
          assertEquals(read(driver, where), expected(0 until count))
        assertEquals(cache.usage.map(_.loaded), Some(2L * count))
      finally cache.close()
    }
  }

  test("where not every expert fits nothing comes ahead, and a layer has no table") {
    withDevice { (driver, memory) =>
      val cache = ExpertCache(driver, memory, Some(first.size * bytes), unneeded)
      try
        val set = register(cache)
        assertEquals(cache.fits(0L), Some(ExpertLoad.CacheLimit))
        assertEquals(cache.usage, None)
        cache.locate(set, first, replacing = true)
        cache.locate(set, Seq(64, 65, 66, 67), replacing = true)
        assertEquals(cache.table(set), None)
      finally cache.close()
    }
  }

  test("a layer whose experts have all come by use has its table with the last of them") {
    withDevice { (driver, memory) =>
      val cache = ExpertCache(driver, memory, Some(count * bytes), unneeded)
      try
        val set = register(cache)
        cache.locate(set, first, replacing = true)
        assertEquals(cache.table(set), None)
        cache.locate(set, 60 until count, replacing = false)
        assert(cache.table(set).isDefined)
        cache.taken(8)
        assertEquals(cache.usage.map(u => (u.found, u.chosen, u.loaded)), Some((4L + 8L, 8L, count.toLong)))
      finally cache.close()
    }
  }

  test("failure assembling the second matrix preserves every resident and retries the same expert") {
    withDevice { (driver, memory) =>
      Using.resource(Arena.ofConfined()) { scope =>
        val up = scope.allocate(JAVA_FLOAT, count)
        up.copyFrom(weights(101))
        val cache = ExpertCache(driver, memory, Some(first.size * bytes), unneeded)
        try
          val set = register(cache, up)
          val original = cache.locate(set, first, replacing = true)
          val before = cache.usage.get
          // The gate can be read on either thread. The up matrix belongs to this one.
          failsOnConfinedMatrix(cache.locate(set, Seq(64), replacing = true))
          assertEquals(cache.usage.get, before)
          assertEquals(cache.locate(set, first, replacing = true), original)
          assertEquals(cache.usage.get.found, before.found + first.size)
          val retried = cache.locate(set, Seq(64), replacing = true)
          assertEquals(read(driver, retried), expected(Seq(64)))
          assertEquals(cache.usage.get.loaded, before.loaded + 1)
        finally cache.close()
      }
    }
  }

  test("an expert FFN retried after partial staging matches a fresh backend and the CPU reference") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(Arena.ofConfined()) { scope =>
      val dim = 32
      def tensor(name: String, seed: Int, rows: Int) =
        Fixtures.f32Tensor(name, rows, dim, Fixtures.randomVector(rows * dim, seed, 0.1f))
      def expert(name: String, seed: Int) = tensor(name, seed, 2 * dim).copy(shape = IArray(2, dim, dim))
      val gate = expert("gate", 1)
      val down = expert("down", 2)
      val up = expert("up", 3)
      val confined = scope.allocate(up.data.byteSize(), 64)
      confined.copyFrom(up.data)
      val router = tensor("router", 4, 2)
      val input = Fixtures.randomVector(dim, 5)
      def prepare(b: Backend): () => Array[Float] =
        val experts = b.experts(gate, up.copy(data = confined), down)
        val route = b.weight(router)
        val in = b.alloc(dim)
        val out = b.alloc(dim)
        b.write(in, input, dim)
        () =>
          b.expertFfn(in, 1, route, experts, 2, Activation.Silu, out)
          val result = new Array[Float](dim)
          b.read(out, 0, result)
          result

      val expected = Using.resource(CpuBackend())(b => prepare(b)())
      val fresh = Using.resource(CudaBackend(exact = true))(b => prepare(b)())
      Using.resource(CudaBackend(exact = true)) { gpu =>
        val run = prepare(gpu)
        failsOnConfinedMatrix(run())
        assertEquals(gpu.expertCache.get.loaded, 0L)
        val retried = run()
        assertEquals(retried.toSeq, fresh.toSeq)
        assert(Fixtures.relativeError(retried, expected) < 1e-5)
        assertEquals(gpu.expertCache.get.loaded, 2L)
      }
    }
  }

  for replacing <- Seq(true, false) do
    val destination = if replacing then "an LRU victim" else "batch scratch"
    test(s"a failed native copy into $destination retries like a fresh cache") {
      withDevice { (driver, memory) =>
        val budget = Some(first.size * bytes)
        var attempts = 0
        val cache = ExpertCache(driver, memory, budget, unneeded, Some { (to, from) =>
          val targeted = from.get(JAVA_FLOAT, 0L) == 66f // gate of expert 65
          if targeted then attempts += 1
          if targeted && attempts == 1 then
            // Write a prefix of the victim, or the whole scratch slot, before a native error.
            driver.upload(to, from.asSlice(0L, if replacing then 4L else bytes))
            driver.upload(DevPtr.Null, from)
          else driver.upload(to, from)
        })
        val fresh = ExpertCache(driver, memory, budget, unneeded)
        try
          val set = register(cache)
          val reference = register(fresh)
          val original = cache.locate(set, first, replacing = true)
          fresh.locate(reference, first, replacing = true)
          val error = intercept[CudaError](cache.locate(set, Seq(64, 65), replacing))
          assert(error.getMessage.contains("cuMemcpyHtoD"), error.getMessage)
          val partial = cache.usage.get
          assertEquals(partial.loaded, if replacing then 65L else 64L)
          // The experts of a batch are one upload: where it fails, none of them counts as here.
          assertEquals(partial.staged, 0L)
          assertEquals(partial.uploadedBytes, (if replacing then 65 else 64) * bytes)
          if replacing then
            assertEquals(read(driver, Map(1 -> original(1)))(1), Seq(66f, 102f, 202f))

          val needed = if replacing then 2 until 66 else 0 until 67
          val retried = cache.locate(set, needed, replacing)
          val actual = read(driver, retried)
          assertEquals(actual, read(driver, fresh.locate(reference, needed, replacing)))
          assertEquals(actual, expected(needed))
          assertEquals(retried.values.toSet.size, needed.size)
          assertEquals(attempts, 2)
          val after = cache.usage.get
          assertEquals(after.found, if replacing then 63L else 64L)
          assertEquals(after.loaded - partial.loaded, if replacing then 1L else 0L)
          assertEquals(after.staged - partial.staged, if replacing then 0L else 3L)
          assertEquals(after.uploadedBytes, (if replacing then 66 else 67) * bytes)
          if replacing then
            // Expert 1 used to occupy the damaged slot. It must now be loaded elsewhere.
            val old = cache.locate(set, Seq(1, 65), replacing = true)
            assertEquals(read(driver, old), expected(Seq(1, 65)))
            assertEquals(cache.usage.get.loaded, after.loaded + 1)
        finally
          fresh.close()
          cache.close()
      }
    }

  test("a partial pool whose every size has slots takes its stage at load, so staging a miss allocates nothing after readiness") {
    withDevice { (driver, memory) =>
      // The processor's trial reads the experts from its workers.
      Using.resource(Arena.ofShared()) { arena =>
        val (experts, dim) = (4, 256)
        def matrix(name: String, t: GgmlType, seed: Int) = scallama.ExpertFixture.quantized(name, IArray(experts, dim, dim), t, seed, arena)
        val (gate, up, down) = (matrix("gate", GgmlType.Q4_K, 1), matrix("up", GgmlType.Q4_K, 2), matrix("down", GgmlType.Q6_K, 3))
        val slot = (gate.data.byteSize() + up.data.byteSize() + down.data.byteSize()) / experts
        // A cap of two slots of four: every size has slots, and a pass stages the other two.
        val cache = ExpertCache(driver, memory, Some(2 * slot), unneeded)
        try
          val set = cache.register(gate, up, down, used = 2)
          val choice = cache.start(0L, None, false, DecodedWeights(memory, () => false), StartProgress.Silent, None)
          assert(choice.exists { case ExpertLoad.Hybrid(_) => true; case _ => false }, clues(choice))
          memory.ready(check = true)
          val placed = cache.placement(set).collect { case h: cache.Hybrid => h }.get
          val where = placed.addresses(set, 0 until experts, ahead = false)
          assertEquals(where.values.toSeq.distinct.size, experts)
          assertEquals(placed.addresses(set, LazyList.range(0, experts), ahead = false), where)
          assertEquals(cache.usage.map(_.staged), Some(2L))
        finally cache.close()
      }
    }
  }

  test("a device spares bytes when its free memory holds them, the scratch reserve and the margin, to the byte") {
    val free = 30L << 30
    val most = free - Footprint.ScratchReserve - ExpertCache.Spare
    assert(ExpertCache.spares(free, most))
    assert(!ExpertCache.spares(free, most + 1))
  }

  test("a card whose experts all fit beside the larger pass takes it") {
    // MiB on an RTX 4090, passes of 2,048 rows: free before the load, the count, and what the load then left beside every expert and the caches.
    val seen = Seq(("qwen4:latest, 24,000 positions", 23721L, 21332L, 2272L), ("qwen4:latest, 36,000 positions", 23721L, 21638L, 1966L),
      ("qwen3:30b, 40,000 positions", 23719L, 21460L, 2157L), ("gpt-oss:20b, 36,000 positions", 23719L, 13162L, 10492L))
    for (model, free, count, left) <- seen do
      assert((left << 20) >= Footprint.ScratchReserve && ExpertCache.spares(free << 20, count << 20), model)
      // The margin is for what the count misses.
      assert((free - count - left) << 20 <= ExpertCache.Spare, model)
  }

  test("an expert KV cache retries growth after parking the old planes before warning about a driver allocation") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val begin = KvLayout.dense(512, Seq(64))
      val full = KvLayout.dense(1024, Seq(64))
      val warnings = mutable.ArrayBuffer.empty[String]
      gpu.arena.reserveExperts(256 + gpu.kvCacheBytes(full))
      val cache = gpu.kvCache(begin)
      gpu.arena.ready(false, warnings += _)
      val grown = gpu.grownKv(cache, Seq(full), rows = 1)
      gpu.releaseKv(grown.cache)
      assertEquals((grown.layout, warnings.toList), (Some(full), List.empty[String]))
    }
  }
