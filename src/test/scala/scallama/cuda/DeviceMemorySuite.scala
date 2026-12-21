package scallama.cuda

class DeviceMemorySuite extends munit.FunSuite with DeviceBlocksFixture:
  test("driver growth within the library allowance passes and growth beyond it fails") {
    val driver = Blocks()
    val arena = DeviceMemory(driver)
    arena.ready(true, allowance = granule)
    val first = driver.alloc(1)
    arena.checkReady()
    val second = driver.alloc(1)
    val error = intercept[IllegalStateException](arena.checkReady())
    assert(error.getMessage.contains(s"${2 * granule} bytes after readiness"), error.getMessage)
    driver.free(second)
    driver.free(first)
  }

  test("the library allowance counts all driver growth since readiness") {
    val driver = Blocks()
    val arena = DeviceMemory(driver)
    arena.ready(true, allowance = granule)
    val first = driver.alloc(1)
    arena.checkReady()
    arena.checkReady()
    val second = driver.alloc(1)
    val error = intercept[IllegalStateException](arena.checkReady())
    assert(error.getMessage.contains(s"${2 * granule} bytes after readiness"), error.getMessage)
    driver.free(second)
    driver.free(first)
  }

  test("without a library allowance any driver growth fails split readiness") {
    val driver = Blocks()
    val arena = DeviceMemory(driver)
    arena.ready(true)
    val module = driver.alloc(1)
    val error = intercept[IllegalStateException](arena.checkReady())
    assert(error.getMessage.contains(s"$granule bytes after readiness"), error.getMessage)
    driver.free(module)
  }

  test("the library allowance does not admit an allocation of the split arena's own") {
    val driver = Blocks()
    val arena = DeviceMemory(driver)
    arena.ready(true, allowance = granule)
    val error = intercept[IllegalStateException](arena.alloc(granule))
    assert(error.getMessage.contains("after readiness"), error.getMessage)
    assert(intercept[IllegalStateException](arena.checkReady()) eq error)
  }

  test("a ready split changes experts and scratch ranges without another driver allocation") {
    val driver = Blocks()
    val arena = DeviceMemory(driver)
    val t = scallama.ExpertFixture.quantized("experts", IArray(4, 32, 32), scallama.gguf.GgmlType.Q8_0, 1)
    val set = DevExperts(0, t, t, t, 1)
    val tier = ExpertTier(Vector(set), 1, arena, None)
    val stage = arena.scratch(cached = true)
    val at = stage(4 * set.slotBytes)
    arena.reserveExperts(granule)
    arena.ready(true, allowance = DenseBudget.libraryAllowance(blas = true, batchKernel = true, partialExperts = true))
    // Two driver granules appeared on the real card even with batch attention.
    val library = driver.alloc(2 * granule)
    val before = driver.next
    val work = arena.scratch(replace = true)
    val slots = arena.checked {
      val seen = Seq(1, 2, 3).map { e =>
        tier.heat.observe(e, 10.0 * e)
        val move = tier.heat.candidate.get
        tier.heat.withdraw(move)
        work(e * 256L)
        tier.heat.publish(move)
        tier.find(set, e)
      }
      work.discard()
      // Reclaim the idle prompt operand before asking for the full state.
      val operand = arena.scratch()
      arena.pass(operand(granule / 2))
      val state = arena.lendingIdle(true)(arena.state(granule - 256))
      arena.release(state)
      seen
    }
    assertEquals((slots, stage(set.slotBytes), driver.next), (Seq.fill(3)(Option(tier.at(0))), at, before))
    val failure = intercept[IllegalStateException](arena.alloc(1))
    assert(intercept[IllegalStateException](arena.checkReady()) eq failure)
    arena.release()
    driver.free(library)
    assertEquals(driver.live.size, 0)
  }

  test("a driver that keeps free memory to itself grants a smaller workspace beside a partial pool") {
    // A card that also drove a desktop refused every block that left less than about 256 MiB free.
    class Keeping extends Blocks:
      var kept = 0L
      override def alloc(bytes: Long): DevPtr =
        if memory.free - bytes < kept then throw CudaError("shortage", outOfMemory = true)
        super.alloc(bytes)
    def left(kept: Long): Long =
      val driver = Keeping()
      val arena = DeviceMemory(driver)
      val pool = driver.alloc(fourGiB - 1700 * mib)
      driver.kept = kept
      try
        arena.reserveExperts(ExpertPools.workspace(driver.memory.free)*)
        driver.memory.free
      finally
        arena.release()
        driver.free(pool)
    assertEquals(Seq(0L, 8 * mib, 256 * mib, 512 * mib).map(left), Seq(128 * mib, 128 * mib, 256 * mib, 512 * mib))
    assert(intercept[CudaError](left(513 * mib)).outOfMemory)
    assertEquals(Seq(1000L, 300L, 400 * mib).map(ExpertPools.workspace), Seq(Seq(750L), Seq.empty, Seq(300, 236, 172).map(_ * mib)))
  }

  test("replacing a larger initial KV plane may use spare physical memory only outside strict checks") {
    def replace(check: Boolean): (Int, Boolean) =
      val driver = Blocks()
      val arena = DeviceMemory(driver)
      val initial = arena.state(2 * granule)
      arena.reserveExperts(granule)
      val warnings = scala.collection.mutable.ArrayBuffer.empty[String]
      arena.ready(check, warnings += _)
      val before = driver.next
      try
        arena.release(initial)
        try arena.state(2 * granule): Unit
        catch case e: CudaError if check && e.outOfMemory => ()
        arena.checkReady()
        (warnings.size, driver.next != before)
      finally arena.release()
    assertEquals((replace(true), replace(false)), ((0, false), (1, true)))
  }

  test("a workspace range remains unavailable until a failed synchronization is retried") {
    class Delayed extends Blocks:
      var failing = false
      override def synchronize(): Unit = if failing then throw IllegalStateException("unfinished")
    val driver = Delayed()
    val arena = DeviceMemory(driver)
    arena.reserveExperts(768)
    arena.ready(true)
    val first = arena.state(256)
    driver.failing = true
    intercept[IllegalStateException](arena.release(first))
    driver.failing = false
    val second = arena.state(256)
    val pending = arena.hasFailedFrees
    val third = arena.pass(arena.state(256))
    assertEquals((pending, second != first, third), (true, true, first))
    arena.release()
  }
