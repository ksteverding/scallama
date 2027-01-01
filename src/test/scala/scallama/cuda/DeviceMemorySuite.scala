package scallama.cuda

class DeviceMemorySuite extends munit.FunSuite with DeviceBlocksFixture:
  test("driver growth within the library allowance passes and growth beyond it fails") {
    checkAllowance(1)
  }

  test("the library allowance counts all driver growth since readiness") {
    checkAllowance(2)
  }

  private def checkAllowance(checks: Int): Unit =
    val driver = Blocks()
    val arena = DeviceMemory(driver)
    arena.ready(true, allowance = granule)
    val first = driver.alloc(1)
    for _ <- 0 until checks do arena.checkReady()
    val second = driver.alloc(1)
    val error = intercept[IllegalStateException](arena.checkReady())
    assert(error.getMessage.contains(s"${2 * granule} bytes after readiness"), error.getMessage)
    driver.free(second)
    driver.free(first)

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
    arena.ready(true, allowance = DenseBudget.libraryAllowance(blas = true))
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

  test("the most scratch held at once counts what a pass has replaced, and nothing that is planned apart") {
    val arena = DeviceMemory(Blocks())
    val (rows, table) = (arena.scratch(), arena.scratch(replace = true))
    val (stage, spare) = (arena.scratch(cached = true), arena.scratch(yielding = true))
    stage(5000)
    spare(7000)
    assertEquals(arena.mostScratch, 0L)
    // The first rows stay until the pass ends. The first table goes before the second is made.
    arena.pass { rows(1000); table(100); rows(3000); table(200) }
    assertEquals(arena.mostScratch, 1000L + 3000 + 200)
    arena.pass { rows(3500); table(200) }
    assertEquals(arena.mostScratch, 3000L + 3500 + 200)
    arena.settle()
    assertEquals(arena.mostScratch, 0L)
    arena.pass(rows(500))
    assertEquals(arena.mostScratch, 500L)
    arena.release()
  }

  test("the caches of sequences can have what the driver has free, or the workspace beside a partial expert pool") {
    val driver = Blocks()
    val arena = DeviceMemory(driver)
    assertEquals(arena.freeForKv, driver.memory.free)
    arena.reserveExperts(granule)
    assertEquals(arena.freeForKv, granule - 256)
    val states = Seq(1024L, 512L, 256L).map(arena.state(_))
    assertEquals(arena.freeForKv, granule - 256 - 1792)
    arena.release(states(1))
    assertEquals(arena.freeForKv, granule - 256 - 1280)
    arena.release()
  }

  test("the driver hears of every range of the workspace that changes its owner, and not of a pass that keeps its own") {
    class Listening extends Blocks:
      var moves = 0
      override def moved(): Unit = moves += 1
    val driver = Listening()
    val arena = DeviceMemory(driver)
    arena.reserveExperts(granule)
    val operand = arena.scratch()
    def heard(work: => Unit): Boolean =
      val before = driver.moves
      work
      driver.moves > before
    assert(heard(arena.pass(operand(1024): Unit)), "an operand grew")
    for _ <- 1 to DeviceMemory.Late do assert(!heard(arena.pass(operand(512): Unit)), "a pass that has its operands")
    assert(heard(arena.trim()), "an operand moved")
    assert(!heard(arena.trim()), "nothing was wide")
    var rows = DevPtr.Null
    assert(heard { rows = arena.state(256) }, "a cache was made")
    assert(heard(arena.release(rows)), "a cache was given back")
    arena.release()
  }

  test("a smaller block that the card refuses as well does not end the search for memory") {
    class Refusing extends Blocks:
      var refusals = 0
      override def alloc(bytes: Long): DevPtr =
        if refusals == 0 then super.alloc(bytes)
        else
          refusals -= 1
          throw CudaError("shortage", outOfMemory = true)
    val driver = Refusing()
    val arena = DeviceMemory(driver)
    val operand = arena.scratch()
    arena.pass(operand(4 * granule): Unit)
    for _ <- 1 to DeviceMemory.Late do arena.pass(operand(granule): Unit)
    // The cache is refused, and then the block of one granule that the idle operand takes for its four.
    driver.refusals = 2
    arena.release(arena.alloc(granule))
    assertEquals((driver.refusals, operand.capacity), (0, 0L))
    arena.pass(operand(granule): Unit)
    assertEquals(operand.capacity, granule)
    arena.release()
    assertEquals(driver.live.size, 0)
  }

  test("beside a partial pool an operand of a long prompt goes back to what the passes after it ask for") {
    val driver = Blocks()
    val arena = DeviceMemory(driver)
    arena.reserveExperts(granule)
    val (both, prompt, cached) = (arena.scratch(), arena.scratch(), arena.scratch(cached = true))
    cached(1024)
    arena.pass { both(granule / 4); prompt(granule / 4) }
    for _ <- 1 until DeviceMemory.Late do arena.pass(both(512))
    arena.trim()
    assertEquals((both.capacity, prompt.capacity), (granule / 4, granule / 4))
    arena.pass(both(512))
    arena.trim()
    assertEquals((both.capacity, prompt.capacity, cached.capacity), (512L, 0L, 1024L))
    assertEquals(arena.freeForKv, granule - 256 - 512 - 1024)
    arena.release()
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
        arena.reserveExperts(ExpertPools.workspace(driver.memory.free, 0L)*)
        driver.memory.free
      finally
        arena.release()
        driver.free(pool)
    assertEquals(Seq(0L, 8 * mib, 256 * mib, 512 * mib).map(left), Seq(128 * mib, 128 * mib, 256 * mib, 512 * mib))
    assert(intercept[CudaError](left(513 * mib)).outOfMemory)
    assertEquals(Seq(1000L, 300L, 400 * mib).map(ExpertPools.workspace(_, 0L)), Seq(Seq(750L), Seq.empty, Seq(300, 236, 172).map(_ * mib)))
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

  test("what can give memory back is asked in turn, and no further than the allocation needs") {
    val driver = Blocks()
    val arena = DeviceMemory(driver)
    val asked = scala.collection.mutable.ArrayBuffer.empty[Int]
    for i <- 0 until 3 do
      val block = arena.alloc(1L << 30)
      arena.onShortage { () =>
        asked += i
        val held = driver.live.contains(block)
        if held then arena.release(block)
        held
      }
    arena.alloc(2L << 30): Unit
    assertEquals(asked.toSeq, Seq(0))
    arena.alloc(2L << 30): Unit
    assertEquals(asked.toSeq, Seq(0, 0, 1, 2))
    assert(intercept[CudaError](arena.alloc(1)).outOfMemory)
    arena.release()
  }

  test("what gives for good is asked last, whenever it was named, and not for what can do without; a failure ends the asking") {
    val driver = Blocks()
    val arena = DeviceMemory(driver)
    val asked = scala.collection.mutable.ArrayBuffer.empty[String]
    def lender(name: String, last: Boolean = false): Unit =
      val block = arena.alloc(1L << 30)
      arena.onShortage(() => {
        asked += name
        val held = driver.live.contains(block)
        if held then arena.release(block)
        held
      }, last)
    lender("layer", last = true)
    lender("slot")
    arena.alloc(2L << 30): Unit
    assert(intercept[CudaError](arena.sparing(arena.alloc(2L << 30))).outOfMemory)
    assertEquals(asked.toSeq, Seq("slot"))
    arena.alloc(2L << 30): Unit
    assertEquals(asked.toSeq, Seq("slot", "slot", "layer"))
    arena.release()

    val failing = DeviceMemory(Blocks())
    failing.onShortage(() => throw IllegalStateException("cannot give"))
    var after = 0
    for last <- Seq(false, true) do failing.onShortage(() => { after += 1; false }, last)
    assertEquals(intercept[IllegalStateException](failing.alloc(fourGiB + 1)).getMessage, "cannot give")
    assertEquals(after, 0)
    failing.release()
  }

  test("a workspace that is taken again by itself is asked before a conversation, though it was named after it") {
    val arena = DeviceMemory(Blocks())
    val asked = scala.collection.mutable.ArrayBuffer.empty[String]
    def giving(name: String): () => Boolean =
      val block = arena.alloc(1L << 30)
      var held = true
      () => held && { asked += name; arena.release(block); held = false; true }
    arena.onShortage(giving("conversation"))
    arena.onShortage(giving("layer"), last = true)
    arena.onShortageFirst(giving("stage"))
    arena.alloc(2L << 30): Unit
    assertEquals(asked.toSeq, Seq("stage"))
    arena.alloc(1L << 30): Unit
    assertEquals(asked.toSeq, Seq("stage", "conversation"))
    arena.release()
  }

  test("a workspace that gives its memory and has the layer begin again costs no conversation") {
    val arena = DeviceMemory(Blocks())
    val stage = arena.alloc(3L << 30)
    var asked = 0
    arena.onShortage(() => { asked += 1; false })
    arena.onShortageFirst { () => arena.release(stage); throw ExpertLending.Moved() }
    intercept[ExpertLending.Moved](arena.alloc(2L << 30)): Unit
    assertEquals(asked, 0)
    arena.alloc(2L << 30): Unit
    arena.release()
  }

  test("scratch that yields goes to a cache that grows between passes, before a conversation, and to nothing else") {
    val driver = Blocks()
    val arena = DeviceMemory(driver)
    val asked = scala.collection.mutable.ArrayBuffer.empty[String]
    val conversation = arena.alloc(1L << 30)
    arena.onShortage { () =>
      asked += "conversation"
      val held = driver.live.contains(conversation)
      if held then arena.release(conversation)
      held
    }
    val decoded = arena.scratch(replace = true, yielding = true)
    decoded(2L << 30): Unit
    // In a pass the scratch is what the pass computes with: a cache that grows there has the conversation's memory.
    arena.pass(arena.lendingIdle(false)(arena.alloc(2L << 30))): Unit
    assertEquals(asked.toSeq, Seq("conversation"))
    assertEquals(decoded.capacity, 2L << 30)
    // Between passes, what is not a cache may be a trial that holds addresses in the scratch: it is refused.
    assert(intercept[CudaError](arena.alloc(1L << 30)).outOfMemory)
    assertEquals(decoded.capacity, 2L << 30)
    // A cache has it, though it asks nothing of what gives for good (it would wait in host memory next).
    val grown = arena.lendingIdle(false)(arena.sparing(arena.alloc(1L << 30)))
    assert(driver.live.contains(grown))
    assertEquals(decoded.capacity, 0L)
    assertEquals(asked.toSeq, Seq("conversation", "conversation"))
    // Its user takes it anew.
    decoded(mib): Unit
    assertEquals(decoded.capacity, mib)
    arena.release()
  }

  test("a cache that was given back for the growth of another no longer keeps the idle operands from it") {
    val driver = Blocks()
    val arena = DeviceMemory(driver)
    val operand = arena.scratch()
    arena.pass(operand(1L << 30)): Unit
    val beside = arena.alloc(512 * mib)
    arena.onShortage(() => {
      val held = driver.live.contains(beside)
      if held then arena.release(beside)
      held
    }, last = true)
    arena.lendingIdle(!driver.live.contains(beside)) {
      assert(driver.live.contains(arena.alloc(fourGiB - 512 * mib)))
    }
    arena.release()
  }

  test("what is releasable is given back whole, its small weights too, and nothing that stays") {
    val driver = Blocks()
    val arena = DeviceMemory(driver)
    val slabs = WeightSlabs(arena)
    slabs.place(1000): Unit
    val staying = driver.live.toMap
    var undone = 0
    def build() =
      arena.onRollback(() => undone += 1)
      slabs.place(1000): Unit
      slabs.place(WeightSlabs.Small + 1): Unit
      arena.allocatingState(arena.state(granule)): Unit
      arena.alloc(1)
    val held = arena.releasable(build())
    assertEquals(driver.live.size, staying.size + 4)
    slabs.place(1000): Unit // has room in the slab of before
    held.release()
    assertEquals((driver.live.toMap, undone), (staying, 1))
    intercept[IllegalStateException](arena.releasable { build(): Unit; throw IllegalStateException("half built") }): Unit
    assertEquals((driver.live.toMap, undone), (staying, 2))
    arena.release()
  }

  test("keepingLent reclaims disposable first lenders and wide operands without touching lent experts or regular lenders") {
    val driver = Blocks()
    val arena = DeviceMemory(driver)
    val slot = 16 * mib
    arena.reserveExperts(8 * slot)
    var left = 0
    var regularAsked = 0
    val stage = arena.scratch(cached = true)
    val operand = arena.scratch()
    arena.lending { space =>
      space.borrowing(places => left += places.size)
      space.lend(5 * slot)(n => Option.when(n >= slot)(slot))(identity)((_, _) => ())
      stage(slot): Unit
      arena.pass(operand(slot): Unit)
      (1 to DeviceMemory.Late).foreach(_ => arena.pass(operand(mib): Unit))
      val lending = ExpertLending(space, Nil, _ => (), (_, _, _) => (), () => (), () => 0L, _ => ())
      space.borrowing(places => left += places.size) // instead of the one that lends nothing
      lending
    }
    arena.onShortageFirst(() => stage.capacity > 0 && { stage.discard(); true })
    arena.onShortage(() => { regularAsked += 1; false })
    // 3 * slot unlent (1 in stage, 1 in operand, ~1 free): asking for 2 * slot inside keepingLent
    // trims the wide operand and discards stage without touching lent slots or regular lenders.
    val allocated = arena.keepingLent(arena.state(2 * slot, trial = true))
    assertEquals((left, regularAsked, stage.capacity), (0, 0, 0L))
    assertEquals(operand.capacity, mib)
    // Asking for another 2 * slot exceeds unlent room and fails without evicting lent slots or asking regular lenders.
    val err = intercept[CudaError](arena.keepingLent(arena.state(2 * slot, trial = true)))
    assert(err.outOfMemory)
    assertEquals((left, regularAsked), (0, 0))
    arena.release(allocated)
    arena.release()
  }

  test("a failed allocation with a cleanup error does not take memory from a lender") {
    val fault = CudaError("allocation", outOfMemory = true)
    fault.addSuppressed(IllegalStateException("release"))
    val driver = new Blocks():
      override def alloc(bytes: Long): DevPtr = throw fault
    val arena = DeviceMemory(driver)
    try
      arena.onShortage(() => fail("asked a lender after cleanup failed"))
      assert(intercept[CudaError](arena.alloc(1)) eq fault)
    finally arena.release()
  }

  test("a trial that runs out of operands propagates a lost context found during cleanup") {
    val lost = CudaError("device lost", terminal = true)
    val driver = new Blocks(granule):
      override def free(ptr: DevPtr): Unit =
        super.free(ptr)
        throw lost
    val error = intercept[CudaError] {
      Trials.optional("attention", () => fail("settled after device loss")) {
        driver.temporary { alloc =>
          alloc(granule)
          alloc(granule): Unit
        }
      }
    }
    assert(error.outOfMemory && error.getSuppressed.exists(_ eq lost))
  }
