package scallama.cuda

import scala.util.Using

/** The cache of decoded weights: what is kept, what makes room, and that it gives way. */
class DecodedWeightsSuite extends munit.FunSuite with DeviceBlocksFixture:
  private val mb = 1L << 20

  test("G14-014 a failed cache release detaches its address in either failure order") {
    for failBeforeFree <- Seq(false, true) do
      val error = CudaError("injected release failure")
      var failOnce = false
      val blocks = new Blocks():
        override def synchronize(): Unit =
          if failOnce && !failBeforeFree then
            failOnce = false
            throw error
        override def free(ptr: DevPtr): Unit =
          if failOnce && failBeforeFree then
            failOnce = false
            throw error
          super.free(ptr)
      val memory = DeviceMemory(blocks)
      val cache = DecodedWeights(memory, () => true)
      val weight = DevPtr(1L)
      try
        cache.expect(80 * mb)
        val (address, _) = cache.place(weight, 80 * mb, _ => true).get
        failOnce = true
        assert(intercept[CudaError](cache.giveBack()) eq error)
        assertEquals(blocks.live.contains(address), failBeforeFree)
        assertEquals(cache.heldBytes, 0L)
        assert(!cache.holds(weight))
        assertEquals(cache.place(weight, 80 * mb, _ => true), None)
        assert(!cache.giveBack())
      finally memory.release()
      assert(blocks.live.isEmpty)
  }

  test("G14-024 an optional cache claim propagates allocation errors other than OOM") {
    val oom = CudaError("injected shortage", outOfMemory = true)
    val fault = CudaError("injected driver fault")
    def claim(failure: CudaError): Long =
      val blocks = new Blocks():
        override def alloc(bytes: Long): DevPtr = throw failure
      val memory = DeviceMemory(blocks)
      try
        val cache = DecodedWeights(memory, () => true)
        cache.expect(80 * mb)
        cache.room._1
      finally memory.release()
    assertEquals(claim(oom), 0L)
    assert(intercept[CudaError](claim(fault)) eq fault)
  }

  test("a cache too small for all weights keeps the ones written last") {
    assume(scallama.Fixtures.ownDeviceMemory, scallama.Fixtures.SharedMemoryReason)
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      try
        // Four weights of 40 MB are expected and three of them fit.
        val cache = DecodedWeights(memory, () => true, most = 120 * mb)
        cache.expect(4 * 40 * mb)
        val Seq(a, b, c, d) = (1L to 4L).map(DevPtr(_))
        val free            = memory.free
        val first           = cache.place(a, 40 * mb, _ => true)
        assert(first.exists(!_(1)), "a weight seen first has to be written")
        assert(Math.abs(free - memory.free - 120 * mb) <= 4 * mb, free - memory.free)
        assertEquals(cache.place(a, 40 * mb, _ => true), first.map((at, _) => (at, true)))
        assert(cache.place(b, 40 * mb, _ => true).exists(!_(1)) && cache.place(c, 40 * mb, _ => true).exists(!_(1)))
        assert(Seq(a, b, c).forall(w => cache.place(w, 40 * mb, _ => true).exists(_(1))))
        // A fourth goes where the first was; the first is no longer kept, the others are.
        assertEquals(cache.place(d, 40 * mb, _ => true), first)
        assert(cache.place(b, 40 * mb, _ => true).exists(_(1)) && cache.place(c, 40 * mb, _ => true).exists(_(1)))
        assert(cache.place(a, 40 * mb, _ => true).exists(!_(1)))
        // A weight larger than the cache is not kept.
        assertEquals(cache.place(DevPtr(9L), 200 * mb, _ => true), None)
      finally memory.release()
    }
  }

  test("a cache with room for all that was expected keeps it, whatever else comes") {
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      try
        val cache = DecodedWeights(memory, () => true)
        cache.expect(3 * 40 * mb)
        val Seq(a, b, c, d) = (1L to 4L).map(DevPtr(_))
        assert(Seq(a, b, c).forall(w => cache.place(w, 40 * mb, _ => true).exists(!_(1))))
        // A weight nobody announced finds no room, and takes none from the others.
        assertEquals(cache.place(d, 40 * mb, _ => true), None)
        assert(Seq(a, b, c).forall(w => cache.place(w, 40 * mb, _ => true).exists(_(1))))
      finally memory.release()
    }
  }

  test("weights with a place for good stay while the others go round") {
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      try
        // Five weights of 40 MB are expected and four fit: two for good, two in turn.
        val cache = DecodedWeights(memory, () => true, most = 160 * mb)
        cache.expect(5 * 40 * mb)
        val Seq(a, b, c, d, e) = (1L to 5L).map(DevPtr(_))
        cache.pin(Seq(a -> 40 * mb, b -> 40 * mb))
        assertEquals(cache.forGood, 80 * mb)
        assert(cache.holds(a) && cache.holds(b) && !cache.holds(c))
        // A place for good is written once.
        val first = cache.place(a, 40 * mb, _ => true)
        assert(first.exists(!_(1)))
        assertEquals(cache.place(a, 40 * mb, _ => true), first.map((at, _) => (at, true)))
        // The others take turns behind it: the third of them goes where the first was.
        val third = cache.place(c, 40 * mb, _ => true)
        assert(third.exists(!_(1)) && cache.place(d, 40 * mb, _ => true).exists(!_(1)) && cache.holds(c) && cache.holds(d))
        assertEquals(cache.place(e, 40 * mb, _ => true), third)
        assert(!cache.holds(c) && cache.holds(d) && cache.holds(e))
        assertEquals(cache.place(a, 40 * mb, _ => true), first.map((at, _) => (at, true)))
        // More than the block has room for is not given a place for good.
        cache.pin(Seq(c -> 40 * mb, d -> 40 * mb, e -> 40 * mb))
        assertEquals(cache.forGood, 160 * mb)
        assert(cache.holds(c) && cache.holds(d) && !cache.holds(e))
        assertEquals(cache.place(e, 40 * mb, _ => true), None)
      finally memory.release()
    }
  }

  test("the cache gives its memory back when the device has none left") {
    assume(scallama.Fixtures.ownDeviceMemory, scallama.Fixtures.SharedMemoryReason)
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    Using.resource(Driver()) { driver =>
      val budget = DeviceBudget()
      val memory = DeviceMemory(budget.on(driver))
      try
        // A fixed allowance keeps the shortage independent of other users of the card.
        budget.leave(ExpertCache.ScratchReserve + 256 * mb)
        val cache = DecodedWeights(memory, () => true)
        cache.expect(1L << 40) // more than there is: the cache takes half of what is spare
        assert(cache.place(DevPtr(1L), 40 * mb, _ => true).isDefined)
        val left = memory.free
        // More than is free now can only be had from the cache.
        val block = memory.alloc(left + 64 * mb)
        assert(block != DevPtr.Null)
        assertEquals(cache.place(DevPtr(1L), 40 * mb, _ => true), None)
        assert(!cache.holds(DevPtr(1L)))
      finally memory.release()
    }
  }

  test("a model with experts leaves the spare memory to them") {
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      try
        val cache = DecodedWeights(memory, () => false)
        cache.expect(100 * mb)
        assertEquals(cache.place(DevPtr(1L), 40 * mb, _ => true), None)
      finally memory.release()
    }
  }
