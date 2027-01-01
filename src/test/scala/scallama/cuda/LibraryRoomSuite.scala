package scallama.cuda

class LibraryRoomSuite extends munit.FunSuite with DeviceBlocksFixture:
  test("capped slots count the pages of each pool before reserving the workspace") {
    val sizes = Seq(1769472L, 2039808L).map(bytes => ExpertPools.Size(bytes, 5120, 8))
    val code = Cublas.LibraryCodeAllowance
    for free <- 78 to 81 do
      val driver = Blocks(free * mib)
      val arena = DeviceMemory(driver)
      try
        // Nineteen slots each take 34 and 38 MiB. The workspace needs at least one more page.
        val slots = ExpertPools.slots(sizes, 0L, arena.free, 0L, Some(70 * mib), code, arena.granule)
        sizes.zip(slots).foreach((size, n) => arena.alloc(n * size.bytes))
        arena.reserveExperts(ExpertPools.workspaceOrShortage(arena.free, code, arena.granule, Iterator.empty)*)
        driver.free(driver.alloc(code))
        assertEquals(slots, if free < 80 then Seq(18, 18) else Seq(19, 19))
      finally arena.release()
  }

  test("a partial pool leaves library code outside the block lent to experts and the driver margin") {
    val driver = Blocks()
    val arena = DeviceMemory(driver)
    val margin = 128 * mib
    try
      val work = ExpertPools.work(arena.free, fourGiB, 0L)
      arena.reserveExperts(ExpertPools.workspace(work, DenseBudget.libraryAllowance(blas = true))*)
      val overhead = driver.alloc(margin)
      val module = driver.alloc(Cublas.LibraryCodeAllowance)
      driver.free(module)
      driver.free(overhead)
    finally arena.release()
  }

  test("a batch attention kernel cannot rule out a projection using cuBLAS") {
    val arena = DeviceMemory(Blocks())
    val code = DenseBudget.libraryAllowance(blas = true)
    assertEquals(code, Cublas.LibraryCodeAllowance)
    assertEquals(arena.kvRoom(code), fourGiB - code)
    try
      arena.reserveExperts(512 * mib)
      assertEquals(arena.kvRoom(code), 512 * mib - 256)
    finally arena.release()
  }

  test("the workspace and library code each reduce the room for experts once") {
    // Two equal pools of 2048 x 512 projections, Q4_K with half the down matrices in Q6_K.
    // Hold non-expert usage and the outstanding state fixed at the rounded 8192-context values.
    val sizes = Seq(1769472L, 2039808L).map(bytes => ExpertPools.Size(bytes, 5120, 8))
    val outstanding = 790000000L
    val stage = sizes.last.bytes * 256
    class Pool(size: ExpertPools.Size, own: Int) extends ExpertLending.Borrower:
      private val places = ExpertLending.Slots(own)
      def bytes = size.bytes
      def experts = size.count
      def slots = own + lentSlots
      def lentSlots = places.size
      def lend(at: DevPtr): Unit = places.add(at): Unit
      def lentAt(taken: Set[DevPtr]) = places.among(taken)
      def leave(gone: Set[Int])(move: (DevPtr, DevPtr) => Unit): Unit = fail("unexpected eviction")

    def count(gib: Int, area: Long, code: Long): Int =
      val free = 21810000000L + (gib - 24) * (1L << 30) - area
      val plan = ExpertPools.partial(sizes, stage, free, outstanding, None)
      val pools = sizes.zip(plan.slots).map((size, n) => Pool(size, n))
      val fixed = pools.map(p => p.bytes * p.slots).sum
      val left = free - fixed - plan.staging
      val block = ExpertPools.workspace(ExpertPools.work(left, outstanding, 0L), code).head
      assertEquals(ExpertPools.onCard(fixed, left, outstanding, None, code), fixed + block)
      val space = ExpertWorkspace(DevPtr(256), block)
      ExpertLending(space, pools, _ => (), (_, _, _) => (), () => (), () => Long.MaxValue, _ => ()).lend(Long.MaxValue)
      pools.map(_.slots).sum
    val cards = Seq(8, 16, 24)
    assertEquals(cards.map(count(_, 0L, 0L)), Seq(2086, 6596, 10240))
    assertEquals(cards.map(count(_, Cublas.workspaceBytes(8), Cublas.LibraryCodeAllowance)), Seq(2080, 6590, 10240))
    assertEquals(cards.map(count(_, Cublas.workspaceBytes(9), Cublas.LibraryCodeAllowance)), Seq(2064, 6574, 10240))
  }

  test("a small workspace still has a first candidate when the code allowance takes most of it") {
    val left = 8 * mib
    val first = ExpertPools.workspace(left, Cublas.LibraryCodeAllowance).headOption
    assert(first.exists(bytes => bytes > 256 && bytes <= left - Cublas.LibraryCodeAllowance))
  }
