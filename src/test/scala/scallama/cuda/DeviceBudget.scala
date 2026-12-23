package scallama.cuda

import scallama.withValue
import scallama.backend.MemoryUse
import scala.collection.mutable
import scala.util.Using

/** A fixed allowance for the arena's own allocations. The addresses, transfers and
  * kernels are real. Changing the allowance simulates a competing allocation without
  * touching anyone else's share of the card. The arena can see extra free bytes the
  * driver will refuse. Device-wide readings outside the arena still see the real card.
  * An engine's worker can hold the backend while the test reads and changes the allowance.
  */
private[scallama] final class DeviceBudget(slack: Long = 0L):
  budget =>
  private val live = mutable.Map.empty[DevPtr, Long]
  private var limit = Option.empty[Long]
  private val refused = mutable.Map.empty[Long, Int]
  private val denied = mutable.Set.empty[Long]

  def refuseTop(width: Int, rows: Int): Unit = refused(TopRows.workspace(width, rows)) = rows
  def used: Long = synchronized(live.valuesIterator.sum)
  def leave(bytes: Long): Unit = synchronized { limit = Some(used + bytes) }
  def lift(): Unit = synchronized { limit = None }

  /** A backend on the allowance, for whoever closes it. */
  def open(): CudaBackend = CudaBackend.arenaDriver.withValue(on(_))(CudaBackend())

  def withBackend[A](work: CudaBackend => A): A = withBackend(CudaBackend())(work)
  def withBackend[A](make: => CudaBackend)(work: CudaBackend => A): A =
    val result = Using.resource(CudaBackend.arenaDriver.withValue(on(_))(make))(work)
    require(denied == refused.keySet, "the test did not try every refused shortlist allocation")
    require(live.isEmpty, s"$used bytes still held after the backend closed")
    result

  private[cuda] def on(driver: DeviceBlocks): DeviceBlocks = new DeviceBlocks:
    override def integrated = driver.integrated
    override def allocationBytes(ptr: DevPtr) = driver.allocationBytes(ptr)
    override def stillOwned(ptr: DevPtr, quiescent: Boolean) = driver.stillOwned(ptr, quiescent)
    def synchronize(): Unit = driver.synchronize()
    override def moved(): Unit = driver.moved()
    def upload(dst: DevPtr, src: Array[Long] | Array[Int] | Array[Double]): Unit = driver.upload(dst, src)
    def memory: MemoryUse = budget.synchronized(limit.fold(driver.memory)(bytes => MemoryUse(bytes + slack - used, bytes + slack)))
    def alloc(bytes: Long): DevPtr = budget.synchronized {
      refused.get(bytes).foreach { rows =>
        denied += bytes
        throw CudaError(s"no room for a $rows-row shortlist", outOfMemory = true)
      }
      if limit.exists(bytes > _ - used) then throw CudaError("out of GPU memory in the test budget", outOfMemory = true)
      val ptr = driver.alloc(bytes)
      live(ptr) = bytes
      ptr
    }
    def free(ptr: DevPtr): Unit = budget.synchronized {
      require(live.contains(ptr), "not an outstanding allocation")
      driver.free(ptr)
      live.remove(ptr): Unit
    }

class DeviceBudgetSuite extends munit.FunSuite with DeviceBlocksFixture:
  test("a short prompt batch beside a decode reuses the warmed integer inputs and shortlist with no free bytes") {
    val budget = DeviceBudget()
    val arena = DeviceMemory(budget.on(Blocks()))
    val quantized = QuantizedInput(arena, 1, _ => arena.scratch(replace = true))
    val top = arena.scratch()
    val bytes = TopRows.workspace(151936, 2)
    try
      val shortlist = arena.pass {
        quantized(2, 3072)
        top(bytes, retirePrevious = true)
      }
      val warmed = budget.used
      budget.leave(0)
      for rows <- Seq(4, 8) do
        arena.pass {
          top.claim()
          for cols <- Seq(1024, 2048, 3072) do quantized(rows, cols): Unit
          // With the inputs warm, only a separate request puts pressure on the shortlist.
          assert(intercept[CudaError](arena.alloc(1)).outOfMemory)
          assertEquals(top(bytes, retirePrevious = true), shortlist)
        }
        assertEquals(budget.used, warmed)
    finally arena.release()
  }

  test("the allowance follows live bytes even as a competing allocation moves") {
    val driver = Blocks()
    val budget = DeviceBudget()
    val blocks = budget.on(driver)
    val old = blocks.alloc(granule)
    budget.leave(granule)
    val second = blocks.alloc(granule)
    assertEquals(blocks.memory.free, 0L)
    val error = intercept[CudaError](blocks.alloc(1))
    assert(error.outOfMemory)
    assertEquals(driver.live.size, 2)
    blocks.free(old)
    assertEquals(blocks.memory.free, granule)
    budget.leave(1)
    assertEquals(blocks.memory.free, 1L)
    budget.lift()
    assertEquals(blocks.memory, driver.memory)
    blocks.free(second)
    assertEquals(budget.used, 0L)
  }

  test("a driver can hold back some of what it reports free") {
    val driver = Blocks()
    val budget = DeviceBudget(32 * mib)
    val blocks = budget.on(driver)
    budget.leave(granule)
    assertEquals(blocks.memory.free, 32 * mib + granule)
    assert(intercept[CudaError](blocks.alloc(granule + 1)).outOfMemory)
    assertEquals(budget.used, 0L)
    assert(driver.live.isEmpty)
  }
