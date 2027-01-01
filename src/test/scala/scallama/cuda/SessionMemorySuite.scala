package scallama.cuda

import scallama.{CardSuite, Fixtures}
import scallama.backend.MemorySize
import java.lang.foreign.Arena
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_LONG}
import scala.util.Using

class SessionMemorySuite extends CardSuite:
  private final class Allocations(arena: Arena) extends Bindings(Libraries.load(arena, "libcuda.so.1", "libcuda.so")):
    private val addressRange = fn("cuMemGetAddressRange_v2", ADDRESS, ADDRESS, JAVA_LONG)
    private val base = arena.allocate(JAVA_LONG)
    private val size = arena.allocate(JAVA_LONG)

    private def bytes(ptr: DevPtr): Option[Long] =
      val rc = addressRange.invokeExact(base, size, ptr.address): Int
      rc match
        case 0 =>
          assertEquals(base.get(JAVA_LONG, 0), ptr.address)
          Some(size.get(JAVA_LONG, 0))
        case 1 | 500 => None // CUDA_ERROR_INVALID_VALUE or CUDA_ERROR_NOT_FOUND for an unallocated address
        case other   => fail(s"cuMemGetAddressRange_v2 failed for ${ptr.address}: CUDA status $other")

    def live(ptr: DevPtr, requested: Long): Unit =
      val found = bytes(ptr)
      assert(found.exists(_ >= requested), clues(ptr.address, requested, found))

    def freed(ptr: DevPtr): Unit = assertEquals(bytes(ptr), None, clues(ptr.address))

  test("a nested allocation can fail and borrow from a cache while its outer state survives") {
    assume(Fixtures.ownDeviceMemory, Fixtures.SharedMemoryReason)
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resources(Driver(), Arena.ofConfined()) { (driver, arena) =>
      val allocations = Allocations(arena)
      val memory = DeviceMemory(driver)
      try
        val cached = memory.alloc(8L << 20)
        allocations.live(cached, 8L << 20)
        memory.onShortage { () =>
          memory.release(cached)
          true
        }
        val value = Array(17, 23)
        val (surviving, rolledBack) = memory.allocatingState {
          val outer = memory.alloc(4L << 20)
          driver.upload(outer, value)
          var inner = Option.empty[DevPtr]
          intercept[CudaError] {
            memory.allocatingState {
              val ptr = memory.alloc(8L << 20)
              allocations.live(ptr, 8L << 20)
              inner = Some(ptr)
              memory.alloc(driver.memory.total + (1L << 20))
            }
          }
          val rolledBack = inner.getOrElse(fail("inner allocation failed before the forced shortage"))
          allocations.freed(cached)
          allocations.freed(rolledBack)
          allocations.live(outer, 4L << 20)
          (outer, rolledBack)
        }
        val read = new Array[Int](value.length)
        driver.download(surviving, read)
        assertEquals(read.toSeq, value.toSeq)
        memory.release(surviving)
        Seq(cached, rolledBack, surviving).foreach(allocations.freed)
      finally memory.release()
    }
  }

  test("a cache that is released gives its planes back, and a later allocation finds the memory") {
    assume(Fixtures.hasCuda, "no CUDA device")
    assume(Fixtures.ownDeviceMemory, Fixtures.SharedMemoryReason)
    Using.resources(CudaBackend(), Arena.ofConfined()) { (gpu, arena) =>
      val allocations = Allocations(arena)
      val kept     = gpu.kvCache(4096, Seq(1024))
      val before   = gpu.deviceMemory.get.free
      val spare    = gpu.kvCache(4096, Seq(1024))
      Seq(spare.k, spare.v).foreach(allocations.live(_, 4096L * 1024 * 2))
      gpu.releaseKv(spare)
      Seq(spare.k, spare.v).foreach(allocations.freed)
      Seq(kept.k, kept.v).foreach(allocations.live(_, 4096L * 1024 * 2))
      assert(math.abs(gpu.deviceMemory.get.free - before) <= (2L << 20))
    }
  }

  test("a failed session gives back its KV and partial recurrent state and leaves earlier state usable") {
    assume(Fixtures.ownDeviceMemory, Fixtures.SharedMemoryReason)
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resources(CudaBackend(), Arena.ofConfined()) { (gpu, arena) =>
      val allocations = Allocations(arena)
      val values = Array(1.5f, -2.25f)
      val surviving = gpu.allocatingState(gpu.alloc(values.length))
      gpu.write(surviving, values, values.length)
      val before = gpu.deviceMemory.get.free
      var planes = Option.empty[CudaBackend.DevKv]

      // Both KV buffers and the small recurrent matrix fit. The recurrent window asks for
      // nearly two TiB, so the last allocation fails without first filling the card.
      intercept[CudaError] {
        gpu.allocatingState {
          val kv = gpu.kvCache(4096, Seq(1024))
          Seq(kv.k, kv.v).foreach(allocations.live(_, 4096L * 1024 * 2))
          planes = Some(kv)
          gpu.memory(256, MemorySize(matrices = 4096, window = Int.MaxValue))
        }
      }

      val after = gpu.deviceMemory.get.free
      val kv = planes.getOrElse(fail("KV allocation failed before the recurrent window"))
      Seq(kv.k, kv.v).foreach(allocations.freed)
      allocations.live(surviving.ptr, values.length * 4L)
      // The failed recurrent constructor never returns its matrix pointer.
      assert(math.abs(after - before) <= (2L << 20), s"free before $before, after $after")
      val read = new Array[Float](values.length)
      gpu.read(surviving, 0, read)
      assertEquals(read.toSeq, values.toSeq)
    }
  }
