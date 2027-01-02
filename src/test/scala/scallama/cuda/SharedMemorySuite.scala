package scallama.cuda

import scala.util.Using
import scallama.{CardSuite, SoftCard}
import scallama.backend.{HostMemory, MemoryUse}

class SharedMemorySuite extends CardSuite:
  private val gb = 1L << 30

  test("a device that shares the host's memory refuses what would leave the host less than it keeps") {
    assert(SharedMemory.allows(90 * gb, Some(117 * gb), 12 * gb))
    assert(SharedMemory.allows(105 * gb, Some(117 * gb), 12 * gb))
    assert(!SharedMemory.allows(105 * gb + 1, Some(117 * gb), 12 * gb))
    assert(!SharedMemory.allows(1, Some(10 * gb), 12 * gb))
    assert(SharedMemory.allows(500 * gb, None, 12 * gb), "the host's memory unknown: the driver decides")
  }

  test("on a card that is part of the host free is what the host can give, not what its driver calls free") {
    assume(SoftCard.present, "asks the software card to be one")
    val small = 256L << 20
    SoftCard.of(small)(SoftCard.as(SoftCard.Kind.Shared)(Using.resource(Driver()) { driver =>
      // The driver counts half of it as free there, and the files that the host keeps in memory as taken.
      assertEquals(driver.memory, MemoryUse(small, small))
    }))
  }

  test("what the host keeps is a sixteenth of its memory and the heap this JVM may still commit") {
    val reserve = SharedMemory.kept(160 * gb, heap = 3 * gb)
    assertEquals(reserve, 13 * gb)
    assert(SharedMemory.allows(104 * gb, Some(117 * gb), reserve))
    assert(!SharedMemory.allows(104 * gb + 1, Some(117 * gb), reserve))
    val runtime = Runtime.getRuntime
    assert(SharedMemory.kept(160 * gb) >= 10 * gb)
    assert(SharedMemory.kept(160 * gb) <= 10 * gb + runtime.maxMemory)
  }

  test("what the host keeps is a part of the host's memory, not of what the card calls its own") {
    for total <- HostMemory.total do
      val left = SharedMemory.free(MemoryUse(free = 0L, total = total / 2), available = Some(total / 4), heap = 0L).free
      assertEquals(left, total / 4 - total / 16)
  }

  test("pinned and device requests keep the same host reserve and identify the failed call") {
    for call <- Seq("cuMemAlloc", "cuMemAllocHost") do
      SharedMemory.reserve(call, gb, Some(13 * gb), 12 * gb)
      SharedMemory.reserve(call, gb, None, 12 * gb)
      val error = intercept[CudaError](SharedMemory.reserve(call, gb + 1, Some(13 * gb), 12 * gb))
      assert(error.outOfMemory && !error.terminal)
      assert(error.getMessage.contains("out of GPU memory"))
      assert(error.getMessage.contains(call) && error.getMessage.contains("host"), error.getMessage)
  }
