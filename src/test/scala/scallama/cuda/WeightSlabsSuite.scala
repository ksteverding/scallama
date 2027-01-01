package scallama.cuda

import scallama.CardSuite
import scala.util.Using

/** Where weights are placed: every placement is aligned, two small weights share one slab, a
  * weight over `Small` takes a block of its own, and the second slab opens when the first has
  * no room.
  */
class WeightSlabsSuite extends CardSuite:
  private val mb = 1L << 20

  private def aligned(bytes: Long): Long =
    (bytes + WeightSlabs.Alignment - 1) / WeightSlabs.Alignment * WeightSlabs.Alignment

  test("every placement starts at a multiple of the alignment") {
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      try
        val slabs = WeightSlabs(memory)
        Seq(1L, 257L, 1000L, mb + 3L, WeightSlabs.Small).foreach { size =>
          assertEquals(slabs.place(size).address % WeightSlabs.Alignment, 0L, s"the placement of $size bytes")
        }
      finally memory.release()
    }
  }

  test("two small weights share one slab, placed by their rounded sizes") {
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      try
        val slabs = WeightSlabs(memory)
        val a = slabs.place(1000L)
        val b = slabs.place(2000L)
        assertEquals(b.address - a.address, aligned(1000L))
        assertEquals(slabs.reserved, WeightSlabs.Slab)
        assertEquals(slabs.used, aligned(1000L) + aligned(2000L))
      finally memory.release()
    }
  }

  test("a weight over Small gets a block of its own") {
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      try
        val slabs = WeightSlabs(memory)
        slabs.place(WeightSlabs.Small)
        assertEquals(slabs.reserved, WeightSlabs.Slab)
        val reserved = slabs.reserved
        assert(slabs.place(WeightSlabs.Small + mb) != DevPtr.Null)
        assertEquals(slabs.reserved, reserved) // the weight over Small took no slab
      finally memory.release()
    }
  }

  test("a weight that does not fit the tail of the first slab opens a second") {
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      try
        val slabs = WeightSlabs(memory)
        // Four small weights fill the first slab: its tail then holds none.
        (1 to 4).foreach(_ => slabs.place(WeightSlabs.Small))
        assertEquals(slabs.reserved, WeightSlabs.Slab)
        slabs.place(WeightSlabs.Small)
        assertEquals(slabs.reserved, 2 * WeightSlabs.Slab)
        // The next small weight is placed where the second slab is, without a third.
        slabs.place(WeightSlabs.Small)
        assertEquals(slabs.reserved, 2 * WeightSlabs.Slab)
      finally memory.release()
    }
  }
