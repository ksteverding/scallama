package scallama.cuda

import scallama.Fixtures
import scallama.backend.{KvLayout, KvPages}
import scala.util.Using

/** `DeviceMemory.settle`: what work outside a pass grew, as the trials of a card's first start
  * do, goes back to the driver before a sizing at load reads the free memory.
  */
class SettleSuite extends munit.FunSuite:
  test("operands grown outside a pass, and the blocks they outgrew, are given back when the memory settles") {
    assume(Fixtures.ownDeviceMemory, Fixtures.SharedMemoryReason)
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      try
        val before  = driver.memory.free
        val operand = memory.scratch()
        // Two growths: the first block is outgrown and kept for queued work, the second is in use.
        operand(64L << 20): Unit
        operand(128L << 20): Unit
        val grown = before - driver.memory.free
        assert(grown >= (192L << 20), clues(grown))
        memory.settle()
        val left = before - driver.memory.free
        assert(left < (8L << 20), clues(grown, left))
        // One whose content the next use replaces goes back too.
        val replaced = memory.scratch(replace = true)
        replaced(64L << 20): Unit
        memory.settle()
        assert(before - driver.memory.free < (8L << 20), clues(before - driver.memory.free))
        // The operand grows again when work asks for it.
        operand(16L << 20): Unit
        assert(operand.capacity >= (16L << 20))
      finally memory.release()
    }
  }

  test("a page table whose operand settled is uploaded again, with every page, before a kernel reads it") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      try
        val pages = CudaKvPages(driver, memory, KvLayout.dense(4 * KvPages.BlockSize, Seq(64)), 64L * 2 * KvPages.BlockSize)
        pages.table.prepare(0, 3 * KvPages.BlockSize)
        val first = pages.published
        memory.settle()
        val again = pages.published
        assert(again ne first, "the table at the address given back was handed out again")
        val read = new Array[Int](2 * pages.table.pages.size)
        driver.download(again.at, read)
        val bases = read.grouped(2).map(w => (w(0).toLong & 0xffffffffL) | (w(1).toLong << 32)).toSeq
        assertEquals(bases, pages.table.pages.map(_.base.address))
        pages.release()
      finally memory.release()
    }
  }
