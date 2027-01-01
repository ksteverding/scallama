package scallama.cuda

import java.nio.file.{Files, Path}
import scallama.{CardSuite, Fixtures, withValue}
import scallama.backend.{Footprint, KvLayout, KvPages}
import scallama.model.Transformer
import scala.util.Using

/** `DeviceMemory.settle`: what work outside a pass grew, as the trials of a card's first start
  * do, goes back to the driver before a sizing at load reads the free memory.
  */
class SettleSuite extends CardSuite:
  private val directory = FunFixture[Path](_ => Files.createTempDirectory("scallama-settle"),
    dir => Using.resource(Files.walk(dir))(_.sorted(java.util.Comparator.reverseOrder()).forEach(Files.delete(_))))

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

  directory.test("a first start, whose trials run, finds the memory for its first slot and for decoded weights that a later start finds") { dir =>
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda, "needs CUDA and the small quantized model")
    val positions = 4096
    def started[A](store: FileStore)(work: (CudaBackend, Transformer, DeviceBudget) => A): A =
      val budget = DeviceBudget()
      CudaBackend.trialStore.withValue(store)(budget.withBackend(gpu => work(gpu, Transformer(gpu, Fixtures.quantized.get), budget)))
    // The weights, the slot and a little more: what the trials took must have come back.
    started(FileStore(None)) { (_, model, budget) =>
      val room = budget.used + model.cacheBytes(positions) + (8L << 20)
      model.calibrate(1, positions)
      budget.leave(room - budget.used)
      assertEquals(model.newSession(positions).reservedPositions, positions)
    }
    // Room for a part of the decoded weights, which take half of what is spare.
    val store = FileStore(Some(dir))
    def placed() = started(store) { (gpu, model, budget) =>
      budget.leave(Footprint.ScratchReserve + (400L << 20))
      model.calibrate(1, positions)
      (gpu.describe.find(_.startsWith("decoded weights")), budget.used)
    }
    val first = placed()
    assertEquals(first, placed())
  }

  test("trials that find no memory for their operands leave the model on the card, which then serves unmeasured") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda, "needs CUDA and the small quantized model")
    val budget = DeviceBudget()
    budget.withBackend(CudaBackend.trialStore.withValue(FileStore(None))(CudaBackend())) { gpu =>
      val model = Transformer(gpu, Fixtures.quantized.get)
      val loaded = budget.used
      // Nothing beside the weights, as on a card that the model only just fits: every trial asks in vain.
      budget.leave(0)
      model.calibrate(4, 4096)
      assert(budget.used <= loaded, clues(budget.used, loaded))
      budget.lift()
      val session = model.newSession(256)
      try assert(session.eval(scallama.model.Input.tokens(Array(1, 2, 3))).forall(_.isFinite))
      finally session.release()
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
