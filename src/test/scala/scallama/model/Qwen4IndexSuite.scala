package scallama.model

import scallama.withValue
import scallama.backend.{CpuBackend, MemorySize}
import scala.util.Using

class Qwen4IndexSuite extends munit.FunSuite:
  test("a 65536-position index keeps three raw keys per layer and a mean per finished block") {
    Qwen4File { file =>
      val config = ModelConfig.fromGguf(file).copy(recurrent = IArray.tabulate(40)(_ % 4 != 3), indexer = Some(IndexerShape(4, 128, 2048, 4)))
      val n = 65536
      val old = MemorySize(n * 128, n / 4 * 128).devicePlanes(10).sum
      val base = config.statePlanes(2051).sum
      assertEquals(config.indexMemory(2051), None)
      assertEquals(base, config.memory.get.devicePlanes(30).sum)
      val full = Indexing.fullIndex.withValue(true)(config.copy())
      assertEquals(full.statePlanes(n).sum - base, old)
      val index = config.statePlanes(n).sum - base
      // The empty plane of a device memory still has a four-byte addressable word.
      assertEquals(old - index, (n - 3L) * 5120 - 4)
      assertEquals(config.statePlanes(n, 513).sum - base, (513 / 4 + 3L) * 5120 + 4)
    }
  }

  test("slot reservations charge only finished blocks as the cache grows") {
    Qwen4File { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 32)
        val ix = model.config.indexer.get
        val slots = 3
        val growth = scallama.SlotMemory.stateGrowth(model, 64, 256, slots)
        assertEquals(growth, slots * (256 - 64) / ix.block * ix.headDim * 4L)
        val later = scallama.SlotMemory.laterState(model, 256, slots, 64)
        assertEquals(later, growth + (slots - 1) * model.config.statePlanes(64).sum)
      }
    }
  }
