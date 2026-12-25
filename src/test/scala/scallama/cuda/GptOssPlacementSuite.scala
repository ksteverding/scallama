package scallama.cuda

import java.lang.foreign.{Arena, ValueLayout}
import scala.util.Using
import scallama.{Engine, ExpertFixture, Fixtures}
import scallama.backend.{ExpertBias, ExpertLoad, KvCacheType, Routes}
import scallama.cpu.ExpertSplit
import scallama.gguf.{GgmlType, GgufFile, TensorInfo}
import scallama.model.{DeviceNeeds, ModelConfig, ModelStore, Transformer}

class GptOssPlacementSuite extends munit.FunSuite:
  private val mx = GgmlType.MXFP4
  test("the rule for slots keeps the scratch free that experts are placed beside") {
    assertEquals(scallama.SlotFit.Scratch, ExpertCache.ScratchReserve)
  }

  test("a promoted prefix and suffix form the same biased expert slot as a whole upload") {
    Using.resource(Arena.ofConfined()) { arena =>
      val (count, dim, hidden) = (3, 96, 160)
      def matrix(r: Int, c: Int, seed: Int) = ExpertFixture.quantized("expert", IArray(count, r, c), mx, seed, arena)
      def bias(r: Int, c: Int, offset: Int) = Fixtures.f32Tensor("bias", r, c, Array.tabulate(r * c)(i => (i + offset).toFloat))
      val b = ExpertBias(bias(1, count, 10), bias(count, hidden, 100), bias(count, hidden, 200), bias(count, dim, 300))
      val set = DevExperts(2, matrix(hidden, dim, 1), matrix(hidden, dim, 2), matrix(dim, hidden, 3), 2, Some(b))
      val pieces = Seq(set.gate, set.up, set.down, b.gate, b.up, b.down)
      assertEquals(set.slotBytes, pieces.map(_.data.byteSize() / count).sum)
      assertEquals(set.onHost.bias.get.down.data.last, b.down.data.getAtIndex(ValueLayout.JAVA_FLOAT, count * dim - 1L))
      for e <- 0 until count do
        val reference = pieces.flatMap { t =>
          val bytes = t.data.byteSize() / count
          t.data.asSlice(e * bytes, bytes).toArray(ValueLayout.JAVA_BYTE).toSeq
        }
        val moved = arena.allocate(set.slotBytes)
        for at <- 0L until set.slotBytes by 113L do set.copyTo(e, at, moved.asSlice(at, 113L.min(set.slotBytes - at)))
        assertEquals(moved.toArray(ValueLayout.JAVA_BYTE).toSeq, reference)
      val picks = Routes(Array(2, 0, 1, 2), Array(0.8f, 0.2f, 0.7f, 0.3f))
      val split = ExpertSplit(picks, 2, _ == 2)
      assertEquals(split.resident.toSeq, Seq(0, 3))
      assertEquals(split.cold.toSeq, Seq(1, 2))
      assertEquals(split.cold.map(picks.weights).toSeq, Seq(0.2f, 0.7f))
    }
  }
  test("the 20b header prices full residency and native, exact and Q8 ring capacities") {
    val path = ModelStore.resolve("gpt-oss:20b").toOption
    assume(path.isDefined, "requires the local 20b GGUF")
    Using.resource(GgufFile.open(path.get)) { file =>
      val config = ModelConfig.fromGguf(file)
      def cost(row: Int => Long) = DeviceNeeds(file, None, config, Transformer.DefaultBatch, config.trainedContext, row)
      val native = cost(_ * 2L)
      val exact = cost(_ * 4L)
      val q8 = cost(KvCacheType.q8RowBytes)
      val slots = file.tensors.valuesIterator.filter(_.name.contains("_exps.")).map(DeviceNeeds.onDevice).sum
      assertEquals(native.weights, 2442475776L)
      assertEquals(native.scratch, 87080960L)
      assertEquals(slots, 10178887680L)
      assertEquals(native.cache(8192), 24576L * (8192 + 1151))
      assertEquals(exact.cache(8192), 2 * native.cache(8192))
      assertEquals(q8.cache(8192), native.cache(8192) / 32 * 17)
      val card = 16L << 30
      assertEquals(ExpertCache.atLoad(slots, None, card - native.weights - native.scratch, 0, native.cache(8192)), ExpertLoad.Fill(slots))
      val upper = Engine.residentContext(config.trainedContext, 1, card - native.weights - native.scratch - slots - ExpertCache.ScratchReserve, native.cache, None)
      assertEquals(upper, 115255)
      // Leave the observed size of CUDA allocations to the live loader. Test the exact boundary.
      val room = native.cache(65536)
      assertEquals(Engine.residentContext(config.trainedContext, 1, room, native.cache, None), 65536)
      assertEquals(Engine.residentContext(config.trainedContext, 1, room - 1, native.cache, None), 65535)
    }
  }
