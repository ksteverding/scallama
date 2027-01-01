package scallama.cuda

import scallama.backend.Footprint
import java.lang.foreign.{Arena, ValueLayout}
import java.nio.channels.FileChannel
import java.nio.file.{Files, StandardOpenOption}
import scallama.{CardSuite, ExpertFixture, Fixtures, Qwen35MoeFixture, SlotMemory}
import scallama.gguf.{GgmlType, TensorInfo}
import scallama.model.Transformer
import scala.util.Using

class VisionWeightsSuite extends CardSuite:
  private val empty = scallama.backend.KvLayout.dense(1, Seq.empty)

  test("a projector shares one half precision matrix only when the experts need its space") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val file = Files.createTempFile("vision", ".bin")
    try Using.resources(Arena.ofConfined(), CudaBackend()) { (scope, gpu) =>
      val n = 32
      val bytes = 2L * n * n
      def stage = gpu.imageStage(3 * bytes, bytes)
      assertEquals(stage, None)
      def matrix(seed: Int) = ExpertFixture.quantized("expert", IArray(4, n, n), GgmlType.Q8_0, seed.toLong, scope)
      val _ = gpu.experts(matrix(0), matrix(1), matrix(2))
      assertEquals(stage, None)
      // Reserve the spare capacity without allocating a card-sized test model.
      gpu.reserve(gpu.deviceMemory.get.free)
      assertEquals(gpu.imageStage(bytes, bytes), None)
      val upload = stage.getOrElse(fail("no shared matrix under memory pressure"))
      def diagonal(scale: Float, format: GgmlType) =
        val data = scope.allocate(bytes, 64)
        val code = if format == GgmlType.F16 then java.lang.Float.floatToFloat16(scale)
          else (java.lang.Float.floatToRawIntBits(scale) >>> 16).toShort
        for i <- 0 until n do data.setAtIndex(ValueLayout.JAVA_SHORT, i * (n + 1L), code)
        TensorInfo("v.blk.0.attn_q.weight", IArray(n, n), format, data)
      val input = gpu.alloc(16 * n)
      val output = gpu.alloc(16 * n)
      val x = Array.tabulate(16 * n)(i => (i % 9).toFloat - 4)
      gpu.write(input, x, x.length)
      val a = diagonal(0.25f, GgmlType.BF16)
      val b = diagonal(-2f, GgmlType.F16)
      Files.write(file, a.data.toArray(ValueLayout.JAVA_BYTE))
      val mapped = Using.resource(FileChannel.open(file, StandardOpenOption.READ)) { channel =>
        a.copy(data = channel.map(FileChannel.MapMode.READ_ONLY, 0, bytes, scope))
      }
      val addresses = Seq(a -> 0.25f, mapped -> 0.25f, b -> -2f, mapped -> 0.25f).map { (source, scale) =>
        val w = upload(source)
        assert(w.staged)
        assertEquals(w.tpe, GgmlType.F16)
        for rows <- Seq(1, 16) do
          gpu.matmul(input, rows)(w -> output)
          val y = new Array[Float](rows * n)
          gpu.read(output, 0, y)
          assertEquals(y.toSeq, x.take(y.length).map(_ * scale).toSeq)
        w.ptr
      }
      assertEquals(addresses.distinct.size, 1)
      intercept[IllegalArgumentException](upload(a.copy(shape = IArray(2 * n, n))))
      intercept[IllegalArgumentException](upload(a.copy(data = scope.allocate(bytes + 16))))
      intercept[IllegalArgumentException](upload(a.copy(tpe = GgmlType.Q8_0)))
    }
    finally Files.delete(file)
  }

  test("a staged Qwen encoder fits a small picture without reserving space for the largest one") {
    val projector = scallama.model.ModelStore.projector("qwen3-vl:4b")
    assume(projector.isDefined && Fixtures.hasCuda, "needs qwen3-vl:4b and CUDA")
    Using.resources(Arena.ofConfined(), scallama.gguf.GgufFile.open(projector.get)) { (scope, file) =>
      val budget = DeviceBudget()
      budget.withBackend { gpu =>
        def matrix(seed: Int) = ExpertFixture.quantized("expert", IArray(4, 32, 32), GgmlType.Q8_0, seed.toLong, scope)
        val _ = gpu.experts(matrix(0), matrix(1), matrix(2))
        gpu.reserve(gpu.deviceMemory.get.free)
        val model = scallama.vision.Qwen3Vision(file)
        val image = scallama.vision.Image(128, 128, Array.tabulate(128 * 128 * 3)(i => (i * 7).toByte))
        val small = model.prepared(image, "small")
        // One weight slab and enough space for a small picture. The largest
        // would need several times this much for its activations alone.
        budget.leave(WeightSlabs.Slab + (96L << 20))
        val encoder = model.encoder(gpu)
        val held = budget.used
        val states = 4L * model.width * model.merge * model.merge * small.tokens
        budget.leave(2 * states)
        assert(intercept[CudaError](encoder.encode(small)).outOfMemory)
        assertEquals(budget.used, held)
        budget.leave(96L << 20)
        def read() =
          val rows = encoder.encode(small)
          assertEquals(rows.length, small.tokens * (1 + model.deepstack.length) * model.dim)
          assert(rows.forall(_.isFinite))
          rows
        // A text pass finished recently enough to keep its entire scratch
        // allocation. Only an image pass can borrow it under this allowance.
        val text = gpu.arena.scratch()
        gpu.arena.pass(text(92L << 20))
        val first = read()
        assertEquals(text.capacity, 0L)
        val after = budget.used
        assert(java.util.Arrays.equals(first, read()))
        assertEquals(budget.used, after)
        gpu.arena.settle()
        assert(budget.used < after)
        assert(java.util.Arrays.equals(first, read()))
      }
    }
  }

  for first <- Seq(false, true) do test(s"a Qwen encoder stays on the card only where every expert fits beside ${if first then "it and the first sequence" else "it and its buffers"}") {
    val projector = scallama.model.ModelStore.projector("qwen3-vl:4b")
    assume(projector.isDefined && Fixtures.hasCuda, "needs qwen3-vl:4b and CUDA")
    Using.resource(scallama.gguf.GgufFile.open(projector.get)) { file =>
      Qwen35MoeFixture().withFile { decoder =>
        /** What is taken where `room` is left beside the experts and the scratch reserve, and whether the experts still fit. */
        def taken(room: Long): (Long, Boolean) =
          val budget = DeviceBudget()
          budget.withBackend { gpu =>
            val model = Transformer(gpu, decoder, maxBatch = 64)
            val context = model.firstPositions
            val experts = gpu.setup.expertStore.fresh.map(s => s.count * s.slotBytes).sum
            budget.leave(experts + Footprint.ScratchReserve + room)
            val before = budget.used
            val _ = SlotMemory.beforeFirst(model, context, None, model.config.statePlanes(context, context))(scallama.vision.Qwen3Vision(file).encoder(gpu))
            if first then { val _ = model.newSession(context) }
            (budget.used - before, gpu.holdsExperts(0))
          }
        val (whole, fits) = taken(6L << 30)
        assert(fits)
        val (staged, still) = taken(whole - 1)
        assert(still && staged < whole / 2, clues(whole, staged, still))
      }
    }
  }

  test("an idle image buffer is available even to a second text session") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val budget = DeviceBudget()
    budget.withBackend { gpu =>
      val n = 1 << 20
      budget.leave(n * 4L)
      val first = gpu.imagePass(empty)((take, _) => take(n))
      assertEquals(gpu.imagePass(empty)((take, _) => take(n)).ptr, first.ptr)
      val cache = gpu.arena.lendingIdle(alone = false)(gpu.arena.alloc(n * 4L))
      gpu.arena.release(cache)
    }
  }

  test("the next image can spend the entire budget on a larger buffer") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val budget = DeviceBudget()
    budget.withBackend { gpu =>
      val n = 1 << 20
      budget.leave(n * 4L)
      val small = gpu.imagePass(empty)((take, _) => take(n / 2))
      val large = gpu.imagePass(empty)((take, _) => take(n))
      assertEquals(small.length, Some(n / 2L))
      assertEquals(large.length, Some(n.toLong))
    }
  }

  test("the temporary image cache can borrow idle text scratch beside a live session") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val budget = DeviceBudget()
    budget.withBackend { gpu =>
      val text = gpu.kvCache(128, Seq(64))
      val idle = gpu.arena.scratch()
      budget.leave(8L << 20)
      gpu.arena.pass(idle(8L << 20))
      val layout = scallama.backend.KvLayout.dense(1024, Seq(128))
      assert(intercept[CudaError](gpu.kvCache(layout)).outOfMemory)
      def image() = gpu.imagePass(layout)((_, cache) => (cache.k, cache.v))
      val planes = image()
      assertEquals(idle.capacity, 0L)
      assert(planes._1 != planes._2)
      assertEquals(image(), planes)
      gpu.releaseKv(text)
    }
  }

  test("an image cannot borrow scratch inside an image pass or a calibration trial") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(CudaBackend()) { gpu =>
      def image() = gpu.imagePass(empty)((take, _) => take(16))
      gpu.imagePass(empty) { (take, _) =>
        val current = take(16)
        intercept[IllegalArgumentException](image())
        assert(current.ptr != DevPtr.Null)
      }
      intercept[IllegalArgumentException](gpu.arena.trialScratch(image()))
    }
  }
