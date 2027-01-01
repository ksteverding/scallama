package scallama.cuda

import scallama.{CardSuite, Fixtures}
import scallama.backend.{CpuBackend, DeltaShape, Span}
import scala.util.Using

class DeltaScanSuite extends CardSuite:
  test("a single NaN in the prepared delta values triggers a retry from the original inputs") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.Manager { use =>
      val driver = use(Driver())
      assume(driver.target.hasAsyncCopies, "the chunked scan needs Ampere or later")
      val arena = DeviceMemory(driver)
      val _ = use[AutoCloseable](() => arena.release())
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, arena)
      val _ = use[AutoCloseable](() => kernels.unload())
      val (prep, scan) = kernels.recurrent.chunked.get
      val n = Recurrent.DeltaChunk
      val d = Recurrent.ChunkHeadDim
      val shape = DeltaShape(1, 1, d, 1)
      val last = (n - 1) * shape.mixedDim
      val raw = new Array[Float](n * shape.mixedDim)
      // Only the last row writes to the state. SiLU(32) rounds to 32, and the
      // normalized query and key are both the first basis vector.
      for i <- Seq(last, last + d, raw.length - 1) do raw(i) = 32f
      val cpu = CpuBackend()
      val memory = cpu.memory(1, shape.memory)
      def weight(size: Int, x: Float) = cpu.weight(Fixtures.f32Tensor("w", 1, size, Array.fill(size)(x)))
      val weights = cpu.DeltaWeights(weight(shape.mixedDim, 1f), weight(1, 0f), weight(1, 0f), weight(d, 1f))
      cpu.deltaNet(raw, new Array[Float](n * d), new Array[Float](n), new Array[Float](n),
        Seq(cpu.Continued(memory, Span(0, n, 0))), 0, weights, shape, 1e-6f, new Array[Float](n * d))
      val expected = memory.maps(0)
      assertEquals(expected((d - 1) * d), 16f)

      val mixed = arena.alloc(raw.length * 4L)
      raw(last) = 1f
      raw(last + d) = 1f
      driver.upload(mixed, raw, raw.length)
      val zeros = arena.alloc(n * 4L)
      driver.zero(zeros, n * 4L)
      val maps = arena.alloc(d * d * 4L)
      val out = arena.alloc(n * d * 4L)
      val w = arena.alloc(n * d * 2L)
      val u = arena.alloc(n * d * 2L)
      val a = arena.alloc(n * n * 2L)
      val decay = arena.alloc(Recurrent.ChunkDecayBytes)
      prep.launch(1, 1, 128)(mixed, zeros, zeros, zeros, zeros, 0, n, 1, 1, d, w, u, a, decay)
      // Replace just the last half of U with a quiet NaN. The other half is zero.
      driver.upload(u.halves(n * d - 2), Array(0x7e000000))
      driver.zero(maps, d * d * 4L)
      scan.launch(2, 1, 256)(mixed, maps, 0L, w, u, a, decay, out, 0, n, 1, 1, d, zeros, zeros, zeros, zeros)
      val state = new Array[Float](d * d)
      driver.download(maps, state)
      assert(state.sameElements(expected))
      val read = new Array[Float](n * d)
      driver.download(out, read)
      assert(read.init.forall(_ == 0f))
      assertEqualsFloat(read.last, 16f / math.sqrt(d.toDouble).toFloat, 1e-6f)
    }.get
  }
