package scallama.cuda

import scallama.{PredictionFixture, Sizes}
import scallama.backend.{CpuBackend, DeltaShape, Footprint}
import scallama.gguf.TensorInfo
import scallama.model.{CheckStates, DenseRequest, DeviceNeeds, ModelConfig, PredictionLayer, SlidingWindowFixture, Transformer}
import scala.collection.mutable

class DenseRecurrentSuite extends munit.FunSuite:
  private val units = Seq(1L, 2L << 20)

  test("the split ledger covers the buffers of linear attention and the separate prediction layer") {
    PredictionFixture.file(4) { file =>
      val buffers = mutable.ArrayBuffer.empty[Long]
      val weights = mutable.ArrayBuffer.empty[Long]
      val cpu = new CpuBackend():
        override def alloc(elems: Int): Buf =
          buffers += 4L * elems
          super.alloc(elems)
        override def weight(t: TensorInfo): Weight =
          weights += t.data.byteSize() + WeightUpload.Padding
          super.weight(t)
      try
        val batch = 32
        val target = Transformer(cpu, file, batch)
        val c = target.config
        val verified = 4L * Transformer.MaxLogitRows * c.dim
        for page <- units do
          assertEquals(DenseBudget.activations(file, c, batch, page), DenseBudget.buffers(buffers.toVector :+ verified, page))
        buffers.clear()
        weights.clear()
        val context = 2 * PredictionLayer.Window
        val layer = PredictionLayer[target.type](target, context)
        val shape = PredictionLayer.attention(file, c).get
        val width = shape.headDim * shape.kvHeads
        for page <- units do
          val head = DenseRecurrent.Head(file, c, shape, page)
          val checks = CheckStates.Places * DenseBudget.buffers(c.statePlanes(context), page)
          assertEquals(head.fixed(_.data.byteSize()), DenseBudget.buffers(weights.toVector ++ buffers, page) + checks)
          def cache(n: Int) = head.cache(n, 2L * _)
          assertEquals(cache(33), 2L * Sizes.aligned(2L * 33 * width, page))
          val ring = PredictionLayer.Window - 1 + PredictionLayer.Rows
          assertEquals(cache(context), 2L * Sizes.aligned(2L * ring * width, page))
        assert(layer.giveBack())
      finally cpu.close()
    }
  }

  test("the card reserves all recurrent layers and the heap only those before the boundary") {
    PredictionFixture.file(8) { file =>
      val config = ModelConfig.fromGguf(file)
      val state = config.memory.get
      val one = 4L * (state.matrices + state.window)
      for slots <- Seq(1, 3) do
        val copies = slots * (Transformer.MaxMarks + 2L)
        for page <- units do
          val planes = DenseBudget.buffers(state.devicePlanes(6), page)
          assertEquals(DenseRecurrent.device(config, slots, page), copies * planes)
        for (prefix, layers) <- Seq(0 -> 0, 1 -> 1, 3 -> 3, 4 -> 3, 6 -> 5) do
          assertEquals(DenseRecurrent.host(config, prefix, slots), one * layers * (copies + CheckStates.Places))
    }
  }

  test("a mixed pass holds both run tables, the convolution output and one strip of chunks") {
    import DenseWorkspace.Operand.*
    PredictionFixture.file(4) { file =>
      val d = DeltaShape(1, 2, 128, 4)
      val config = ModelConfig.fromGguf(file).copy(delta = Some(d))
      def plan(batch: Int, exact: Boolean = false) = DenseRecurrent.scratch(config, batch, 9, exact).plan
      assert(!plan(63).contains(DeltaChunks))
      assert(!plan(64).contains(DeltaShort))
      assert(!plan(65, exact = true).contains(DeltaChunks))
      val mixed = plan(65)
      assertEquals(mixed(DeltaMix), 65L * d.mixedDim * 4)
      assertEquals(mixed(DeltaRows), 16L * 4 * 8)
      assertEquals(mixed(DeltaShort), mixed(DeltaRows))
      val chunks = 2L * d.valueHeads
      val bytes = chunks * (2L * 64 * 128 * 2 + 64 * 64 * 2) + Sizes.aligned(chunks * (2 * 64 + 4) * 4, 256L)
      assertEquals(mixed(DeltaChunks), bytes)
      assertEquals(plan(65536)(DeltaChunks), plan(131072)(DeltaChunks))
    }
  }

  test("a shared draft pays once for each full cache and each session's output row") {
    SlidingWindowFixture.modelFile(31, everywhere = true, family = "llama") { file =>
      val batch = 32
      val three = DraftPlacement.Host(file, batch, slots = 3)
      val four = three.copy(slots = 4)
      val c = three.config
      val kv = DeviceNeeds(file, None, c, batch, c.trainedContext, _ * 4L)
      val plain = DenseRequest(file, c, batch, 64, 4)
      val shared = plain.copy(draft = Some(file), predictionMode = DenseRequest.Prediction.Draft)
      assertEquals(shared.attentionRows(2), 8)
      val row = 4L * c.vocabSize
      assertEquals(DenseBudget.fixedHeap(shared, None) - DenseBudget.fixedHeap(plain, None),
        row * shared.slots * (shared.verificationLimit + 1))
      for positions <- Seq(9, 64, c.trainedContext * 2) do
        val added = kv.cache(positions.min(c.trainedContext)) + row
        assertEquals(four.heap(positions) - three.heap(positions), added)
        assertEquals(four.bytes(positions) - three.bytes(positions), added)
      val needs = Footprint(Nil, 0L, Seq(Footprint.Cached(18L, 5), Footprint.Cached(32L, 10)), 10)
      assertEquals(DraftPlacement.cache(needs, 16, 4, 64L), 8L * 448)
      assertEquals(DraftPlacement.cache(needs, 1, 4, 64L), 8L * 64)
      assertEquals(DraftPlacement.cache(needs, 1, 1, 64L), needs.cache(1))
    }
  }
