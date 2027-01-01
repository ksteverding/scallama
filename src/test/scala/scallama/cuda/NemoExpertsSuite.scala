package scallama.cuda

import java.lang.foreign.{Arena, ValueLayout}
import java.nio.channels.FileChannel
import java.nio.file.{Files, Path}
import scala.util.Using
import scallama.{CardSuite, ExpertFixture, Fixtures}
import scallama.backend.{ExpertGating, ExpertRouting, FlashMath, NemoOps, StartProgress, RouterBiasSpace, Routes, Routing}
import scallama.cpu.{ExpertKernel, ExpertSplit}
import scallama.gguf.{Dequant, GgmlType, TensorInfo}

class NemoExpertsSuite extends CardSuite:
  override val cardLimit = scala.concurrent.duration.Duration(3, "min")

  private def activated(x: Double): Double =
    val positive = Math.max(0.0, 16 * Math.tanh(x / 16))
    positive * positive

  /** The formats of a layer's two matrices, and their widths: whole blocks of either format. */
  private final case class Matrices(up: GgmlType, down: GgmlType):
    val dim: Int    = if up.blockElems == 32 then 96 else 256
    val hidden: Int = if down.blockElems == 32 then 160 else 256
  private val Mxfp4 = Matrices(GgmlType.MXFP4, GgmlType.MXFP4)
  // Published files mix the formats of their experts. Q5_K has no product for pairs of rows.
  private val Mixed = Seq(GgmlType.MXFP4 -> GgmlType.Q2_K, GgmlType.Q3_K -> GgmlType.Q4_K, GgmlType.IQ2_XXS -> GgmlType.IQ2_XS,
    GgmlType.IQ2_S -> GgmlType.IQ3_XXS, GgmlType.IQ3_S -> GgmlType.IQ1_M, GgmlType.Q6_K -> GgmlType.Q5_K).map(Matrices(_, _))

  private val count = 7
  import Mxfp4.dim

  // Decode the two tensors in full here so neither the slot offsets nor the row products
  // of the host and device implementations enter the reference.
  private final class Layer(arena: Arena, experts: Int = count, matrices: Matrices = Mxfp4):
    import matrices.{dim, hidden}
    val up = ExpertFixture.quantized("up", IArray(experts, hidden, dim), matrices.up, 107, arena)
    val down = ExpertFixture.quantized("down", IArray(experts, dim, hidden), matrices.down, 108, arena)
    private val u = Dequant.all(up)
    private val d = Dequant.all(down)

    def expert(e: Int, x: Array[Float]): Array[Float] =
      def product(matrix: Array[Float], rows: Int, input: Array[Float]): Array[Double] =
        Array.tabulate(rows) { row =>
          val start = (e * rows + row) * input.length
          input.indices.iterator.map(i => matrix(start + i).toDouble * input(i)).sum
        }
      val inner = product(u, hidden, x).map(a => activated(a).toFloat)
      product(d, dim, inner).map(_.toFloat)

  for matrices <- Mxfp4 +: Mixed do test(s"an ungated $matrices slot holds both matrices through assembly, pinning and direct transfers") {
    Using.resource(Arena.ofShared()) { arena =>
      val layer = Layer(arena, matrices = matrices)
      val set = DevExperts(0, layer.up, layer.up, layer.down, 3, ungated = true)
      val up = layer.up.data.byteSize() / count
      val down = layer.down.data.byteSize() / count
      assertEquals(set.upAt, 0L)
      assertEquals(set.downAt, up)
      assertEquals(set.slotBytes, up + down)
      assertEquals(set.storedBytes, count * (up + down))
      assertEquals(set.direct.map(_.name), Seq("up", "down"))
      val slot = arena.allocate(up + down)
      def check(): Unit =
        for e <- 0 until count do
          // The middle copy straddles the boundary between the two matrices.
          set.copyTo(e, 0, slot.asSlice(0, up - 1))
          set.copyTo(e, up - 1, slot.asSlice(up - 1, 3))
          set.copyTo(e, up + 2, slot.asSlice(up + 2))
          assertEquals(slot.asSlice(0, up).mismatch(layer.up.data.asSlice(e * up, up)), -1L)
          assertEquals(slot.asSlice(up).mismatch(layer.down.data.asSlice(e * down, down)), -1L)
          if set.isPinned then
            val parts = set.pieces(e).get
            assertEquals(parts.map(_.at), Seq(0L, up))
            assertEquals(parts.map(_.data.byteSize()), Seq(up, down))
            parts.foreach(p => assertEquals(p.data.mismatch(slot.asSlice(p.at, p.data.byteSize())), -1L))
      check()
      val copies = scala.collection.mutable.ArrayBuffer.empty[Long]
      set.pin { data =>
        copies += data.byteSize()
        arena.allocate(data.byteSize()).copyFrom(data)
      }
      assertEquals(copies.toSeq, Seq(count * up, count * down))
      assert(set.onHost.ungated && set.onHost.gate.eq(set.onHost.up))
      check()
    }
  }

  test("one host expert reads its own up and down matrices and squares the softened ReLU") {
    Using.resource(Arena.ofShared()) { arena =>
      for matrices <- Mxfp4 +: Mixed; vectorized <- Seq(false, true) do
        val layer = Layer(arena, matrices = matrices)
        for e <- 0 until count do
          val x = Fixtures.randomVector(matrices.dim, 130 + e, 12f)
          val expected = layer.expert(e, x)
          val set = DevExperts(0, layer.up, layer.up, layer.down, 1, ungated = true)
          val actual = unweighted(set, ExpertSplit(Routes(Array(e), Array(1f)), 1, _ => false), x, vectorized)
          val error = Fixtures.relativeError(actual, expected)
          assert(error < 1e-5, clues(matrices, vectorized, e, error))
    }
  }

  private def unweighted(set: DevExperts, split: ExpertSplit, x: Array[Float], vectorized: Boolean = false): Array[Float] =
    Using.resource(ExpertKernel(set.onHost, split.rows, set.used, threads = 1, vectorized = vectorized)) { kernel =>
      split.products(kernel, set.onHost, x)
    }

  private final class Card(gpu: CudaBackend):
    val driver = gpu.setup.driver
    val memory = gpu.setup.arena
    val ops = gpu.setup.mixtures.nemo

    def put(values: Array[Float]): DevPtr =
      val dst = memory.alloc(values.length * 4L)
      driver.upload(dst, values, values.length)
      dst

    def read(at: DevPtr, n: Int): Array[Float] =
      val out = new Array[Float](n)
      driver.download(at, out)
      out

    /** Give fixed choices and host assignments to the same slot lookup and products as the engine. */
    final class LayerSlots(val store: ExpertCache, val set: DevExperts, capacity: Int):
      private val experts = NemoExperts(gpu.setup.kernels, memory, store, gpu.setup.products.isBatch, None)
      def mix(x: Array[Float], ids: Array[Int], shares: Array[Float], onHost: Set[Int]): Array[Float] =
        val out = put(Array.fill(x.length)(Float.NaN))
        val split = ExpertSplit(Routes(ids, shares), ids.length / set.used, e => capacity > 0 && !onHost(e))
        val batch = experts.Batch(set, put(x), split.rows)
        driver.upload(batch.shares, shares, shares.length)
        batch.group(split.picks, split.resident, 0)(store.locate(set, _, replacing = false))
        if split.cold.nonEmpty then batch.host(split.cold, unweighted(set, split, x))
        batch.finish(out)
        read(out, x.length)

    def slots(up: TensorInfo, down: TensorInfo, capacity: Int, used: Int)(check: LayerSlots => Unit): Unit =
      val bytes = (up.data.byteSize() + down.data.byteSize()) / up.shape(0)
      val store = ExpertCache(driver, memory, Some(capacity * bytes), fail("no rewrite for MXFP4"))
      try
        val set = store.registerUngated(up, down, used)
        store.start(0L, None, true, gpu.setup.decodedWeights, StartProgress.Silent, None)
        assertEquals(store.usage.get.cachedBytes, capacity * bytes)
        check(LayerSlots(store, set, capacity))
      finally store.close()

  private def withCard(check: Card => Unit): Unit =
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(exact = true))(gpu => check(Card(gpu)))

  test("the activation overwrites just the requested values including the short last tile") {
    withCard { card =>
      val input = Fixtures.randomVector(513, 44, 24f) ++ Array(-500f, 0f, 0.001f, 16f, 500f, -13f)
      val at = card.put(input)
      card.ops.squaredRelu(at, input.length - 1)
      val actual = card.read(at, input.length)
      for i <- 0 until input.length - 1 do
        val expected = activated(input(i))
        assertEqualsDouble(actual(i), expected, Math.max(1e-12, expected * 1e-6), clues(i, input(i)))
      assertEquals(actual.last, input.last)
    }
  }

  test("routing breaks ties by ID and uses the unbiased sigmoid shares even below the sum floor") {
    withCard { card =>
      for (experts, used) <- Seq((512, 10), (37, 5)) do
        val rows = 3
        val bias = Array.fill(experts)(0f)
        bias(0) = -0.5f
        bias(experts / 2) = 0.25f
        bias(experts - 1) = 0.875f
        val scores = Array.tabulate(rows * experts) { i =>
          val e = i % experts
          if i < experts then 0f
          else if i < 2 * experts then (e % 11 - 5) * 0.5f
          else -14f - e % 5
        }
        val ids = new Array[Int](rows * used)
        val choices = card.memory.alloc(ids.length * 4L)
        val weights = card.memory.alloc(ids.length * 4L)
        card.ops.route(card.put(scores), card.put(bias), choices, weights, rows, experts, used)
        card.driver.download(choices, ids)
        val actual = card.read(weights, ids.length)
        for row <- 0 until rows do
          val p = Array.tabulate(experts)(e => (1.0 / (1 + Math.exp(-scores(row * experts + e).toDouble))).toFloat)
          val selected = p.indices.sortBy(e => (-(p(e) + bias(e)), e)).take(used)
          val sum = selected.iterator.map(e => p(e).toDouble).sum
          val denom = Math.max(sum, 1.0 / 16384)
          for (e, k) <- selected.zipWithIndex do
            val slot = row * used + k
            assertEquals(ids(slot), e, clues(experts, row, k))
            assertEqualsDouble(actual(slot), p(e) / denom * 3.16, 1e-7, clues(experts, row, k))
    }
  }

  test("the router that all mixtures share leaves ranking by logit and bias to NemoExperts") {
    val sigmoid = ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = 3.16f)
    assert(ExpertRouter.supports(sigmoid))
    for policy <- Seq(sigmoid, ExpertRouting()) do assert(!ExpertRouter.supports(policy.copy(biasSpace = RouterBiasSpace.Logit)))
  }

  test("each of the two rules chooses and weighs experts on the card as on the processor, also where every score is tiny") {
    withCard { card =>
      val tiny = FlashMath.routing.map(r => r.copy(name = s"${r.name} tiny", scores = r.scores.map(_ - 20f)))
      for routed <- FlashMath.routing ++ tiny; space <- RouterBiasSpace.values do
        val expected = routed.selected(space)
        val ids = new Array[Int](routed.rows * routed.used)
        val choices = card.memory.alloc(ids.length * 4L)
        val weights = card.memory.alloc(ids.length * 4L)
        card.ops.route(card.put(routed.scores), card.put(Array.from(routed.bias)), choices, weights, routed.rows, routed.count, routed.used, space)
        card.driver.download(choices, ids)
        val actual = card.read(weights, ids.length)
        assertEquals(ids.toSeq, expected.experts.toSeq, clues(routed.name, space))
        for i <- actual.indices do
          assertEqualsDouble(actual(i).toDouble, expected.weights(i).toDouble, 1e-6, clues(routed.name, space, i))
    }
  }

  test("a long prompt keeps a float router's narrow lead for the tenth expert") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(productsBy = Some("float16"), kvCacheType = scallama.backend.KvCacheType.Native)) { gpu =>
      val card = Card(gpu)
      val (rows, experts, used) = (257, 512, 10)
      // The lead comes from the input on even rows and the weight on odd rows.
      // Rounding either to half would give the last slot to expert 9 on a tie.
      val prompt = new Array[Float](rows * dim)
      for row <- 0 until rows do
        prompt(row * dim) = 1f
        if row % 2 == 0 then prompt(row * dim + 1) = 1.0001f
        else prompt(row * dim + 2) = 1f
      val router = new Array[Float](experts * dim)
      for e <- 0 until 9 do router(e * dim) = 2f
      router(9 * dim) = 1f
      router(10 * dim + 1) = 1f
      router(10 * dim + 2) = 1.0001f
      val input = gpu.alloc(prompt.length)
      gpu.write(input, prompt, prompt.length)
      val weight = gpu.weight(Fixtures.f32Tensor("router", experts, dim, router))
      val scores = gpu.alloc(rows * experts)
      gpu.nemoOps.get.router(input, rows, weight, scores)
      val ids = new Array[Int](rows * used)
      val choices = card.memory.alloc(ids.length * 4L)
      val weights = card.memory.alloc(ids.length * 4L)
      card.ops.route(scores.ptr, card.put(Array.fill(experts)(0f)), choices, weights, rows, experts, used)
      card.driver.download(choices, ids)
      val actual = card.read(scores.ptr, rows * experts)
      for row <- 0 until rows do
        assertEquals(actual(row * experts + 9), 1f, clues(row))
        assertEquals(actual(row * experts + 10), 1.0001f, clues(row))
        assertEquals(ids((row + 1) * used - 1), 10, clues(row))
    }
  }

  /** The sum of ten experts for each row, five of them the first and five the last of the layer. */
  private def mixesTen(matrices: Matrices, experts: Int): Unit =
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Arena.ofShared()) { arena =>
      import matrices.dim
      val used = 10
      val layer = Layer(arena, experts, matrices)
      val policy = ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = 3.16f)
      val rows = ExpertTiles.SliceSlots / used + 1
      // A pool of five starts with experts 0 through 4. Alternate their scores with
      // the last five experts and include a row below the denominator floor.
      val bias = Array.tabulate(experts)(e => if e < 5 || e >= experts - 5 then 0.5f else -0.5f)
      val samples = (0 until 3).map { r =>
        val x = Fixtures.randomVector(dim, 700 + r, 3f)
        val scores = Array.tabulate(experts)(e => (e % 5) * 0.25f + (if e < 5 then r * 0.125f else 0f) - (if r == 2 then 16f else 0f))
        val route = Routing.select(scores, 1, experts, used, policy, Some(IArray.unsafeFromArray(bias)), NemoOps.leastSum(policy.biasSpace))
        val parts = route.experts.map(layer.expert(_, x))
        val expected = Array.tabulate(dim)(i => parts.indices.iterator.map(j => parts(j)(i) * route.weights(j)).sum)
        (x, scores, expected)
      }
      val data = Array.tabulate(rows)(r => samples(r % samples.size))
      val bytes = (layer.up.data.byteSize() + layer.down.data.byteSize()) / experts
      def run(exact: Boolean, capacity: Int): Array[Float] =
        val way = Option.when(!exact && capacity < experts)("float")
        Using.resource(CudaBackend(exact = exact, expertCacheBytes = Some(bytes * capacity), expertsBy = way)) { gpu =>
          val card = Card(gpu)
          val set = gpu.setup.expertStore.registerUngated(layer.up, layer.down, used)
          val x = card.put(data.flatMap(_._1))
          val logits = card.put(data.flatMap(_._2))
          val pick = card.put(bias)
          val out = card.put(Array.fill(rows * dim)(Float.NaN))
          gpu.prefetch(0L)
          gpu.expertPass(false)(card.ops.ungated(x, logits, rows, set, pick, used, policy, out))
          val values = card.read(out, rows * dim)
          val use = gpu.expertCache.get
          assertEquals(use.cachedBytes, capacity * bytes)
          // The host groups the rows where the card has no pair product for the down matrices.
          if capacity == experts then assertEquals(use.chosen, if matrices.down == GgmlType.Q5_K then 0L else rows.toLong * used)
          else if exact then assertEquals(use.streamedUses, rows.toLong * used)
          else
            assertEquals(use.cpuUses, rows.toLong * 5)
            assertEquals(use.residentUses, rows.toLong * 5)
          for row <- data.indices do
            val error = Fixtures.relativeError(values.slice(row * dim, (row + 1) * dim), data(row)._3)
            assert(error < 1e-5, clues(exact, capacity, row, error))
          values
        }
      val resident = run(true, experts)
      assert(run(true, 0).sameElements(resident))
      assert(run(false, experts).sameElements(resident))
      assert(run(false, 5).forall(_.isFinite))
    }

  // As many experts as the model has, and with fewer of them every other format.
  for (matrices, experts) <- (Mxfp4 -> 512) +: Mixed.map(_ -> 24) do
    test(s"a 10-of-$experts layer in ${matrices.up} and ${matrices.down} mixes resident and processor products across a scratch boundary") {
      mixesTen(matrices, experts)
    }

  test("uneven groups mix before RMS across repeated passes with zero, one, some or all expert slots") {
    withCard { card =>
      Using.resource(Arena.ofShared()) { arena =>
        val layer = Layer(arena)
        val used = 3
        val passes = Seq(Array(6, 1, 3), Array(1, 0, 6, 2, 1, 4, 5, 6, 3, 0, 5, 1, 6, 3, 2), Array(4, 2, 0), Array(6, 1, 3))
        for capacity <- Seq(0, 1, 3, count) do
          card.slots(layer.up, layer.down, capacity, used) { slots =>
            for (ids, pass) <- passes.zipWithIndex do
              val rows = ids.length / used
              val x = Fixtures.randomVector(rows * dim, 152 + pass, 3f)
              val shares = Array.tabulate(ids.length)(i => 0.1f + (i * 7 % 13) / 10f)
              val onHost = if capacity == 3 then Set(1, 6) else Set.empty[Int]
              val actual = slots.mix(x, ids, shares, onHost)
              for row <- 0 until rows do
                val input = x.slice(row * dim, (row + 1) * dim)
                val parts = Array.tabulate(used)(j => layer.expert(ids(row * used + j), input))
                val expected = Array.tabulate(dim)(i => parts.indices.iterator.map(j => parts(j)(i) * shares(row * used + j)).sum)
                val error = Fixtures.relativeError(actual.slice(row * dim, (row + 1) * dim), expected)
                assert(error < 1e-5, clues(capacity, pass, row, error))
          }
      }
    }
  }

  test("grouping restores each row's routing order before cancellation") {
    withCard { card =>
      Using.resource(Arena.ofShared()) { arena =>
        // Only the top left coefficient of each matrix is nonzero. The up products saturate
        // at 256 after activation. The down products are 256, -256 and 2^-19 respectively.
        def diagonal(name: String, first: Seq[(Int, Int)]): TensorInfo =
          val data = arena.allocate(3L * 32 * 17, 64)
          for ((exponent, code), e) <- first.zipWithIndex do
            val at = e * 32L * 17
            data.set(ValueLayout.JAVA_BYTE, at, exponent.toByte)
            data.set(ValueLayout.JAVA_BYTE, at + 1, code.toByte)
          TensorInfo(name, IArray(3, 32, 32), GgmlType.MXFP4, data)
        val up = diagonal("up", Seq.fill(3)(127 -> 2))
        val down = diagonal("down", Seq(127 -> 2, 127 -> 10, 100 -> 2))
        val x = Array.tabulate(64)(i => if i % 32 == 0 then 512f else 0f)
        val ids = Array(0, 2, 1, 0, 1, 2)
        val expected = Array.tabulate(64)(i => if i == 32 then Math.scalb(1f, -19) else 0f)
        // Read-only file slices exercise the same uploads and eviction
        // ordering as a mapped checkpoint. Keep the mapping until after the readback.
        val file = Files.createTempFile(Path.of("target"), "nemo-experts", ".bin")
        try
          val bytes = up.data.byteSize()
          Files.write(file, up.data.toArray(ValueLayout.JAVA_BYTE) ++ down.data.toArray(ValueLayout.JAVA_BYTE))
          val mapped = Using.resource(FileChannel.open(file))(_.map(FileChannel.MapMode.READ_ONLY, 0, bytes * 2, arena))
          for capacity <- Seq(1, 3) do
            card.slots(up.copy(data = mapped.asSlice(0, bytes)), down.copy(data = mapped.asSlice(bytes)), capacity, 3) { slots =>
              for host <- Seq(Set.empty[Int], Set(2)) do
                val actual = slots.mix(x, ids, Array.fill(6)(1f), host)
                assertEquals(actual.toSeq, expected.toSeq, clues(capacity, host))
            }
        finally Files.delete(file)
      }
    }
  }
