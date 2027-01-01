package scallama.cuda

import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.JAVA_SHORT_UNALIGNED
import scallama.{CardSuite, Fixtures}
import scallama.backend.{Activation, Backend, CpuBackend, ExpertBias, ExpertLoad, Routes, Routing}
import scallama.gguf.{GgmlType, TensorInfo}
import scala.util.{Random, Using}

class ExactExpertSuite extends CardSuite:
  // The first test compiles its kernels in a fresh checkout, which took 43 s on an RTX A4000.
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")

  private val dim = 32
  private val groups = 9
  private val specialists = 8
  private val used = 1 + specialists
  private val count = 2 + groups * specialists
  private val rows = (0 until 16).toVector

  // Every row uses expert 0 and its group's eight specialists. Expert 1 wins the final
  // place on index if the router rounds 1.0002 to 1.0 in float16.
  private val router = Fixtures.f32Tensor("router", count, dim, Array.tabulate(count * dim) { i =>
    val e = i / dim
    val col = i % dim
    if e == 0 && col < groups then 2f
    else if e == 1 && col < groups then 1f
    else if e >= 2 && col == (e - 2) / specialists then
      if (e - 2) % specialists == specialists - 1 then 1.0002f else 1.25f
    else 0f
  })

  private val inputs = rows.map { row =>
    val x = Fixtures.randomVector(dim, 100 + row, 0.17f)
    java.util.Arrays.fill(x, 0, groups, 0f)
    x(row % groups) = 1f
    x
  }

  private def matrices(name: String, seed: Long): TensorInfo =
    val tpe = GgmlType.Q8_0
    val blocks = count * dim // one 32-weight block per matrix row
    val bytes = new Array[Byte](blocks * tpe.blockBytes)
    Random(seed).nextBytes(bytes)
    val data = MemorySegment.ofArray(bytes)
    for block <- 0 until blocks do
      data.set(JAVA_SHORT_UNALIGNED, block.toLong * tpe.blockBytes, java.lang.Float.floatToFloat16(0.001953125f))
    TensorInfo(name, IArray(count, dim, dim), tpe, data)

  private val gate = matrices("gate", 11)
  private val up   = matrices("up", 12)
  private val down = matrices("down", 13)
  private val slotBytes = (gate.data.byteSize() + up.data.byteSize() + down.data.byteSize()) / count

  private class Pass(b: Backend):
    private val route = b.weight(router)
    private val experts = b.experts(gate, up, down)
    private val x = b.alloc(rows.size * dim)
    private val scores = b.alloc(rows.size * count)

    private def write(batch: Seq[Int]): Unit =
      val values = batch.iterator.flatMap(inputs(_)).toArray
      b.write(x, values, values.length)

    def routes(batch: Seq[Int]): Routes =
      write(batch)
      b.matmul(x, batch.size)(route -> scores)
      val values = new Array[Float](batch.size * count)
      b.read(scores, 0, values)
      Routing.select(values, batch.size, count, used)

    def apply(batch: Seq[Int]): Array[Float] =
      write(batch)
      b.expertFfn(x, batch.size, route, experts, used, Activation.Silu, x)
      val values = new Array[Float](batch.size * dim)
      b.read(x, 0, values)
      values

  private def expectedIds(batch: Seq[Int]): Seq[Int] = batch.flatMap { row =>
    val first = 2 + (row % groups) * specialists
    0 +: (first until first + specialists)
  }

  private val first = Array(0, 2, 1)
  private val second = Array(0, 1, 2)
  private def grouped(chosen: Array[Int]) =
    val contributions = Array(1.0e8f, -1.0e8f, 1f)
    val layout = GroupedSlots(chosen, chosen.indices.toArray, 3)
    val products = layout.served.flatMap(s => Seq.fill(s.until - s.from)(contributions(s.value)))
    (layout.slotOf, products.toArray)

  test("grouped GPU results sum in each row's routing order even when cancellation is exact") {
    def sums(chosen: Array[Int]) =
      val (places, products) = grouped(chosen)
      places.grouped(3).map(_.foldLeft(0f)((sum, place) => sum + products(place))).toList
    assertEquals(sums(first ++ second), List(0f, 1f))
    assertEquals(sums(first) ++ sums(second), sums(first ++ second))
  }

  test("GroupedExperts.packTables matches separate contiguous uploads byte for byte") {
    import java.lang.foreign.ValueLayout.{JAVA_FLOAT_UNALIGNED, JAVA_INT_UNALIGNED, JAVA_LONG_UNALIGNED}
    for (longs, slotRow, slotOf, weights, all) <- Seq(
      (Array(0x1122334455667788L, 0x0000000300000001L), Array(0, 1, 0), Array(0, 2, 1), Array(0.25f, -0.5f, 1.25f), 3),
      (Array.empty[Long], Array(0, 2), Array(0, 2, 1, 2), Array(0.1f, 0.2f, 0.3f, 0.4f), 4),
      (Array.empty[Long], Array.empty[Int], Array(0, 0), Array(0.6f, 0.4f), 2),
      (Array(0x0102030405060708L, 2L, 0x090a0b0c0d0e0f10L), Array(1), Array(0, 1), Array(-0.0f, Float.MinPositiveValue, 99f), 2),
    ) do
      val packed = GroupedExperts.packTables(longs, slotRow, slotOf, weights, all)
      val seg = MemorySegment.ofArray(packed)
      assertEquals(seg.byteSize(), longs.length * 8L + (slotRow.length + 2 * all) * 4L)
      for i <- longs.indices do assertEquals(seg.get(JAVA_LONG_UNALIGNED, i * 8L), longs(i))
      val rowOff = longs.length * 8L
      for i <- slotRow.indices do assertEquals(seg.get(JAVA_INT_UNALIGNED, rowOff + i * 4L), slotRow(i))
      val slotOff = rowOff + slotRow.length * 4L
      for i <- 0 until all do assertEquals(seg.get(JAVA_INT_UNALIGNED, slotOff + i * 4L), slotOf(i))
      val shareOff = slotOff + all * 4L
      for i <- 0 until all do
        assertEquals(java.lang.Float.floatToRawIntBits(seg.get(JAVA_FLOAT_UNALIGNED, shareOff + i * 4L)),
          java.lang.Float.floatToRawIntBits(weights(i)))
  }

  test("ExpertRouter.unpackChoices splits contiguous shares and IDs bit for bit") {
    for count <- Seq(1, 2, 3, 7) do
      val weights = Array.tabulate(count)(i => if i % 2 == 0 then 0.125f * (i + 1) else -Float.MinPositiveValue * (i + 1))
      val ids = Array.tabulate(count)(i => 100 + 7 * i)
      val both = weights.map(java.lang.Float.floatToRawIntBits) ++ ids
      val routes = ExpertRouter.unpackChoices(both, count)
      assertEquals(routes.experts.toSeq, ids.toSeq)
      assertEquals(routes.weights.map(java.lang.Float.floatToRawIntBits).toSeq, weights.map(java.lang.Float.floatToRawIntBits).toSeq)
  }

  test("expert_mix sums grouped products in routing order on the card") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val (places, products) = grouped(first ++ second)
      val n = products.length
      val (y, shares, slotOf, out) = (gpu.alloc(n), gpu.alloc(n), gpu.alloc(n), gpu.alloc(2))
      gpu.write(y, products, n)
      gpu.write(shares, Array.fill(n)(1f), n)
      gpu.setup.driver.upload(slotOf.ptr, places)
      val sums = Array.fill(2)(Float.NaN)
      gpu.write(out, sums, 2)
      gpu.setup.kernels.expertMix.launch(1, 2, 256)(y.ptr, shares.ptr, slotOf.ptr, out.ptr, 1, 3, 0)
      gpu.read(out, 0, sums)
      assertEquals(sums.toList, List(0f, 1f))
    }
  }

  test("the host's choice and grouping of a prompt's slots are those of the collections they replaced") {
    import scallama.runs
    // The code before 9 December 2026, which made a collection per row and sorted boxed slots.
    def selected(scores: Array[Float], n: Int, count: Int, used: Int): Routes =
      val rows = (0 until n).map { t =>
        val row    = scores.slice(t * count, (t + 1) * count)
        val chosen = scallama.topIndices(row, used)
        val shares = chosen.map(e => Math.exp(row(e) - row(chosen(0))))
        (chosen, shares.map(share => (share / shares.sum).toFloat))
      }
      Routes(rows.flatMap(_(0)).toArray, rows.flatMap(_(1)).toArray)
    val random = Random(9)
    for (n, count, used) <- Seq((1, 4, 1), (7, 32, 4), (300, 32, 4), (64, 128, 8), (5, 3, 4)) do
      // Few distinct scores, so that ties are common.
      val scores = Array.fill(n * count)(random.nextInt(6).toFloat / 2f)
      val Routes(chosen, weights) = Routing.select(scores, n, count, used)
      val Routes(chosenBefore, weightsBefore) = selected(scores, n, count, used)
      assertEquals(chosen.toSeq, chosenBefore.toSeq)
      assertEquals(weights.toSeq, weightsBefore.toSeq)
      val k = chosen.length / n
      for active <- Seq(chosen.indices.toArray, chosen.indices.filter(_ % 3 != 1).toArray, Array.empty[Int]) do
        val layout = GroupedSlots(chosen, active, k)
        val order  = active.sortBy(chosen(_))
        assertEquals(layout.slotRow.toSeq, order.map(_ / k).toSeq)
        val slotOf = Array.fill(chosen.length)(active.length)
        order.indices.foreach(slot => slotOf(order(slot)) = slot)
        assertEquals(layout.slotOf.toSeq, slotOf.toSeq)
        assertEquals(layout.served.toList, order.toIndexedSeq.map(chosen(_)).runs)
  }

  test("a near-tied router selects one shared expert and eight specialists per row") {
    Using.resource(CpuBackend()) { cpu =>
      val pass = Pass(cpu)
      assertEquals(pass.routes(rows).experts.toSeq, expectedIds(rows))
      assertEquals(pass(rows).toSeq, rows.flatMap(row => pass(Seq(row))))
    }
  }

  test("exact expert pairs and the one-expert buffer give the same bits for uneven groups") {
    assume(Fixtures.hasCuda, "requires CUDA")
    import GgmlType.{MXFP4, Q4_0, Q4_K, Q6_K}
    val (width, inner, experts, active) = (256, 512, 7, 3)
    val route = Fixtures.f32Tensor("route", experts, width, Fixtures.randomVector(experts * width, 172))
    val data = Fixtures.randomVector(35 * width, 173)
    for (gt, ut, dt) <- Seq((Q4_K, Q4_K, Q6_K), (Q6_K, Q4_K, Q4_K), (MXFP4, MXFP4, MXFP4), (Q4_0, Q4_0, Q4_0)) do
      def matrix(tpe: GgmlType, r: Int, c: Int, seed: Int) =
        scallama.ExpertFixture.quantized("matrix", IArray(experts, r, c), tpe, seed)
      val (g, u, d) = (matrix(gt, inner, width, 61), matrix(ut, inner, width, 62), matrix(dt, width, inner, 63))
      val biases = if gt == MXFP4 then 4L * (2 * inner + width) else 0L
      val bytes = (g.data.byteSize() + u.data.byteSize() + d.data.byteSize()) / experts + biases
      def run(slots: Int) = Using.resource(CudaBackend(exact = true, expertCacheBytes = Some(slots * bytes))) { b =>
        val layer = if gt == MXFP4 then
          def bias(r: Int, c: Int, seed: Int) = Fixtures.f32Tensor("bias", r, c, Fixtures.randomVector(r * c, seed))
          b.mappedExperts(g, u, d, active, ExpertBias(bias(1, experts, 64), bias(experts, inner, 65),
            bias(experts, inner, 66), bias(experts, width, 67)))
        else b.experts(g, u, d, active)
        val router = b.weight(route)
        val loaded = b.prefetchAtLoad(0L)
        if slots == experts then assertEquals(loaded, Some(ExpertLoad.Fill(bytes * experts)))
        else assert(loaded.exists {
          case ExpertLoad.Hybrid(_) => true
          case _                    => false
        })
        val x = b.alloc(data.length)
        val out = b.alloc(data.length)
        Seq(1, 2, 7, 35).map { n =>
          val before = b.expertCache.get.chosen
          b.write(x, data, n * width)
          b.expertFfn(x, n, router, layer, active, Activation.Silu, out)
          assertEquals(b.expertCache.get.chosen - before, if slots == experts then n.toLong * active else 0L, clues(gt, slots, n))
          val result = new Array[Float](n * width)
          b.read(out, 0, result)
          assert(result.forall(_.isFinite) && result.exists(_ != 0f))
          result
        }
      }
      val baseline = run(1)
      val grouped = run(experts)
      for (a, b) <- baseline.zip(grouped) do assert(a.sameElements(b), clues(gt, ut, dt, a.length / width))
  }

  test("exact routing rounds a midpoint the same way with resident experts and a streaming pool") {
    assume(Fixtures.hasCuda, "requires CUDA")
    // The two smallest scores put the largest share next to a float
    // midpoint. A tree sum and a left-to-right sum round it differently.
    val scores = Array(0f, 0f, 0f, 0f, -8f, -10f, -14.461164f, -28.211662f)
    val k = scores.length
    def matrix(name: String) =
      val tensor = scallama.ExpertFixture.quantized(name, IArray(k, dim, dim), GgmlType.Q4_0, 4)
      tensor.data.fill(0.toByte)
      tensor
    val zero = new Array[Float](k * dim)
    val bias = Fixtures.f32Tensor("zero", k, dim, zero)
    // All products vanish. Only expert zero contributes, by its output bias.
    val down = Fixtures.f32Tensor("down", k, dim, Array.tabulate(k * dim)(i => if i < dim then 1f else 0f))
    def answer(limit: Option[Long]) = Using.resource(CudaBackend(exact = true, expertCacheBytes = limit)) { b =>
      val set = b.mappedExperts(matrix("gate"), matrix("up"), matrix("down"), k,
        ExpertBias(Fixtures.f32Tensor("scores", 1, k, scores), bias, bias, down))
      val route = b.weight(Fixtures.f32Tensor("route", k, dim, zero))
      val x = b.alloc(dim)
      b.prefetchAtLoad(0L)
      b.write(x, zero, dim)
      b.expertFfn(x, 1, route, set, k, Activation.Silu, x)
      val result = new Array[Float](dim)
      b.read(x, 0, result)
      result(0)
    }
    val full = answer(None)
    assertEquals(full, answer(Some(0L)))
    assertEquals(full, Routing.select(scores, 1, k, k).weights.head)
  }

  test("exact pairs and biases cross the grid limit with a short final group") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(CudaBackend(exact = true)) { b =>
      val width = 32
      val n = 65535 + 4
      def matrix(seed: Int) = scallama.ExpertFixture.quantized("matrix", IArray(2, width, width), GgmlType.Q4_0, seed)
      def bias(r: Int, c: Int, seed: Int) = Fixtures.f32Tensor("bias", r, c, Fixtures.randomVector(r * c, seed))
      val set = b.mappedExperts(matrix(51), matrix(52), matrix(53), 2,
        ExpertBias(bias(1, 2, 54), bias(2, width, 55), bias(2, width, 56), bias(2, width, 57)))
      val router = b.weight(Fixtures.f32Tensor("router", 2, width, Fixtures.randomVector(2 * width, 58)))
      assert(b.prefetchAtLoad(0L).exists {
        case ExpertLoad.Fill(_) => true
        case _                  => false
      })
      // Every row chooses both experts, giving n + 1 groups of one or two slots.
      val cycle = Fixtures.randomVector(7 * width, 59)
      val data = Array.tabulate(n * width)(i => cycle(i % cycle.length))
      val x = b.alloc(data.length)
      val out = b.alloc(data.length)
      def result(size: Int) =
        b.expertFfn(x, size, router, set, 2, Activation.Silu, out)
        val values = new Array[Float](size * width)
        b.read(out, 0, values)
        values
      // Seven does not divide 65535, so the weights and products differ on either side of a cut.
      val expected = cycle.grouped(width).flatMap { row =>
        b.write(x, row, width)
        result(1)
      }.toArray
      b.write(x, data, data.length)
      val many = result(n)
      assert(expected.forall(_.isFinite) && expected.distinct.length > width)
      assert(many.indices.forall(i => many(i) == expected(i % expected.length)))
    }
  }

  test("exact expert routes and outputs survive batching, cache overflow and decode replacement") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val (cpuOutput, shares) = Using.resource(CpuBackend()) { cpu =>
      val pass = Pass(cpu)
      (pass(rows), pass.routes(rows).weights.grouped(used).toVector)
    }
    val solo = Using.resource(CudaBackend(exact = true, expertCacheBytes = Some(count * slotBytes))) { gpu =>
      val pass = Pass(gpu)
      val each = rows.map(row => pass(Seq(row)))
      assertEquals(pass(rows).map(java.lang.Float.floatToRawIntBits).toSeq, each.flatten.map(java.lang.Float.floatToRawIntBits))
      assertEquals(gpu.expertCache.get.staged, 0L)
      assert(Fixtures.relativeError(each.flatten.toArray, cpuOutput) < 1e-5)
      each
    }

    Using.resource(CudaBackend(exact = true, gemmMinBatch = 9, expertCacheBytes = Some(64 * slotBytes))) { gpu =>
      val pass = Pass(gpu)
      def check(batch: Seq[Int]): Unit =
        val routes = pass.routes(batch)
        assertEquals(routes.experts.toSeq, expectedIds(batch))
        assertEquals(routes.weights.toSeq, batch.flatMap(shares(_)))
        val result = pass(batch).map(java.lang.Float.floatToRawIntBits)
        val reference = batch.iterator.flatMap(solo(_)).map(java.lang.Float.floatToRawIntBits).toArray
        assertEquals(result.toSeq, reference.toSeq, s"rows $batch")

      // Eight rows request 65 distinct experts from an empty 64-slot pool.
      check(rows.take(8))
      val short = gpu.expertCache.get
      assertEquals((short.loaded, short.staged), (64L, 1L))
      // A prefill sharing one group stages its eight new experts. Decoding then admits them.
      check(Seq.fill(9)(8))
      val prefill = gpu.expertCache.get
      assertEquals((prefill.loaded, prefill.staged), (64L, 9L))
      check(Seq(8))
      assertEquals(gpu.expertCache.get.loaded, prefill.loaded + specialists)
      check(rows.reverse)
    }
  }
