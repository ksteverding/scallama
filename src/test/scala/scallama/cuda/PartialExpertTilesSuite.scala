package scallama.cuda

import java.lang.foreign.Arena
import scala.util.Using
import scallama.{CardSuite, ExpertFixture, Fixtures}
import scallama.backend.{Activation, ExpertBias, ExpertLoad}
import scallama.gguf.{GgmlType, TensorInfo}
import scallama.model.{Architecture, SlidingWindowFixture}

class PartialExpertTilesSuite extends CardSuite:
  override val cardLimit = scala.concurrent.duration.Duration(3, "min")

  private final case class Layer(gate: TensorInfo, up: TensorInfo, down: TensorInfo, router: TensorInfo, bytes: Long)

  private def layer(arena: Arena, count: Int = 8, used: Int = 2, dim: Int = 256): Layer =
    def matrix(t: GgmlType, seed: Int) = ExpertFixture.quantized("expert", IArray(count, dim, dim), t, seed, arena)
    val gate = matrix(GgmlType.Q4_K, 31)
    val up = matrix(GgmlType.Q4_K, 32)
    val down = matrix(GgmlType.Q6_K, 33)
    val bytes = (gate.data.byteSize() + up.data.byteSize() + down.data.byteSize()) / count
    val router = Fixtures.f32Tensor("router", count, dim, Array.tabulate(count * dim)(i => if i / dim == i % dim then 1f else 0f))
    Layer(gate, up, down, router, bytes)

  private def bits(values: Array[Float]): Seq[Int] = values.map(java.lang.Float.floatToRawIntBits).toSeq

  test("a check of several rows of a text counts the uses of its experts as so many steps do") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(Arena.ofShared()) { arena =>
      val (count, used, dim) = (8, 2, 256)
      val l = layer(arena, count, used, dim)
      /** The counts of all experts after 20 rows in passes of `rows`. They are halved after every 4 steps. */
      def counts(rows: Int): Seq[Double] =
        Using.resource(CudaBackend(expertCacheBytes = Some(4 * l.bytes))) { gpu =>
          val set = gpu.experts(l.gate, l.up, l.down, used)
          val router = gpu.weight(l.router)
          val x = gpu.alloc(rows * dim)
          assert(gpu.prefetchAtLoad(0L).exists { case ExpertLoad.Hybrid(_) => true; case _ => false })
          for first <- 0 until 20 by rows do
            val input = Fixtures.randomVector(rows * dim, first, 0.1f)
            for row <- 0 until rows do
              input(row * dim + (first + row) % 5) = 2f
              input(row * dim + 5 + (first + row) % 3) = 1f
            gpu.write(x, input, input.length)
            gpu.expertPass(true, steps = rows)(gpu.expertFfn(x, rows, router, set, used, Activation.Silu, x))
          gpu.setup.expertStore.placement(set) match
            case Some(partial: gpu.setup.expertStore.Hybrid) => partial.tier.tiers.head.heat.counts.toSeq
            case other => fail(s"no partial pool: $other")
        }
      val steps = counts(1)
      assertEquals(steps.sum, (1 to 5).map(times => 4 * 2 / Math.pow(2, times)).sum)
      assertEquals(counts(4), steps)
      assertEquals(counts(2), steps)
    }
  }

  test("partial batches group hits on the device and preserve the host result across a miss") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val widths = scala.collection.mutable.ArrayBuffer.empty[Int]
    Using.resource(Arena.ofShared()) { arena =>
      val (count, used, dim) = (8, 2, 256)
      val l = layer(arena, count, used, dim)
      val (gate, up, down, router, bytes) = (l.gate, l.up, l.down, l.router, l.bytes)

      def check(gpu: CudaBackend, wide: Boolean): Unit =
        val s = gpu.setup
        val set = gpu.experts(gate, up, down, used)
        assume(s.mixtures.eligible(set) && s.blas.nonEmpty, "requires grouped integer tiles and cuBLAS")
        assertEquals(s.kernels.wideInputs, wide)
        assertEquals(s.kernels.codeBytes, if wide then 2 else 1)
        widths += s.kernels.codeBytes
        val weights = gpu.weight(router)
        val byHost = ExpertFfn(s.driver, s.arena, s.kernels, s.products, s.expertStore, Some(ExpertWay.Host))
        val x = gpu.alloc(64 * dim)
        val choice = gpu.prefetchAtLoad(0L)
        assert(choice.exists { case ExpertLoad.Hybrid(_) => true; case _ => false }, clues(choice))

        // Hold all four seeded slots in the miss case so none can be evicted.
        // Row zero has tied winners. The other rows repeatedly select expert 0.
        def compare(n: Int, miss: Boolean, hot: IndexedSeq[Int]): Unit =
          val input = Fixtures.randomVector(n * dim, n, 0.1f)
          for row <- 0 until n do
            val other = if miss && row % 4 == 3 then 7 else hot(1 + row % 3)
            input(row * dim + hot.head) = 2f
            input(row * dim + other) = if row == 0 then 2f else 1f
          def run(mix: ExpertFfn, grouped: Boolean) =
            gpu.write(x, input, input.length)
            val before = gpu.expertCache.get
            gpu.expertPass(false)(mix(x.ptr, n, weights, set, used, Activation.Silu, x.ptr))
            val found = new Array[Float](input.length)
            gpu.read(x, 0, found)
            val after = gpu.expertCache.get
            val cold = if miss then n / 4 else 0
            assertEquals(after.chosen - before.chosen, if grouped then n.toLong * used else 0L, clues(n, s.kernels.codeBytes))
            assertEquals(after.splitUses - before.splitUses, n.toLong * used)
            assertEquals(after.residentUses - before.residentUses, n.toLong * used - cold)
            assertEquals(after.found - before.found, n.toLong * used - cold)
            assert(found.forall(java.lang.Float.isFinite) && found.exists(_ != 0f))
            found.map(java.lang.Float.floatToRawIntBits).toSeq
          assertEquals(run(s.mixtures, !miss), run(byHost, false), clues(n, miss, s.kernels.codeBytes))

        val seeded = 0 until 4
        compare(11, false, seeded)
        compare(33, true, seeded)
        compare(61, false, seeded)

        // Reassign one address between passes. The next device groups must
        // read the new occupant, even when the previous pass hit every slot.
        val pool = s.expertStore.placement(set).collect { case h: s.expertStore.Hybrid => h.tier.tiers.head }.get
        pool.heat.observe(7, 100.0)
        val move = pool.heat.candidate.get
        pool.heat.withdraw(move)
        s.expertStore.admit(set, move.fresh, pool.at(move.slot))
        pool.heat.publish(move)
        compare(13, false, seeded.updated(move.old.get, move.fresh))

      Using.resource(CudaBackend(expertCacheBytes = Some(4 * bytes)))(check(_, wide = false))
      SlidingWindowFixture.modelFile(1, everywhere = true) { file =>
        Using.resource(CudaBackend(expertCacheBytes = Some(4 * bytes), dense = Some(WideRows.request(Architecture.Qwen4, file))))(check(_, wide = true))
      }
      assertEquals(widths.toSeq, Seq(1, 2))
    }
  }

  test("an expert moved to another slot is read from its new address after an all-hit pass") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(Arena.ofShared()) { arena =>
      val (count, used, dim) = (8, 2, 256)
      val l = layer(arena, count, used, dim)
      Using.resource(CudaBackend(expertCacheBytes = Some(4 * l.bytes))) { gpu =>
        val s = gpu.setup
        val set = gpu.experts(l.gate, l.up, l.down, used)
        assume(s.mixtures.eligible(set) && s.blas.nonEmpty, "requires grouped integer tiles and cuBLAS")
        val weights = gpu.weight(l.router)
        val byHost = ExpertFfn(s.driver, s.arena, s.kernels, s.products, s.expertStore, Some(ExpertWay.Host))
        val x = gpu.alloc(64 * dim)
        val choice = gpu.prefetchAtLoad(0L)
        assert(choice.exists { case ExpertLoad.Hybrid(_) => true; case _ => false }, clues(choice))
        val pool = s.expertStore.placement(set).collect { case h: s.expertStore.Hybrid => h.tier.tiers.head }.get
        def run(n: Int, hot: IndexedSeq[Int]): Unit =
          val input = Fixtures.randomVector(n * dim, n, 0.1f)
          for row <- 0 until n do
            input(row * dim + hot.head) = 2f
            input(row * dim + hot(1 + row % 3)) = if row == 0 then 2f else 1f
          def pass(mix: ExpertFfn, grouped: Boolean): Seq[Int] =
            gpu.write(x, input, input.length)
            val before = gpu.expertCache.get.chosen
            gpu.expertPass(false)(mix(x.ptr, n, weights, set, used, Activation.Silu, x.ptr))
            val found = new Array[Float](input.length)
            gpu.read(x, 0, found)
            assertEquals(gpu.expertCache.get.chosen - before, if grouped then n.toLong * used else 0L, clues(n))
            assert(found.forall(java.lang.Float.isFinite) && found.exists(_ != 0f))
            bits(found)
          assertEquals(pass(s.mixtures, grouped = true), pass(byHost, grouped = false), clues(n))
        val hot = IndexedSeq(0, 1, 1, 1)
        run(11, hot)
        // Expert 1 leaves slot 1 for expert 4, then returns into slot 2.
        val out = ExpertUses.Move(Some(1), 4, 1, 1.0)
        pool.heat.withdraw(out)
        s.expertStore.admit(set, 4, pool.at(1))
        pool.heat.publish(out)
        val back = ExpertUses.Move(Some(2), 1, 2, 1.0)
        pool.heat.withdraw(back)
        s.expertStore.admit(set, 1, pool.at(2))
        pool.heat.publish(back)
        assertEquals((pool.heat.slot(1), pool.heat.slot(4), pool.heat.slot(2)), (Some(2), Some(1), None))
        run(13, hot)
      }
    }
  }

  test("a biased eligible set stays on the host path") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(Arena.ofShared()) { arena =>
      val (count, used, dim) = (8, 2, 256)
      val l = layer(arena, count, used, dim)
      def bias(rows: Int, cols: Int, seed: Int) = Fixtures.f32Tensor("bias", rows, cols, Fixtures.randomVector(rows * cols, seed, 0.1f))
      val biases = ExpertBias(bias(1, count, 41), bias(count, dim, 42), bias(count, dim, 43), bias(count, dim, 44))
      val slotBytes = DevExperts(0, l.gate, l.up, l.down, used, Some(biases)).slotBytes
      Using.resource(CudaBackend(expertCacheBytes = Some(4 * slotBytes))) { gpu =>
        val s = gpu.setup
        val set = gpu.mappedExperts(l.gate, l.up, l.down, used, biases)
        assume(s.mixtures.eligible(set) && s.blas.nonEmpty, "requires grouped integer tiles and cuBLAS")
        val weights = gpu.weight(l.router)
        val byHost = ExpertFfn(s.driver, s.arena, s.kernels, s.products, s.expertStore, Some(ExpertWay.Host))
        val x = gpu.alloc(64 * dim)
        val choice = gpu.prefetchAtLoad(0L)
        assert(choice.exists { case ExpertLoad.Hybrid(_) => true; case _ => false }, clues(choice))
        val n = 11
        val input = Fixtures.randomVector(n * dim, n, 0.1f)
        for row <- 0 until n do
          input(row * dim) = 2f
          input(row * dim + 1) = if row == 0 then 2f else 1f
        def run(mix: ExpertFfn, expected: Long, label: String): Seq[Int] =
          gpu.write(x, input, input.length)
          val before = gpu.expertCache.get.chosen
          gpu.expertPass(false)(mix(x.ptr, n, weights, set, used, Activation.Silu, x.ptr))
          val chosen = gpu.expertCache.get.chosen - before
          assertEquals(chosen, expected, clues(label))
          val found = new Array[Float](input.length)
          gpu.read(x, 0, found)
          bits(found)
        val device = run(s.mixtures, 0L, "device")
        val host = run(byHost, 0L, "host")
        assertEquals(device, host)
      }
    }
  }

  test("exact partial and resident pools match host routing bit for bit") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(Arena.ofShared()) { arena =>
      val (count, used, dim) = (8, 8, 256)
      def matrix(t: GgmlType, seed: Int) = ExpertFixture.quantized("expert", IArray(count, dim, dim), t, seed, arena)
      val gate = matrix(GgmlType.Q4_K, 31)
      val up = matrix(GgmlType.Q4_K, 32)
      val down = matrix(GgmlType.Q6_K, 33)
      val bytes = (gate.data.byteSize() + up.data.byteSize() + down.data.byteSize()) / count
      // Shares near a float midpoint distinguish the ordered sum from the tree sum.
      val scores = Array(0f, 0f, 0f, 0f, -8f, -10f, -14.461164f, -28.211662f)
      val router = Fixtures.f32Tensor("router", count, dim, Array.tabulate(count * dim)(i => if i % dim == 0 then scores(i / dim) else 0f))
      val n = 11
      val input = Array.tabulate(n * dim)(i => if i % dim == 0 then 1f else 0f)
      def check(limit: Option[Long]): Unit =
        Using.resource(CudaBackend(exact = true, expertCacheBytes = limit)) { gpu =>
          val s = gpu.setup
          assert(s.kernels.exact)
          val set = gpu.experts(gate, up, down, used)
          val weights = gpu.weight(router)
          val byHost = ExpertFfn(s.driver, s.arena, s.kernels, s.products, s.expertStore, Some(ExpertWay.Host))
          val x = gpu.alloc(n * dim)
          val choice = gpu.prefetchAtLoad(0L)
          if limit.isDefined then assert(choice.exists { case ExpertLoad.Hybrid(_) => true; case _ => false }, clues(limit, choice))
          else assertEquals(choice, Some(ExpertLoad.Fill(count * bytes)))
          def run(mix: ExpertFfn): (Seq[Int], Map[String, Int]) =
            val calls = scala.collection.mutable.Map.empty[String, Int]
            gpu.write(x, input, input.length)
            EncoderCounters.counting(calls)(gpu.expertPass(false)(mix(x.ptr, n, weights, set, used, Activation.Silu, x.ptr)))
            val found = new Array[Float](input.length)
            gpu.read(x, 0, found)
            assert(found.forall(java.lang.Float.isFinite) && found.exists(_ != 0f))
            (bits(found), calls.toMap)
          val (device, calls) = run(s.mixtures)
          assertEquals(calls.getOrElse("expert_route_exact", 0), 1, clues(limit, calls))
          assertEquals(calls.getOrElse("expert_route", 0), 0, clues(limit, calls))
          val (host, _) = run(byHost)
          assertEquals(device, host, clues(limit))
        }
      check(Some(4 * bytes))
      check(None)
    }
  }

  test("partial passes observe heat and admit a hot miss") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(Arena.ofShared()) { arena =>
      val (count, used, dim) = (8, 2, 256)
      val l = layer(arena, count, used, dim)
      Using.resource(CudaBackend(expertCacheBytes = Some(4 * l.bytes))) { gpu =>
        val s = gpu.setup
        val set = gpu.experts(l.gate, l.up, l.down, used)
        assume(s.mixtures.eligible(set) && s.blas.nonEmpty, "requires grouped integer tiles and cuBLAS")
        val weights = gpu.weight(l.router)
        val x = gpu.alloc(64 * dim)
        val choice = gpu.prefetchAtLoad(0L)
        assert(choice.exists { case ExpertLoad.Hybrid(_) => true; case _ => false }, clues(choice))
        val pool = s.expertStore.placement(set).collect { case h: s.expertStore.Hybrid => h.tier.tiers.head }.get
        val n = 16
        def pass(input: Array[Float]): Unit =
          gpu.write(x, input, input.length)
          gpu.expertPass(false)(s.mixtures(x.ptr, n, weights, set, used, Activation.Silu, x.ptr))
          val found = new Array[Float](input.length)
          gpu.read(x, 0, found)
          assert(found.forall(java.lang.Float.isFinite) && found.exists(_ != 0f))
        val hit = Fixtures.randomVector(n * dim, n, 0.1f)
        for row <- 0 until n do
          hit(row * dim) = 2f
          hit(row * dim + 1) = if row == 0 then 2f else 1f
        val beforeHit = pool.heat.counts.clone()
        pass(hit)
        val afterHit = pool.heat.counts
        for e <- 0 until count do
          assertEquals(afterHit(e) - beforeHit(e), if e <= 1 then 1.0 else 0.0, clues(e))
        val miss = Fixtures.randomVector(n * dim, n + 1, 0.1f)
        for row <- 0 until n do
          miss(row * dim) = 2f
          val other = if row % 4 == 3 then 7 else 1
          miss(row * dim + other) = if row == 0 then 2f else 1f
        pool.heat.observe(7, 100.0)
        val beforeMiss = pool.heat.counts.clone()
        val before = s.expertStore.usage.get
        pass(miss)
        val afterMiss = pool.heat.counts
        val after = s.expertStore.usage.get
        assertEquals(afterMiss(0) - beforeMiss(0), 1.0)
        assertEquals(afterMiss(1) - beforeMiss(1), 0.75)
        assertEquals(afterMiss(7) - beforeMiss(7), 0.25)
        assertEquals(afterMiss(2) - beforeMiss(2), 0.0)
        assertEquals(afterMiss(3) - beforeMiss(3), 0.0)
        assertEquals(after.admitted - before.admitted, 1L)
        assertEquals(after.loaded - before.loaded, 1L)
        assert(pool.heat.residentAt(7))
        assert(!pool.heat.residentAt(3))
        assertEquals(pool.heat.slot(7), Some(3))
      }
    }
  }

  test("a sparse partial batch selects the tile family for its distinct experts") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(Arena.ofShared()) { arena =>
      val (count, used, dim) = (8, 2, 256)
      val l = layer(arena, count, used, dim)
      Using.resource(CudaBackend(expertCacheBytes = Some(4 * l.bytes))) { gpu =>
        val s = gpu.setup
        val set = gpu.experts(l.gate, l.up, l.down, used)
        assume(s.mixtures.eligible(set) && s.blas.nonEmpty, "requires grouped integer tiles and cuBLAS")
        val weights = gpu.weight(l.router)
        val byHost = ExpertFfn(s.driver, s.arena, s.kernels, s.products, s.expertStore, Some(ExpertWay.Host))
        val x = gpu.alloc(64 * dim)
        val choice = gpu.prefetchAtLoad(0L)
        assert(choice.exists { case ExpertLoad.Hybrid(_) => true; case _ => false }, clues(choice))
        // Nine rows choose only experts 0 and 1: 18 slots over 2 distinct
        // experts, nine rows each, not over the layer's 8 experts.
        val n = 9
        val input = Fixtures.randomVector(n * dim, n, 0.1f)
        for row <- 0 until n do
          input(row * dim) = 2f
          input(row * dim + 1) = if row == 0 then 2f else 1f
        val expectedGate = s.kernels.fewGrouped(GgmlType.Q4_K).forRows(16).name
        val expectedDown = s.kernels.fewGrouped(GgmlType.Q6_K).forRows(16).name
        val calls = scala.collection.mutable.Map.empty[String, Int]
        gpu.write(x, input, input.length)
        val before = gpu.expertCache.get.chosen
        EncoderCounters.counting(calls)(gpu.expertPass(false)(s.mixtures(x.ptr, n, weights, set, used, Activation.Silu, x.ptr)))
        val device = new Array[Float](input.length)
        gpu.read(x, 0, device)
        assertEquals(gpu.expertCache.get.chosen - before, n.toLong * used)
        assert(calls.getOrElse(expectedGate, 0) > 0, clues(calls, expectedGate))
        assert(calls.getOrElse(expectedDown, 0) > 0, clues(calls, expectedDown))
        gpu.write(x, input, input.length)
        gpu.expertPass(false)(byHost(x.ptr, n, weights, set, used, Activation.Silu, x.ptr))
        val host = new Array[Float](input.length)
        gpu.read(x, 0, host)
        assertEquals(bits(device), bits(host))
      }
    }
  }

  test("a miss in a partial batch reuses the device's choices") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(Arena.ofShared()) { arena =>
      val (count, used, dim) = (8, 2, 256)
      val l = layer(arena, count, used, dim)
      val routerBias = Fixtures.f32Tensor("router bias", 1, count, Array(0f, 0f, 0f, 0f, 0f, 0f, 0f, 100f))
      Using.resource(CudaBackend(expertCacheBytes = Some(4 * l.bytes))) { gpu =>
        val s = gpu.setup
        val set = s.expertStore.register(l.gate, l.up, l.down, used, None, gpu.weight(routerBias).ptr)
        assume(s.mixtures.eligible(set) && s.blas.nonEmpty, "requires grouped integer tiles and cuBLAS")
        val weights = gpu.weight(l.router)
        val byHost = ExpertFfn(s.driver, s.arena, s.kernels, s.products, s.expertStore, Some(ExpertWay.Host))
        val x = gpu.alloc(64 * dim)
        val choice = gpu.prefetchAtLoad(0L)
        assert(choice.exists { case ExpertLoad.Hybrid(_) => true; case _ => false }, clues(choice))
        val n = 11
        val input = Fixtures.randomVector(n * dim, n, 0.1f)
        for row <- 0 until n do
          input(row * dim) = 2f
          input(row * dim + 1) = if row == 0 then 2f else 1f
        val calls = scala.collection.mutable.Map.empty[String, Int]
        gpu.write(x, input, input.length)
        val before = gpu.expertCache.get.chosen
        EncoderCounters.counting(calls)(gpu.expertPass(false)(s.mixtures(x.ptr, n, weights, set, used, Activation.Silu, x.ptr)))
        val device = new Array[Float](input.length)
        gpu.read(x, 0, device)
        assertEquals(gpu.expertCache.get.chosen - before, 0L)
        assertEquals(calls.getOrElse("expert_route_exact", 0), 1, clues(calls))
        assertEquals(calls.getOrElse("add_bias", 0), 0, clues(calls))
        gpu.write(x, input, input.length)
        gpu.expertPass(false)(byHost(x.ptr, n, weights, set, used, Activation.Silu, x.ptr))
        val host = new Array[Float](input.length)
        gpu.read(x, 0, host)
        assertEquals(bits(device), bits(host))
      }
    }
  }
