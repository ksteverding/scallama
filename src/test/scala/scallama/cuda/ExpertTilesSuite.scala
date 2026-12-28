package scallama.cuda

import java.lang.foreign.{Arena, ValueLayout}
import scala.util.Using
import scallama.{ExpertFixture, Fixtures}
import scallama.backend.Activation
import scallama.gguf.GgmlType

class ExpertTilesSuite extends munit.FunSuite:
  test("resident tiles preserve both permutations with skewed, empty and full groups") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resources(CudaBackend(), Arena.ofConfined()) { (b, host) =>
      val driver = b.setup.driver
      def check(tile: Int, count: Int, used: Int, ids: Array[Int], slice: Int = 1 << 20): Unit =
        val slots = ids.length
        val groups = slots.min(count + slots / tile + slots / slice)
        val capacity = groups + 1
        val bases = Array.tabulate(count)(e => 0x1234567800000000L + 17L * e)
        val experts = b.alloc(slots).ptr
        val where = b.alloc(count * 2).ptr
        import GroupedSlots.Group
        val descriptors = b.alloc(capacity * Group.Words * 2).ptr
        driver.upload(descriptors, Array.fill(capacity * Group.Words * 2)(-1))
        val ordered = b.alloc(slots * 2).ptr
        val rows = b.alloc(slots).ptr
        val places = b.alloc(slots).ptr
        driver.upload(experts, ids)
        driver.upload(where, bases)
        b.setup.kernels.expertTiles.launch(count, 1, 256)(experts, where, descriptors, ordered, rows, places, slots, used, tile, slice)
        val pairs = host.allocate(capacity * Group.Bytes)
        val addresses = host.allocate(slots * 8L)
        val rowOf = new Array[Int](slots)
        val slotOf = new Array[Int](slots)
        driver.download(descriptors, pairs)
        assertEquals(pairs.get(ValueLayout.JAVA_LONG, groups * Group.Bytes), -1L, clues(tile, slots, count))
        driver.download(ordered, addresses)
        driver.download(rows, rowOf)
        driver.download(places, slotOf)
        val ref = GroupedSlots(ids, ids.indices.toArray, used)
        assert(rowOf.sameElements(ref.slotRow))
        assert(slotOf.sameElements(ref.slotOf))
        assert(ids.indices.forall(i => addresses.getAtIndex(ValueLayout.JAVA_LONG, slotOf(i)) == bases(ids(i))))
        // Expand just the active tiles. They must cover each place once
        // and each tile must address exactly one expert.
        val covered = (0 until groups).flatMap { g =>
          val at = g * Group.Bytes
          val base = pairs.get(ValueLayout.JAVA_LONG, at + Group.Base)
          val first = pairs.get(ValueLayout.JAVA_INT, at + Group.First)
          val size = pairs.get(ValueLayout.JAVA_INT, at + Group.Count)
          assert(size >= 0 && size <= tile)
          assert(size == 0 || first / slice == (first + size - 1) / slice, clues(tile, slice, first, size))
          val range = first until first + size
          assert(range.forall(i => addresses.getAtIndex(ValueLayout.JAVA_LONG, i) == base))
          range
        }
        assert(covered.sameElements(ids.indices))
      for tile <- Seq(Kernels.PairInputs, 8, 16, 32, 64, 128) do
        for n <- Seq(1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257, 1025) do
          val ids = Array.tabulate(n * 3)(i => if i % 3 == 0 then 0 else 1 + (i * 5 % 7))
          check(tile, 11, 3, ids)
          for slice <- Seq(ids.length, 100, 128, 7) do check(tile, 11, 3, ids, slice)
        check(tile, 1024, 1, Array.fill(257)(1023))
        check(tile, 1, 1, Array.fill(65535)(0))
        check(tile, 1024, 2, Array.tabulate(794)(i => (103 * i) % 1024))
    }
  }

  test("a saved grouped plan has one supported choice at each measured load") {
    import ExpertBatchTrials.{Method, read}
    val line = "8 slots,16 slots,32 slots,64 slots,cuBLAS"
    assertEquals(read(line), Some(Vector(Method.Group(8), Method.Group(16), Method.Group(32), Method.Group(64), Method.Blas)))
    assertEquals(read(line, wide = true), None)
    assertEquals(read(line.replace("64 slots", "32 slots"), wide = true),
      Some(Vector(Method.Group(8), Method.Group(16), Method.Group(32), Method.Group(32), Method.Blas)))
    for broken <- Seq("", line.drop(8), line + ",", line.replace("8 slots", "cuBLAS"), line.replace("64 slots", "8 slots"),
        line.replace("32 slots", "128 slots"), line.replace("16 slots", "0 slots")) do
      assertEquals(read(broken), None, broken)
    // Formats without tiles of a few slots have the 64 alone, or the host's way, at every load.
    assertEquals(read("64 slots,cuBLAS,64 slots,64 slots,cuBLAS", few = false),
      Some(Vector(Method.Group(64), Method.Blas, Method.Group(64), Method.Group(64), Method.Blas)))
    assertEquals(read(line, few = false), None)
  }

  test("grouped measurements are reusable with no live expert pool and without cuBLAS") {
    assume(Fixtures.hasCuda, "requires CUDA")
    assume(!sys.env.contains("SCALLAMA_PRODUCTS"), "requires automatic product plans")
    import scallama.backend.Measuring
    Using.resources(CudaBackend(), Arena.ofShared()) { (gpu, host) =>
      val setup = gpu.setup
      assume(setup.kernels.groupedK.nonEmpty, "requires integer tensor cores")
      val (count, used, dim, hidden) = (8, 2, 512, 256)
      def matrix(rows: Int, cols: Int, format: GgmlType, seed: Int) =
        ExpertFixture.quantized("expert", IArray(count, rows, cols), format, seed, host)
      val set = gpu.experts(matrix(hidden, dim, GgmlType.Q4_K, 31), matrix(hidden, dim, GgmlType.Q4_K, 32),
        matrix(dim, hidden, GgmlType.Q6_K, 33), used)
      val store = Some(Remembered(Kept(None), "test"))
      val timer = Trials(setup.driver, setup.kernels, store)
      def newPlans = ExpertBatchTrials(setup.driver, setup.arena, timer, store, throttled = false)
      val loads = Seq(1.0, 8.0, 8.1, 16.0, 32.0, 64.0, 128.0, 129.0)
      val first = newPlans
      assertEquals(first.choice(set, 8), None)
      val tiles = ExpertTiles(setup.kernels, setup.products)
      assert(tiles.resident(set, count * 16L).isEmpty)
      assert(tiles.host(set, 33, None, hasBlas = true).isEmpty)
      assert(tiles.host(set, 20, None, hasBlas = false).isEmpty)
      assertEquals(tiles.host(set, 20, None, hasBlas = true).map(_.rows), Some(32))
      val tried = scala.collection.mutable.Set.empty[ExpertBatchTrials.Method]
      first.calibrate(Seq(set, set), Measuring.Anew, _ => false, setup.expertStore.deliver) { (sample, method) =>
        tried += method
        setup.mixtures.trial(sample, method)
      }
      assertEquals(tried.toSet, Set(8, 16, 32, 64).map(ExpertBatchTrials.Method.Group(_)))
      val measured = loads.map(first.choice(set, _))
      assert(measured.forall(_.isDefined))
      assertEquals(measured.head, measured(1))
      assertEquals(measured(2), measured(3))
      assertEquals(measured.last, measured(6))
      val again = newPlans
      again.calibrate(Seq(set), Measuring.AsKept, _ => false, setup.expertStore.deliver)((_, _) => fail("remeasured a saved plan"))
      assertEquals(loads.map(again.choice(set, _)), measured)
      assertEquals(again.describe, first.describe)
      // The saved cuBLAS choice cannot win a report with cuBLAS disabled.
      val key = s"expert batches 2 Q4_K/Q4_K/Q6_K $dim x $hidden $used of $count bias=false throttled=false"
      val preset = "8 slots,16 slots,32 slots,cuBLAS,cuBLAS"
      val saved = store.get
      saved(key) = preset
      val report = newPlans
      report.calibrate(Seq(set), Measuring.ForReport, _ => false, setup.expertStore.deliver)(setup.mixtures.trial)
      assertEquals(report.choice(set, 128.0), Some(ExpertBatchTrials.Method.Blas))
      assertEquals(saved(key), Some(preset))
      val timings = report.describe.tail
      assertEquals(timings.size, 5)
      assert(timings.head.contains("8 slots") && timings.head.contains("64 slots"))
      assert(timings.forall(line => line.contains("µs") && !line.contains("cuBLAS")))
    }
  }

  test("measured K tiles agree with CPU for sparse and full expert groups") {
    assume(Fixtures.hasCuda, "requires CUDA")
    import scallama.backend.{CpuBackend, Measuring}
    Using.resources(CudaBackend(), CpuBackend(), Arena.ofShared()) { (gpu, cpu, host) =>
      val s = gpu.setup
      assume(s.kernels.groupedK.nonEmpty, "requires integer tensor cores")
      val (count, used, dim, hidden) = (24, 2, 512, 256)
      def matrix(rows: Int, cols: Int, format: GgmlType, seed: Int) =
        ExpertFixture.quantized("expert", IArray(count, rows, cols), format, seed, host)
      val gate = matrix(hidden, dim, GgmlType.Q6_K, 61)
      val up   = matrix(hidden, dim, GgmlType.Q6_K, 62)
      val down = matrix(dim, hidden, GgmlType.Q4_K, 63)
      val router = Fixtures.f32Tensor("router", count, dim, Array.tabulate(count * dim)(i => if i / dim == i % dim then 1f else 0f))
      val weights = gpu.weight(router)
      val set = gpu.experts(gate, up, down, used)
      val onCpu = cpu.experts(gate, up, down, used)
      gpu.prefetch(0L)
      val saved = Remembered(Kept(None), "test")
      val products = Products(s.driver, s.arena, s.kernels, s.blas, 9, None, None, s.decodedWeights, remembered = Some(saved))
      val device = ExpertFfn(s.driver, s.arena, s.kernels, products, s.expertStore, None)
      val byHost = ExpertFfn(s.driver, s.arena, s.kernels, products, s.expertStore, Some(ExpertWay.Host))
      // 11 rows give fewer slots than experts. At 83 rows one expert has
      // several tiles, all the rest have only a tail.
      for n <- Seq(11, 83) do
        val input = Fixtures.randomVector(n * dim, n)
        for i <- 0 until n; j <- 0 until count do
          input(i * dim + j) = if j == 0 then 2f else if j == 1 + i % (count - 1) then 1f else 0f
        val expected = cpu.alloc(input.length)
        cpu.expertFfn(input, n, cpu.weight(router), onCpu, used, Activation.Silu, expected)
        val x = gpu.alloc(input.length)
        val y = gpu.alloc(input.length)
        gpu.write(x, input, input.length)
        for width <- (if n == 11 then Seq(8) else Seq(8, 16, 32, 64)) do
          val key = s"expert batches 2 Q6_K/Q6_K/Q4_K $dim x $hidden $used of $count bias=false throttled=false"
          saved(key) = s"$width slots,$width slots,$width slots,32 slots,64 slots"
          products.expertBatches.calibrate(Seq(set), Measuring.AsKept, _ => false, s.expertStore.deliver)((_, _) => fail("did not read the saved plan"))
          for (mix, chosen) <- Seq(device -> (n * used), byHost -> 0) do
            val before = gpu.expertCache.get.chosen
            mix(x.ptr, n, weights, set, used, Activation.Silu, y.ptr)
            val got = new Array[Float](input.length)
            gpu.read(y, 0, got)
            assertEquals(gpu.expertCache.get.chosen - before, chosen.toLong)
            val error = Fixtures.relativeError(got, expected)
            assert(error < 0.05, clues(width, n, chosen, error))
    }
  }

  test("Q8_0 experts by 8-bit inputs are measured as 64 slots against the host's way, and their tiles agree with CPU") {
    assume(Fixtures.hasCuda, "requires CUDA")
    assume(!sys.env.contains("SCALLAMA_PRODUCTS"), "requires automatic product plans")
    import scallama.backend.{CpuBackend, Measuring}
    import ExpertBatchTrials.Method
    Using.resources(CudaBackend(), CpuBackend(), Arena.ofShared()) { (gpu, cpu, host) =>
      val s = gpu.setup
      assume(s.kernels.groupedK.nonEmpty && !s.kernels.wideExperts, "requires integer tensor cores and 8-bit inputs")
      val (count, used, dim, hidden) = (24, 2, 512, 256)
      def matrix(rows: Int, cols: Int, seed: Int) = ExpertFixture.quantized("expert", IArray(count, rows, cols), GgmlType.Q8_0, seed, host)
      val (gate, up, down) = (matrix(hidden, dim, 71), matrix(hidden, dim, 72), matrix(dim, hidden, 73))
      val router = Fixtures.f32Tensor("router", count, dim, Array.tabulate(count * dim)(i => if i / dim == i % dim then 1f else 0f))
      val weights = gpu.weight(router)
      val set = gpu.experts(gate, up, down, used)
      val onCpu = cpu.experts(gate, up, down, used)
      gpu.prefetch(0L)
      val saved = Remembered(Kept(None), "test")
      val products = Products(s.driver, s.arena, s.kernels, s.blas, 9, None, None, s.decodedWeights, remembered = Some(saved))
      val device = ExpertFfn(s.driver, s.arena, s.kernels, products, s.expertStore, None)
      val byHost = ExpertFfn(s.driver, s.arena, s.kernels, products, s.expertStore, Some(ExpertWay.Host))
      assert(device.eligible(set), "Q8_0 experts have no grouped tiles")
      val key = s"expert batches 2 Q8_0/Q8_0/Q8_0 $dim x $hidden $used of $count bias=false throttled=false"
      // A plan of tiles that the format does not have is not read: the shape is measured.
      saved(key) = "8 slots,16 slots,32 slots,64 slots,64 slots"
      val tried = scala.collection.mutable.Set.empty[Method]
      products.expertBatches.calibrate(Seq(set), Measuring.AsKept, _ => true, s.expertStore.deliver) { (sample, method) =>
        tried += method
        device.trial(sample, method)
      }
      assertEquals(tried.toSet, Set(Method.Group(64), Method.Blas))
      for load <- Seq(8.0, 16.0, 32.0, 64.0, 128.0) do assert(products.expertBatches.choice(set, load).exists(tried), clues(load))
      // 11 rows give fewer slots than experts: no tiles, and the host chooses. At 83 rows one expert has two
      // tiles and the others a few slots each; at 700 it has eleven and the others half a tile each.
      saved(key) = "64 slots,64 slots,64 slots,64 slots,64 slots"
      products.expertBatches.calibrate(Seq(set), Measuring.AsKept, _ => true, s.expertStore.deliver)((_, _) => fail("did not read the saved plan"))
      for n <- Seq(11, 83, 700) do
        val input = Fixtures.randomVector(n * dim, n)
        for i <- 0 until n; j <- 0 until count do
          input(i * dim + j) = if j == 0 then 2f else if j == 1 + i % (count - 1) then 1f else 0f
        val expected = cpu.alloc(input.length)
        cpu.expertFfn(input, n, cpu.weight(router), onCpu, used, Activation.Silu, expected)
        val x = gpu.alloc(input.length)
        val y = gpu.alloc(input.length)
        gpu.write(x, input, input.length)
        for (mix, chosen) <- Seq(device -> (if n == 11 then 0 else n * used), byHost -> 0) do
          val before = gpu.expertCache.get.chosen
          mix(x.ptr, n, weights, set, used, Activation.Silu, y.ptr)
          val got = new Array[Float](input.length)
          gpu.read(y, 0, got)
          assertEquals(gpu.expertCache.get.chosen - before, chosen.toLong)
          val error = Fixtures.relativeError(got, expected)
          assert(error < 0.05, clues(n, chosen, error))
    }
  }

  test("a large forced tile does not replace the short groups of a sparse batch") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resources(CudaBackend(productsBy = Some("larger-tiles")), Arena.ofShared()) { (b, host) =>
      val setup = b.setup
      assume(setup.kernels.groupedK.nonEmpty, "requires integer tensor cores")
      val tiles = ExpertTiles(setup.kernels, setup.products)
      def matrix(seed: Int) = ExpertFixture.quantized("expert", IArray(8, 256, 256), GgmlType.Q4_K, seed, host)
      val set = b.experts(matrix(91), matrix(92), matrix(93), used = 2)
      assertEquals(tiles.host(set, 3.5, None, hasBlas = true).map(_.rows), Some(8))
      assertEquals(tiles.host(set, 4.0, None, hasBlas = true).map(_.rows), Some(64))
      assert(tiles.resident(set, 31).isEmpty)
      assertEquals(tiles.resident(set, 32).map(_.rows), Some(64))
    }
  }

  test("unmeasured expert shapes keep the host fallback") {
    assume(Fixtures.hasCuda, "requires CUDA")
    assume(!sys.env.contains("SCALLAMA_PRODUCTS"), "requires automatic product plans")
    Using.resource(CudaBackend()) { b =>
      assert(!b.setup.products.allowsGroupedTiles(96, 160))
    }
  }

  test("the MXFP4 tile path agrees with individual expert products at the route boundary") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(Arena.ofShared()) { host =>
      val (count, used, dim, hidden) = (5, 2, 96, 160)
      def matrix(rows: Int, cols: Int, seed: Int) =
        ExpertFixture.quantized("expert", IArray(count, rows, cols), GgmlType.MXFP4, seed, host)
      val gate = matrix(hidden, dim, 42)
      val up = matrix(hidden, dim, 52)
      val down = matrix(dim, hidden, 62)
      val router = Fixtures.f32Tensor("router", count, dim, Array.tabulate(count * dim)(i => if i % dim == i / dim then 1f else 0f))
      val batches = Seq(59, 60, 257)
      def run(mode: Option[String], products: String) =
        Using.resource(CudaBackend(expertsBy = mode, productsBy = Some(products))) { b =>
          assume(b.setup.kernels.groupedMx.isDefined, "requires asynchronous tensor tiles")
          val set = b.experts(gate, up, down, used = used)
          val weights = b.weight(router)
          b.prefetchAtLoad(0L)
          for n <- batches yield
            val input = Fixtures.randomVector(n * dim, n)
            // Force one expert into every row. The down product then
            // has at least three tiles and ends with a single slot.
            for r <- 0 until n do
              input(r * dim) = 2f
              // Give the final expert only one slot, below the host
              // crossover for an individual product.
              val other = if r == n - 1 then count - 1 else 1 + r % (count - 2)
              for j <- 1 until count do input(r * dim + j) = if j == other then 1f else 0f
            val x = b.alloc(n * dim)
            b.write(x, input, input.length)
            val before = b.expertCache.get.chosen
            b.expertFfn(x, n, weights, set, used, Activation.Silu, x)
            val result = new Array[Float](input.length)
            b.read(x, 0, result)
            val resident = mode.isEmpty && products == "larger-tiles" && n >= 60
            assertEquals(b.expertCache.get.chosen - before, if resident then n.toLong * used else 0L, clues(mode, products, n))
            result
        }
      for products <- Seq("larger-tiles", "rows") do
        val hostChoice = run(Some("host"), products)
        for ((got, ref), n) <- run(None, products).zip(hostChoice).zip(batches) do
          val error = Fixtures.relativeError(got, ref)
          assert(error < 1e-5, clues(n, products, error))
    }
  }
