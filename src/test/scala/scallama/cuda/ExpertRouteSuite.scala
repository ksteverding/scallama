package scallama.cuda

import java.lang.foreign.{Arena, ValueLayout}
import scallama.ExpertFixture.quantized
import scallama.{CardSuite, Fixtures}
import scallama.backend.{Activation, Backend, CpuBackend, ExpertBias, EarlyLaunches, StablePass}
import scallama.gguf.{GgmlType, TensorInfo}
import scallama.model.Architecture
import scala.collection.mutable
import scala.util.{Try, Using}

/** A few rows through a layer of experts, slot by slot (`ExpertFfn`): where the experts are
  * all on the device, the device chooses among them (`expert_route`), the same experts and
  * the same result as where the host chooses and as by groups, the reference's within what
  * 8-bit rows allow, in steps that are given to the device ahead. And where the experts come
  * from the start, and where they do not.
  */
class ExpertRouteSuite extends CardSuite:
  // A test may be the first to compile the kernels of its backend, which takes half a minute.
  override val cardLimit = scala.concurrent.duration.Duration(3, "min")
  private val (count, used, hidden, dim) = (24, 4, 256, 512)

  /** A layer: its router, and gate, up and down of the given formats. */
  private final case class Layer(router: TensorInfo, gate: TensorInfo, up: TensorInfo, down: TensorInfo, gain: TensorInfo)

  private def layer(seed: Int, gate: GgmlType = GgmlType.Q4_K, up: GgmlType = GgmlType.Q4_K, down: GgmlType = GgmlType.Q6_K, experts: Int = count,
                    router: Option[Array[Float]] = None): Layer =
    Layer(
      Fixtures.f32Tensor("router", experts, dim, router.getOrElse(Fixtures.randomVector(experts * dim, seed + 3))),
      quantized("gate", IArray(experts, hidden, dim), gate, seed), quantized("up", IArray(experts, hidden, dim), up, seed + 1),
      quantized("down", IArray(experts, dim, hidden), down, seed + 2), Fixtures.f32Tensor("gain", 1, dim, Fixtures.randomVector(dim, seed + 4).map(_ * 0.1f + 1f)),
    )

  /** What `expertFfn` makes of `n` rows on `b`, the experts brought ahead where `b` does that. */
  private def mixed(b: Backend, of: Layer, n: Int, seed: Int, uses: Int = used, rows: Option[Array[Float]] = None,
                    bias: Option[ExpertBias[TensorInfo]] = None): Array[Float] =
    val set = bias.fold(b.experts(of.gate, of.up, of.down))(b.mappedExperts(of.gate, of.up, of.down, uses, _))
    b.prefetch(0L)
    val (x, out) = (b.alloc(n * dim), b.alloc(n * dim))
    b.write(x, rows.getOrElse(Fixtures.randomVector(n * dim, seed)), n * dim)
    b.expertFfn(x, n, b.weight(of.router), set, uses, Activation.Silu, out)
    val result = new Array[Float](n * dim)
    b.read(out, 0, result)
    result

  /** The same for the whole sub-block: normalized, through the experts, added to the rows. */
  private def block(b: Backend, of: Layer, n: Int, seed: Int): Array[Float] =
    val set = b.experts(of.gate, of.up, of.down)
    b.prefetch(0L)
    val (x, via) = (b.alloc(n * dim), b.alloc(n * dim))
    b.write(x, Fixtures.randomVector(n * dim, seed), n * dim)
    b.expertBlock(x, b.weight(of.gain), n, dim, 1e-6f, via)(b.weight(of.router), set, used, Activation.Silu)
    val result = new Array[Float](n * dim)
    b.read(x, 0, result)
    result

  private def withDevices(check: (CudaBackend, CudaBackend) => Unit): Unit =
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(CudaBackend())(device => Using.resource(CudaBackend(expertsBy = Some("host")))(host => check(device, host)))

  private def chosen(b: CudaBackend): Long = b.expertCache.fold(0L)(_.chosen)

  for n <- Seq(1, 3, 8) do
    test(s"the device chooses among a layer's experts as the host does: $n rows") {
      withDevices { (device, host) =>
        val of       = layer(10 * n)
        val expected = Using.resource(CpuBackend())(mixed(_, of, n, 7 + n))
        val byDevice = mixed(device, of, n, 7 + n)
        val byHost   = mixed(host, of, n, 7 + n)
        val byGroups = Using.resource(CudaBackend(expertsBy = Some("by-use")))(mixed(_, of, n, 7 + n))
        assertEquals(chosen(device), n.toLong * used)
        assertEquals(chosen(host), 0L)
        // The same experts, the same 8-bit rows and the same products: the shares apart, which
        // the device computes with its own exponential.
        assert(Fixtures.relativeError(byDevice, byHost) < 1e-6, clues(Fixtures.relativeError(byDevice, byHost)))
        // By groups that the host makes, as before 27 November 2026.
        assert(Fixtures.relativeError(byHost, byGroups) < 1e-6, clues(Fixtures.relativeError(byHost, byGroups)))
        // And every slot for itself, where several rows go by the groups the device makes.
        val bySlots = Using.resource(CudaBackend(expertsBy = Some("slots")))(mixed(_, of, n, 7 + n))
        assertEquals(bySlots.toSeq, byDevice.toSeq)
        assert(Fixtures.relativeError(byDevice, expected) < 0.05, clues(Fixtures.relativeError(byDevice, expected)))
      }
    }

  test("the whole sub-block where the device chooses: normalized, mixed and added to the rows") {
    withDevices { (device, host) =>
      for n <- Seq(1, 5) do
        val of       = layer(50 + n)
        val expected = Using.resource(CpuBackend())(block(_, of, n, 60 + n))
        val before   = chosen(device)
        val byDevice = block(device, of, n, 60 + n)
        assertEquals(chosen(device) - before, n.toLong * used)
        assert(Fixtures.relativeError(byDevice, block(host, of, n, 60 + n)) < 1e-5)
        assert(Fixtures.relativeError(byDevice, expected) < 0.02, clues(Fixtures.relativeError(byDevice, expected)))
    }
  }

  test("gate and up of different formats are two launches, with the same result") {
    withDevices { (device, host) =>
      val of       = layer(80, gate = GgmlType.Q4_K, up = GgmlType.Q8_0, down = GgmlType.Q8_0)
      val byDevice = mixed(device, of, 3, 81)
      assertEquals(chosen(device), 3L * used)
      assert(Fixtures.relativeError(byDevice, mixed(host, of, 3, 81)) < 1e-6)
    }
  }

  test("rows that choose the same experts are multiplied together, with the result of each for itself") {
    withDevices { (device, host) =>
      val of = layer(85)
      // Eight rows: three the same, two the same, and three of their own; and eight the same.
      val distinct = Seq.tabulate(5)(i => Fixtures.randomVector(dim, 86 + i))
      for pattern <- Seq(Seq(0, 1, 0, 2, 3, 0, 1, 4), Seq.fill(8)(0), Seq(0, 0)) do
        val rows     = pattern.flatMap(distinct(_)).toArray
        val n        = pattern.length
        val byDevice = mixed(device, of, n, 0, rows = Some(rows))
        // The same rows have the same result, whatever shares their experts with them.
        for (which, t) <- pattern.zipWithIndex do
          assertEquals(byDevice.slice(t * dim, (t + 1) * dim).toSeq, byDevice.slice(pattern.indexOf(which) * dim, (pattern.indexOf(which) + 1) * dim).toSeq, clues(pattern, t))
        val bySlots = Using.resource(CudaBackend(expertsBy = Some("slots")))(mixed(_, of, n, 0, rows = Some(rows)))
        assertEquals(byDevice.toSeq, bySlots.toSeq, clues(pattern))
        assert(Fixtures.relativeError(byDevice, mixed(host, of, n, 0, rows = Some(rows))) < 1e-6)
        assert(Fixtures.relativeError(byDevice, Using.resource(CpuBackend())(mixed(_, of, n, 0, rows = Some(rows)))) < 0.05)
    }
  }

  test("a float router preserves an expert lead smaller than half precision") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val router = new Array[Float](count * dim)
    router(0) = 1f
    router(dim) = 1f + 1f / 8192f
    val of = layer(987, router = Some(router))
    val row = Fixtures.randomVector(dim, 231)
    row(0) = 1f
    val expected = Using.resource(CpuBackend())(mixed(_, of, 1, 0, uses = 1, rows = Some(row)))
    val blas = Using.resource(Driver())(driver => Try(Using.resource(Cublas(driver))(_ => ())).isSuccess)
    for (way, route) <- Seq(None -> None, Some("host") -> None, None -> Some("float16"), None -> Some("rows")) do
      Using.resource(CudaBackend(expertsBy = way, productsBy = route)) { gpu =>
        for n <- Seq(1, 8, 9, 23, 131) do
          val inputs = Array.tabulate(n * dim)(i => row(i % dim))
          val calls = mutable.Map.empty[String, Int]
          val results = EncoderCounters.counting(calls)(mixed(gpu, of, n, 0, uses = 1, rows = Some(inputs)))
          val batched = blas && n >= 9 && !route.contains("rows")
          assertEquals(calls.getOrElse("cublas_gemm_f32", 0), if batched then 1 else 0, clues(way, route, n, calls))
          for i <- 0 until n do
            val gap = Fixtures.relativeError(results.slice(i * dim, (i + 1) * dim), expected)
            assert(gap < 0.05, clues(way, n, i, gap))
      }
  }

  test("among equal scores the device takes the expert the host takes, the lower index first") {
    withDevices { (device, host) =>
      // Every expert has one of three router rows: eight experts score the same in each row.
      val rows   = Seq.tabulate(3)(i => Fixtures.randomVector(dim, 90 + i))
      val router = Array.tabulate(count * dim)(i => rows(i / dim % 3)(i % dim))
      val of     = layer(100, router = Some(router))
      val byDevice = mixed(device, of, 4, 101)
      assert(Fixtures.relativeError(byDevice, mixed(host, of, 4, 101)) < 1e-6)
      assert(Fixtures.relativeError(byDevice, Using.resource(CpuBackend())(mixed(_, of, 4, 101))) < 0.05)
    }
  }

  test("a NaN router score does not displace a finite winner in a partial pool") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val scores = Array(Float.NaN, 2f, 1f)
    val router = Array.tabulate(scores.length * dim)(i => if i % dim == 0 then scores(i / dim) else 0f)
    val of = layer(102, experts = scores.length, router = Some(router))
    val rows = Array.tabulate(dim)(i => if i == 0 then 1f else 0f)
    val payload = of.gate.data.byteSize() + of.up.data.byteSize() + of.down.data.byteSize()
    // The best finite expert is in the partial pool's seed, so both arms use the card products.
    def run(cap: Option[Long], devicePicks: Long): Array[Float] =
      Using.resource(CudaBackend(expertCacheBytes = cap)) { b =>
        val set = b.experts(of.gate, of.up, of.down, used = 1)
        b.prefetch(0L)
        assertEquals(b.expertCache.map(_.cachedBytes), Some(cap.getOrElse(payload)))
        val (x, out) = (b.alloc(dim), b.alloc(dim))
        b.write(x, rows, dim)
        b.expertFfn(x, 1, b.weight(of.router), set, 1, Activation.Silu, out)
        val result = new Array[Float](dim)
        b.read(out, 0, result)
        assertEquals(chosen(b), devicePicks)
        result
      }
    val full = run(None, 1L)
    val partial = run(Some(payload / scores.length * 2), 0L)
    assert(full.forall(java.lang.Float.isFinite))
    assert(partial.forall(java.lang.Float.isFinite))
    assert(Fixtures.relativeError(partial, full) < 1e-6)
  }

  test("a row may use every expert of a layer, and a layer may have more experts than a warp has threads") {
    withDevices { (device, host) =>
      // An odd number of slots (three rows of three): the host's one table has shares and
      // experts two to a word, and the experts then begin in the upper half of one.
      val odd = layer(105)
      assert(Fixtures.relativeError(mixed(device, odd, 3, 106, uses = 3), mixed(host, odd, 3, 106, uses = 3)) < 1e-6)
      assert(Fixtures.relativeError(mixed(host, odd, 3, 106, uses = 3), Using.resource(CpuBackend())(mixed(_, odd, 3, 106, uses = 3))) < 0.05)
      assert(Fixtures.relativeError(mixed(host, odd, 1, 107, uses = 3), mixed(device, odd, 1, 107, uses = 3)) < 1e-6)
      val few = layer(110, experts = 4)
      assert(Fixtures.relativeError(mixed(device, few, 2, 111, uses = 4), mixed(host, few, 2, 111, uses = 4)) < 1e-6)
      val many = layer(120, experts = 70)
      assert(Fixtures.relativeError(mixed(device, many, 2, 121), mixed(host, many, 2, 121)) < 1e-6)
      assertEquals(chosen(device), 3L * 3 + 3 + 2L * 4 + 2L * used)
    }
  }

  test("an unmeasured integer batch keeps host routing") {
    withDevices { (device, _) =>
      val of       = layer(130)
      val expected = Using.resource(CpuBackend())(mixed(_, of, 16, 131))
      assert(Fixtures.relativeError(mixed(device, of, 16, 131), expected) < 1e-2)
      assertEquals(chosen(device), 0L)
    }
  }

  test("exact resident pairs route on the device unless host grouping is requested") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val of = layer(140)
    val expected = Using.resource(CpuBackend())(mixed(_, of, 2, 141))
    for way <- Seq(None, Some("host")) do
      Using.resource(CudaBackend(exact = true, expertsBy = way)) { exact =>
        assert(Fixtures.relativeError(mixed(exact, of, 2, 141), expected) < 1e-4)
        assertEquals(chosen(exact), if way.isDefined then 0L else 2L * used)
      }
  }

  test("resident Q4_K, Q6_K, IQ4_NL, IQ4_XS and NVFP4 tiles agree with host groups and CPU across the routing boundary") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resources(CudaBackend(productsBy = Some("tiles")), CudaBackend(expertsBy = Some("host"))) { (device, host) =>
      assume(device.setup.kernels.groupedK.nonEmpty, "requires integer tensor cores")
      val usual = layer(501)
      // All rows tie on the same four experts. Several full tiles and
      // one tail per expert, the rest of the group descriptors empty.
      val tied = layer(511, up = GgmlType.Q6_K, down = GgmlType.Q4_K, router = Some(new Array[Float](count * dim)))
      // And the four-bit formats beside them, which have the same tile of 64 slots.
      val mixes = layer(521, GgmlType.IQ4_XS, GgmlType.IQ4_XS, GgmlType.IQ4_NL)
      val nv = layer(531, GgmlType.NVFP4, GgmlType.NVFP4, GgmlType.NVFP4)
      val iq = layer(541, GgmlType.IQ3_S, GgmlType.IQ3_XXS, GgmlType.IQ2_S)
      for (of, n) <- Seq((usual, 23), (usual, 24), (usual, 65), (tied, 129), (usual, 193), (mixes, 65), (mixes, 193), (nv, 65), (nv, 193), (iq, 65), (iq, 193)) do
        val before = chosen(device)
        val byDevice = mixed(device, of, n, 503 + n)
        assertEquals(chosen(device) - before, if n >= 24 then n.toLong * used else 0L)
        val byHost = mixed(host, of, n, 503 + n)
        assertEquals(chosen(host), 0L)
        val expected = Using.resource(CpuBackend())(mixed(_, of, n, 503 + n))
        val error = Fixtures.relativeError(byDevice, expected)
        val hostError = Fixtures.relativeError(byHost, expected)
        assert(error < 0.05 && hostError < 0.05, clues(n, error, hostError))
    }
  }

  test("wide experts keep Q4 and Q6 inputs across routed, grouped and host products") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val ordinary = layer(889)
    val tied = layer(896, up = GgmlType.Q6_K, down = GgmlType.Q4_K, router = Some(new Array[Float](count * dim)))
    val cases = Seq(ordinary -> 1, ordinary -> 2, ordinary -> 4, ordinary -> 8, ordinary -> 9,
      tied -> 17, ordinary -> 23, tied -> 65, ordinary -> 131, tied -> 193)
    val targets = Using.resource(CpuBackend())(cpu => cases.map((of, n) => mixed(cpu, of, n, 1110 + n)))
    for way <- Seq(None, Some("host")) do
      WideRows.withDevice(Architecture.Qwen4, experts = way) { gpu =>
        assume(gpu.setup.driver.hasIntegerTensorCores, "requires integer tensor cores")
        assert(gpu.setup.kernels.wideInputs)
        for ((of, n), expected) <- cases.zip(targets) do
          val before = chosen(gpu)
          val result = mixed(gpu, of, n, 1110 + n)
          val gap = Fixtures.relativeError(result, expected)
          assert(gap < 0.001, clues(way, n, gap))
          if way.isEmpty then assertEquals(chosen(gpu) - before, n.toLong * used, clues(n))
          else assertEquals(chosen(gpu), 0L)
      }
  }

  test("wide experts in Q5_K, Q8_0, IQ4_NL, IQ4_XS, NVFP4 and the IQ1, IQ2 and IQ3 formats agree with the processor across routed, grouped and host products") {
    assume(Fixtures.hasCuda, "requires CUDA")
    import GgmlType.{IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, NVFP4, Q4_K, Q5_K, Q8_0}
    val layers = Seq((IQ4_XS, IQ4_XS, Q5_K), (Q5_K, Q5_K, IQ4_XS), (IQ4_NL, IQ4_NL, IQ4_NL), (NVFP4, NVFP4, NVFP4), (Q4_K, IQ4_XS, Q8_0),
      (IQ3_S, IQ3_S, IQ3_S), (IQ3_XXS, IQ3_XXS, IQ3_XXS), (IQ2_S, IQ2_S, IQ2_S), (IQ2_XS, IQ2_XS, IQ2_XS), (IQ2_XXS, IQ2_XXS, IQ2_XXS), (IQ1_M, IQ1_M, IQ2_XXS))
      .zipWithIndex.map { case ((gate, up, down), i) => layer(930 + 10 * i, gate, up, down) }
    val cases = for of <- layers; n <- Seq(1, 4, 9, 23, 65) yield of -> n
    val targets = Using.resource(CpuBackend())(cpu => cases.map((of, n) => mixed(cpu, of, n, 1110 + n)))
    for way <- Seq(None, Some("host")) do
      WideRows.withDevice(Architecture.Gemma4, experts = way, stores = Seq(IQ4_XS, IQ3_S)) { gpu =>
        assert(gpu.setup.kernels.wideInputs)
        for ((of, n), expected) <- cases.zip(targets) do
          val before = chosen(gpu)
          val gap = Fixtures.relativeError(mixed(gpu, of, n, 1110 + n), expected)
          assert(gap < 0.001, clues(way, of.gate.tpe, of.up.tpe, of.down.tpe, n, gap))
          if way.isEmpty then assertEquals(chosen(gpu) - before, n.toLong * used, clues(n))
          else assertEquals(chosen(gpu), 0L)
      }
  }

  test("expert offsets use the same input width as the grouped down product") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val of = layer(899)
    def bias(rows: Int, cols: Int, seed: Int) = Fixtures.f32Tensor("bias", rows, cols, Fixtures.randomVector(rows * cols, seed))
    val offsets = ExpertBias(bias(1, count, 901), bias(count, hidden, 902), bias(count, hidden, 903), bias(count, dim, 904))
    WideRows.withDevice(Architecture.Qwen4) { gpu =>
      assert(gpu.setup.kernels.wideExperts)
      Using.resource(CpuBackend()) { cpu =>
        for n <- Seq(1, 4, 23) do
          def run(b: Backend) = mixed(b, of, n, 923, bias = Some(offsets))
          val gap = Fixtures.relativeError(run(gpu), run(cpu))
          assert(gap < 0.001, clues(n, gap))
      }
    }
  }

  test("a second row in Qwen4 prediction leaves each expert sum unchanged") {
    assume(Fixtures.hasCuda, "requires CUDA")
    // Equal scores send both inputs through the same experts.
    val of = layer(897, router = Some(new Array[Float](count * dim)))
    val inputs = Fixtures.randomVector(2 * dim, 113)
    for stable <- Seq(false, true) do
      WideRows.withDevice(Architecture.Qwen4, stable) { gpu =>
        assert(gpu.setup.kernels.wideExperts)
        def result(data: Array[Float]) =
          gpu.stablePass(StablePass.Prediction)(mixed(gpu, of, data.length / dim, 0, rows = Some(data)))
        val single = inputs.grouped(dim).flatMap(result).toArray
        assertEquals(result(inputs).toSeq, single.toSeq, clues(stable))
      }
  }

  test("whole pools fill at startup, partial pools seed resident slots, and forced uploads stay lazy") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val of    = layer(150, experts = 96)
    val bytes = of.gate.data.byteSize() + of.up.data.byteSize() + of.down.data.byteSize()
    /** The bytes that came ahead, and what a pass of two rows makes after that. */
    def ahead(b: CudaBackend): (Long, Array[Float]) =
      val set = b.experts(of.gate, of.up, of.down)
      b.prefetch(0L)
      val came     = b.expertCache.fold(0L)(_.uploadedBytes)
      val (x, out) = (b.alloc(2 * dim), b.alloc(2 * dim))
      b.write(x, Fixtures.randomVector(2 * dim, 151), 2 * dim)
      b.expertFfn(x, 2, b.weight(of.router), set, used, Activation.Silu, out)
      val result = new Array[Float](2 * dim)
      b.read(out, 0, result)
      (came, result)
    val expected = Using.resource(CpuBackend())(mixed(_, of, 2, 151))
    def right(result: Array[Float]): Unit = assert(Fixtures.relativeError(result, expected) < 0.05, clues(Fixtures.relativeError(result, expected)))
    Using.resource(CudaBackend()) { b =>
      val (came, result) = ahead(b)
      assertEquals(came, bytes)
      assertEquals(chosen(b), 2L * used)
      assertEquals(b.expertCache.map(_.loaded), Some(96L))
      right(result)
    }
    Using.resource(CudaBackend(expertsBy = Some("host"))) { b =>
      val (came, result) = ahead(b)
      assertEquals((came, chosen(b)), (bytes, 0L))
      right(result)
    }
    Using.resource(CudaBackend(expertsBy = Some("by-use"))) { b =>
      val (came, result) = ahead(b)
      assertEquals((came, chosen(b)), (0L, 0L))
      assertEquals(b.expertCache.map(_.loaded), Some(2L * used))
      right(result)
    }
    // A partial pool seeds 70 slots at load. The router supplies IDs for the split.
    Using.resource(CudaBackend(expertCacheBytes = Some(bytes / 96 * 70))) { b =>
      val (came, result) = ahead(b)
      assertEquals(b.expertCache.get.cachedBytes, bytes / 96 * 70)
      assert(came >= bytes / 96 * 70) // also transfers distinct experts in the link trial
      assertEquals(chosen(b), 0L)
      right(result)
    }
    intercept[IllegalArgumentException](CudaBackend(expertsBy = Some("device")))
  }

  test("a layer whose experts have all come by use is the device's from then on") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(CudaBackend()) { b =>
      val of  = layer(160, experts = 4)
      val set = b.experts(of.gate, of.up, of.down)
      val (x, out) = (b.alloc(dim), b.alloc(dim))
      def pass(): Seq[Float] =
        b.write(x, Fixtures.randomVector(dim, 161), dim)
        b.expertFfn(x, 1, b.weight(of.router), set, 4, Activation.Silu, out)
        val result = new Array[Float](dim)
        b.read(out, 0, result)
        result.toSeq
      val first = pass() // the host chooses, and all four experts come
      assertEquals(chosen(b), 0L)
      val second = pass()
      assertEquals(chosen(b), 4L)
      assert(Fixtures.relativeError(second.toArray, first.toArray) < 1e-6)
    }
  }

  test("steps through layers of experts the device chooses among are given ahead, with the walked result bit for bit") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val layers = Seq(layer(170), layer(180), layer(190))
    def stepped(b: CudaBackend, n: Int, steps: Int): (Seq[Seq[Float]], (Long, Long)) =
      val sets  = layers.map(of => (b.weight(of.gain), b.weight(of.router), b.experts(of.gate, of.up, of.down)))
      b.prefetch(0L)
      val cache    = b.kvCache(64, Seq(32))
      val (x, via) = (b.alloc(n * dim), b.alloc(n * dim))
      val results = (0 until steps).map { step =>
        b.launchEarly("steps through experts", Seq((cache, step)), () => ()) {
          b.write(x, Fixtures.randomVector(n * dim, 200 + step), n * dim)
          for (gain, router, set) <- sets do b.expertBlock(x, gain, n, dim, 1e-6f, via)(router, set, used, Activation.Silu)
          val result = new Array[Float](n * dim)
          b.read(x, 0, result)
          result.toSeq
        }
      }
      val seen = b.foreseenPasses.getOrElse(EarlyLaunches(0L, 0L))
      (results, (seen.launched, seen.repeated))
    for n <- Seq(1, 4) do
      val (ahead, (early, missed)) = Using.resource(CudaBackend())(stepped(_, n, 40))
      val (walked, none)           = Using.resource(CudaBackend(foresight = false))(stepped(_, n, 40))
      val (hosted, never)          = Using.resource(CudaBackend(expertsBy = Some("host")))(stepped(_, n, 40))
      assertEquals(none, (0L, 0L))
      assertEquals(never, (0L, 0L)) // the host reads the scores back in every layer
      assert(early >= 30 && missed <= 2, clues(n, early, missed))
      assertEquals(ahead, walked)
      for (a, h) <- ahead.zip(hosted) do assert(Fixtures.relativeError(a.toArray, h.toArray) < 1e-5)
  }

  test("expert slots align every matrix to its format's load boundary even when an earlier matrix has odd or non-16-byte size") {
    assume(Fixtures.hasCuda, "no CUDA device")
    for (hidden, dim, gateTpe, upTpe, downTpe) <- Seq(
      (4, 256, GgmlType.Q6_K, GgmlType.Q4_K, GgmlType.F16),
      (3, 32, GgmlType.MXFP4, GgmlType.Q8_0, GgmlType.F16),
      (3, 256, GgmlType.IQ4_NL, GgmlType.IQ4_XS, GgmlType.F16),
      (3, 256, GgmlType.IQ4_NL, GgmlType.NVFP4, GgmlType.F16),
    ) do
      val experts = 2
      val router = Fixtures.f32Tensor("router", experts, dim, Fixtures.randomVector(experts * dim, hidden + dim))
      val gate = quantized("gate", IArray(experts, hidden, dim), gateTpe, hidden + 1)
      val up = quantized("up", IArray(experts, hidden, dim), upTpe, hidden + 2)
      val down = quantized("down", IArray(experts, dim, hidden), downTpe, hidden + 3)
      val input = Fixtures.randomVector(dim, hidden + 4)
      def run(b: Backend): Array[Float] =
        val set = b.experts(gate, up, down)
        b.prefetch(0L)
        val (x, out) = (b.alloc(dim), b.alloc(dim))
        b.write(x, input, dim)
        b.expertFfn(x, 1, b.weight(router), set, 2, Activation.Silu, out)
        val result = new Array[Float](dim)
        b.read(out, 0, result)
        result
      val expected = Using.resource(CpuBackend())(run)
      val got = Using.resource(CudaBackend())(run)
      assert(Fixtures.relativeError(got, expected) < 1e-3, clues(gateTpe, upTpe, Fixtures.relativeError(got, expected)))
  }

  test("grouped expert launches chunk slots beyond CUDA's 65,535 gridDim.y limit") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val (experts, u, h, d, n) = (8, 8, 32, 32, 8193) // 8193 * 8 = 65,544 > 65,535
    val router = Fixtures.f32Tensor("router", experts, d, Fixtures.randomVector(experts * d, 301))
    val gate = quantized("gate", IArray(experts, h, d), GgmlType.Q8_0, 302)
    val up = quantized("up", IArray(experts, h, d), GgmlType.Q8_0, 303)
    val down = quantized("down", IArray(experts, d, h), GgmlType.Q8_0, 304)
    val allInput = Fixtures.randomVector(n * d, 305)
    // Force the integer gather as well as the usual large-batch path. The final
    // chunk holds the last nine inputs of the last expert in the permutation.
    def bias(rows: Int, cols: Int, seed: Int) = Fixtures.f32Tensor("bias", rows, cols, Fixtures.randomVector(rows * cols, seed))
    val biases = ExpertBias(bias(1, experts, 306), bias(experts, h, 307), bias(experts, h, 308), bias(experts, d, 309))
    for threshold <- Seq(9, Int.MaxValue); biased <- Seq(false, true) do
      Using.resource(CudaBackend(gemmMinBatch = threshold, expertsBy = Some("by-use"))) { gpu =>
        val set = if biased then gpu.mappedExperts(gate, up, down, u, biases) else gpu.experts(gate, up, down)
        gpu.prefetch(0L)
        val w = gpu.weight(router)
        def run(input: Array[Float], rows: Int): Array[Float] =
          val (x, out) = (gpu.alloc(rows * d), gpu.alloc(rows * d))
          gpu.write(x, input, rows * d)
          gpu.expertFfn(x, rows, w, set, u, Activation.Silu, out)
          val result = new Array[Float](rows * d)
          gpu.read(out, 0, result)
          result
        val batch = run(allInput, n)
        for i <- Seq(0, n - 10, n - 9, n - 1) do
          val ref = run(allInput.slice(i * d, (i + 1) * d), 1)
          val err = Fixtures.relativeError(batch.slice(i * d, (i + 1) * d), ref)
          assert(err < 0.05, clues(threshold, biased, i, err))
      }
  }

  test("Q2_K and Q3_K expert rows work together in routed and grouped products") {
    withDevices { (device, host) =>
      for (gate, up) <- Seq(GgmlType.Q2_K -> GgmlType.Q3_K, GgmlType.Q3_K -> GgmlType.Q2_K) do
        val experts = layer(407, gate, up, down = gate, experts = 12)
        for n <- Seq(1, 3, 8, 16, 48) do
          val expected = Using.resource(CpuBackend())(mixed(_, experts, n, 407 + n))
          for gpu <- Seq(device, host) do
            val got = mixed(gpu, experts, n, 407 + n)
            val error = Fixtures.relativeError(got, expected)
            assert(error < 0.05, clues(gate, up, n, error))
    }
  }

  test("prompt-time quantized experts agree with CPU across few-tile sizes (t1, t2, t4), small-int formats, and cuBLAS fallback") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(CudaBackend(expertsBy = Some("host"))) { gpu =>
      // The unmeasured host keeps its 8, 16 and 32 slot groups, then cuBLAS.
      val qk = layer(401, gate = GgmlType.Q4_K, up = GgmlType.Q4_K, down = GgmlType.Q6_K, experts = 12)
      for n <- Seq(16, 40, 80, 128) do
        val expected = Using.resource(CpuBackend())(mixed(_, qk, n, 410 + n))
        val got = mixed(gpu, qk, n, 410 + n)
        assert(Fixtures.relativeError(got, expected) < 0.05, clues("Q4_K/Q6_K", n, Fixtures.relativeError(got, expected)))
      // Q4_0 through few_q4_0_i8_grouped (t1 and t2)
      val q40 = layer(420, gate = GgmlType.Q4_0, up = GgmlType.Q4_0, down = GgmlType.Q4_0, experts = 12)
      for n <- Seq(16, 40) do
        val expected = Using.resource(CpuBackend())(mixed(_, q40, n, 430 + n))
        val got = mixed(gpu, q40, n, 430 + n)
        assert(Fixtures.relativeError(got, expected) < 0.05, clues("Q4_0", n, Fixtures.relativeError(got, expected)))
      // Q5_K through few_q5_k_i8_grouped (t1, t2, t4) and cuBLAS fallback
      val q5k = layer(440, gate = GgmlType.Q5_K, up = GgmlType.Q5_K, down = GgmlType.Q5_K, experts = 12)
      for n <- Seq(16, 40, 80, 128) do
        val expected = Using.resource(CpuBackend())(mixed(_, q5k, n, 450 + n))
        val got = mixed(gpu, q5k, n, 450 + n)
        assert(Fixtures.relativeError(got, expected) < 0.05, clues("Q5_K", n, Fixtures.relativeError(got, expected)))
      // The formats of files named Q4_K_M and the IQ2 and IQ3 codebook formats, through their own tiles and cuBLAS.
      for (tpe, i) <- Seq(GgmlType.IQ4_NL, GgmlType.IQ4_XS, GgmlType.NVFP4, GgmlType.IQ1_M, GgmlType.IQ2_XXS, GgmlType.IQ2_XS, GgmlType.IQ2_S, GgmlType.IQ3_XXS, GgmlType.IQ3_S).zipWithIndex do
        val of = layer(460 + 10 * i, gate = tpe, up = tpe, down = tpe, experts = 12)
        for n <- Seq(1, 5, 16, 40, 80, 128) do
          val expected = Using.resource(CpuBackend())(mixed(_, of, n, 470 + n))
          val got = mixed(gpu, of, n, 470 + n)
          assert(Fixtures.relativeError(got, expected) < 0.05, clues(tpe, n, Fixtures.relativeError(got, expected)))
    }
  }

  for (count, used) <- Seq((4, 3), (97, 8), (512, 10), (1024, 32)) do
    test(s"device routing handles ties, infinite scores and invalid bias sums among $count experts") {
      assume(Fixtures.hasCuda, "no CUDA device")
      Using.resource(CudaBackend()) { b =>
        val high = Float.PositiveInfinity
        val low = Float.NegativeInfinity
        val sample = Array(high, 0f, high, high, low, low, low, high, -0f, 0f, low, Float.NaN)
        val data = Array.tabulate(3 * count)(i => sample((i / count) * 4 + (i % count) % 4))
        val bias = Array.tabulate(count)(i => if i % 4 == 3 then low else 0f)
        val slots = used * 3
        val scores = b.alloc(data.length)
        val offsets = b.alloc(count)
        b.write(scores, data, data.length)
        b.write(offsets, bias, bias.length)
        val (table, bases, shares, ids) = (b.alloc(count * 2), b.alloc(slots * 2), b.alloc(slots), b.alloc(slots))
        val driver = b.setup.driver
        val addresses = Array.tabulate(count)(i => table.ptr.address + i * 8L)
        driver.upload(table.ptr, addresses)
        b.setup.kernels.expertRoute.launch(1, 3, Kernels.blocks(count, Kernels.Warp) * Kernels.Warp)(scores.ptr, table.ptr, bases.ptr, shares.ptr, ids.ptr, count, used, offsets.ptr)
        val indices = new Array[Int](slots)
        val weights = new Array[Float](slots)
        val selected = Arena.ofAuto().allocate(ValueLayout.JAVA_LONG, slots)
        driver.download(bases.ptr, selected)
        driver.download(ids.ptr, indices)
        driver.download(shares.ptr, weights)
        val expected = scallama.backend.Routing.select(data.indices.map(i => data(i) + bias(i % count)).toArray, 3, count, used)
        assert(weights.forall(_.isFinite))
        assertEquals(indices.toSeq, expected.experts.toSeq)
        assertEquals(selected.toArray(ValueLayout.JAVA_LONG).toSeq, expected.experts.map(addresses).toSeq)
        assertEquals(weights.toSeq, expected.weights.toSeq)
      }
    }
