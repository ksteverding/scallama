package scallama.cuda

import scallama.backend.Closing
import scallama.Fixtures
import java.nio.file.Files
import scala.util.{Try, Using}

/** The forms a kernel module is kept and loaded in: device code where the target is the card's
  * own, PTX elsewhere and wherever the driver refuses device code.
  */
class KernelCodeSuite extends DriverLifetimeTests:
  private val folder = FunFixture[java.nio.file.Path](_ => Files.createTempDirectory("kept"), dir => Files.walk(dir).sorted(java.util.Comparator.reverseOrder()).forEach(Files.delete(_)))

  folder.test("saved decoder product trials follow cuBLAS availability in both cache formats") { dir =>
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend()) { b =>
      val setup = b.setup
      assume(setup.blas.isDefined, "needs cuBLAS")
      val kept = Kept(Some(dir))
      def trials(packed: Boolean, library: Option[Cublas]) =
        setup.calibration.remembered(kept, encoder = false, packed, library, throttled = false)
      val key = "product Q4_K 512 2048 1024"
      for packed <- Seq(false, true) do
        trials(packed, setup.blas)(key) = "with library"
        assertEquals(trials(packed, None)(key), None)
        trials(packed, None)(key) = "without library"
        assertEquals(trials(packed, setup.blas)(key), Some("with library"))
        assertEquals(trials(packed, None)(key), Some("without library"))
    }
  }

  test("a kernel's parameters are counted from its PTX entry, as a driver before CUDA 12.4 needs them") {
    val ptx =
      """// .entry commented(.param .u32 commented_param_0)
        |.visible .entry two(
        |	.param .u64 two_param_0, // .param .u32 in a comment
        |	.param .u32 two_param_1
        |)
        |{
        |	ret;
        |}
        |/* .entry hidden(
        |	.param .u32 hidden_param_0) */
        |.visible .entry none()
        |{
        |	ret;
        |}
        |.entry bare
        |{
        |	ret;
        |}
        |.func (.param .b32 func_retval0) helper(.param .b32 helper_param_0)
        |""".stripMargin
    assertEquals(KernelCode.parameters(ptx), Map("two" -> 2, "none" -> 0, "bare" -> 0))
  }

  test("forced row-by-row attention of a long prompt on a large cache keeps its scores to a pass of rows") {
    assume(Fixtures.hasCuda, "needs CUDA")
    import scallama.backend.{KvLayout, Span}
    // Heads of 48 have no kernel that reads each key once, so rows take the striped kernel,
    // whose scores used to span the cache capacity. At this window the scratch takes
    // just a single float per query and head, even for a million-position cache.
    val (rows, dim, capacity) = (16384, 48, 1 << 20)
    Using.resource(CudaBackend(attentionBy = Some("rows"))) { b =>
      def upload(values: Array[Float]): b.Buf =
        val buf = b.alloc(values.length)
        b.write(buf, values, values.length)
        buf
      val cache = b.kvCache(KvLayout.dense(capacity, Seq(dim)))
      val history = upload(Array.tabulate(rows * dim)(i => (i / dim % 251) / 251f))
      b.kvStore(cache, 0, Span(0, rows, 0), history, history)
      val q = upload(Array.fill(rows * dim)(0.5f))
      val out = upload(Array.fill(rows * dim)(Float.NaN))
      // A window of one: every row sees only its own position.
      b.attention(q, cache, 0, Span(0, rows, 0), 1, 1, dim, 0.1f, 1, out)
      val last = new Array[Float](dim)
      b.read(out, (rows - 1) * dim, last)
      val expected = ((rows - 1) % 251) / 251f
      assert(last.forall(x => math.abs(x - expected) < 1e-3), clues(last.take(4).toSeq))
    }
  }

  // The test of the row kernel below compiles the kernels first.
  override val munitTimeout = scala.concurrent.duration.Duration(3, "min")

  test("a row-attention launch given fewer slices than its positions need keeps each head's scores apart") {
    assume(Fixtures.hasCuda, "requires CUDA")
    // A pass given ahead (Foresight) keeps the slice count of the pass before. At 64 k + 1
    // positions with slices of 64 the row kernel is then given k slices, 65 positions each.
    import java.lang.Float.{float16ToFloat, floatToFloat16}
    import java.lang.foreign.ValueLayout.JAVA_SHORT_UNALIGNED
    Using.resources(Driver(), java.lang.foreign.Arena.ofConfined()) { (driver, host) =>
      val memory  = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, Kept.byDefault, memory)
      try
        val (heads, kvHeads, headDim, slices) = (2, 1, 128, 2)
        val len  = 64 * slices + 1
        val once = kernels.attentionOnce(heads, kvHeads, headDim).getOrElse(fail("no row kernel for these heads"))
        assume(once.heads == heads && once.share == 1, "needs one block for both query heads")
        def floats(values: Array[Float]): DevPtr =
          val ptr = memory.alloc(values.length * 4L)
          driver.upload(ptr, values, values.length)
          ptr
        def halves(values: Array[Float]): DevPtr =
          val bytes = host.allocate(values.length * 2L, 16)
          values.indices.foreach(i => bytes.setAtIndex(JAVA_SHORT_UNALIGNED, i.toLong, floatToFloat16(values(i))))
          val ptr = memory.alloc(values.length * 2L)
          driver.upload(ptr, bytes)
          ptr
        // Head 0 looks along component 0 and head 1 along component 1: key 64 scores 8 for
        // head 0, key 0 scores -8 for head 1, and every other score is 0.
        val q = Array.tabulate(heads * headDim)(i => if i == 0 || i == headDim + 1 then 1f else 0f)
        val k = new Array[Float](len * headDim)
        k(64 * headDim) = 8f
        k(1) = -8f
        val v    = Fixtures.randomVector(len * headDim, 65L).map(x => float16ToFloat(floatToFloat16(x)))
        val part = memory.alloc(slices.toLong * (heads * headDim + 2 * heads) * 4L)
        val out  = floats(Array.fill(heads * headDim)(Float.NaN))
        once.kernel.launch(kvHeads * slices, 1, 128)(floats(q), halves(k), halves(v), part, out, len - 1, heads, kvHeads, 1f, Int.MaxValue, slices, once.share, DevPtr.Null, 0, len)
        kernels.attentionMerge.launch(kvHeads, 1, heads * headDim)(part, out, heads, kvHeads, headDim, slices, 1, DevPtr.Null)
        val got = new Array[Float](heads * headDim)
        driver.download(out, got)
        // The attention of head h over the first `until` positions.
        def reference(h: Int, until: Int): Array[Float] =
          val scores  = (0 until until).map(j => (0 until headDim).map(e => q(h * headDim + e).toDouble * k(j * headDim + e)).sum)
          val weights = scores.map(s => Math.exp(s - scores.max))
          Array.tabulate(headDim)(c => ((0 until until).map(j => weights(j) * v(j * headDim + c)).sum / weights.sum).toFloat)
        // A launch whose slices cannot hold its positions may drop the last one, never mix heads.
        for h <- 0 until heads do
          val mine   = got.slice(h * headDim, (h + 1) * headDim)
          val errors = Seq(len, len - 1).map(until => Fixtures.relativeError(mine, reference(h, until)))
          assert(errors.min < 1e-3, clues(h, errors))
      finally
        kernels.unload()
        memory.release()
    }
  }

  test("an interrupted constructor rolls back modules, arena and context in acquisition order") {
    val released = scala.collection.mutable.ArrayBuffer.empty[String]
    val install = IllegalArgumentException("install failed")
    val unload = IllegalStateException("unload failed")
    val error = intercept[IllegalArgumentException] {
      Closing.constructing { take =>
        take("context")(name => released += name)
        take("arena")(name => released += name)
        Closing.constructing { module =>
          module("one")(name => released += name)
          module("two")(name => { released += name; throw unload })
          throw install
        }
      }
    }
    assert(error eq install)
    assert(error.getSuppressed.contains(unload))
    assertEquals(released.toList, List("two", "one", "arena", "context"))
    val owner = Closing.constructing(take => take("next")(name => released += name))
    assertEquals(owner, "next")
    assert(!released.contains(owner))
  }

  test("a kernel installation failure in a temporary backend releases the primary context") {
    assume(Fixtures.hasCuda, "requires CUDA")
    import java.lang.foreign.{Arena, FunctionDescriptor, Linker}
    import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_INT}
    import scallama.backend.Preparing
    Using.resource(Arena.ofConfined()) { scope =>
      val library = Libraries.load(scope, "libcuda.so.1", "libcuda.so")
      val init = Linker.nativeLinker().downcallHandle(library.find("cuInit").orElseThrow(), FunctionDescriptor.of(JAVA_INT, JAVA_INT))
      assertEquals(init.invokeExact(0): Int, 0)
      val query = Linker.nativeLinker().downcallHandle(library.find("cuDevicePrimaryCtxGetState").orElseThrow(),
        FunctionDescriptor.of(JAVA_INT, JAVA_INT, ADDRESS, ADDRESS))
      val flags = scope.allocate(JAVA_INT)
      val active = scope.allocate(JAVA_INT)
      def retained(): Int =
        assertEquals(query.invokeExact(0, flags, active): Int, 0)
        active.get(JAVA_INT, 0)
      val failure = IllegalStateException("interrupt after installing the first module")
      val listener = new Preparing:
        def started(step: Preparing.Step, total: Option[Long]): Unit = ()
        def finished(step: Preparing.Step): Unit = ()
        def advanced(step: Preparing.Step, by: Long): Unit = if step == Preparing.Step.Kernels then throw failure
      val before = retained()
      assert(intercept[IllegalStateException](CudaBackend(preparing = listener)) eq failure)
      assertEquals(retained(), before)
    }
  }

  test("device code is made only for the card whose own the target is") {
    assert(CompileTarget(8, 6).ownedBy((8, 6)))
    // Another major version: device code for 9.0 does not run on 12.0 at all.
    assert(!CompileTarget(9, 0).ownedBy((12, 0)))
    // The same major version: it would run, but the card gets PTX translated for itself.
    assert(!CompileTarget(8, 6).ownedBy((8, 9)))
    assertEquals(CompileTarget(12, 0).virtualArch, "compute_120")
    assertEquals(CompileTarget(12, 0).arch, "sm_120")
  }

  folder.test("split installations prefer a matching header and accept a minimal runtime") { dir =>
    def headers(name: String, version: Option[Int]) =
      val include = Files.createDirectory(dir.resolve(name))
      Files.createFile(include.resolve("cuda_fp16.h")): Unit
      for v <- version do Files.writeString(include.resolve("cuda.h"), s"#define CUDA_VERSION $v\n"): Unit
      include
    val older = headers("older", Some(11080))
    val newer = headers("newer", Some(13050))
    val minimal = headers("minimal", None)
    val all = Seq(newer, minimal, older)
    assertEquals(Libraries.headers(all, (11, 8)), Some(older))
    assertEquals(Libraries.headers(all, (13, 5)), Some(newer))
    assertEquals(Libraries.headers(all, (12, 4)), Some(minimal))
    assertEquals(Libraries.headers(all, (11, 7)), Some(older))
  }

  folder.test("kept bytes come back as they went, and say whether they are device code or PTX") { dir =>
    val kept   = Kept(Some(dir))
    val device = Array[Byte](0x7f, 'E', 'L', 'F', 2, 1, 1, 0, -1, 0)
    val ptx    = "//\n// Generated by NVIDIA NVVM Compiler\n.version 9.0\n.target sm_86\n"
    kept.keep("kernels", "device", device)
    kept.keep("kernels", "ptx", KernelCode.Ptx(ptx).bytes)
    assertEquals(kept.bytes("kernels", "device").map(_.toSeq), Some(device.toSeq))
    kept.bytes("kernels", "device").map(KernelCode.of) match
      case Some(code @ KernelCode.Device(_)) => assertEquals(code.bytes.toSeq, device.toSeq)
      case other                            => fail(s"device code read as $other")
    assertEquals(kept.bytes("kernels", "ptx").map(KernelCode.of), Some(KernelCode.Ptx(ptx)))
    assertEquals(kept.bytes("kernels", "nothing"), None)
  }

  test("the first form the driver takes is loaded, and the last one's error is what is left") {
    def load(form: String): String = if form.startsWith("good") then s"module of $form" else throw CudaError(s"refused $form")
    assertEquals(Kernels.firstTaken(Seq("device", "good ptx"))(load), ("good ptx", "module of good ptx"))
    assertEquals(Kernels.firstTaken(Seq("good device", "good ptx"))(load), ("good device", "module of good device"))
    assertEquals(Kernels.firstTaken(Seq("good ptx"))(load), ("good ptx", "module of good ptx"))
    assertEquals(Try(Kernels.firstTaken(Seq("device", "ptx"))(load)).failed.map(_.getMessage).toOption, Some("refused ptx"))
  }

  test("few-row kernel selection rejects a batch larger than any tile") {
    val entries = Kernels.FewRows(Kernels.TileInputTiles)
    intercept[IllegalArgumentException](entries.forRows(Kernels.MaxTileRows + 1))
  }

  test("row kernel guards accept valid boundary counts and reject counts outside their ranges") {
    val laid = Kernels.Laid(Kernels.LaidInputs, -1)
    assertEquals(laid.forRows(1), (Kernels.LaidInputs.head, Kernels.LaidInputs.head))
    assertEquals(laid.forRows(Int.MaxValue), (Kernels.LaidInputs.last, Kernels.LaidInputs.last))
    intercept[IllegalArgumentException](laid.forRows(0))

    val tiled = Kernels.Tiled(Kernels.TileInputs)
    assertEquals(tiled.forRows(1), (Kernels.TileInputs.head, Kernels.TileInputs.head))
    assertEquals(tiled.forRows(Int.MaxValue), (Kernels.TileInputs.last, Kernels.TileInputs.last))
    intercept[IllegalArgumentException](tiled.forRows(0))

    val async = AsyncTiles.load("mxfp4")(identity)
    assertEquals(async.forShape(2880, 64, 48).kernel, "mxfp4_64x32")
    assertEquals(async.forShape(2880, 128, 48).kernel, "mxfp4_64x64")
    assertEquals(async.forShape(2880, 256, 48).kernel, "mxfp4_128x128")
    assertEquals(async.forShape(1024, 512, 48).kernel, "mxfp4_64x64")
    assertEquals(async.forShape(5760, 32, 48).kernel, "mxfp4_64x32")
    assertEquals(async.forShape(5760, 64, 48).kernel, "mxfp4_64x64")
    assertEquals(async.forShape(5760, 256, 48).kernel, "mxfp4_128x128")
    intercept[IllegalArgumentException](async.forShape(0, 64, 48))
    intercept[IllegalArgumentException](async.forShape(64, 0, 48))

    val maxRows = Kernels.MaxRowsPerPass
    val integer = Kernels.IntegerKernels(IArray.tabulate(maxRows)(_ + 1))
    assertEquals(integer.forRows(1), 1)
    assertEquals(integer.forRows(maxRows), maxRows)
    intercept[IllegalArgumentException](integer.forRows(0))
    intercept[IllegalArgumentException](integer.forRows(maxRows + 1))

    // Bypass CUDA initialization. The correctly sized table has null entries so a valid
    // count reaches the launch call, where it stops before invoking the driver.
    val unsafeField = classOf[sun.misc.Unsafe].getDeclaredField("theUnsafe")
    unsafeField.setAccessible(true)
    val unsafe = classOf[sun.misc.Unsafe].cast(unsafeField.get(null))
    val kernels = classOf[Kernels].cast(unsafe.allocateInstance(classOf[Kernels]))
    val halfRows = classOf[Kernels].getDeclaredField("halfRows")
    halfRows.setAccessible(true)
    halfRows.set(kernels, new Array[Driver#Kernel](maxRows - 1))

    def launchHalfRows(n: Int): Unit = kernels.halfRowsMatmul(DevPtr.Null, DevPtr.Null, DevPtr.Null, rows = 8, cols = 32, n = n)
    for n <- Seq(2, maxRows) do
      val stopped = intercept[NullPointerException](launchHalfRows(n))
      assertEquals(stopped.getStackTrace.head.getMethodName, "halfRowsMatmul", s"$n rows")
    for n <- Seq(0, 1, maxRows + 1) do
      val _ = intercept[IllegalArgumentException](launchHalfRows(n))
  }

  test("a plain paged entry survives a bounded compile or load failure") {
    for failure <- Seq("compile failed", "load failed") do
      val entries = Kernels.Q8PagedEntries[Int]()
      assertEquals(entries.entry(256, 2, 3)(2, throw CudaError(failure))(identity), 2)
      assertEquals(entries.entry(256, 2, 3)(fail("plain entry was already selected"), fail("bounded entry was already tried"))(identity), 2)
    val entries = Kernels.Q8PagedEntries[Int]()
    assertEquals(entries.entry(256, 2, 3)(1, 2)(identity), 1)
    assertEquals(entries.entry(256, 2, 4)(4, fail("plain entry already meets the bound"))(identity), 4)
  }

  test("paged entries are selected once per width, head group and resident block count in each backend") {
    val entries = Kernels.Q8PagedEntries[(String, Int)]()
    assertEquals(entries.entry(256, 2, 3)("plain" -> 2, "bounded" -> 3)(_._2), "bounded" -> 3)
    assertEquals(entries.entry(256, 2, 3)(fail("plain entry read twice"), fail("bounded entry loaded twice"))(_._2), "bounded" -> 3)
    assertEquals(entries.entry(128, 2, 3)("other width" -> 3, fail("already fits"))(_._2), "other width" -> 3)
    assertEquals(entries.entry(256, 4, 3)("other group" -> 3, fail("already fits"))(_._2), "other group" -> 3)
    assertEquals(entries.entry(256, 2, 4)("plain" -> 2, "higher bound" -> 4)(_._2), "higher bound" -> 4)
    val other = Kernels.Q8PagedEntries[(String, Int)]()
    assertEquals(other.entry(256, 2, 3)("other backend" -> 3, fail("already fits"))(_._2), "other backend" -> 3)
  }

  test("a module hands out one kernel per name, so asking in every pass allocates nothing") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val source = """extern "C" __global__ void twice(float* x) { x[threadIdx.x] *= 2.0f; }"""
    Using.resource(Driver()) { driver =>
      val module = driver.loadModule(KernelCode.Ptx(Nvrtc.compile(source, "twice.cu", driver.target).ptx))
      val first = module.kernel("twice")
      assert((1 to 1000).forall(_ => module.kernel("twice") eq first), "a second lookup made a new kernel")
      module.unload()
    }
  }

  test("on the card, device code for its own target loads, that of another major version is refused, and the PTX of both loads") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val source = """extern "C" __global__ void twice(float* x) { x[threadIdx.x] *= 2.0f; }"""
    Using.resource(Driver()) { driver =>
      val own = Nvrtc.compile(source, "twice.cu", driver.target, device = true)
      assert(own.device.isDefined, "no device code for the card's own target")
      own.device.filter(_ => driver.target.ownedBy(driver.computeCapability)).foreach(image => driver.loadModule(KernelCode.Device(image)).unload())
      // PTX alone, without device code, and the same text either way.
      val ptxOnly = Nvrtc.compile(source, "twice.cu", driver.target)
      assertEquals(ptxOnly.device, None)
      assertEquals(ptxOnly.ptx, own.ptx)
      // Device code of another major version than the card's, where the compiler has one below it.
      val (major, _) = driver.computeCapability
      Nvrtc.supportedArchs.getOrElse(Seq.empty).map(n => CompileTarget(n / 10, n % 10)).filter(_.major < major).lastOption.foreach { older =>
        val other = Nvrtc.compile(source, "twice.cu", older, device = true)
        val (taken, module) = Kernels.firstTaken(other.forms)(driver.loadModule)
        module.unload()
        assertEquals(taken, KernelCode.Ptx(other.ptx), s"device code for ${older.arch} was taken on a card of ${driver.capabilityDescribed}")
      }
    }
  }

  test("split kernel installation propagates an allocation shortage to placement") {
    val error = CudaError("module allocation", outOfMemory = true)
    val attempted = scala.collection.mutable.ArrayBuffer.empty[String]
    val failure = intercept[CudaError] {
      Kernels.firstTaken(Seq("image", "ptx"), split = true) { form =>
        attempted += form
        if form == "image" then throw error
        fail("compiled the fallback after a device shortage")
      }
    }
    assert(failure eq error)
    assertEquals(attempted.toList, List("image"))
  }

  test("pricing an unseen Q8 draft head group never resolves CUDA entries") {
    val loads = scala.collection.mutable.ArrayBuffer.empty[Int]
    val pages = scala.collection.mutable.ArrayBuffer.empty[Int]
    def paged(kv: Int): Int =
      pages += kv
      2
    val reads = Q8Geometry.Reads[Int]((_, kv, _) => {
      loads += kv
      Q8Geometry.Q8Read(1, paged(kv), 4, 64, 3)
    }, sms = 8, threadsPerSm = 1536, keyHeads = _ => true)
    reads(32, 4, 128)
    val hint = reads.room(32, 8, 128, 8192, 1)
    assertEquals(loads.toList, List(4))
    reads(32, 8, 128)
    val admitted = reads.room(32, 8, 128, 8192, 1)
    assertEquals(admitted, 4L * 32 * 130 * 4)
    assert(hint >= admitted)
    assertEquals(loads.toList, List(4, 8))
    assert(pages.isEmpty)
    assertEquals(reads(32, 8, 128).paged, 2)
    assertEquals(reads(32, 8, 128).paged, 2)
    assertEquals(pages.toList, List(8))
  }

  test("Q8 scratch covers grouped query head partials before and after entry loading") {
    // At four query heads per key head, each row uses eight blocks per slice.
    // Model two resident blocks per SM on 16 SMs. One wave gives 32 / 8 = 4 slices.
    val reads = Q8Geometry.Reads[Int]((_, _, _) => Q8Geometry.Q8Read(1, 2, blocks = 8, chunk = 64, most = 4),
      sms = 16, threadsPerSm = 1536, keyHeads = _ == 128)
    // At width 128, kv_q8_heads.cu takes 64 positions per chunk. All eight paged rows
    // have 193 positions (64 + 64 + 64 + 1), so q8_slices in kv_q8_pages.cuh uses all four slices.
    // Each slice writes a max, a sum and 128 accumulator floats per query head.
    // 8 rows × 4 slices × 32 heads × (1 + 1 + 128) floats × 4 bytes = 532,480 bytes.
    val written = 532480L
    def room = reads.room(heads = 32, kvHeads = 8, dim = 128, count = 193, rows = 8)
    val hint = room
    assert(hint >= written, s"no-entry hint reserved $hint bytes for $written bytes of partials")
    reads(32, 8, 128)
    val measured = room
    assert(measured >= written, s"measured entry reserved $measured bytes for $written bytes of partials")
  }

  test("a failed event creation releases the previous events and the stream") {
    val released = scala.collection.mutable.ArrayBuffer.empty[Int]
    val attempts = new java.util.concurrent.atomic.AtomicInteger
    val fault = CudaError("cuEventCreate", outOfMemory = true)
    val thrown = intercept[CudaError] {
      StreamEvents(3, () => 0, () => {
        val i = attempts.incrementAndGet()
        if i == 3 then throw fault else i
      }, stream => released += stream, event => released += event)
    }
    assert(thrown eq fault)
    assertEquals(released.toList, List(2, 1, 0))
  }

  test("a failed cublasCreate closes its native arena before reporting the shortage") {
    val arena = java.lang.foreign.Arena.ofShared()
    try
      val error = intercept[CudaError](Cublas.State(arena, _ => 3))
      assert(error.outOfMemory)
      assert(!arena.scope().isAlive)
    finally if arena.scope().isAlive then arena.close()
  }

  test("chosen-block counts and indices stay 64-bit where a long is 32 bits") {
    // CUDA's long is 32-bit on Windows (LLP64), where a cache row beyond 2^31 values would
    // wrap. The element counts and slice indices are size_t; the host passes 64-bit Longs.
    val source = Kernels.sourceOf("chosen.cu")
    assert(source.contains("block_mean(const float* raw, float* out, size_t elems"), "block_mean's count")
    assert(source.contains("const size_t i = (size_t)blockIdx.x"), "block_mean's index")
    assert(!source.contains("(long)"), "a long cast is 32-bit where long is 32 bits")
  }

  test("a rotary axis beyond the three position words of a row is refused before the device reads it") {
    assume(Fixtures.hasCuda, "needs CUDA")
    import scallama.backend.{AxisPositions, RopePairing, Span}
    Using.resource(CudaBackend()) { gpu =>
      val x = gpu.alloc(4)
      gpu.write(x, Array(1f, 2f, 3f, 4f), 4)
      // One row has the words 0 to 2; axis 3 would read the word after this row's table.
      val positions = AxisPositions(Array(5, 6, 7), Array(3, 0))
      intercept[IllegalArgumentException](gpu.rope(x, Span(0, 1, 0), 1, 4, Array(1.0, 0.5), RopePairing.SplitHalf, Some(positions)))
    }
  }
