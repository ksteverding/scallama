package scallama.cuda

import scallama.assertWaited
import scallama.{CardSuite, Fixtures}
import java.lang.foreign.{Arena, FunctionDescriptor, Linker, MemorySegment, ValueLayout}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_INT, JAVA_LONG}
import java.nio.file.Files
import java.util.concurrent.TimeUnit
import scala.jdk.CollectionConverters.*
import scala.util.{Try, Using}

private[cuda] abstract class DriverLifetimeTests extends CardSuite:
  private def lifetimeProbe(test: String, recording: Boolean = true): List[String] =
    val root = Files.createTempDirectory("driver-lifetime")
    try
      val probe = Fixtures.testJvm("scallama.cuda.DriverLifetimeProbe", test)
      if recording then
        val selected = if test == "compiler-headers" then Files.createDirectory(root.resolve("selected")) else root
        RecordingDriver.install(selected, test)
        val env = probe.environment()
        env.keySet().removeIf(_.startsWith("SCALLAMA_"))
        env.put("CUDA_HOME", root.toString)
        if test == "compiler-headers" then
          RecordingDriver.install(root, "compiler-new")
          val lib = Files.move(selected.resolve("lib64"), selected.resolve("lib"))
          Files.move(lib.resolve("libnvrtc.so"), lib.resolve("libnvrtc.so.11.2")): Unit
          for (home, version) <- Seq(root -> 13050, selected -> 11080) do
            val include = Files.createDirectory(home.resolve("include"))
            Files.createFile(include.resolve("cuda_fp16.h")): Unit
            Files.writeString(include.resolve("cuda.h"), s"#define CUDA_VERSION $version\n"): Unit
          env.put("CUDA_PATH", selected.toString): Unit
        env.put("SCALLAMA_CACHE_DIR", root.resolve("kept").toString)
        env.put("SCALLAMA_TEST_CUDA_FAILURE", test): Unit
      val traceFile = root.resolve("trace")
      val child = probe.redirectOutput(traceFile.toFile).start()
      try assertWaited(child.waitFor(60, TimeUnit.SECONDS), "the driver probe did not finish")
      finally if child.isAlive then child.destroyForcibly().waitFor(): Unit
      val trace = Files.readAllLines(traceFile).asScala.toList
      assertEquals(child.exitValue(), 0, trace.mkString("\n"))
      trace
    finally Using.resource(Files.walk(root))(_.iterator.asScala.toList.reverse.foreach(Files.delete))

  test("measuring uploads again waits for the previous pass to finish reading the stage") {
    val lines = lifetimeProbe("decode")
    assertEquals(lines.dropWhile(_ != "copy-async 4").take(3), List("copy-async 4", "wait context", "write stage"))
  }

  test("capped expert slots leave room for the workspace and cuBLAS code") {
    lifetimeProbe("capped-slots"): Unit
  }

  test("a partial expert cache limits cumulative pinning to half the free card memory") {
    lifetimeProbe("pinning"): Unit
  }

  test("the selected compiler takes the headers from its own toolkit") {
    val trace = lifetimeProbe("compiler-headers")
    assertEquals(trace.filter(_.startsWith("--include-path=")).map(_.endsWith("/selected/include")), List(true))
  }

  test("allocation restores the first driver's context on a shared thread") {
    val trace = lifetimeProbe("interleave")
    assertEquals(trace.filter(_.startsWith("allocate in context")), List("allocate in context 2", "allocate in context 1"))
  }

  test("launching a kept image without parameter info never compiles") {
    val trace = lifetimeProbe("kept-image")
    assert(trace.contains("launch scale"))
    assert(!trace.contains("compile program"))
  }

  test("one count query checks the arguments of a kept image across launches") {
    val trace = lifetimeProbe("parameter-count")
    assertEquals(trace.count(_ == "count parameters"), 1)
    assertEquals(trace.count(_ == "launch scale"), 2)
  }

  test("register pressure limits block threads below the driver maximum") {
    lifetimeProbe("register-limit"): Unit
  }

  test("interleaving two drivers allocates on the requested card") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(Arena.ofConfined()) { scope =>
      val library = Libraries.load(scope, "libcuda.so.1", "libcuda.so")
      val init = Linker.nativeLinker().downcallHandle(library.find("cuInit").orElseThrow(), FunctionDescriptor.of(JAVA_INT, JAVA_INT))
      val count = Linker.nativeLinker().downcallHandle(library.find("cuDeviceGetCount").orElseThrow(), FunctionDescriptor.of(JAVA_INT, ADDRESS))
      val attribute = Linker.nativeLinker().downcallHandle(library.find("cuPointerGetAttribute").orElseThrow(),
        FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT, JAVA_LONG))
      val out = scope.allocate(JAVA_INT)
      assertEquals(init.invokeExact(0): Int, 0)
      assertEquals(count.invokeExact(out): Int, 0)
      assume(out.get(JAVA_INT, 0) >= 2, "requires two visible CUDA devices")
      Using.resources(Driver(0), Driver(1)) { (first, second) =>
        val ptr = first.alloc(4L)
        val deviceOrdinal = 9 // CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL
        assertEquals(attribute.invokeExact(out, deviceOrdinal, ptr.address): Int, 0)
        val actual = out.get(JAVA_INT, 0)
        (if actual == 0 then first else second).free(ptr)
        assertEquals(actual, 0)
      }
    }
  }

  test("float upload rejects a prefix outside its source array") {
    lifetimeProbe("upload"): Unit
  }

  test("a short kernel launch is rejected after a complete launch") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val source = """extern "C" __global__ void store(float* out, float value) { *out = value; }"""
    Using.resource(Driver()) { driver =>
      val ptr = driver.alloc(8L)
      try
        val module = driver.loadModule(Nvrtc.compile(source, "store.cu", driver.target).ptx)
        try
          val kernel = module.kernel("store")
          driver.zero(ptr, 8L)
          kernel.launch(1, 1, 1)(ptr, 7f)
          val short = Try(kernel.launch(1, 1, 1)(ptr.floats(1)))
          val got = new Array[Float](2)
          driver.download(ptr, got)
          assertEquals(got.toList, List(7f, 0f))
          assert(short.isFailure)
        finally module.unload()
      finally driver.free(ptr)
    }
  }

  test("an integrated device reported by the driver is available to CUDA tests") {
    lifetimeProbe("integrated"): Unit
  }

  test("a CUDA 11 driver reports the required driver version before binding CUDA 12 graph calls") {
    lifetimeProbe("old-driver"): Unit
  }

  test("a driver constructor releases what it acquired before failing") {
    val trace = lifetimeProbe("constructor")
    assertEquals(trace.takeWhile(_ != "finished constructor checks"),
      List("driver library unloaded", "release context 1", "driver library unloaded"))
  }

  test("retrying stream close never touches destroyed handles") {
    val trace = lifetimeProbe("stream")
    assertEquals(trace, List("sync stream", "destroy event", "destroy stream"))
  }

  test("a graph handoff propagates a failing callback without replaying the pass") {
    val trace = lifetimeProbe("graph")
    assertEquals(trace.count(_ == "replay"), 1)
  }

  test("device lookup distinguishes a deinitialized driver from an invalid ordinal") {
    lifetimeProbe("lookup"): Unit
  }

  test("memory diagnostics cannot mask an allocation shortage") {
    lifetimeProbe("allocation"): Unit
  }

  test("a failed state gives back the address table of a paged cache with reserved pages") {
    lifetimeProbe("paged-rollback"): Unit
  }

  test("a kernel's reported block limit can be launched") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val source = """extern "C" __global__ void __launch_bounds__(32) bounded(float* out) {
      |  if (threadIdx.x == 0) *out = blockDim.x;
      |}""".stripMargin
    Using.resource(Driver()) { driver =>
      val ptr = driver.alloc(4L)
      try
        val module = driver.loadModule(Nvrtc.compile(source, "bounded.cu", driver.target).ptx)
        try
          val kernel = module.kernel("bounded")
          kernel.launch(1, 1, 32)(ptr)
          val got = new Array[Float](1)
          driver.download(ptr, got)
          assertEquals(got(0), 32f)
          val limit = kernel.maxBlockThreads
          kernel.launch(1, 1, limit)(ptr)
          driver.download(ptr, got)
          assertEquals(got(0), limit.toFloat)
        finally module.unload()
      finally driver.free(ptr)
    }
  }

  test("unidentified cards do not reuse each other's calibration") {
    lifetimeProbe("identity"): Unit
  }

  test("CUDA buffer operations reject ranges beyond their logical bounds") {
    lifetimeProbe("bounds"): Unit
  }

  test("closing a driver clears its thread binding while a separate retain remains") {
    assume(Fixtures.hasCuda, "requires CUDA")
    lifetimeProbe("unbind", recording = false): Unit
  }

/** Separate JVM because the recording library and CUDA context are process resources. */
object DriverLifetimeProbe:
  private def failedOpen(ordinal: Int): CudaError =
    Try(Using.resource(Driver(ordinal))(_ => ())).failed.get match
      case error: CudaError => error
      case other => throw other

  private def rejectsRange(operation: => Unit): Boolean =
    Try(operation).failed.toOption.exists {
      case _: IllegalArgumentException | _: IndexOutOfBoundsException => true
      case _ => false
    }

  def main(args: Array[String]): Unit = args(0) match
    case "decode" =>
      import scala.util.boundary
      Using.resources(Driver(), Arena.ofShared()) { (driver, arena) =>
        require(driver.deviceName.shown == "recording driver")
        val memory = DeviceMemory(driver)
        try
          val matrix = scallama.ExpertFixture.quantized("expert", IArray(2, 32, 32), scallama.gguf.GgmlType.Q8_0, 1, arena)
          val set = DevExperts(0, matrix, matrix, matrix, 1)
          val tier = ExpertTier(Vector(set), 0, DevPtr.Null)
          val rewrite = DownRewriter(driver, memory, sys.error("unexpected rewrite"))
          val bytes = set.count * set.slotBytes
          val stage = memory.alloc(bytes)
          Using.resource(HybridExperts(driver, rewrite, Seq(tier), None, () => bytes, None, None, DevPtr.Null)) { hybrid =>
            memory.pass(driver.copyAsyncRaw(memory.alloc(4L), stage, 4L))
            // Stop at the first write. No rate or timing sample is needed.
            boundary[Unit] {
              hybrid.timeAgain(stage, items => {
                require(items.head.to == stage)
                println("write stage")
                boundary.break(())
              })
            }
          }
        finally memory.release()
      }
    case "capped-slots" =>
      import scallama.gguf.{GgmlType, TensorInfo}
      val mib = 1L << 20
      // Each slot takes 3 MiB. Four fit under the cap, but then even the first
      // workspace allocation would spend the last bytes reserved for library code.
      val matrix = TensorInfo("expert", IArray(8, 512, 512), GgmlType.F32, MemorySegment.ofArray(new Array[Float](8 * 512 * 512)))
      for (free, cap) <- Seq(16 -> 12, 18 -> 12, 30 -> 24, 31 -> 24); code <- Seq(0L, Cublas.LibraryCodeAllowance) do Using.resource(Driver()) { driver =>
        val budget = DeviceBudget()
        budget.leave(free * mib)
        val memory = DeviceMemory(budget.on(driver))
        val cache = ExpertCache(driver, memory, Some(cap * mib), sys.error("unexpected rewrite"), libraryCode = code)
        try
          cache.register(matrix, matrix, matrix, used = 1)
          val partial = cache.prepareServing()
          // All eight slots need a table of addresses once they fill.
          assert(memory.free >= code + (if partial then 0L else 8 * 8L), s"$free MiB free, $cap MiB cap")
          assert(partial == (cap < 24 || (free == 30 && code > 0)))
          assert(memory.freeForKv > 0)
          if code == 0 then assert(cache.usage.exists(_.cachedBytes == cap * mib))
        finally
          cache.close()
          memory.release()
      }
    case "pinning" =>
      import scallama.backend.HostMemory
      Using.resource(Driver()) { driver =>
        require(driver.deviceName.shown == "recording driver" && driver.memory.free == (32L << 20))
        val memory = DeviceMemory(driver)
        val cache = ExpertCache(driver, memory, Some(DevExperts.LoadBoundary), sys.error("unexpected rewrite")) // room for one of two experts
        try
          val matrix = scallama.gguf.TensorInfo("expert", IArray(2, 1, 1), scallama.gguf.GgmlType.F32, MemorySegment.ofArray(Array(1f, 2f)))
          val _ = cache.register(matrix, matrix, matrix, used = 1)
          val gb = 1_000_000_000L
          val host = PinnedExperts.Host(driver, PinnedExperts.Read(FileBytes(9 * gb), FileBytes(9 * gb), FileBytes(0L)))
          cache.pinning.set(Some(PinnedExperts(Nil, host)))
          require(cache.prepareServing())
          // In this child JVM give the host room for the whole file, regardless of other jobs.
          // Only the recording driver sees the range. It never reads or locks the pages.
          val room = 9 * gb + HostMemory.total.get / PinnedPages.ReserveShare
          val first = MemorySegment.ofAddress(4096L).reinterpret(8 * gb)
          HostMemory.unlock(room)
          try
            require(host.spare(8 * gb, 8 * gb), "8 GB should fit")
            host.pin(first)
            try require(!host.spare(gb, 9 * gb), "9 GB should exceed the reserve")
            finally host.unpin(first)
          finally HostMemory.lock(room)
        finally
          cache.close()
          memory.release()
      }
    case "interleave" =>
      Using.resources(Driver(0), Driver(1)) { (first, second) =>
        second.free(second.alloc(4L))
        first.free(first.alloc(4L))
      }
    case "compiler-headers" =>
      val target = Nvrtc.target(CardCapability(8, 9), (12, 0))
      require(Nvrtc.version == "11.8", Nvrtc.version)
      Nvrtc.compile("#include <cuda_fp16.h>", "test.cu", target): Unit
    case "kept-image" =>
      Using.resource(Driver()) { driver =>
        val kept = FileStore.byDefault
        // Nothing is known of a model here, so the kernels of all formats are in the image (`Kernels.added`).
        val name = KernelCache.keptName(Kernels.sourceOf("kernels.cu"), driver.target, Nvrtc.version,
          device = true, KernelRows.Added.values.map(_.define -> "1").toMap, Nvrtc.includeDir)
        kept.keep("kernels", name, Array[Byte](0x7f, 'E', 'L', 'F'))
        val memory = DeviceMemory(driver)
        try
          val kernels = Kernels(driver, exact = true, kept, memory)
          try kernels.scale.launch(1, 1, 1)(memory.alloc(4L), 1f, 1)
          finally kernels.unload()
        finally memory.release()
      }
    case "parameter-count" =>
      Using.resource(Driver()) { driver =>
        val module = driver.loadModule(KernelCode.Device(IArray[Byte](0x7f, 'E', 'L', 'F')))
        try
          val scale = module.kernel("scale")
          assert(rejectsRange(scale.launch(1, 1, 32)(DevPtr.Null, 1f)))
          for _ <- 0 until 2 do scale.launch(1, 1, 32)(DevPtr.Null, 1f, 1)
        finally module.unload()
      }
    case "register-limit" =>
      Using.resource(Driver()) { driver =>
        val module = driver.loadModule(".visible .entry register_heavy() { ret; }")
        try
          val limit = module.kernel("register_heavy").maxBlockThreads
          assert(limit == 512, s"expected 512 threads with 128 registers per thread, got $limit")
        finally module.unload()
      }
    case "upload" =>
      Using.resource(Driver()) { driver =>
        val src = Array(3f, 5f)
        val dst = driver.alloc(4L * (src.length + 1))
        try
          for elems <- Seq(0, 1, src.length) do driver.upload(dst, src, elems)
          val accepted = Seq(-1, src.length + 1).filterNot(elems => rejectsRange(driver.upload(dst, src, elems)))
          assert(accepted.isEmpty, s"accepted invalid source counts: $accepted")
        finally driver.free(dst)
      }
    case "integrated" =>
      require(CudaDevices.present)
      require(Fixtures.hasCuda, "the integrated device was skipped")
    case "old-driver" =>
      val message = failedOpen(0).getMessage
      assert(CudaDevices.available == Left(message))
      assert(message.contains("11.8") && message.contains("525.60.13"), message)
    case "constructor" =>
      assert(!failedOpen(9).terminal)
      assert(!failedOpen(1).terminal)
      println("finished constructor checks")
    case "stream" =>
      Using.resource(Driver()) { driver =>
        val stream = driver.copyStream(0)
        assert(Try(stream.close()).failed.get.isInstanceOf[CudaError])
        stream.close()
      }
    case "graph" =>
      Using.resource(Driver()) { driver =>
        val module = driver.loadModule(
          ".version 7.0\n.target sm_80\n.address_size 64\n.visible .entry probe(.param .u32 value) { ret; }")
        try
          val kernel = module.kernel("probe")
          for position <- 0 until 3 do
            driver.withForesight("decode", Seq(position), () => ())(kernel.launch(1, 1, 1)(position))
          val failure = IllegalStateException("callback failed")
          val callbacks = new java.util.concurrent.atomic.AtomicInteger
          val passes = new java.util.concurrent.atomic.AtomicInteger
          val result = Try {
            driver.withForesight("decode", Seq(3), () => { callbacks.incrementAndGet(); throw failure }) {
              passes.incrementAndGet()
              kernel.launch(1, 1, 1)(3)
            }
          }
          assert(result.failed.toOption.exists(_ eq failure) && callbacks.get() == 1 && passes.get() == 1,
            s"handoff result $result, callback calls $callbacks, pass calls $passes")
        finally module.unload()
      }
    case "lookup" =>
      assert(!failedOpen(9).terminal)
      assert(failedOpen(1).terminal, "a deinitialized driver was classified as a non-terminal fault")
    case "allocation" =>
      Using.resource(Driver()) { driver =>
        val error = Try(driver.alloc(4096L)).failed.get
        val shortage = error match
          case failed: CudaError => failed.outOfMemory && !failed.terminal
          case _ => false
        assert(shortage, s"expected a shortage, got $error")
      }
    case "paged-rollback" =>
      import scallama.backend.{KvLayout, KvPages}
      val budget = DeviceBudget()
      budget.withBackend { gpu =>
        val layout = KvLayout.dense(KvPages.BlockSize, Seq(64))
        gpu.arena.pagePool.reserve(gpu.kvCacheBytes(layout), layout.positions, slots = 1)
        val before = budget.used
        val failure = IllegalStateException("state construction failed")
        val built = Try {
          gpu.allocatingState {
            gpu.pagedKvCache(layout)
            assert(budget.used > before, "the cache did not take an address table")
            throw failure
          }
        }
        assert(built.failed.get eq failure)
        assert(budget.used == before, s"the failed state kept ${budget.used - before} bytes")
      }
    case "identity" =>
      val measurement = "test product route"
      Using.resource(CudaBackend(deviceIndex = 0, exact = true)) { first =>
        first.remembered.update(measurement, "measured on the first card")
        assert(first.remembered(measurement).nonEmpty)
      }
      Using.resource(CudaBackend(deviceIndex = 1, exact = true)) { second =>
        val inherited = second.remembered(measurement)
        assert(inherited.isEmpty, s"second card inherited the first card's record: $inherited")
      }
    case "bounds" =>
      val accepted = Using.resource(CudaBackend(exact = true)) { gpu =>
        val one = gpu.alloc(1)
        val two = gpu.alloc(2)
        Seq(
          "write" -> rejectsRange(gpu.write(one, Array(3f, 5f), 2)),
          "read" -> rejectsRange(gpu.read(one, 1, new Array[Float](1))),
          "copy source" -> rejectsRange(gpu.copy(one, 0, two, 0, 2)),
          "copy destination" -> rejectsRange(gpu.copy(two, 0, one, 0, 2))
        ).collect { case (name, false) => name }
      }
      val unalignedZero = Using.resource(Driver()) { driver =>
        val ptr = driver.alloc(4L)
        try !rejectsRange(driver.zero(ptr, 3L))
        finally driver.free(ptr)
      }
      assert(accepted.isEmpty && !unalignedZero, s"accepted invalid buffer ranges: $accepted, unaligned zero: $unalignedZero")
    case "unbind" =>
      Using.resource(Arena.ofConfined()) { scope =>
        val library = Libraries.load(scope, "libcuda.so.1", "libcuda.so")
        def fn(name: String, args: ValueLayout*) =
          Linker.nativeLinker().downcallHandle(library.find(name).orElseThrow(), FunctionDescriptor.of(JAVA_INT, args*))
        val init = fn("cuInit", JAVA_INT)
        val deviceGet = fn("cuDeviceGet", ADDRESS, JAVA_INT)
        val retain = fn("cuDevicePrimaryCtxRetain", ADDRESS, JAVA_INT)
        val release = fn("cuDevicePrimaryCtxRelease_v2", JAVA_INT)
        val getCurrent = fn("cuCtxGetCurrent", ADDRESS)
        val setCurrent = fn("cuCtxSetCurrent", ADDRESS)
        val out = scope.allocate(ADDRESS)
        def current(): MemorySegment =
          assert((getCurrent.invokeExact(out): Int) == 0)
          out.get(ADDRESS, 0)
        assert((init.invokeExact(0): Int) == 0)
        assert(current() == MemorySegment.NULL)
        assert((deviceGet.invokeExact(out, 0): Int) == 0)
        val device = out.get(JAVA_INT, 0)
        assert((retain.invokeExact(out, device): Int) == 0)
        try
          Using.resource(Driver())(driver => driver.memory): Unit
          assert(current() == MemorySegment.NULL, "the closed driver left its context current")
        finally
          assert((setCurrent.invokeExact(MemorySegment.NULL): Int) == 0)
          assert((release.invokeExact(device): Int) == 0)
      }
