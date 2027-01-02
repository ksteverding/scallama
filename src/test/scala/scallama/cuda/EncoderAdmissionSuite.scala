package scallama.cuda

import scallama.assertWaited
import scallama.{Engine, EngineOptions}
import scallama.backend.{EncoderLayout, Footprint, KvCacheType, KvFormatNeeds}

class EncoderAdmissionSuite extends munit.FunSuite with DeviceBlocksFixture:
  test("decoder startup gets the weights-only placement, KV choice and slot context") {
    val driver = Blocks()
    val shared = new EncoderMemory
    val encoder = DeviceMemory(driver)
    val weights = encoder.alloc(fourGiB / 4)
    val operand = encoder.scratch(replace = true)
    val ws = EncoderWorkspace(encoder, () => operand.discard(), Some(shared))
    val native = Footprint(Nil, 2L << 30, Seq(Footprint.Cached(65536, Int.MaxValue)), 8192)
    val wanted = KvFormatNeeds(8192, 1, native, native.copy(layers = Seq(Footprint.Cached(32768, Int.MaxValue))), Set(128), None)
    def startup() =
      val decoder = DeviceMemory(driver, Some(shared))
      val kv = Fits.choice(Some(wanted), KvCacheType.Auto, decoder)
      val available = driver.memory
      (Fits.placement(native.refusal(available), None), kv.format, Engine.slotContext(8192, EngineOptions(parallel = 2, contextAsFits = true),
        Some(available.free - native.scratch / 2), n => 32768L * n, None))
    scala.util.Using.resource(shared.lend(ws)) { _ =>
      val before = startup()
      assertEquals(before, (Right(None), KvCacheType.Native, 8192))
      ws.use(EncoderLayout(8, 1, 32, 64, false))(_ => operand(1L << 30))
      assert(native.refusal(driver.memory).nonEmpty)
      assertEquals(startup(), before)
      assertEquals(driver.live.keySet.toSet, Set(weights))
    }
    encoder.release()
  }

  test("an encoder short of memory in its pass takes back another encoder's idle scratch, never a busy one") {
    import scala.util.Using
    val driver = Blocks(4 * granule)
    val shared = new EncoderMemory
    def encoder() =
      val arena = DeviceMemory(driver)
      val operand = arena.scratch(replace = true)
      (arena, operand, EncoderWorkspace(arena, () => operand.discard(), Some(shared)))
    val (first, held, one) = encoder()
    val (second, wanted, two) = encoder()
    val layout = EncoderLayout(8, 1, 32, 64, false)
    Using.resources(shared.lend(one), shared.lend(two)) { (_, _) =>
      // Before its first pass a workspace is loading: nothing is taken from it, whatever it holds.
      held(2 * granule): Unit
      assert(!one.discardIdle() && !shared.discardIdle(two))
      assertEquals(driver.memory.free, 2 * granule)
      // The first keeps three of the four granules after its pass; the second needs three.
      one.use(layout)(_ => held(2 * granule))
      assertEquals(driver.memory.free, granule)
      two.use(layout)(_ => wanted(2 * granule))
      assertEquals(driver.memory.free, granule)
      // A workspace in a pass gives nothing back, to itself or to another thread.
      one.use(layout)(_ => held(2 * granule))
      val live = driver.live.keySet.toSet
      one.use(layout)(_ => assert(!one.discardIdle() && !shared.discardIdle(two)))
      val inPass = java.util.concurrent.CountDownLatch(1)
      val done = java.util.concurrent.CountDownLatch(1)
      val other = Thread.ofVirtual().start(() => one.use(layout) { _ => inPass.countDown(); done.await() })
      inPass.await()
      assert(!shared.discardIdle(two))
      assertEquals(driver.live.keySet.toSet, live)
      done.countDown()
      other.join()
      // While the second is in a pass, the first short of memory takes nothing from it.
      two.use(layout) { _ =>
        val refused = intercept[CudaError](one.use(layout)(_ => held(3 * granule)))
        assert(refused.outOfMemory, refused.getMessage)
      }
    }
    first.release()
    second.release()
  }

  test("an encoder whose memory does not come free hides no other's from the one that is short") {
    val layout = EncoderLayout(8, 1, 32, 64, false)
    for broken <- 0 to 1 do
      var bad = DevPtr.Null
      val driver = new Blocks(4 * granule):
        override def free(ptr: DevPtr): Unit =
          if ptr == bad then throw CudaError("free refused")
          super.free(ptr)
      val shared = new EncoderMemory
      val arenas = Seq.fill(3)(DeviceMemory(driver))
      val encoders = arenas.map(EncoderWorkspace(_, () => (), Some(shared)))
      scala.util.Using.resources(shared.lend(encoders(0)), shared.lend(encoders(1))) { (_, _) =>
        val held = encoders.take(2).map(_.use(layout)(identity))
        bad = held(broken)
        assert(intercept[CudaError](shared.discardIdle(encoders(2))).getMessage.contains("free refused"))
        assertEquals(driver.live.keySet.toSet, Set(bad))
        bad = DevPtr.Null
      }
      arenas.foreach(_.release())
  }

  test("the target reserves half the free bytes after an encoder returns its scratch") {
    import scallama.backend.CpuBackend
    import scallama.gguf.GgufFile
    import scallama.model.SlidingWindowFixture
    import scala.util.Using

    val driver = Blocks(3 * granule)
    val shared = new EncoderMemory
    val encoder = DeviceMemory(driver)
    val weights = encoder.alloc(granule)
    val ws = EncoderWorkspace(encoder, () => (), Some(shared))
    val decoder = DeviceMemory(driver, Some(shared))
    val backend = new CpuBackend():
      override private[scallama] def admitting[A](read: => A): A = decoder.admitting(read)
      override def deviceMemory = Some(driver.memory)
      override def reserve(bytes: Long, lending: Long): Unit =
        assertEquals((bytes, lending), (granule, granule))
    val context = 16384
    Using.resource(shared.lend(ws)) { _ =>
      ws.use(EncoderLayout(8, 1, 32, 64, false))(_ => ())
      assertEquals(driver.memory.free, granule)
      SlidingWindowFixture.modelFile(5, everywhere = true, trained = context, assistant = true) { file =>
        Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None,
            EngineOptions(contextSize = context), Some(() => backend))) { engine =>
          assertEquals(engine.slotContext, context)
          assertEquals(driver.live.keySet.toSet, Set(weights))
        }
      }
    }
    encoder.release()
  }

  test("decoder reclaim reports the failed free and its shortage, tries other lenders and revisits the failed free") {
    var bad = DevPtr.Null
    val driver = new Blocks(4 * granule):
      override def free(ptr: DevPtr): Unit =
        if ptr == bad then throw CudaError("free refused")
        super.free(ptr)
    val shared = new EncoderMemory
    val encoder = DeviceMemory(driver)
    val decoder = DeviceMemory(driver, Some(shared))
    val local = decoder.alloc(granule)
    decoder.onShortage(() => { decoder.release(local); true })
    val layout = EncoderLayout(8, 1, 32, 64, false)
    val a = EncoderWorkspace(encoder, () => (), Some(shared))
    val b = EncoderWorkspace(encoder, () => (), Some(shared))
    scala.util.Using.resources(shared.lend(a), shared.lend(b)) { (_, _) =>
      bad = a.use(layout)(identity)
      b.use(layout)(identity)
      val error = intercept[CudaError](decoder.alloc(4 * granule))
      assert(error.getMessage.contains("free refused"))
      assert(error.getSuppressed.exists(_.getMessage == "shortage"))
      assertEquals(driver.live.keySet.toSet, Set(bad))
      bad = DevPtr.Null
      decoder.alloc(4 * granule)
      assertEquals(driver.live.size, 1)
    }
    decoder.release()
    encoder.release()
  }

  test("decoder holds both lenders until allocation as a real encoder queues for the bytes") {
    import java.util.concurrent.{CompletableFuture, CountDownLatch, TimeUnit}
    import scallama.backend.{CpuBackend, EncoderOps, EncoderRegion}
    import scallama.gguf.GgufFile
    import scallama.model.{ModelConfig, TextEncoder}
    import scala.util.{Try, Using}
    val path = java.nio.file.Files.createTempFile("encoder-loan", ".gguf")
    try
      scallama.TinyEncoder.write(path)
      for enough <- Seq(true, false) do
        val driver = Blocks(4 * granule)
        val shared = new EncoderMemory
        val encoder = DeviceMemory(driver)
        val decoder = DeviceMemory(driver, Some(shared))
        val ws = EncoderWorkspace(encoder, () => (), Some(shared))
        val local = decoder.alloc(granule)
        val lending = new CountDownLatch(1)
        val finish = new CountDownLatch(1)
        val queued = new CountDownLatch(1)
        decoder.onShortage(() => {
          lending.countDown()
          require(finish.await(5, TimeUnit.SECONDS))
          decoder.release(local)
          true
        })
        val backend = new CpuBackend():
          owner =>
          override private[scallama] lazy val encoderOps: EncoderOps[Buf, Weight] = new EncoderOps[Buf, Weight]:
            private val reference = EncoderOps.reference(owner)
            export reference.{attention, activateProduct, budget, matmul, pool, postNorm, prepare, splitRotary}
            def scratch[A](layout: EncoderLayout)(run: (EncoderRegion => Buf) => A): A =
              if lending.getCount == 0 then queued.countDown()
              ws.use(layout)(_ => reference.scratch(layout)(run))
        Using.Manager { use =>
          use(backend)
          use(shared.lend(ws))
          val file = use(GgufFile.open(path))
          val threads = use(java.util.concurrent.Executors.newVirtualThreadPerTaskExecutor())
          val model = TextEncoder(backend, file, ModelConfig.fromGguf(file))
          def embed() = model.embed(Seq(Array(1, 2)), 8)
          val expected = embed().head.vector.toSeq
          val kv = CompletableFuture.supplyAsync(() => Try(decoder.alloc((if enough then 4 else 5) * granule)), threads)
          require(lending.await(5, TimeUnit.SECONDS))
          val next = CompletableFuture.supplyAsync(() => embed(), threads)
          try
            require(queued.await(5, TimeUnit.SECONDS))
            intercept[java.util.concurrent.TimeoutException](next.get(150, TimeUnit.MILLISECONDS))
          finally finish.countDown()
          val allocation = kv.get(5, TimeUnit.SECONDS)
          assertEquals(allocation.isSuccess, enough)
          assertEquals(next.get(5, TimeUnit.SECONDS).head.vector.toSeq, expected)
          assertEquals(model.cpuFallbacks, if enough then 1L else 0L)
          if enough then assertEquals(driver.live.keySet.toSet, Set(allocation.get))
        }.get
        decoder.release()
        encoder.release()
    finally java.nio.file.Files.delete(path)
  }

  test("a shared device fault retires an idle text encoder on its own thread") {
    val ordinal = -new java.security.SecureRandom().nextInt(1, Int.MaxValue)
    val stopped = new java.util.concurrent.CountDownLatch(1)
    val backend = new scallama.backend.CpuBackend():
      override val name = "cuda:simulated"
      override def cudaOrdinal = Some(ordinal)
      override def close(): Unit =
        require(Thread.currentThread().getName == "scallama-engine")
        super.close()
        stopped.countDown()
    val path = java.nio.file.Files.createTempFile("idle-encoder", ".gguf")
    try
      scallama.TinyEncoder.write(path)
      scala.util.Using.resource(new Engine("encoder", scallama.gguf.GgufFile.open(path), _ => None, None,
          EngineOptions(contextSize = 8), Some(() => backend))) { engine =>
        CudaError.observed(ordinal, CudaError("sticky decoder readback", terminal = true))
        assertWaited(stopped.await(3, java.util.concurrent.TimeUnit.SECONDS))
        assert(engine.embed("bolt").isRight)
        assertEquals(engine.backendName, "cpu")
      }
    finally java.nio.file.Files.delete(path)
  }

  test("a forced unavailable attention launch is refused during model construction") {
    val backend = new scallama.backend.CpuBackend():
      owner =>
      override private[scallama] lazy val encoderOps: scallama.backend.EncoderOps[Buf, Weight] = new scallama.backend.EncoderOps[Buf, Weight]:
        private val reference = scallama.backend.EncoderOps.reference(owner)
        export reference.{attention, activateProduct, budget, matmul, pool, postNorm, prepare, scratch, splitRotary}
        override def bindAttention(heads: Int, width: Int, scale: Float): Attend =
          EncoderAttention.grouped(Some(EncoderAttention.Route.Grouped), Set(32, 64)(width))
          super.bindAttention(heads, width, scale)
    val path = java.nio.file.Files.createTempFile("encoder-route-load", ".gguf")
    try
      scallama.TinyEncoder.write(path)
      val error = intercept[IllegalArgumentException] {
        scala.util.Using.resource(new Engine("encoder", scallama.gguf.GgufFile.open(path), _ => None, None,
          EngineOptions(), Some(() => backend)))(_ => ())
      }
      assert(error.getMessage.contains("grouped"))
    finally java.nio.file.Files.delete(path)
  }

  test("clean reclaim reuses the completed readback; growth and unfinished work still synchronize") {
    val syncs = new java.util.concurrent.atomic.AtomicInteger()
    val driver = new Blocks(4 * granule):
      override def synchronize(): Unit = { syncs.incrementAndGet(); () }
    val shared = new EncoderMemory
    val encoder = DeviceMemory(driver)
    val decoder = DeviceMemory(driver, Some(shared))
    val operand = encoder.scratch(replace = true)
    val workspace = EncoderWorkspace(encoder, () => operand.discard(), Some(shared))
    val layout = EncoderLayout(8, 1, 32, 64, false)
    scala.util.Using.resource(shared.lend(workspace)) { _ =>
      workspace.use(layout)(_ => operand(64))
      val block = decoder.alloc(4 * granule)
      assertEquals(syncs.get(), 0)
      decoder.release(block)
      workspace.use(layout)(_ => operand(64))
      val before = syncs.get()
      workspace.use(layout)(_ => operand(128))
      assert(syncs.get() > before)
      val grown = syncs.get()
      intercept[IllegalArgumentException](workspace.use(layout)(_ => throw IllegalArgumentException("unfinished")))
      assertEquals(syncs.get() - grown, 2)
    }
    encoder.release()
    decoder.release()
  }

  test("unrelated driver errors do not disable a packaged image encoder") {
    val fault = CudaError.driver("cuMemAlloc", "CUDA_ERROR_INVALID_VALUE", 1)
    val short = CudaError.driver("cuMemAlloc", "CUDA_ERROR_OUT_OF_MEMORY", 2)
    assert(scallama.EngineLoader.refusedByCard(IllegalArgumentException("image", short)))
    assert(!scallama.EngineLoader.refusedByCard(fault))
    short.addSuppressed(CudaError("device lost", terminal = true))
    assert(!scallama.EngineLoader.refusedByCard(short))
  }

  test("a footprint over budget or a split blocked by media permits text alone") {
    scallama.model.SlidingWindowFixture.modelFile(9, everywhere = true) { file =>
      import scallama.model.DenseRequest
      val request = DenseRequest(file, scallama.model.ModelConfig.fromGguf(file), 4, 32, 1,
        media = true, overrides = DenseRequest.Overrides(forced = Some(1)))
      val arena = DeviceMemory(Blocks())
      def refusal(bytes: Long, plan: scallama.model.DenseRequest = request) = intercept[CudaError] {
        scallama.DenseLoading.opening(None)(Fits(arena, Footprint(Nil, bytes, Nil, 32), Some(plan)))
      }
      try
        val large = refusal(2 * fourGiB, request.copy(media = false, overrides = DenseRequest.Overrides(forced = Some(0))))
        assert(large.getMessage.startsWith("The model does not fit this GPU"))
        assert(!scallama.DenseLoading.shortage(large))
        assert(scallama.EngineLoader.refusedByCard(large))
        large.addSuppressed(IllegalStateException("release"))
        assert(!scallama.EngineLoader.refusedByCard(large))
        val split = refusal(1)
        assert(!scallama.DenseLoading.shortage(split))
        assert(scallama.EngineLoader.refusedByCard(split))
        assert(!scallama.EngineLoader.refusedByCard(refusal(1, request.copy(predictionMode = DenseRequest.Prediction.Assistant))))
      finally arena.release()
    }
  }
