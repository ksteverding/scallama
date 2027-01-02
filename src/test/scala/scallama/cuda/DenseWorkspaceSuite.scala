package scallama.cuda

import java.lang.foreign.MemorySegment
import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import scala.collection.mutable
import scala.util.Using
import scallama.*
import scallama.Fixtures.ok
import scallama.backend.{CpuBackend, Footprint, KvLayer, KvLayout, KvPages, Span}
import scallama.gguf.{GgmlType, GgufFile, TensorInfo}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import scallama.model.*

class DenseWorkspaceSuite extends CardSuite with DeviceBlocksFixture:
  import DenseWorkspace.Operand.*

  test("reading a ring checks the size of one plane"):
    intercept[ArithmeticException](CacheStorage.ringBytes(1 << 30, 1L << 34))

  test("workspace padding cannot wrap"):
    intercept[ArithmeticException](DenseWorkspace.aligned(Long.MaxValue))

  test("a split counts all slots of the host cache before fitting"):
    val layout = KvLayout.dense(1 << 30, Seq(1 << 30))
    intercept[ArithmeticException](DenseBudget.hostCache(layout, 2, 1, scallama.backend.KvCacheType.Native))

  test("dropping pinned layers frees siblings and retains the failed page for close") {
    val live = mutable.Set.empty[MemorySegment]
    val fault = CudaError("injected pinned free failure")
    val io = new DenseTransfer.Channel:
      private var failFirst = true
      def pin(bytes: Long): MemorySegment =
        val page = MemorySegment.ofArray(new Array[Byte](bytes.toInt))
        live += page
        page
      def free(page: MemorySegment): Unit =
        if failFirst then
          failFirst = false
          throw fault // This free did not release the page and can safely be retried.
        assert(live.remove(page), "page freed twice")
      def follow(): Unit = ()
      def upload(page: MemorySegment, independent: Boolean): Unit = ()
      def depend(): Unit = ()
      def finish(): Unit = ()
      def close(): Unit = ()
    val weight = TensorInfo("weight", IArray(1), GgmlType.F32, MemorySegment.ofArray(Array(1f)))
    Using.resource(new DenseTransfer(io, Vector.fill(2)(Seq(weight)))) { transfer =>
      transfer.keep(Set(0, 1))
      assertEquals(live.size, 2)
      assert(intercept[CudaError](transfer.keep(Set.empty)) eq fault)
      assertEquals(live.size, 1)
    }
    assert(live.isEmpty, "close lost the page whose free failed")
  }

  test("a descriptor belongs to one allocation even if the driver reuses its address and size") {
    val writes = mutable.ArrayBuffer.empty[DevPtr]
    val driver = new Blocks():
      override def upload(dst: DevPtr, src: Array[Long] | Array[Int] | Array[Double]): Unit = writes += dst: Unit
    val arena = DeviceMemory(driver)
    try
      val storage = arena.scratch(replace = true)
      val rows = DeviceRows[Int](driver, storage, 1)
      def place() = rows(List(3))(i => Iterator(i.toLong))
      val first = place()
      arena.settle()
      driver.next = first.address
      assertEquals(place(), first)
      assertEquals(place(), first)
      assertEquals(writes.toList, List(first, first))
    finally arena.release()
  }

  test("rows and rotary positions upload once per temporary buffer and again in the next pass") {
    import scallama.backend.{AxisPositions, RopePairing, Rotation}
    val writes = mutable.ArrayBuffer.empty[DevPtr]
    val driver = new Blocks():
      override def upload(dst: DevPtr, src: Array[Long] | Array[Int] | Array[Double]): Unit = writes += dst: Unit
    val arena = DeviceMemory(driver)
    try
      val positions = arena.scratch(replace = true)
      val rotation = CudaRotation(driver, arena, positions)
      val rows = DeviceRows[Int](driver, arena.scratch(), 1)
      val phases = Rotation(Array(1.0, 0.5), RopePairing.SplitHalf, Some(AxisPositions(Array(5, 6, 7), Array(0, 1))))
      def place() = rotation(phases, Span(0, 1, 0), 4).at
      def arrange() = rows(List(1))(i => Iterator(i.toLong))
      for pass <- 1 to 2 do
        arena.trialScratch {
          val at = place()
          val input = arrange()
          assertEquals(place(), at)
          assertEquals(arrange(), input)
        }
        assertEquals(positions.capacity, 0L)
        // Two constant tables live for the model. The others are local to this pass.
        assertEquals(writes.size, 2 + 2 * pass)
    finally arena.release()
  }

  test("a descriptor used in a load trial is uploaded again after admission grows its block") {
    val uploads = scala.collection.mutable.ArrayBuffer.empty[DevPtr]
    val driver = new Blocks():
      override def upload(dst: DevPtr, src: Array[Long] | Array[Int] | Array[Double]): Unit = uploads += dst: Unit
    val arena = DeviceMemory(driver)
    val work = DenseWorkspace(arena)
    val descriptors = DeviceRows[Int](driver, work(PagedRows), 2)
    def put() = descriptors(List(1))(i => Iterator(i.toLong, 0L))
    val earlier = put()
    work.acquire(Map(PagedRows -> granule))
    val serving = put()
    assertEquals(put(), serving)
    assertEquals(uploads.toList, List(earlier, serving))
    arena.release()
  }

  test("a split serves 5748 tokens then fills both 8192-token slots after the remaining device memory is taken") {
    val context = 8192
    SlidingWindowFixture.modelFile(19, trained = context, everywhere = true, assistant = true) { file =>
      val driver = Blocks()
      val arena = DeviceMemory(driver)
      val placement = DensePlacement(2, CpuBackend(), None, "split", hostRoom = _ => true)
      val written = scala.collection.mutable.Map.empty[CpuBackend.Kv, Int]
      val gpu = new CpuBackend():
        override private[scallama] def densePlacement(f: GgufFile) = Some(placement)
        override def kvStore(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf): Unit =
          written(cache) = written.getOrElse(cache, 0).max(span.pos0 + span.n)
          super.kvStore(cache, layer, span, k, v)
        override def kvCache(layout: KvLayout): KvCache =
          val _ = arena.alloc(kvCacheBytes(layout))
          super.kvCache(layout)
      val model = Transformer(gpu, file, 128)
      val tokenizer = Tokenizer.fromGguf(file)
      val inbox = LinkedBlockingQueue[Command]()
      val metrics = Metrics()
      val scheduler = Scheduler(model, None, None, None, None, EngineOptions(contextSize = context, parallel = 2),
        false, metrics, Set.empty, inbox)
      val pressure = driver.alloc(driver.memory.free)
      val ready = driver.live.toMap
      def job(length: Int, seed: Int) = Job(CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, 1, pastEnd = true),
        Encoded(Input.tokens(SlidingWindowFixture.tokens(length, seed)), Nil), _ => (), metrics, tokenizer)
      val first = job(5748, 1)
      val both = Seq(job(context, 2), job(context, 3))
      first.result.whenComplete((_, _) => both.foreach(j => inbox.put(Command.Generate(j))))
      CompletableFuture.allOf(both.map(_.result)*).whenComplete((_, _) => inbox.put(Command.Shutdown))
      inbox.put(Command.Generate(first))
      scheduler.run()
      assertEquals(first.result.join().ok.completionTokens, 1)
      for j <- both do
        val result = j.result.join().ok
        assertEquals(result.promptTokens, context)
        assertEquals(result.finish, FinishReason.Context)
      assertEquals(metrics.occupancy.slotsCreated, 2)
      assertEquals(written.values.toList.sorted, List(context, context))
      assertEquals(driver.live.toMap, ready)
      driver.free(pressure)
      arena.release()
    }
  }

  test("a 5748-token packed prefill and independent full slots reuse the admitted blocks with zero free bytes") {
    val driver = Blocks(4L << 30)
    val arena = DeviceMemory(driver)
    val workspace = DenseWorkspace(arena)
    val context = 8192
    val width = 2048
    val slots = 2
    val pageBytes = KvPages.BlockSize * 2L * scallama.backend.KvCacheType.q8RowBytes(width)
    val model = DenseWorkspace.combine(
      Map(Temporary -> (2L * 4608 * 36864)),
      DenseWorkspace.reads(KvLayer(width, context, Int.MaxValue), context, 128, true, true, 2),
      DenseWorkspace.attention(128, slots, context, 32, 128, false, true, true, DenseWorkspace.fused(128, 32, 16, 128, false, 16, 32, 128), 0))
    workspace.acquire(model)
    arena.pagePool.reserve(pageBytes, context, slots)
    val pressure = driver.alloc(driver.memory.free)
    val ready = driver.live.toMap
    def pages(n: Int) = Vector.fill(Math.ceilDiv(n, KvPages.BlockSize))(arena.pagePool.acquire(pageBytes))
    val prompt = pages(5748)
    for n <- 1 to 5748 by 128 do
      workspace(Joined)(CacheStorage.workspaceBytes(n * width * 2L))
      workspace(RawPages)(CacheStorage.workspaceBytes(n * scallama.backend.KvCacheType.q8RowBytes(width)))
    workspace(Temporary)(2L * 4608 * 36864)
    prompt.foreach(arena.pagePool.give)
    assert(!arena.pagePool.drain())
    val full = Vector.fill(slots)(pages(context)).flatten
    assertEquals(full.distinct.size, slots * context / KvPages.BlockSize)
    assertEquals(driver.live.toMap, ready)
    full.foreach(arena.pagePool.give)
    driver.free(pressure)
    arena.release()
    assert(driver.live.isEmpty)
  }

  test("the 24 GB llama3.3:70b ledger keeps 42 card layers at 8192 by reducing the chunk to 128") {
    // Recorded with 42 Q8 layers: 24.121 GB free, 0.029 GB unassigned at 256 rows.
    // The widest decoded FFN and its half input are already in that ledger.
    val context = 8192
    val layer = KvLayer(1024, context, Int.MaxValue)
    def extra(rows: Int) =
      val products = Map(Temporary -> (8192L * 28672 * 2), HalfInput -> (2L * rows * 28672))
      val plan = DenseWorkspace.combine(products, DenseWorkspace.reads(layer, context, rows, true, false, 2),
        DenseWorkspace.attention(rows, 1, context, 64, 128, false, true, true, DenseWorkspace.fused(rows, 64, 8, 128, false, 16, 32, 128), 32L * 64 * 130 * 4),
        Map(Top -> TopRows.workspace(128256, Transformer.MaxLogitRows)))
      DenseWorkspace.bytes(plan, granule) - DenseWorkspace.bytes(products, granule)
    // These permanent activation arrays alone shrink by 60 MiB across this step.
    val widths = Seq(4 * 8192, 8192, 8192, 8192, 8192, 1024, 1024, 28672, 28672)
    def activations(rows: Int) = DenseBudget.buffers(widths.map(4L * rows * _), granule)
    val slack = 29000000L
    assert(extra(256) > slack)
    assert(extra(128) <= slack + activations(256) - activations(128))
  }

  test("qwen3:235b still spends its 24 GB card budget on expert tiers") {
    SlidingWindowFixture.modelFile(3, routedFirst = true, everywhere = true) { file =>
      val r = DenseRequest(file, ModelConfig.fromGguf(file), 256, 8192, 1)
      assertEquals(Fits.placement(None, Some(r)), Right(None))
      assert(r.obstacle.exists(_.contains("expert placement")))
    }
    // Rounded figures of a run on an RTX 4090: free 17.9 GB, outstanding KV
    // 0.79 GB, stage 1.57 GB. Two expert sizes share the remaining bytes.
    val blocks = 4096L * 1536 / 256
    val expertBytes = Seq(144, 210).map(down => blocks * (2 * 144 + down))
    val stage = expertBytes.max * 128
    // Each pool rounds down by less than one expert, for any layer mix.
    for heavier <- 1 until 94 do
      val sizes = expertBytes.zip(Seq(94 - heavier, heavier)).map((b, n) => ExpertPools.Size(b, n * 128, 8))
      val plan = ExpertPools.partial(sizes, stage, 17900000000L, 790000000L, None)
      val resident = sizes.zip(plan.slots).map((s, n) => s.bytes * n).sum
      assertEquals(plan.staging, stage)
      val room = 17900000000L - 790000000L - Footprint.ScratchReserve - stage
      assert(resident <= room && resident > room - expertBytes.sum, clues(resident, room))
      assert(resident > 13.90e9 && resident < 14.0e9)
  }

  test("native verifier spans include the pending token and clip at the batch and serving context") {
    SlidingWindowFixture.modelFile(7, everywhere = true) { file =>
      val r = DenseRequest(file, ModelConfig.fromGguf(file), 128, 64, 1, draft = Some(file), drafting = DenseRequest.Drafting(limit = 31))
      assertEquals(r.attentionRows(64), 32)
      assertEquals(r.copy(batch = 16).attentionRows(64), 16)
      assertEquals(r.attentionRows(7), 7)
      assertEquals(r.unpaired.attentionRows(64), 1)
    }
  }

  test("a recurrent table survives position changes and is uploaded again when a slot moves") {
    val writes = mutable.ArrayBuffer.empty[DevPtr]
    val driver = new Blocks():
      override def upload(dst: DevPtr, src: Array[Long] | Array[Int] | Array[Double]): Unit = writes += dst: Unit
    val arena = DeviceMemory(driver)
    try
      val rows = DeviceRows[Recurrent.Run](driver, arena.scratch(cached = true), 4)
      val state = Recurrent.State(DevPtr(4), DevPtr(8), 4L, 4L, 1)
      def step(pos: Int, row: Int, s: Recurrent.State = state): DevPtr =
        rows(Seq(Recurrent.Run(s, Span(row, 1, pos))))(_.words)
      val at = step(0, 0)
      assertEquals(step(1, 0), at)
      assertEquals(writes.toList, List(at))
      assertEquals(step(2, 1), at)
      assertEquals(step(3, 1, state.copy(inputs = DevPtr(12))), at)
      assertEquals(writes.toList, List(at, at, at))
    finally arena.release()
  }

  test("a real device row descriptor cannot grow after split readiness while ordinary scratch can") {
    for split <- Seq(false, true) do
      val driver = new Blocks():
        override def upload(dst: DevPtr, src: Array[Long] | Array[Int] | Array[Double]): Unit = ()
      val arena = DeviceMemory(driver)
      val rows = DeviceRows[Int](driver, arena.scratch(), 3)
      def upload(n: Int) = rows(0 until n)(i => Iterator.fill(3)(i.toLong))
      upload(1)
      arena.ready(split)
      if split then
        val e = intercept[IllegalStateException](upload(32))
        assert(e.getMessage.contains("after readiness"), e.getMessage)
        assert(intercept[IllegalStateException](arena.checkReady()) eq e)
      else upload(32)
      arena.release()
  }

  test("outside tests a ready split that allocates after all says so once and goes on") {
    val driver = new Blocks():
      override def upload(dst: DevPtr, src: Array[Long] | Array[Int] | Array[Double]): Unit = ()
    val arena = DeviceMemory(driver)
    val rows = DeviceRows[Int](driver, arena.scratch(), 3)
    def upload(n: Int) = rows(0 until n)(i => Iterator.fill(3)(i.toLong))
    upload(1)
    val told = scala.collection.mutable.ArrayBuffer.empty[String]
    arena.ready(false, told += _)
    upload(32)
    upload(256)
    arena.checkReady()
    assertEquals(told.size, 1, told)
    assert(told.head.contains("after it was ready"), told.head)
    arena.release()
  }

  test("the readiness snapshot also detects bytes acquired outside the arena") {
    val driver = Blocks()
    val arena = DeviceMemory(driver)
    arena.ready(true)
    val module = driver.alloc(1)
    val error = intercept[IllegalStateException](arena.checkReady())
    assert(error.getMessage.contains(s"$granule bytes after readiness"), error.getMessage)
    driver.free(module)
    assert(intercept[IllegalStateException](arena.checkReady()) eq error)
  }

  test("exact attention budgets double score storage, chunked unless a single row exceeds the target") {
    def temporary(rows: Int, positions: Int) =
      DenseWorkspace.attention(rows, 1, positions, 16, 128, exact = true, once = false,
        blas = false, fusedBytes = 0L, q8Partials = 0L)(Temporary)
    assertEquals(temporary(5, 128), CacheStorage.bucket(5L * 16 * 128 * 8))
    assertEquals(temporary(512, 32768), Attention.ScoreBudgetBytes)
    assertEquals(temporary(2, 1 << 22), 512L << 20)
  }

  test("split readiness checks this process even when another process changes device usage") {
    class Metered extends Blocks():
      var elsewhere = 2 * granule
      def processBytes: Option[Long] = Some(live.values.sum)
      override def memory =
        val own = super.memory
        own.copy(free = own.free - elsewhere)
    val driver = Metered()
    val arena = DeviceMemory(driver)
    arena.ready(true, process = () => driver.processBytes)
    driver.elsewhere = 4 * granule
    arena.checkReady()
    // A library allocation can also coincide with another process releasing memory.
    val module = driver.alloc(1)
    driver.elsewhere = 0L
    val error = intercept[IllegalStateException](arena.checkReady())
    assert(error.getMessage.contains(s"$granule bytes after readiness"), error.getMessage)
    driver.free(module)
  }

  test("a missing process reading falls back to free memory at both ends of the comparison") {
    class Metered extends Blocks():
      var reporting = true
      def processBytes: Option[Long] = Option.when(reporting)(live.values.sum)
    for initial <- Seq(false, true) do
      val driver = Metered()
      val arena = DeviceMemory(driver)
      driver.reporting = initial
      arena.ready(true, process = () => driver.processBytes)
      driver.reporting = !initial
      arena.checkReady()
      val module = driver.alloc(1)
      val error = intercept[IllegalStateException](arena.checkReady())
      assert(error.getMessage.contains(s"$granule bytes after readiness"), error.getMessage)
      driver.free(module)
  }

  test("the driver accounts for an allocation made outside the split arena") {
    assume(Fixtures.ownDeviceMemory, Fixtures.SharedMemoryReason)
    Using.Manager { use =>
      val driver = use(Driver())
      val arena = DeviceMemory(driver)
      val meter = Nvml.meter(driver).map(m => use(m))
      def reading = meter.flatMap(_.processBytes)
      val before = reading
      arena.ready(true, process = () => reading)
      driver.temporary { alloc =>
        val _ = alloc(16 * mib)
        before.foreach { bytes =>
          assert(reading.exists(_ > bytes), clues(bytes, reading))
        }
        intercept[IllegalStateException](arena.checkReady())
      }
    }.get
  }

  test("the plan for a split counts the draft model's cache on the card once for each slot") {
    import scallama.backend.KvCacheType
    assume(Fixtures.hasCuda, "requires CUDA")
    SlidingWindowFixture.modelFile(31, everywhere = true, family = "llama") { file =>
      val c = ModelConfig.fromGguf(file)
      val (batch, positions, free) = (32, 64, 1L << 30)
      DeviceBudget().withBackend { gpu =>
        def planned(slots: Int, draft: Option[GgufFile]): Long =
          val request = DenseRequest(file, c, batch, positions, slots, draft = draft, overrides = DenseRequest.Overrides(forced = Some(1)))
          DenseSize(request, gpu.setup.kernels, gpu.arena, false, KvCacheType.Native, KvCacheType.Native, DenseBudget.hostSnapshot).choose(free, None).toOption.get.device
        def drafting(slots: Int) = planned(slots, Some(file)) - planned(slots, None)
        val needs = DeviceNeeds(file, None, c, batch, c.trainedContext, _ * 2L)
        def caches(slots: Int) = DraftPlacement.cache(needs, positions, slots, gpu.arena.granule)
        // A few row descriptors that the plain plan adds for two more slots are there for the draft's passes already.
        val (more, two) = (drafting(4) - drafting(2), caches(4) - caches(2))
        assert(more > two / 2 && more <= two, clues(more, two))
      }
    }
  }

  test("a shared physical budget charges both halves of a split and their growing context") {
    import scallama.backend.KvCacheType
    assume(Fixtures.hasCuda && Fixtures.quantized.isDefined, "needs the CUDA kernels and a dense checkpoint")
    val file = Fixtures.quantized.get
    val request = DenseRequest(file, ModelConfig.fromGguf(file), 8, 512, 2, overrides = DenseRequest.Overrides(forced = Some(2)))
    val roomy = DenseBudget.HostRoom(scallama.backend.HeapMemory.Heap(fourGiB, fourGiB, () => false), Some(2 * fourGiB))
    Using.resource(CudaBackend()) { gpu =>
      def size(room: DenseBudget.HostRoom) =
        DenseSize(request, gpu.setup.kernels, gpu.arena, false, KvCacheType.Native, KvCacheType.Native, room)
      val separate = size(roomy)
      val split = separate.choose(fourGiB, Some(true)).toOption.get
      val both = split.device + separate.hostNeed(split, request.positions)
      def sharing(bytes: Long) = size(roomy.copy(shared = Some(DenseBudget.Shared(bytes, 0))))
      val just = sharing(both)
      assert(separate.fitsHost(split).isRight)
      assert(just.fitsHost(split).isRight)
      assert(sharing(both - 1).fitsHost(split).isLeft)
      assertEquals(just.context(split, both), request.positions)
      assertEquals(just.residualRows(split, request.positions, both), 4 * request.batch)
      assert(separate.context(split, fourGiB) > request.positions)
    }
  }
