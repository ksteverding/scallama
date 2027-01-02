package scallama.cuda

import scallama.backend.{CpuAttention, HeapMemory}
import scallama.backend.TrialConditions.Result
import scallama.cpu.{DenseLayout, DenseTimes, DenseTrial, ExpertTrial}
import scallama.cpu.DenseLayout.{Prepared, Q8}
import scallama.gguf.GgmlType
import scallama.model.{DenseRequest, ModelConfig, SlidingWindowFixture, Transformer}

class DenseBudgetSuite extends munit.FunSuite:
  private def heapRoom(need: Long, room: DenseBudget.HostRoom): Either[String, Unit] =
    DenseBudget.heapShortage(need, room).toLeft(()).left.map(_.message)

  private val page = 1L << 20
  private val weights = Seq(96 * page, 48 * page)
  private val layer = DenseBudget.Layer(weights, weights.sum, 13 * page, 24 * page, true)
  private val layers = Vector.fill(6)(layer)
  private def kv(first: Int): Long = layers.drop(first).map(_.cache).sum
  private val globals = Seq(130 * page)
  private val scratch = 33 * page
  private val footprint = DenseBudget.Footprint(layers, globals, scratch, hostScratch = 0, page = page)
  private def needed(count: Int) = DenseBudget.allocated(globals ++ layers.drop(count).flatMap(_.weights), page) + scratch + kv(count)

  test("the staged residual uses only spare driver pages and host bytes after reserving the context") {
    def rows(spareCard: Long, spareHost: Long, context: Int = 80) =
      DenseBudget.residualRows(4, context, 8, 1024, spareCard)((_, host) => host <= spareHost)
    // Sixteen ordinary rows occupy half a driver page, with exactly 32 bytes per extra host row.
    assertEquals(rows(0, 0), 16)
    assertEquals(rows(1023, 4096), 32)
    assertEquals(rows(1024, 4096), 64)
    assertEquals(rows(2048, 32 * 25 - 1), 40)
    assertEquals(rows(2048, 4096, 73), 73)
    def shared(bytes: Long) = DenseBudget.residualRows(4, 80, 8, 1024, bytes)(_ + _ <= bytes)
    // Row 33 needs another page alongside 17 additional host rows.
    assertEquals(shared(1024 + 17 * 32 - 1), 32)
    assertEquals(shared(1024 + 17 * 32), 33)
  }

  test("library code is reserved for every handle") {
    assertEquals(DenseBudget.libraryAllowance(blas = true), Cublas.LibraryCodeAllowance)
    assertEquals(DenseBudget.libraryAllowance(blas = false), 0L)
    assert(Cublas.LibraryCodeAllowance >= (2L << 20), "the measured late load is one 2 MiB granule")
  }

  test("the split activation ledger covers the actual model buffers at either driver granule") {
    SlidingWindowFixture.modelFile(31, everywhere = true, family = "llama") { file =>
      for n <- Seq(4, 32, 128) do
        val sizes = scala.collection.mutable.ArrayBuffer.empty[Long]
        val cpu = new scallama.backend.CpuBackend():
          override def alloc(elems: Int): Buf =
            sizes += 4L * elems
            super.alloc(elems)
        val model = Transformer(cpu, file, maxBatch = n)
        assertEquals(sizes.count(_ == 4L), 1)
        val verifiedStates = 4L * Transformer.MaxLogitRows * model.config.dim
        for unit <- Seq(1L, 2L << 20) do
          val resident = (sizes.toVector :+ verifiedStates).map(b => Math.ceilDiv(b, unit) * unit).sum
          assertEquals(DenseBudget.activations(file, model.config, n, unit), resident)
        cpu.close()
    }
  }

  test("the heap of a split holds what the processor's layers hand on and what its attention works in, both at once") {
    SlidingWindowFixture.modelFile(31, independent = true) { file =>
      val config = ModelConfig.fromGguf(file)
      for batch <- Seq(4, 32) do
        val handed = DenseBudget.activations(file, config, batch, 1)
        val worked = CpuAttention.scratchBytes(config.attention.map(_.headDim).max, config.heads, batch)
        assert(DenseBudget.fixedHeap(DenseRequest(file, config, batch, 64, 1), None) >= handed + worked, clues(batch, handed, worked))
    }
  }

  test("host KV cannot spend the heap needed to encode the first split image") {
    SlidingWindowFixture.modelFile(31, family = "gemma3", independent = true) { target =>
      SlidingWindowFixture.gemmaProjector { projector =>
        val config = ModelConfig.fromGguf(target)
        val text = DenseRequest(target, config, 4, 64, 1)
        val tower = scallama.vision.Gemma3Vision(projector)
        val image = text.copy(image = DenseRequest.Image(tower.frameFloor, tower.encodingHeap))
        val states = 4L * (tower.side / tower.patch) * (tower.side / tower.patch) * tower.width
        val pooled = 4L * tower.frameFloor * (tower.width + config.dim)
        assert(image.imageHeap >= states + pooled)
        val kv = DenseBudget.hostCache(scallama.backend.KvLayout.dense(64, Seq(config.dim)), 1, 64, scallama.backend.KvCacheType.Native)
        val free = DenseBudget.fixedHeap(text, None) + kv
        val room = DenseBudget.HostRoom(HeapMemory.Heap(free, free, () => false), None)
        assert(heapRoom(DenseBudget.fixedHeap(text, None) + kv, room).isRight)
        assert(heapRoom(DenseBudget.fixedHeap(image, None) + kv, room).isLeft)
      }
    }
  }

  test("projected embedding states allocate their own width on the device") {
    for declared <- Seq(true, false) do
      val width = if declared then 7 else SlidingWindowFixture.dim
      SlidingWindowFixture.modelFile(32, everywhere = true, family = "llama", projection = Some(width), declareWidth = declared) { file =>
        val sizes = scala.collection.mutable.ArrayBuffer.empty[Long]
        val cpu = new scallama.backend.CpuBackend():
          override def alloc(elems: Int): Buf =
            sizes += 4L * elems
            super.alloc(elems)
        val batch = 4
        val model = Transformer(cpu, file, batch)
        val session = model.newSession(64)
        val states = session.states(scallama.model.Input.tokens(Array(2, 3)), projected = true)
        assertEquals(states.length, 2 * width)
        session.evalEach(Array.fill(Transformer.MaxLogitRows)(3))
        for unit <- Seq(1L, 2L << 20) do
          assertEquals(DenseBudget.activations(file, model.config, batch, unit), DenseBudget.buffers(sizes.toVector, unit))
        session.release()
        cpu.close()
      }
  }

  // The card caches of gemma2:27b split as it was on a 24 GB card: 36 layers of 16 key heads of
  // 128, a window of 4,096 in every second one, a context of 8,192 read in batches of 512.
  private def cardLayers(positions: Int, batch: Int) =
    scallama.backend.KvLayout.windowed(positions, Vector.fill(36)(2048), Vector.tabulate(36)(l => if l % 2 == 0 then 4096 else Int.MaxValue))(_ => batch).layers

  test("what attention takes beside the card's caches to read them is priced by the sizes it asks for") {
    val layers = cardLayers(8192, 512)
    def reads(q8: Boolean, shared: Boolean, context: Int = 8192): Long =
      DenseWorkspace.bytes(DenseWorkspace.combine(cardLayers(context, 512).map(l =>
        DenseWorkspace.reads(l, context, 512, q8, shared, 2))*), page)
    val gathered = CacheStorage.workspaceBytes(8192L * 2048 * 2)
    assertEquals(reads(true, false), gathered)
    assertEquals(reads(true, true), gathered + CacheStorage.workspaceBytes(8192L * scallama.backend.KvCacheType.q8RowBytes(2048)))
    assertEquals(reads(false, false), DenseBudget.buffers(Seq(CacheStorage.ringBytes(layers.head.capacity, 4096)), page))
    assertEquals(reads(false, false, 2048), 0L)

  }

  test("a split that fits the card with its caches alone does not pass when reading them does not fit") {
    // All the card has is what two layers on the processor leave the others to need.
    val free = footprint.choose(Long.MaxValue, kv(_), Some(2), Some(false)).map(_.device).getOrElse(fail("no split"))
    def count(reads: Long) = footprint.choose(free, kv(_) + reads, None, Some(false)).map(_.count)
    assertEquals(count(0), Right(2))
    assertEquals(count(page), Right(3))
    // And the context an automatic choice may grow to stops where caches and their reads fill what is spare.
    def context(spare: Long, reads: Int => Long) = DenseBudget.largestContext(4096, 16384)(n => 1000L * (n - 4096) + reads(n) <= spare)
    assertEquals(context(4096 * 1000L, _ => 0L), 8192)
    assertEquals(context(4096 * 1000L, n => 500L * (n - 4096)), 4096 + 2730)
  }

  test("host admission includes the old and new planes of the one slot growing rings") {
    import scallama.backend.{KvCacheType, KvLayout}
    val full = KvLayout.windowed(8192, Vector(16, 32, 64), Vector(256, Int.MaxValue, Int.MaxValue))(_ => 64).keeping(_ < 2)
    val older = KvLayout.windowed(8191, Vector(16, 32, 64), Vector(256, Int.MaxValue, Int.MaxValue))(_ => 64).keeping(_ < 2)
    val cpu = scallama.backend.CpuBackend()
    assertEquals(DenseBudget.hostCache(full, 3, 64, KvCacheType.Native), 3 * cpu.kvCacheBytes(full) + cpu.kvCacheBytes(older))
    assertEquals(DenseBudget.hostCache(full, 3, 8192, KvCacheType.Native), 3 * cpu.kvCacheBytes(full))
  }

  test("only a refused or explicitly split dense target enters placement") {
    SlidingWindowFixture.modelFile(9, everywhere = true) { file =>
      val r = DenseRequest(file, ModelConfig.fromGguf(file), 4, 32, 1)
      val refusal = Some("The model does not fit this GPU.")
      assertEquals(DenseBudget.batches(1024, true, 256), Seq(1024, 512, 256))
      assertEquals(DenseBudget.batches(1024, true, 384), Seq(1024, 512, 384))
      assert(Fits.placement(refusal, Some(r.copy(image = DenseRequest.Image(rows = 5)))).left.toOption.exists(_.contains("one image needs 5 rows")))
      assertEquals(Fits.placement(None, Some(r)), Right(None))
      assertEquals(Fits.placement(refusal, Some(r)), Right(Some(r)))
      assertEquals(Fits.placement(refusal, Some(r.copy(overrides = DenseRequest.Overrides(forced = Some(0))))), Left(refusal.get))
      val forced = r.copy(overrides = DenseRequest.Overrides(forced = Some(2)))
      assertEquals(Fits.placement(None, Some(forced)), Right(Some(forced)))
      assert(Fits.placement(refusal, Some(r.copy(media = true))).left.toOption.exists(s => s.startsWith(refusal.get) && s.contains("media encoder")))
    }
    SlidingWindowFixture.modelFile(10) { file =>
      val r = DenseRequest(file, ModelConfig.fromGguf(file), 4, 32, 1)
      assert(r.obstacle.exists(_.contains("borrow")))
    }
  }

  test("a split that stages nothing is priced without the staging a staged one reserves") {
    val staging = 5 * page
    val plain = layers.map(_.copy(canStage = false))
    val alone = footprint.copy(layers = plain).choose(Long.MaxValue, kv, Some(2), None).toOption.get
    // Priced with staging, two layers on the processor no longer fit what they need without it.
    val priced = footprint.copy(layers = plain).choose(alone.device, kv(_) + staging, None, None).toOption.get
    assert(priced.count > 2, priced)
    val fitted = footprint.copy(layers = plain).choose(alone.device, kv(_) + staging, None, None, unstaged = Some(kv)).toOption.get
    assertEquals((fitted.count, fitted.stage, fitted.device), (2, 0L, alone.device))
  }

  test("the smallest host prefix leaves scratch and resident KV, pricing the boundary slot once") {
    val free = needed(3)
    val picked = footprint.copy(hostScratch = 17).choose(free, kv, None, None).toOption.get
    assertEquals(picked.count, 3)
    assert(picked.stage >= weights.sum)
    assert(picked.device <= free && needed(2) > free)
    assertEquals(picked.host, 17L + 3 * (layer.host + layer.hostCache))
    assertEquals(picked.extra, needed(0) - free)
    assertEquals(picked.weights, globals.sum + 3 * weights.sum)
  }

  test("a draft reservation moves the boundary, and a forced count must still fit") {
    val free = needed(3)
    val before = footprint.choose(free, kv, None, Some(false)).toOption.get
    val after = footprint.copy(fixed = scratch + weights.sum).choose(free, kv, None, Some(false)).toOption.get
    assertEquals(after.count, before.count + 1)
    val retry = footprint.choose(free, kv, None, None, minimum = 5).toOption.get
    assertEquals(retry.count, 5)
    assert(footprint.choose(free, kv, Some(1), None).isLeft)
    assert(footprint.choose(scratch, kv, None, None).isLeft)
    assert(DenseBudget.hostRoom(before.host, Some(before.host - 1)).left.toOption.get.contains("host RAM"))
    assert(DenseBudget.hostRoom(before.host, Some(before.host)).isRight)
  }

  test("the minimum processor geometry can need a separate candidate for the staging block") {
    val big = layers.updated(0, layer.copy(weights = Seq(600 * page)))
    val picked = footprint.copy(layers = big).choose(needed(2), kv, None, None).toOption.get
    assertEquals(picked.count, 2)
    assertEquals(picked.stage, 0L)
    assertEquals(footprint.copy(layers = layers.map(_.copy(canStage = false))).choose(needed(2), kv, None, None).toOption.get.stage, 0L)
  }

  test("heap admission retries a short reading once across dense placement candidates") {
    var used = 5970000000L
    var collections = 0
    val heap = HeapMemory.Heap(6000000000L, 6000000000L - used, () => {
      collections += 1
      used = 3590000000L
      true
    })
    val room = DenseBudget.HostRoom(heap, Some(31000000000L))
    assert(heapRoom(30000000L, room).isRight)
    assertEquals(collections, 0)
    assert(heapRoom(50000000L, room).isRight)
    val why = heapRoom(4150000000L, room).swap.toOption.get
    Seq("JVM heap limit", "2.41 GB free", "4.15 GB of KV", "31.00 GB available", "SCALLAMA_HEAP=10g", "default 6g").foreach(s => assert(why.contains(s)))
    assert(!heapRoom(4150000000L, room.copy(ram = None)).swap.toOption.get.contains("fits this placement"))
    assertEquals(collections, 1)
    val larger = HeapMemory.Heap(10L << 30, (10L << 30) - used, () => fail("the larger heap already fits"))
    assert(heapRoom(4150000000L, room.copy(heap = larger)).isRight)
  }

  test("automatic device Q8 tries the native host format first, except in a heap that a restart sized for the packed one") {
    import scallama.backend.KvCacheType
    assertEquals(DenseBudget.hostFormats(KvCacheType.Q8, automatic = true, restarted = true), Seq(KvCacheType.Q8))
    assertEquals(DenseBudget.hostFormats(KvCacheType.Q8, automatic = true, restarted = false), Seq(KvCacheType.Native, KvCacheType.Q8))
    assertEquals(DenseBudget.hostFormats(KvCacheType.Native, automatic = true, restarted = false), Seq(KvCacheType.Native))
    assertEquals(DenseBudget.hostFormats(KvCacheType.Q8, automatic = false, restarted = false), Seq(KvCacheType.Q8))
  }

  test("a restart picks the smallest heap among placements with the same card layers") {
    // The seen qwen3:32b split: 43.21 GB of host KV in float32 and 11.48 GB in 8 bits.
    val wide = DenseBudget.RestartPlacement(count = 19, stage = 0L, heap = 43210000000L)
    val packed = DenseBudget.RestartPlacement(count = 19, stage = 0L, heap = 11480000000L)
    assertEquals(DenseBudget.smallestHeap(Seq(packed -> "q8", wide -> "float32")), Some("q8"))
    // A placement with more layers on the card wins before heap size is compared.
    val moreOnCard = DenseBudget.RestartPlacement(count = 18, stage = 0L, heap = 90000000000L)
    assertEquals(DenseBudget.smallestHeap(Seq(moreOnCard -> "more card", packed -> "q8")), Some("more card"))
  }

  test("the crossover includes a shared CPU read, GPU computation, activation copies and restoring the boundary") {
    val batched = DenseTimes(0.1, 0.3, 0.15, 32)
    assertEqualsDouble(batched(32), 0.15, 1e-9)
    assertEqualsDouble(batched(128), 0.15, 1e-9)
    val host = DenseTimes(0.025, 0.028, 0.24, 32)
    val gpu = DenseTimes(0.005, 0.006, 0.02, 32)
    def streams(n: Int, link: Double, restore: Long = 1000, acts: Long = 2, card: DenseTimes = gpu) =
      DenseTrial.stream(n, 10000, restore, acts, host, card, link, link)
    assert(!streams(1, 8))
    assert(!streams(4, 8))
    assert(streams(32, 8))
    assert(!streams(32, 3))
    assert(!streams(32, 8, restore = 10000))
    assert(!streams(32, 8, acts = 1000))
    assert(!streams(32, 8, card = host))
    assert(!DenseTrial.stream(32, 10000, 1000, 2, host, gpu, 8, 8, bridgeNanos = 1000))
    // Four small compute chunks still share one upload.
    assert(DenseTrial.stream(64, 10000, 1000, 2, host, gpu, 8, 8, batch = 16))
  }

  test("a smaller causal chunk buys residency only at a better boundary") {
    assertEquals(DenseBudget.batches(17, true), Seq(17))
    assertEquals(DenseBudget.batches(133, true), Seq(133, 66, 33, 32))
    assertEquals(DenseBudget.batches(8192, false), Seq(8192))
    val choices = DenseBudget.batches(256, true).map(b => b -> footprint.copy(fixed = scratch + b * page).choose(needed(3) + 64 * page, kv, None, None))
    val DenseBudget.Pick(batch, picked) = DenseBudget.best(choices).toOption.get
    assertEquals(picked.count, 3)
    assertEquals(batch, 64)
  }

  test("one allocation per eligible resident layer can recover a staging slot at the same boundary") {
    val p = 2L << 20
    val small = Seq[Long](2949120, 512, 20480, 23592960, 23592960, 512, 10485760)
    def qwen(down: Long) =
      val ts = small ++ Seq(down, 73728000L, 20480L, 73728000L)
      DenseBudget.Layer(ts, ts.sum, 0, 0, true)
    // The down-projection formats in the real 64-layer Qwen GGUF.
    val six = (0 to 7).toSet ++ (10 to 55 by 3) ++ (56 until 64)
    val blocks = Vector.tabulate(64)(i => qwen(if six(i) then 107520000 else 73728000))
    val global = Seq(638131200L, 20480L)
    val ordinary = DenseBudget.allocated(global ++ blocks.drop(19).flatMap(_.weights), p)
    assertEquals(ordinary, 14355005440L)
    val free = ordinary + 6000000
    val pick = DenseBudget.Footprint(blocks, global, 0, 0, p).choose(free, _ => 0, None, None).toOption.get
    assertEquals(pick.count, 19)
    assert(pick.layerSlabs && pick.stage >= blocks.take(20).map(_.stage).max)
    assertEquals(pick.device, 14218690560L)
    assertEquals(DenseBudget.allocated(global ++ blocks.drop(20).flatMap(_.weights), p) + pick.stage, 14411628544L)
  }

  private val saved = FunFixture[java.nio.file.Path](_ => java.nio.file.Files.createTempDirectory("dense-placements"),
    dir => scala.util.Using.resource(java.nio.file.Files.walk(dir))(_.sorted(java.util.Comparator.reverseOrder()).forEach(java.nio.file.Files.delete)))

  saved.test("admission compares two physical boundaries, keeps both times, and rechecks a reversed serving result") { dir =>
    val cache = FileStore(Some(dir))
    for staged <- Seq(70L, 130L) do
      val key = s"machine-prefix-$staged"
      val seen = scala.collection.mutable.ArrayBuffer.empty[Boolean]
      def open(): Unit =
        val c = DenseBoundary.Choice(cache, key)
        seen += c.stage
        val time = if c.stage then staged else 100L
        c.predict(DenseBoundary.Prices(100, 90))
        try c.confirm(Result(Vector(500L, 500L) ++ Vector.fill(6)(time)), Option.when(c.stage)(time))
        catch case _: DenseBoundary.Reopen => open()
      DenseBoundary.comparing(open())
      assertEquals(seen.toList, if staged < 100 then List(true, false, true) else List(true, false))
      val next = DenseBoundary.Choice(cache, key)
      assert(!next.checking && next.reason.contains("predicted") && next.reason.contains("completed passes"))
      assertEquals(next.stage, staged < 100)
      next.whileServing(150, reporting = true)
      assert(!DenseBoundary.Choice(cache, key).checking)
      next.whileServing(150)
      assert(DenseBoundary.Choice(cache, key).checking)
  }

  private val preparedTrial = DenseTrial.Result(Prepared, ExpertTrial.Rate(Prepared.arithmetic, 12, 10), 32,
    DenseTimes(0.1, 0.14, 0.8, 32, Some(0.3), Map(7 -> 0.26)), Int.MaxValue)

  saved.test("a saved prefix restores the complete width curve only for that placement and eligible layouts") { dir =>
    val cache = FileStore(Some(dir))
    val h = new DenseHistory(cache, "target/prefix/processor")
    val layouts = DenseLayout.values.toSeq
    val result = preparedTrial.copy(rate = ExpertTrial.Rate(Prepared.arithmetic, 1, 10))
    val times = result.times
    val results = layouts.map(l => result.copy(layout = l, times = times.copy(one = 0.1 + l.ordinal)))
    h.save(layouts, results, layouts.size)
    val curves = new DenseHistory(cache, "target/prefix/processor").read(layouts, layouts.size).get
    assertEquals(curves.map(r => r.layout -> r.times.one), results.map(r => r.layout -> r.times.one))
    val restored = curves.last
    assertEquals(restored.layout, result.layout)
    assertEquals(restored.chunk, result.chunk)
    assertEquals((1 to 32).map(restored.times(_)), (1 to 32).map(results.last.times(_)))
    h.save(layouts, Seq(result), layouts.size)
    assertEquals(h.read(layouts, layouts.size).get.map(_.layout), Seq(DenseLayout.Prepared))
    assertEquals(h.read(layouts.take(2), 2), None)
    assertEquals(h.read(Seq(DenseLayout.Prepared), 1), None)
    assertEquals(new DenseHistory(cache, "another-prefix").read(layouts, layouts.size), None)
  }

  saved.test("both physical proposers are priced and the saved winner respects quiet decode") { dir =>
    import DraftPlacement.{Choice, Side}
    import scallama.model.DenseDraftCost
    for (single, winner) <- Seq(101 -> Side.CUDA, 120 -> Side.CPU) do
      val visits = scala.collection.mutable.ArrayBuffer.empty[Side]
      val record = ExpertHistory.Record(FileStore(Some(dir)), "partner-test", FileStore.key(single.toString), DraftPlacement.RecordBytes)
      def choose() = Choice(Side.values.toSet, Some(record), None, 3, 100, again = false)
      def load(): Unit =
        val c = choose()
        visits += c.side
        val fast = c.side == Side.CUDA
        val quote = DenseDraftCost(_ => if fast then single else 100, 100, if fast then 2 else 20)
        try c.confirm(Prepared, quote)
        catch case _: DenseBoundary.Reopen => load()
      DraftPlacement.comparing(load())
      assertEquals(visits.take(2).toList, List(Side.CPU, Side.CUDA))
      assertEquals(visits.last, winner)
      visits.clear()
      DraftPlacement.comparing(load())
      assertEquals(visits.toList, List(winner))
      assert(choose().said.contains("CPU") && choose().said.contains("CUDA"))
  }

  saved.test("the round-six and round-seven 4090 timings both select prepared and admit the named CPU draft") { dir =>
    import DraftPlacement.{Choice, Side}
    import scallama.model.DenseDraftCost
    val bytes = 19.501e9
    val step = 30.49e6
    // The logs give singleton and eight-row products. Interpolate the missing
    // widths for the forecast. The round-six CPU quote includes a completed
    // three-row check at 289.2 ms per delivered token with two guesses.
    def curve(ms: Double, eight: Double, many: Double) =
      val one = ms * 1e6 / bytes
      DenseTimes(one, one + (1 / eight - one) / 7, 1 / many, 32, Some(1 / eight))
    for (mapped, prepared, eight, plain) <- Seq((386.1, 387.3, 7.9, 439.3), (392.1, 396.4, 7.7, 437.1)) do
      val curves = Map(Q8 -> curve(mapped, eight, 1.9), Prepared -> curve(prepared, 15.4, 4.2))
      assertEquals(DenseLayout.plain(curves), Prepared)
      val live = DenseDraftCost(n => bytes * curves(Q8)(n), plain * 1e6, step)
      live.singleRowTime((plain * 1e6).toLong)
      val DraftPlacement.Forecast(layout, quote) = DraftPlacement.forecast(curves, live, step, 31)(t => n => bytes * t(n))
      assertEquals(layout, Prepared)
      val record = ExpertHistory.Record(FileStore(Some(dir)), "partner-test", FileStore.key(mapped.toString), DraftPlacement.RecordBytes)
      def choice() = Choice(Set(Side.CPU), Some(record), None, 31, 8192, false)
      DraftPlacement.comparing {
        intercept[DenseBoundary.Reopen](choice().useLayout(Q8)(layout))
        val c = choice()
        assertEquals(c.layout, Some(Prepared))
        val check = 289.2e6 * quote.yieldAt(2, quote.agreement) - 2 * step
        val verified = quote.copy(verify = n => if n == 3 then check else quote.target(n))
        c.confirm(layout, verified)
      }
      assertEquals(choice().layout, Some(Prepared))
      assertEquals(choice().side, Side.CPU)
      assert(!choice().measuring)
  }

  test("the same saved target curves can favor different layouts for plain, a narrow burst or a faster proposer") {
    import scallama.model.DenseDraftCost
    val curves = Map(Q8 -> DenseTimes(100, 95, 800, 32, Some(350)),
      Prepared -> DenseTimes(160, 180, 480, 32, Some(180), Map(4 -> 130)))
    assertEquals(DenseLayout.plain(curves), Q8)
    val live = DenseDraftCost(curves(Q8).apply, 100, 1)
    def choose(step: Double, limit: Int) = DraftPlacement.forecast(curves, live, step, limit)(t => t.apply).layout
    assertEquals(choose(1, 3), Prepared)
    assertEquals(choose(1, 1), Q8)
    assertEquals(choose(100, 3), Q8)
  }

  saved.test("a decline keeps both delivery prices and the plain baseline before the next weight load") { dir =>
    import DraftPlacement.{Choice, Side}
    import scallama.model.DenseDraftCost
    val record = ExpertHistory.Record(FileStore(Some(dir)), "partner-test", FileStore.key("pair"), DraftPlacement.RecordBytes)
    def choose(forced: Option[Side] = None, again: Boolean = false) =
      Choice(Side.values.toSet, Some(record), forced, 1, 8192, again)
    def cost(single: Double, check: Double, step: Double) =
      DenseDraftCost(n => 1e6 * (if n == 1 then single else check), 200e6, step * 1e6)
    val slow = cost(200, 355, 30)
    val gpu = cost(240, 360, 7.5)
    val reason = DraftPlacement.comparing {
      val c = choose()
      assert(c.comparingRival)
      intercept[DenseBoundary.Reopen](c.confirm(Prepared, slow, Some(DraftPlacement.Forecast(Q8, gpu))))
      assertEquals(record.read(), None)
      val physical = choose()
      assertEquals(physical.side, Side.CUDA)
      intercept[scallama.LoadParts.WithoutPartner](physical.confirm(Q8, gpu)).getMessage
    }
    for part <- Seq("plain decoding is faster on this machine", "CPU 220.0 ms (target layout prepared)", "CUDA 210.0 ms (target layout q8)", "plain 200.0",
        "SCALLAMA_DENSE_DRAFT_DEVICE=cpu", "SCALLAMA_DENSE_DRAFT_DEVICE=cuda") do assert(reason.contains(part), clues(reason))
    assertEquals(intercept[scallama.LoadParts.WithoutPartner](choose()).getMessage, reason)
    for side <- Side.values do
      val forced = choose(Some(side))
      assertEquals(forced.side, side)
      forced.confirm(Q8, cost(300, 100, 1))
    assertEquals(intercept[scallama.LoadParts.WithoutPartner](choose()).getMessage, reason)
    assert(reason.contains("SCALLAMA_DENSE_DRAFT_REMEASURE=1"))
    assert(choose(again = DraftPlacement.remeasure(Some("1"))).comparingRival)
    assertEquals(intercept[scallama.LoadParts.WithoutPartner](choose(again = DraftPlacement.remeasure(Some("0")))).getMessage, reason)
    val bytes = java.nio.file.Files.readAllBytes(dir.resolve("partner-test").resolve(FileStore.key("pair")))
    bytes(bytes.length - 1) = (~bytes.last).toByte
    java.nio.file.Files.write(dir.resolve("partner-test").resolve(FileStore.key("pair")), bytes)
    assert(choose().comparingRival)
  }

  saved.test("pricing displaced layers keeps a winning host target and checks a winning CUDA forecast physically") { dir =>
    import DraftPlacement.{Choice, Side}
    import scallama.model.DenseDraftCost
    val host = DenseDraftCost(_ => 100, 100, 20)
    for (step, winner) <- Seq(40 -> Side.CPU, 1 -> Side.CUDA) do
      val record = ExpertHistory.Record(FileStore(Some(dir)), "partner-test", FileStore.key(step.toString), DraftPlacement.RecordBytes)
      def choose() = Choice(Side.values.toSet, Some(record), None, 2, 8192, again = false)
      DraftPlacement.comparing {
        val c = choose()
        val gpu = DenseDraftCost(_ => 100, 100, step)
        if winner == Side.CPU then c.confirm(Prepared, host, Some(DraftPlacement.Forecast(Q8, gpu)))
        else
          intercept[DenseBoundary.Reopen](c.confirm(Prepared, host, Some(DraftPlacement.Forecast(Q8, gpu))))
          assert(record.read().isEmpty)
          val physical = choose()
          assertEquals(physical.side, Side.CUDA)
          physical.confirm(Q8, gpu)
      }
      val saved = choose()
      assertEquals(saved.side, winner)
      assert(!saved.measuring)
      saved.confirm(saved.layout.get, DenseDraftCost(_ => 1000, 1000, 5000))
      assertEquals(choose().side, winner)
  }

  test("an unavailable proposer releases the first load and skips its stale quote") {
    import DraftPlacement.{Choice, Side}
    def choice() = Choice(Side.values.toSet, None, None, 3, 8192, again = false)
    DraftPlacement.comparing {
      val first = choice()
      assertEquals(first.side, Side.CPU)
      intercept[DenseBoundary.Reopen] {
        scallama.LoadParts.partner(true, () => first.failed()) {
          scallama.LoadParts.component("test draft")(throw CudaError("trial failed", outOfMemory = true))
        }
      }
      val next = choice()
      assertEquals(next.side, Side.CUDA)
      intercept[scallama.LoadParts.WithoutPartner](next.confirm(Q8, scallama.model.DenseDraftCost(_ => 102, 100, 2)))
      val moved = Choice(Side.values.toSet, None, None, 3, 8192, again = false, minimum = 1)
      assertEquals(moved.side, Side.CPU)
    }
  }

  saved.test("cold and saved declines replay the plain routes despite different free device and heap capacity") { dir =>
    import DraftPlacement.{Choice, Side}
    import scallama.model.DenseDraftCost
    SlidingWindowFixture.modelFile(1, everywhere = true) { file =>
      val ordinary = DenseRequest(file, ModelConfig.fromGguf(file), 4, 32, 1)
      val paired = ordinary.copy(draft = Some(file), drafting = DenseRequest.Drafting(DenseRequest.Proposer.Compare(reusePlain = true)))
      val record = ExpertHistory.Record(FileStore(Some(dir)), "partner-test", FileStore.key("one"), DraftPlacement.RecordBytes)
      def choose() = Choice(Set(Side.CUDA), Some(record), None, 3, 32, again = false, reasons = Map(Side.CPU -> "prepared prefix exceeds host budget"))
      val history = new DenseHistory(FileStore(Some(dir)), "plain target")
      def routes(r: DenseRequest, capacity: Int) = history.routes(preparedTrial, r.servingContext(capacity), true, 19, 128)
      val plain = routes(ordinary, 9000)
      plain.save(Result(Vector(2, 5, 10, 13, 16)), _ >= 11)
      val cold = DraftPlacement.admit(paired, true)(Some(choose()))
      intercept[scallama.LoadParts.WithoutPartner](cold.choice.get.confirm(Q8, DenseDraftCost(_ => 100, 100, 1000)))
      val retry = DraftPlacement.admit(ordinary, false)(fail("plain retry entered the draft comparison"))
      val saved = DraftPlacement.admit(paired, true)(Some(choose()))
      for admission <- Seq(retry, saved) do
        assertEquals(admission.request, ordinary)
        assertEquals(admission.choice, None)
        val plan = routes(admission.request, 8800).read().get
        assertEquals(plan.prefetch, Vector(2, 5, 10, 13, 16))
        assertEquals(plan.stream.min, 11)
      assertEquals(routes(ordinary.copy(context = DenseRequest.Context.Automatic), 8800).read(), None)
      assert(saved.leftOut.exists(_.contains("CPU unavailable (prepared prefix exceeds host budget)")))
      intercept[scallama.LoadParts.WithoutPartner](DraftPlacement.admit(paired, false)(Some(choose())))
      // Either version of a partial record, a win or a decline, misses once both sides fit.
      for step <- Seq(1000.0, 1.0) do
        val only = Choice(Set(Side.CUDA), Some(record), None, 3, 32, again = true)
        scala.util.Try(only.confirm(Q8, DenseDraftCost(_ => 100, 100, step)))
        val both = Choice(Side.values.toSet, Some(record), None, 3, 32, again = false)
        assert(both.measuring && both.side == Side.CPU)
    }
  }

  saved.test("temporary CPU allocation failure cannot persist a one-device verdict under the pair key") { dir =>
    import DraftPlacement.{Choice, Side}
    for step <- Seq(1.0, 1000.0) do
      val record = ExpertHistory.Record(FileStore(Some(dir)), "partner-test", FileStore.key(step.toString), DraftPlacement.RecordBytes)
      def choose() = Choice(Side.values.toSet, Some(record), None, 3, 32, again = false)
      DraftPlacement.comparing {
        intercept[DenseBoundary.Reopen](choose().failed("temporary allocation failure"))
        val other = choose()
        assertEquals(other.side, Side.CUDA)
        val result = scala.util.Try(other.confirm(Q8, scallama.model.DenseDraftCost(_ => 100, 100, step)))
        if step == 1 then assert(result.isSuccess)
        else assert(result.failed.get.getMessage.contains("CPU unavailable (temporary allocation failure)"))
        assertEquals(record.read(), None)
      }
      assert(choose().comparingRival)
  }

  saved.test("a plain load replays its completed layer and width routes only at matching geometry") { dir =>
    val kept = FileStore(Some(dir))
    def routes(rows: Int = 128) =
      new DenseHistory(kept, "model").routes(preparedTrial, 8192, true, 16, rows)
    val layers = Vector(3, 7, 9)
    val streaming = Set(2, 8, 64, 128)
    routes().save(Result(layers), streaming)
    assertEquals(routes().read().map(p => p.prefetch -> p.stream), Some(layers -> streaming))
    assertEquals(routes(64).read(), None)
    routes().save(Result(Vector.empty), _ => false)
    assert(routes().read().exists(p => p.prefetch.isEmpty && p.stream.isEmpty))
  }

  test("load comparison state stays on the loader thread for both boundaries and proposers") {
    import DraftPlacement.{Choice, Side}
    def boundary = DenseBoundary.Choice(FileStore(None), "stage")
    def proposer = Choice(Side.values.toSet, None, None, 3, 32, again = false)
    DenseBoundary.comparing {
      val first = boundary
      first.predict(DenseBoundary.Prices(110, 100))
      intercept[DenseBoundary.Reopen](first.confirm(Result(Seq.fill(8)(100L)), None))
      intercept[DenseBoundary.Reopen](proposer.confirm(Q8, scallama.model.DenseDraftCost(_ => 100, 100, 1)))
      assert(!boundary.stage && proposer.side == Side.CUDA)
      val child = new java.util.concurrent.FutureTask(() => boundary.stage -> proposer.side)
      Thread.ofPlatform().start(child).join()
      assertEquals(child.get(), true -> Side.CPU)
      assert(!boundary.stage && proposer.side == Side.CUDA)
    }
  }

  saved.test("a draft placement retry keeps its comparison when memory-dependent geometry moves") { dir =>
    import DraftPlacement.{Choice, Side}
    import scallama.model.DenseDraftCost
    val host = DenseDraftCost(n => if n == 1 then 1000.0 else 500.0, 100, 1)
    val gpu = DenseDraftCost(_ => 100.0, 100, 1)
    def choose(key: String) =
      val record = ExpertHistory.Record(FileStore(Some(dir)), "partner-test", FileStore.key(key), DraftPlacement.RecordBytes)
      Choice(Side.values.toSet, Some(record), None, 3, 32, again = true)
    DraftPlacement.comparing {
      val first = choose("geometry-a")
      assertEquals(first.side, Side.CPU)
      intercept[DenseBoundary.Reopen](first.confirm(Prepared, host, Some(DraftPlacement.Forecast(Prepared, gpu))))
      val retried = choose("geometry-b")
      assertEquals(retried.side, Side.CUDA)
      retried.confirm(Prepared, gpu)
    }
  }

  test("a draft without added weight formats asks for no added kernel group") {
    import scallama.MadeUpGguf
    MadeUpGguf.withFile(Nil, Seq(MadeUpGguf.Tensor("token_embd.weight", Seq(4, 4)))) { file =>
      assertEquals(DraftPlacement.draftGroups(file), Some(Set.empty[KernelRows.Added]))
    }
    MadeUpGguf.withFile(Nil, Seq(MadeUpGguf.Tensor("blk.0.attn_q.weight", Seq(4, 256), GgmlType.IQ3_S, raw = Seq.fill(4 * 110)(0.toByte)))) { file =>
      assertEquals(DraftPlacement.draftGroups(file), Some(Set(KernelRows.Added.Codebook)))
    }
  }

  test("only heap bytes can spend the heap reserve when the GPU shares host RAM") {
    val heap = HeapMemory.Heap(8 * page, 8 * page, () => false)
    val room = DenseBudget.HostRoom(heap, Some(56 * page))
    val shared = room.copy(shared = Some(DenseBudget.Shared(40 * page, 4 * page)))
    assertEquals(room.after(32 * page, 0), Some(56 * page))
    assertEquals(shared.after(32 * page, 0), Some(8 * page))
    assertEquals(shared.after(32 * page, page), Some(9 * page))
    assertEquals(shared.after(32 * page, 7 * page), Some(12 * page))
    assertEquals(shared.copy(ram = None).after(32 * page, page), Some(9 * page))
    assertEquals(shared.copy(ram = Some(5 * page)).after(32 * page, page), Some(5 * page))
    // Two pages of optional copies are already resident. A later fall in available
    // RAM caps subsequent choices independently of what the original plan allowed.
    assertEquals(shared.live(32 * page, page, 2 * page, Some(10 * page)), Some(7 * page))
    assertEquals(shared.live(32 * page, page, 2 * page, Some(6 * page)), Some(6 * page))
    assertEquals(shared.live(32 * page, page, 2 * page, None), None)
    assertEquals(room.live(fail("separate device"), fail("separate heap"), fail("separate budget"), Some(page)), Some(page))
  }

  saved.test("a rejected CPU measurement cannot supply the saved batch table") { dir =>
    import scallama.backend.TrialConditions
    val h = new DenseHistory(FileStore(Some(dir)), "cpu")
    val cpu = TrialConditions.assessed(() => TrialConditions(other = true))(preparedTrial)(_ => false)
    val routes = h.routes(cpu.value, 8192, true, 16, 128)
    routes.save(cpu.map(_ => Vector(3)), _ > 4)
    assert(h.routes(preparedTrial, 8192, true, 16, 128).read().isEmpty)
    def pair(input: Result[?], batch: Long) =
      h.pair("route", () => TrialConditions(), input)(scallama.model.DensePair.Times(batch, 5L))
    assert(pair(cpu, 7).separate)
    assert(!pair(Result(preparedTrial), 3).separate)
    assert(!pair(Result(preparedTrial), 7).separate)
  }

  saved.test("a serial win without a measured staging plan lasts for just this load") { dir =>
    def boundary = DenseBoundary.Choice(FileStore(Some(dir)), "no-pinned-copy")
    DenseBoundary.comparing {
      val first = boundary
      first.predict(DenseBoundary.Prices(100, 120))
      intercept[DenseBoundary.Reopen](first.confirm(Result(Seq.fill(8)(120L)), None))
      boundary.confirm(Result(Seq.fill(8)(100L)), None)
      assert(!boundary.stage && !boundary.checking)
    }
    assert(boundary.checking)
  }
