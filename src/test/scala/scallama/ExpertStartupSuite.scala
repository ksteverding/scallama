package scallama

import java.lang.reflect.{InvocationTargetException, Proxy}
import scallama.backend.{Backend, CpuBackend, ExpertLoad, Heads, KvLayout, MemoryUse, PageAllocation, PagedQ8Tuning}
import scallama.cuda.CudaError
import scallama.gguf.{GgufFile, TensorInfo}
import scallama.model.SlidingWindowFixture
import scala.collection.mutable.ArrayBuffer
import scala.util.Using

class ExpertStartupSuite extends munit.FunSuite:
  private def observe(cpu: CpuBackend)(change: PartialFunction[(String, Seq[AnyRef]), AnyRef]): Backend =
    Proxy.newProxyInstance(classOf[Backend].getClassLoader, Array(classOf[Backend]), (_, method, args) =>
      val arguments = Option(args).toSeq.flatten
      change.applyOrElse((method.getName, arguments), _ =>
        try method.invoke(cpu, arguments*)
        catch case wrapped: InvocationTargetException => throw wrapped.getCause)
    ).asInstanceOf[Backend]

  test("engine prefetch sees the unreserved growth of both trained contexts after both initial slots exist") {
    val reserved = ArrayBuffer.empty[Long]
    val prefetched = ArrayBuffer.empty[Long]
    var allocations = 0
    val cpu = CpuBackend()
    val backend = observe(cpu) {
      case ("deviceMemory", _) => Some(MemoryUse(2048, 2048))
      case ("reserve", arguments) => reserved += arguments.head.asInstanceOf[Long]; null
      case ("kvCache", Seq(layout: KvLayout)) =>
        allocations += 1
        cpu.kvCache(layout)
      case ("prefetchAtLoad", Seq(more: java.lang.Long)) =>
        assertEquals(allocations, 2)
        prefetched += more.longValue
        Some(ExpertLoad.Scratch)
    }
    SlidingWindowFixture.modelFile(1, everywhere = true, trained = 8192, assistant = true) { target =>
      SlidingWindowFixture.modelFile(2, everywhere = true, trained = 6144, assistant = true) { draft =>
        val options = EngineOptions(device = Device.Cpu, contextSize = 16384, draftModel = Some("draft"))
        Using.resource(Engine("target", GgufFile.open(target.path), _ => Some(GgufFile.open(draft.path)), None, options, Some(() => backend))) { engine =>
          val rowBytes = 5L * SlidingWindowFixture.headDim * 2 * 4
          assertEquals(reserved.toList, List(1024L, 1024L))
          assertEquals(prefetched.toList, List((8192L + 6144 - 2 * 4096) * rowBytes - 2048))
          assertEquals(engine.expertsSaid, Some(ExpertLoad.Scratch.line(8192)))
        }
      }
    }
  }

  test("the resolved layout reaches the slot, calibration, reserve and expert fit") {
    for everywhere <- Seq(true, false) do
      val options = EngineOptions(device = Device.Cpu, parallel = 2, contextSize = 65,
        prefixSharing = Option.unless(everywhere)(true))
      val cpu = CpuBackend()
      val slots = ArrayBuffer.empty[(String, KvLayout)]
      val reserves = ArrayBuffer.empty[(Long, Long)]
      val configured = ArrayBuffer.empty[(Int, Int)]
      val outstanding = ArrayBuffer.empty[Long]
      val tuning = new PagedQ8Tuning:
        def configure(model: java.nio.file.Path, heads: Seq[Heads], slots: Int, positions: Int): Unit =
          configured += ((slots, positions))
        def settled(widths: Seq[Int]): Boolean = false
        def select(rows: Int, reach: Int, direct: Boolean, keep: Boolean): Boolean = false
      val backend = observe(cpu) {
        case ("deviceMemory", _) => Some(MemoryUse(64000L, 64000L))
        case ("pageAllocation", Seq(bytes: java.lang.Long)) => PageAllocation(bytes, 8, 196608)
        case ("reserve", Seq(bytes: java.lang.Long, lending: java.lang.Long)) =>
          reserves += ((bytes.longValue, lending.longValue)); null
        case ("pagedQ8Tuning", _) => Some(tuning)
        case ("pagedKvCache", Seq(layout: KvLayout)) => slots += "paged" -> layout; cpu.pagedKvCache(layout)
        case ("kvCache", Seq(layout: KvLayout)) => slots += "ordinary" -> layout; cpu.kvCache(layout)
        case ("prefetchAtLoad", Seq(bytes: java.lang.Long)) => outstanding += bytes.longValue; None
      }
      SlidingWindowFixture.modelFile(5, everywhere = everywhere, trained = 65, assistant = true) { file =>
        Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, options, Some(() => backend))) { engine =>
          assertEquals(engine.prefixSharing, everywhere)
          val request = CompletionRequest(Prompt.Raw("abc"), maxTokens = 1, pastEnd = true)
          assertEquals(Fixtures.ok(engine.complete(request)()).completionTokens, 1)
          assertEquals(slots.map(_._1).toList, List(if everywhere then "paged" else "ordinary"))
          assertEquals(configured.toList, Option.when(everywhere)((2, 65)).toList)
          val first = cpu.kvCacheBytes(slots.head._2)
          assertEquals(reserves.toList, List(if everywhere then (32000L, 0L) else (first, first)))
          // Four logical pages fit in a single rounded slab. No page is allocated for the empty slot.
          assertEquals(outstanding.toList, List(if everywhere then 196608L - 32000L else 0L))
        }
      }
  }

  test("an automatic decoder dropped after calibration reports the device's reason") {
    for q8 <- Seq(true, false) do
      val cpu = CpuBackend()
      val backend = observe(cpu) {
        case ("kvFormat", _) if q8 => scallama.backend.KvCacheType.Q8
        case ("deviceMemory", _) => Some(MemoryUse(1024L, 1024L))
      }
      SlidingWindowFixture.modelFile(5, everywhere = true, assistant = true) { file =>
        Using.resource(Engine("target", GgufFile.open(file.path), _ => Some(GgufFile.open(file.path)), None,
            EngineOptions(device = Device.Cpu), Some(() => backend))) { engine =>
          val why = if q8 then "the engine selected 8-bit KV for the context" else "too little free device memory for the decoder"
          assertEquals(engine.assistantMode, "none")
          assertEquals(engine.assistantLeftOut, Some(why))
          assertEquals(server.MetricsReport.json(engine)("assistant_left_out").str, why)
          assertEquals(engine.prefixSharingUnmet, Seq("one slot"))
        }
      }
  }

  test("a failing automatic partner releases the backend before the target is loaded alone") {
    val events = ArrayBuffer.empty[String]
    def backend(): Backend =
      val first = events.isEmpty
      events += "open"
      val cpu = CpuBackend()
      var registered = false
      observe(cpu) {
        case ("deviceMemory", _) => Some(MemoryUse(1L << 30, 1L << 30))
        case ("experts", Seq(gate: TensorInfo, up: TensorInfo, down: TensorInfo, used: java.lang.Integer)) =>
          assertEquals(used.intValue, 2)
          registered = true
          events += "experts"
          cpu.experts(gate, up, down)
        case ("weight", _) if first && registered => throw CudaError("test allocation", outOfMemory = true)
        case ("prefetchAtLoad", _) => events += "prefetch"; None
        case ("close", _) => events += "close"; null
      }
    SlidingWindowFixture.modelFile(3, assistant = true) { file =>
      SlidingWindowFixture.modelFile(4, assistant = true, routedFirst = true) { draft =>
        Using.resource(Engine("target", GgufFile.open(file.path), _ => Some(GgufFile.open(draft.path)), None,
            EngineOptions(device = Device.Cpu), Some(() => backend()))) { engine =>
          assertEquals(engine.assistantMode, "none")
          assert(engine.assistantLeftOut.exists(_.contains("draft model does not fit in GPU memory")))
        }
      }
      assertEquals(events.toList, List("open", "experts", "close", "open", "prefetch", "close"))
    }
  }

  test("a requested startup component names the allocation that did not fit and preserves its cause") {
    for name <- Seq("assistant", "vision encoder", "sound encoder", "speaker") do
      val cause = CudaError("needed 20 MB, 10 MB free", outOfMemory = true)
      val error = intercept[IllegalArgumentException](LoadParts.partner(automatic = false)(LoadParts.component(name)(throw cause)))
      assert(error.getMessage.contains(s"$name does not fit in GPU memory"))
      assertEquals(error.getCause, cause)
  }

  test("partial residency reports a file larger than host RAM on the startup line") {
    val hybrid = ExpertLoad.Hybrid("experts: 7 of 90 on the card")
    val said = LoadParts.expertLine(hybrid, 128, 142_000_000_000L, Some(64_000_000_000L))
    assert(said.contains("64.0 GB") && said.contains("cannot hold") && said.contains("142.0 GB"))
    assertEquals(said.linesIterator.size, 1)
    assertEquals(LoadParts.expertLine(hybrid, 128, 142L, Some(184L)), hybrid.line(128))
    val whole = ExpertLoad.Fill(142L)
    assertEquals(LoadParts.expertLine(whole, 128, 142L, fail("full residency asked for host RAM")), whole.line(128))
  }

  test("resident context finds the last affordable position or slab without sacrificing the initial allocation") {
    val first = scallama.model.SessionCache.First
    val top = first + 10001
    def ordinary(room: Long) = Engine.residentContext(top, 2, room, n => n * 3L, None)
    assertEquals(ordinary(top * 6L), top)
    assertEquals(ordinary((first + 123) * 6L + 5), first + 123)
    assertEquals(ordinary(first * 6L), first)
    assertEquals(ordinary(first * 6L - 1), top)
    // A separately loaded draft shares the text up to its own trained limit. Its first
    // allocation already reduced the free bytes that this search sees.
    def draft(n: Int) = (n.min(first + 500) - first) * 10L
    val both = 6L * (first + 400) + draft(first + 400)
    assertEquals(Engine.residentContext(top, 2, both, n => 3L * n, None, draft), first + 400)
    val slab = PageAllocation(100, 5, 512)
    val positions = first + 500
    val room = slab.cache(positions, 3)
    val limit = Engine.residentContext(top, 3, room, _ => fail("expected physical pages"), Some(slab))
    assert(slab.cache(limit, 3) <= room && slab.cache(limit + 1, 3) > room)
    assertEquals(Engine.residentContext(100, 1, 5, _.toLong, None), 100)
  }

  test("a model that names far more positions than it takes by itself grows to them only while all experts fit, and keeps its own where none does") {
    val first = scallama.model.SessionCache.First
    val (own, named) = (first * 8, first * 256)
    def taken(room: Long) = Engine.residentContext(named, 1, room, _.toLong, None, fallback = own)
    assertEquals(taken(named.toLong), named)
    assertEquals(taken(first * 40L), first * 40)
    assertEquals(taken(first - 1L), own)
    // The state a sequence keeps for every position of its context counts as it grows.
    assertEquals(Engine.residentContext(named, 1, first * 40L, _.toLong, None, n => n.toLong, fallback = own), first * 20)
  }

  test("a model of experts takes 32,768 positions by itself at first, a dense model all it was trained for") {
    for (experts, taken) <- Seq(true -> 32768, false -> 65536) do
      scallama.model.SlidingWindowFixture.modelFile(3, everywhere = true, routedFirst = experts, trained = 65536, assistant = true) { file =>
        assertEquals(scallama.model.ModelConfig.fromGguf(file).automaticContext, taken)
      }
  }

  test("on the processor a model of experts takes all it was trained for: there is no card room to win") {
    scallama.model.SlidingWindowFixture.modelFile(3, everywhere = true, routedFirst = true, trained = 65536, assistant = true) { file =>
      scala.util.Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu, contextSize = 65536, contextAsFits = true))) { engine =>
        assertEquals(engine.slotContext, 65536)
        assert(engine.contextSize < engine.slotContext, clues(engine.contextSize))
        // The limit in characters follows the context the slot got, not the one chosen at first.
        assertEquals(engine.servingLimits.promptUnits, ServingLimits.resolve(context = engine.slotContext).promptUnits)
        assert(engine.servingLimits.promptUnits > (256 << 10), clues(engine.servingLimits.promptUnits))
      }
    }
  }

  test("only an automatic context trades extra KV for full residency after calibration") {
    val first = scallama.model.SessionCache.First
    val top = first * 4
    val wanted = first + 113
    SlidingWindowFixture.modelFile(5, everywhere = true, trained = top, assistant = true) { file =>
      for automatic <- Seq(false, true) do
        val cpu = CpuBackend()
        val row = 5L * SlidingWindowFixture.headDim * 2 * 4
        val room = row * wanted
        var calibrated = false
        var reserved = 0L
        val backend = observe(cpu) {
          case ("deviceMemory", _) => Some(MemoryUse(room * 4, room * 4))
          case ("calibrateAttention", _) => calibrated = true; null
          case ("reserve", Seq(bytes: java.lang.Long, _)) => reserved += bytes.longValue; null
          case ("residentKvRoom", _) => assert(automatic && calibrated); Some(room)
          case ("prefetchAtLoad", Seq(more: java.lang.Long)) =>
            val total = reserved + more.longValue + first * row
            assertEquals(total, (if automatic then wanted else top) * row)
            Some(if total <= room then ExpertLoad.Fill(123L) else ExpertLoad.Context)
        }
        val options = EngineOptions(device = Device.Cpu, contextSize = top, contextAsFits = automatic)
        Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, options, Some(() => backend))) { engine =>
          assertEquals(engine.slotContext, if automatic then wanted else top)
          assertEquals(engine.expertsSaid.exists(_.contains(s"--context $top")), automatic)
        }
    }
  }

  test("where not all experts fit, an automatic context is what every slot can have at once in the memory that experts give way in") {
    val first = scallama.model.SessionCache.First
    val top = first * 4
    val row = 5L * SlidingWindowFixture.headDim * 2 * 4
    SlidingWindowFixture.modelFile(5, everywhere = true, routedFirst = true, trained = top, assistant = true) { file =>
      // The room of each slot in positions, and what it takes: the ordinary choice is the least, half of what is free.
      for (room, expected) <- Seq(Some(first + 113) -> (first + 113), Some(top * 2) -> top, Some(first - 1) -> first, None -> first) do
        val cpu = CpuBackend()
        val slots = 2
        val backend = observe(cpu) {
          case ("deviceMemory", _) => Some(MemoryUse(row * first, row * first))
          case ("residentKvRoom", _) => None
          case ("lentKvRoom", _) => room.map(_ * slots * row)
          case ("prefetchAtLoad", _) => Some(ExpertLoad.Context)
        }
        val options = EngineOptions(device = Device.Cpu, contextSize = top, contextAsFits = true, parallel = slots, prefixSharing = Some(false))
        Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, options, Some(() => backend))) { engine =>
          assertEquals(engine.slotContext, expected, clues(room))
        }
    }
  }

  test("resident fit reserves every future recurrent slot and counts the first exactly once") {
    scallama.model.RecurrentFixture.modelFile { file =>
      val slots = 32
      val cpu = CpuBackend()
      val config = scallama.model.ModelConfig.fromGguf(file)
      val planes = config.memory.get.devicePlanes(config.recurrent.count(identity))
      var reserved = 0L
      var checked = false
      val backend = observe(cpu) {
        case ("deviceMemory", _) => Some(MemoryUse(1L << 30, 1L << 30))
        case ("reserve", Seq(bytes: java.lang.Long, _)) => reserved += bytes.longValue; null
        case ("residentKvRoom", Seq(kv: java.lang.Long, _, firstPlanes: Seq[?])) =>
          assert(firstPlanes == planes, clues(firstPlanes, planes))
          assertEquals(reserved - kv.longValue, (slots - 1) * planes.sum)
          checked = true
          None
      }
      val options = EngineOptions(device = Device.Cpu, contextAsFits = true, parallel = slots)
      Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, options, Some(() => backend))) { engine =>
        assertEquals(engine.slotContext, config.trainedContext)
        assert(checked)
      }
    }
  }

  test("beside experts that borrow memory, the engine starts its first slot small and keeps the budget exact, and stays at 4,096 where all fit") {
    SlidingWindowFixture.modelFile(5, everywhere = false, routedFirst = true, trained = 8192, assistant = true) { file =>
      val slots = 4
      def run(allFit: Boolean): (Int, Long, Long) =
        val cpu = CpuBackend()
        var reserved = 0L
        var firstAllocated = 0
        var firstBytes = 0L
        var prefetched = 0L
        val backend = observe(cpu) {
          case ("deviceMemory", _) => Some(MemoryUse(1L << 30, 1L << 30))
          case ("reserve", Seq(bytes: java.lang.Long, _)) => reserved += bytes.longValue; null
          case ("kvCache", Seq(layout: KvLayout)) =>
            firstAllocated = layout.positions
            firstBytes = cpu.kvCacheBytes(layout)
            cpu.kvCache(layout)
          case ("holdsExperts", _) => java.lang.Boolean.valueOf(allFit)
          case ("prefetchAtLoad", Seq(more: java.lang.Long)) =>
            prefetched = more.longValue
            Some(if allFit then ExpertLoad.Fill(123L) else ExpertLoad.Context)
        }
        val options = EngineOptions(device = Device.Cpu, contextSize = 8192, parallel = slots)
        Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, options, Some(() => backend))) { _ =>
          val full = slots.toLong * cpu.kvCacheBytes(scallama.model.SessionCache.layout(scallama.model.ModelConfig.fromGguf(file), 1024, 4096)(8192))
          (firstAllocated, reserved + prefetched + firstBytes, full)
        }
      val (fitFirst, fitTotal, full) = run(allFit = true)
      val (lentFirst, lentTotal, _) = run(allFit = false)
      assertEquals((fitFirst, fitTotal), (scallama.model.SessionCache.First, full))
      assertEquals((lentFirst, lentTotal), (scallama.model.SessionCache.Small, full))
    }
  }
