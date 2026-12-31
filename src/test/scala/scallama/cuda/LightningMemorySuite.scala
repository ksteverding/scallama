package scallama.cuda

import java.util.concurrent.atomic.LongAdder
import scala.collection.mutable.ArrayBuffer
import scala.util.Using
import scallama.{Engine, EngineOptions, ListCommand, LoadParts, MadeUpGguf, ModelKind, NemoMemory, SlotMemory}
import scallama.backend.{CpuBackend, ExpertLoad, ExpertRouting, Footprint, KvCacheType, KvLayout, KvFormatNeeds, MemoryUse, SquaredExperts}
import scallama.gguf.TensorInfo
import scallama.model.{DeviceNeeds, LightningFiles, ModelConfig, SessionCache, StoredModel, Transformer}

/** The Lightning directory, allocations and placement arithmetic without a device. */
class LightningMemorySuite extends munit.FunSuite:
  private val state = 49930240L
  private val pair = 5612544L
  private val stage = 128 * pair
  private val routed = 23 * stage

  /** Count the buffers of a pass and the tensors that go through weight upload. */
  private class Counting extends CpuBackend():
    val weights = LongAdder()
    val scratch = LongAdder()
    override def alloc(elems: Int): Buf =
      scratch.add(4L * elems)
      Array.emptyFloatArray
    override def weight(t: TensorInfo): Weight =
      weights.add(t.data.byteSize())
      CpuBackend.Matrix.mapped(t)

  test("Lightning counts the entire pass once and leaves only the embedding and routed pairs off the card") {
    LightningFiles.header { file =>
      val config = ModelConfig.fromGguf(file)
      val n = config.automaticContext
      val batch = Transformer.DefaultBatch
      val need = DeviceNeeds(file, None, config, batch, n, _ * 2L)
      val experts = file.tensors.valuesIterator.filter(_.name.endsWith("_exps.weight")).map(DeviceNeeds.expertsOnDevice(file)).sum
      assertEquals(experts, routed)
      assertEquals(need.weights, 1992524544L)
      Using.resource(new Counting) { backend =>
        val model = Transformer(backend, file)
        assertEquals(model.maxPass, 4 * batch)
        assertEquals(need.weights, backend.weights.sum)
        assertEquals(need.scratch, backend.scratch.sum)
        assertEquals(need.scratch, 177815556L)
        val larger = DeviceNeeds(file, None, config, LoadParts.LargerPass, n, _ * 2L)
        val slots = 4
        val kept = slots * state * (1 + Transformer.MaxMarks)
        val full = need.weights + routed + larger.scratch + kept + slots * 6144L * n
        assertEquals(LoadParts.largerPassNeeds(file, config, n, slots, _ * 2L, kept, 0L), Some(full))
      }
    }
  }

  test("store Lightning loads and budgets only the 52 decoder blocks, including 23 pairs of expert stacks") {
    LightningFiles.store { file =>
      val dense = ArrayBuffer.empty[TensorInfo]
      val pairs = ArrayBuffer.empty[(String, String)]
      val device = new Counting:
        override def weight(t: TensorInfo): Weight =
          dense += t
          super.weight(t)
        override private[scallama] def squaredExperts(up: TensorInfo, down: TensorInfo, choice: TensorInfo, used: Int,
            routing: ExpertRouting): SquaredExperts[Buf, Weight] =
          pairs += up.name -> down.name
          super.squaredExperts(up, down, choice, used, routing)
      Using.resource(device) { backend =>
        val config = Transformer(backend, file, maxBatch = 8).config
        assertEquals(config.layers, 52)
        assertEquals(config.trainedContext, 1048576)
        assertEquals(pairs.size, 23)
        val loaded = dense.iterator.map(_.name) ++ pairs.iterator.flatMap((up, down) => Iterator(up, down))
        val expected = file.storedTensors.keysIterator.filterNot(k => k == "token_embd.weight" || k.startsWith("blk.52."))
        assertEquals(loaded.toList.sorted, expected.toList.sorted)
        val n = config.automaticContext
        val need = DeviceNeeds(file, None, config, LoadParts.LargerPass, n, _ * 2L)
        assertEquals(need.weights, dense.iterator.map(DeviceNeeds.onDevice).sum)
        assertEquals(need.weights, 1832878848L)
        // Both matrices of a pair take 34 bytes per 32 values on the card, even where stored as Q5_0.
        val layer = 128L * 2 * 2688 * 1856 / 32 * 34
        assertEquals(need.recurrent.get.reserve, Footprint.ScratchReserve + layer)
        val slots = 4
        val kept = slots * state * (1 + Transformer.MaxMarks)
        val full = need.weights + 23 * layer + need.scratch + kept + slots * 6144L * n
        assertEquals(LoadParts.largerPassNeeds(file, config, n, slots, _ * 2L, kept, 0L), Some(full))
      }
    }
  }

  test("the Lightning host RAM warning omits the store prediction block and its experts") {
    LightningFiles.store { file =>
      assertEquals(NemoMemory.warning(file, Some(25000000000L)), None)
      val warning = NemoMemory.warning(file, Some(8L << 30)).get
      assert(warning.contains("24.3 GB") && warning.contains("21.0 GiB of routed experts"), warning)
    }
  }

  test("the first live state counts at admission and each slot has one at either KV precision") {
    LightningFiles.header { file =>
      val config = ModelConfig.fromGguf(file)
      val n = config.automaticContext
      def needs(row: Int => Long) = DeviceNeeds(file, None, config, Transformer.DefaultBatch, n, row)
      val native = needs(_ * 2L)
      val exact = needs(_ * 4L)
      val packed = needs(KvCacheType.q8RowBytes)
      assertEquals(config.statePlanes(n), Seq(48234496L, 1695744L))
      for (need, row) <- Seq(native -> 6144L, exact -> 12288L, packed -> 3264L) do
        assertEquals(need.cache(config.trainedContext), row * config.trainedContext)
        val fixed = need.weights + need.scratch + state
        assertEquals(need.needs(n), fixed + row * n)
        val enough = MemoryUse(fixed + row * n, 4L << 30)
        assertEquals(need.refusal(enough), None)
        val less = need.refusal(enough.copy(free = fixed - 1)).get
        assert(less.contains("live state") && !less.contains("--context"), less)
      val page = 2L << 20
      val rounded = native.copy(page = page)
      assertEquals(rounded.needs(0), rounded.weights + rounded.scratch + 24 * page)
      val slots = 4
      val wanted = KvFormatNeeds(n, slots, native, packed, Set(128), None)
      val room = native.weights + native.scratch + slots * state + 2 * native.cache(n, slots)
      assertEquals(wanted.choose(room, Set(128)).format, KvCacheType.Native)
      // The caches may take half of what is free beside the model, rounded up.
      assertEquals(wanted.choose(room - 2, Set(128)).format, KvCacheType.Q8)
    }
  }

  test("automatic context leaves room for the live states, marks and one growing cache beside partial experts") {
    LightningFiles.header { file =>
      val config = ModelConfig.fromGguf(file)
      val limit = config.trainedContext
      for (gib, slots) <- Seq(4 -> 1, 6 -> 4, 16 -> 32, 24 -> 32); bytes <- Seq(2L, 4L) do
        val need = DeviceNeeds(file, None, config, Transformer.DefaultBatch, config.automaticContext, _ * bytes)
        val capacity = gib.toLong << 30
        val free = capacity - need.weights - need.scratch
        val room = free - (if bytes == 4 then pair else stage) - Footprint.ScratchReserve // exact products stage one expert
        val held = LongAdder()
        val device = new Counting:
          override def deviceMemory = Some(MemoryUse(free, capacity))
          override def kvCacheBytes(layout: KvLayout): Long = 2 * bytes * layout.elements
          override def reserve(bytes: Long, lending: Long): Unit = held.add(bytes)
          override private[scallama] def lentKvRoom(reserved: Long, first: Long, planes: Seq[Long]) =
            Some(room - (held.sum - reserved) - planes.sum)
        Using.resource(device) { backend =>
          // The full batch's scratch is already deducted. A small batch keeps the simulation's host array small.
          val model = Transformer(backend, file, maxBatch = 8)
          val options = EngineOptions(parallel = slots, contextAsFits = true)
          val ordinary = Engine.slotContext(config.automaticContext, options, Some(free), model.cacheBytes)
          val initial = config.statePlanes(ordinary, SessionCache.First)
          val kv = Engine.cacheBudget(ordinary, slots, Some(free), model.cacheBytes)
          backend.reserve(kv.reserved + SlotMemory.laterState(model, ordinary, slots, SessionCache.First))
          val each = SlotMemory.residentContext(model, ordinary, slots, None, kv, None, initial)
          def required(n: Int): Long =
            val cache = 3072L * bytes * n
            slots * (state * (1 + Transformer.MaxMarks) + cache) + (if n > SessionCache.Small then cache else 0L)
          val least = ordinary.min(SessionCache.First)
          if required(least) > room then assertEquals(each, least)
          else
            assert(required(each) <= room, clues(gib, slots, bytes, each))
            assert(each == limit || required(each + 1) > room, clues(gib, slots, bytes, each))
          val finalKv = SlotMemory.Reservation(ordinary, SessionCache.First, kv).resize(model, slots, Some(free), None)(each, SessionCache.Small).kv
          assertEquals(held.sum + initial.sum + finalKv.more, required(each))
          if gib == 4 && bytes == 4 then
            val pool = ExpertPools.exact(Seq(ExpertPools.Size(pair, 23 * 128, 6)), free, required(each), None)
            assertEquals(pool.staging, pair)
            assert(each > least)
          if gib == 4 && bytes == 2 then
            val pool = ExpertPools.partial(Seq(ExpertPools.Size(pair, 23 * 128, 6)), stage, free, required(each), None)
            assertEquals(pool.staging, 0L)
            assertEquals(pool.slots.head.toLong, (free - required(each) - Footprint.ScratchReserve).max(0L) / pair)
        }
    }
  }

  test("each Q4_0 expert uses one pair and zero resident slots still allow staged misses") {
    LightningFiles.header { file =>
      val up = file.tensor("blk.1.ffn_up_exps.weight")
      val down = file.tensor("blk.1.ffn_down_exps.weight")
      val layer = DevExperts(0, up, up, down, 6, ungated = true)
      assertEquals(layer.slotBytes, pair)
      assertEquals(layer.count * layer.slotBytes, stage)
      val sizes = Seq(ExpertPools.Size(layer.slotBytes, 23 * layer.count, layer.used))
      val reserved = state + 6144L * 4096
      val fixed = reserved + Footprint.ScratchReserve
      assertEquals(ExpertPools.partial(sizes, stage, fixed + stage, reserved, Some(0L)), ExpertPools.Partial(Seq(0), stage))
      assertEquals(ExpertPools.exact(sizes, fixed + pair, reserved, Some(0L)), ExpertPools.Partial(Seq(0), pair))
      val failure = intercept[IllegalArgumentException](ExpertPools.exact(sizes, fixed + pair - 1, reserved, None))
      assert(failure.getMessage.contains("stage one expert"))
      assertEquals(ExpertCache.atLoad(routed, None, fixed + routed, reserved, 0L), ExpertLoad.Fill(routed))
      assertEquals(ExpertCache.atLoad(routed, None, fixed + routed - 1, reserved, 0L), ExpertLoad.Scratch)
    }
  }

  test("list distinguishes the Lightning text file from MTP and media, and the host RAM warning names the mapped experts") {
    import MadeUpGguf.{Meta, Tensor}
    LightningFiles.header { file =>
      val model = StoredModel("lightning", file.byteSize, file.path, None)
      val listed = ListCommand.described(model)
      assertEquals(listed.kind, ModelKind.Text)
      assertEquals(listed.described, "text")
      assertEquals(listed.state, "supported, not tested")
      assertEquals(ListCommand.described(model.copy(projector = Some(file.path))).kind, ModelKind.Unsupported("nemotron_h_moe, vision"))
      val warning = NemoMemory.warning(file, Some(8L << 30)).get
      assert(warning.contains("Lightning") && warning.contains("15.4 GiB of routed experts"), warning)
      assertEquals(NemoMemory.warning(file, Some(file.byteSize)), None)
    }
    def kind(extra: Seq[(String, Meta)], tensors: Seq[Tensor]) =
      MadeUpGguf.withFile(Seq("general.architecture" -> Meta.Str("nemotron_h_moe")) ++ extra, tensors) { file =>
        ListCommand.described(StoredModel("lightning", file.byteSize, file.path, None)).kind
      }
    assertEquals(kind(Seq("nemotron_h_moe.nextn_predict_layers" -> Meta.Num(1)), Nil), ModelKind.Unsupported("nemotron_h_moe, MTP"))
    assertEquals(kind(Nil, Seq(Tensor("blk.52.nextn.eh_proj.weight", Seq(1)))), ModelKind.Unsupported("nemotron_h_moe, MTP"))
    assertEquals(kind(Seq("general.type" -> Meta.Str("mmproj")), Nil), ModelKind.Unsupported("nemotron_h_moe, mmproj"))
  }

  test("automatic KV choice cannot promise a native floor that saved states and staging would consume") {
    LightningFiles.header { file =>
      val config = ModelConfig.fromGguf(file)
      val n = config.automaticContext
      def need(row: Int => Long) = DeviceNeeds(file, None, config, Transformer.DefaultBatch, n, row)
      val native = need(_ * 2L)
      val slots = 22
      val least = KvFormatNeeds.NativeFloor
      val wanted = KvFormatNeeds(n, slots, native, need(KvCacheType.q8RowBytes), Set(128), None, floor = Some(least))
      val required = native.weights + native.scratch + slots * (1 + Transformer.MaxMarks) * state +
        stage + Footprint.ScratchReserve + native.cache(least, slots + 1)
      assertEquals(wanted.choose(required, Set(128)).format, KvCacheType.Native)
      assertEquals(wanted.choose(required - 1, Set(128)).format, KvCacheType.Q8)
      assertEquals(wanted.choose(10L << 30, Set(128)).format, KvCacheType.Q8)
    }
  }

  test("exact products keep room for an expert, whatever length the first cache has"):
    val page = 2L << 20
    val row = 12288L // K and V of a position
    val free = 4L << 30
    def rounded(positions: Int) = 2 * ((positions * row / 2 + page - 1) / page * page)
    for planned <- Seq(4096, 512); first <- Seq(512, 1024, 4096) do
      val room = free - ExpertPools.stage(pair, 128, exact = true, page) - Footprint.ScratchReserve - (rounded(planned) - planned * row)
      val held = room + rounded(first) - first * row
      assertEquals(ExpertPools.exact(Seq(ExpertPools.Size(pair, 23 * 128, 6)), free, held, None).staging, pair, clues(planned, first))
