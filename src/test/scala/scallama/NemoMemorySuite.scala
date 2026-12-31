package scallama

import java.io.RandomAccessFile
import java.nio.file.{Files, StandardCopyOption}
import java.util.concurrent.atomic.LongAdder
import scala.util.Using
import scallama.backend.{CpuBackend, Footprint, KvLayout, MemoryUse}
import scallama.gguf.{GgufFile, TensorInfo}
import scallama.model.{BigHeaders, DeviceNeeds, ModelConfig, SessionCache, StoredModel, Transformer}

class NemoMemorySuite extends munit.FunSuite:
  private val fileBytes = 53382640032L
  private val expertBytes = 47915728896L

  /** Only the directory of Nano, with a hole in place of its weights. */
  private def nano(check: GgufFile => Unit): Unit =
    val path = Files.createTempFile("nano", ".gguf")
    try
      Using.resource(getClass.getResourceAsStream("/nemochonk/nano.header"))(Files.copy(_, path, StandardCopyOption.REPLACE_EXISTING))
      Using.resource(new RandomAccessFile(path.toFile, "rw"))(_.setLength(fileBytes))
      Using.resource(GgufFile.open(path))(check)
    finally Files.deleteIfExists(path): Unit

  /** Count the decoder's requests without allocating the buffers. The card widens vectors to F32. */
  private class Counting extends CpuBackend():
    val weights = LongAdder()
    val scratch = LongAdder()
    override def alloc(elems: Int): Buf =
      scratch.add(4L * elems)
      Array.emptyFloatArray
    override def weight(t: TensorInfo): Weight =
      weights.add(if t.shape.length == 1 then 4L * t.elems else t.data.byteSize())
      CpuBackend.Matrix.mapped(t)

  test("Nano keeps the embedding and routed experts on the host and counts the entire pass on the card") {
    nano { file =>
      val config = ModelConfig.fromGguf(file)
      val batch = Transformer.DefaultBatch
      val need = DeviceNeeds(file, None, config, batch, SessionCache.First, _ * 2L)
      Using.resource(new Counting) { counted =>
        val model = Transformer(counted, file, maxBatch = batch)
        assertEquals(model.maxPass, 4 * batch)
        assertEquals(counted.weights.sum, 53363369260L - expertBytes - file.tensor("token_embd.weight").data.byteSize())
        assertEquals(Map("weights" -> need.weights, "scratch" -> need.scratch),
          Map("weights" -> counted.weights.sum, "scratch" -> counted.scratch.sum))
      }
      assert(need.refusal(MemoryUse(4L << 30, 4L << 30)).isDefined)
    }
  }

  test("Flash counts the loaded projections and scratch, and only the active experts in a larger pass") {
    import scallama.gguf.GgmlType.{IQ2_XXS, MXFP4, Q2_K}
    val context = 32768
    val batch = LoadParts.LargerPass
    // Each of the 36 routed layers has 512 experts. The IQ file ends with an unused MXFP4 prediction block.
    val elements = 36L * 512 * 7168 * 1536
    for (id, up, down) <- Seq(("flash2", MXFP4, Q2_K), ("flashiq", IQ2_XXS, IQ2_XXS)) do
      BigHeaders.open(id) { file =>
        val card = new Counting:
          override private[scallama] val cudaOrdinal = Some(0)
        Using.resource(card) { counted =>
          val model = Transformer(counted, file, maxBatch = batch)
          val need = DeviceNeeds(file, None, model.config, batch, context, _ * 4L)
          assertEquals(need.weights, counted.weights.sum, id)
          assertEquals(need.scratch, counted.scratch.sum, id)
          val whole = LoadParts.largerPassNeeds(file, model.config, context, 1, _ * 4L, 0L, 0L)
          val experts = up.byteSize(elements) + down.byteSize(elements)
          assertEquals(whole, Some(need.weights + need.scratch + model.cacheBytes(context) + experts), id)
        }
      }
  }

  test("Nano's automatic context fits the index and KV of every slot beside a layer of experts on 16 and 24 GiB") {
    nano { file =>
      val config = ModelConfig.fromGguf(file)
      val ordinary = config.automaticContext
      val stage = expertBytes / config.nemo.get.routed.count(_ > 0)
      for slots <- Seq(1, 4, 32); bytes <- Seq(2L, 4L) do
        val need = DeviceNeeds(file, None, config, Transformer.DefaultBatch, ordinary, _ * bytes)
        val row = 4096L * bytes
        val limits = Seq(16L << 30, 24L << 30).map { capacity =>
          val free = capacity - need.weights - need.scratch
          val room = free - stage - Footprint.ScratchReserve
          val held = LongAdder()
          val device = new Counting:
            override def deviceMemory = Some(MemoryUse(free, capacity))
            override def kvCacheBytes(layout: KvLayout): Long = layout.elements * 2 * bytes
            override def reserve(bytes: Long, lending: Long): Unit = held.add(bytes)
            override private[scallama] def lentKvRoom(reserved: Long, first: Long, state: Seq[Long]) =
              Some(room - (held.sum - reserved) - state.sum)
          Using.resource(device) { backend =>
            val model = Transformer(backend, file)
            val kv = Engine.cacheBudget(ordinary, slots, Some(free), model.cacheBytes)
            val initial = config.statePlanes(ordinary, SessionCache.First)
            backend.reserve(kv.reserved + SlotMemory.laterState(model, ordinary, slots, SessionCache.First))
            val each = SlotMemory.residentContext(model, ordinary, slots, None, kv, None, initial)
            // Each slot keeps its own marks, index and KV. Only one copy is in progress.
            def required(n: Int) =
              val index = 4096L * n + 4L
              val cache = row * n
              slots * (31653888L * (1 + Transformer.MaxMarks) + index + cache) + index.max(cache)
            assert(each > SessionCache.First && each <= config.trainedContext)
            assert(required(each) <= room, clues(each, room))
            assert(each == config.trainedContext || required(each + 1) > room, clues(each, room))
            assertEquals(model.cacheBytes(each), row * each)
            assertEquals(need.cache(each, slots), slots * row * each)
            val sized = SlotMemory.Reservation(ordinary, SessionCache.First, kv).resize(model, slots, Some(free), None)(each, SessionCache.First).kv
            assertEquals(held.sum + sized.more + initial.sum, required(each))
            each
          }
        }
        assert(limits.last > limits.head, clues(slots, bytes, limits))
        println(s"Nano simulated ${bytes * 8}-bit KV with $slots slots on 16 and 24 GiB fits ${limits.head} and ${limits.last} positions per slot")
    }
  }

  test("a draft in the shared passes shortens the resident context by its cache") {
    nano { file =>
      val config = ModelConfig.fromGguf(file)
      val ordinary = config.automaticContext
      val slots = 1
      val bytes = 2L
      val stage = expertBytes / config.nemo.get.routed.count(_ > 0)
      val need = DeviceNeeds(file, None, config, Transformer.DefaultBatch, ordinary, _ * bytes)
      val capacity = 24L << 30
      val free = capacity - need.weights - need.scratch
      val room = free - stage - Footprint.ScratchReserve
      val held = LongAdder()
      val device = new Counting:
        override def deviceMemory = Some(MemoryUse(free, capacity))
        override def kvCacheBytes(layout: KvLayout): Long = layout.elements * 2 * bytes
        override def reserve(bytes: Long, lending: Long): Unit = held.add(bytes)
        override private[scallama] def residentKvRoom(reserved: Long, first: Long, state: Seq[Long]) =
          Some(room - (held.sum - reserved) - state.sum)
      Using.resource(device) { backend =>
        val model = Transformer(backend, file)
        val kv = Engine.cacheBudget(ordinary, slots, Some(free), model.cacheBytes)
        val initial = config.statePlanes(ordinary, SessionCache.First)
        backend.reserve(kv.reserved + SlotMemory.laterState(model, ordinary, slots, SessionCache.First))
        val row = 4096L * bytes
        val plain = SlotMemory.residentContext(model, ordinary, slots, None, kv, None, initial)
        val drafted = SlotMemory.residentContext(model, ordinary, slots, None, kv, None, initial, draftBytes = n => row * n)
        // Each slot keeps its own marks, index and KV; the draft adds its cache to each slot.
        def required(n: Int) =
          val index = 4096L * n + 4
          val cache = row * n
          slots * (31653888L * (1 + Transformer.MaxMarks) + index + cache + row * n) + index.max(cache)
        assert(drafted < plain, clues(plain, drafted))
        assert(required(drafted) <= room, clues(drafted, room))
        assert(required(drafted + 1) > room, clues(drafted, room))
      }
    }
  }

  test("Nano keeps one old native KV cache on the card when host parking is not assured") {
    nano { file =>
      val config = ModelConfig.fromGguf(file)
      val slots = 4
      val context = config.automaticContext
      val marks = slots * Transformer.MaxMarks * 31653888L
      for bytes <- Seq(2L, 4L) do
        val device = new Counting:
          override def deviceMemory = Some(MemoryUse(16L << 30, 16L << 30))
          override def kvCacheBytes(layout: KvLayout): Long = layout.elements * 2 * bytes
        Using.resource(device) { backend =>
          val oldKv = 4096L * bytes * context
          assertEquals(NemoMemory.reserve(backend, config, context, slots), marks + slots * 4L + oldKv)
          assertEquals(NemoMemory.reserve(backend, config, 1, slots), marks)
        }
    }
  }

  test("Nano reserves whole device pages for the live and growing indexes only beyond the attention budget") {
    nano { file =>
      val page = 2L << 20
      val device = new Counting:
        override private[scallama] def allocationBytes(bytes: Long): Long = Math.ceilDiv(bytes, page) * page
      Using.resource(device) { backend =>
        val model = Transformer(backend, file)
        assertEquals(SlotMemory.stateGrowth(model, 1, 2048, 4), 0L)
        // Five pages for 2,049 index positions and one for the empty matrix plane.
        assertEquals(SlotMemory.stateGrowth(model, 2048, 2049, 4), (4 + 1) * 6 * page)
      }
      val card = new Counting:
        override private[scallama] val cudaOrdinal = Some(0)
        override private[scallama] def allocationBytes(bytes: Long): Long = Math.ceilDiv(bytes, page) * page
      Using.resource(card) { backend =>
        val model = Transformer(backend, file)
        // The old KV is larger than the old index. Both KV planes cross a page boundary.
        assertEquals(SlotMemory.stateGrowth(model, 2048, 2049, 4), (4 * 6 + 2) * page)
      }
    }
  }

  test("list takes NemoChonk with a prediction layer as text and refuses an image encoder in its file") {
    import MadeUpGguf.{Meta, Tensor}
    def kind(extra: Seq[(String, Meta)], tensors: Seq[Tensor]) =
      MadeUpGguf.withFile(Seq("general.architecture" -> Meta.Str("nemochonk")) ++ extra, tensors) { file =>
        ListCommand.described(StoredModel("nano", file.byteSize, file.path, None)).kind
      }
    assertEquals(kind(Nil, Nil), ModelKind.Text)
    assertEquals(kind(Seq("nemochonk.nextn_predict_layers" -> Meta.Num(1)), Seq(Tensor("blk.4.nextn.enorm.weight", Seq(1)))), ModelKind.Text)
    assertEquals(kind(Nil, Seq(Tensor("v.blk.0.attn_q.weight", Seq(1)))), ModelKind.Unsupported("nemochonk, vision"))
    assertEquals(kind(Seq("general.type" -> Meta.Str("mmproj")), Nil), ModelKind.Unsupported("nemochonk, mmproj"))
  }

  test("a host short of RAM sees the file and expert sizes before weight loading") {
    nano { file =>
      val warning = NemoMemory.warning(file, Some(32L << 30)).get
      assert(warning.contains("53.4 GB") && warning.contains("44.6 GiB of routed experts"), warning)
      assert(warning.contains("32.0 GiB") && warning.contains("disk"), warning)
      assertEquals(NemoMemory.warning(file, Some(fileBytes)), None)
      assertEquals(NemoMemory.warning(file, None), None)
    }
  }
