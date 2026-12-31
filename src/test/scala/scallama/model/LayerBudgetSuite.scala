package scallama.model

import scala.collection.mutable.ArrayBuffer
import scala.util.Using
import scallama.backend.{CpuBackend, KvCacheType, KvLayout}
import scallama.gguf.TensorInfo

class LayerBudgetSuite extends munit.FunSuite:
  import LayerBudget.{Device, Pair, Room, Single, Use, choose}
  import SlidingWindowFixture.{batch, dim, modelFile, tokens}

  private final case class Layer(weights: Long, kv: Long)
  private final case class Usage(cut: Int, primary: BigInt, other: BigInt)

  private def check(a: Room, b: Room, layers: IndexedSeq[Layer], head: Long): Unit =
    // Enumerate every placement with unbounded integers, including the two whole models.
    def bytes(room: Room, range: IndexedSeq[Layer]): BigInt =
      range.foldLeft(BigInt(room.fixed))((total, layer) => total + layer.weights + layer.kv)
    val all = Seq(Usage(layers.size, bytes(a, layers) + head, 0), Usage(0, 0, bytes(b, layers) + head))
    val pairs = for
      reverse <- Seq(false, true)
      cut <- 1 until layers.size
    yield
      val prefix = layers.take(cut)
      val suffix = layers.drop(cut)
      if reverse then Usage(-cut, bytes(a, suffix) + head, bytes(b, prefix))
      else Usage(cut, bytes(a, prefix), bytes(b, suffix) + head)
    def excess(p: Usage): BigInt = (p.primary - a.free).max(p.other - b.free)
    val expected = all.find(excess(_) <= 0).orElse {
      pairs.filter(excess(_) <= 0).minByOption(p => (excess(p), p.cut < 0, p.cut.abs))
    }
    def cost(range: Range): Long =
      val output = if range.last == layers.size - 1 then head else 0L
      range.foldLeft(output)((total, i) => Math.addExact(total, Math.addExact(layers(i).weights, layers(i).kv)))
    val actual = choose(layers.size, Device(1, a, cost), Device(2, b, cost)).map {
      case Single(Use(1, n)) => Usage(layers.size, n, 0)
      case Single(only) => Usage(0, 0, only.bytes)
      case Pair(cut, Use(1, left), Use(2, right)) => Usage(cut, left, right)
      case Pair(cut, Use(2, right), Use(1, left)) => Usage(-cut, left, right)
      case pair => fail(s"unexpected owners $pair")
    }
    assertEquals(actual, expected, clues(a, b, layers, head))

  test("all four-layer orders and budgets agree with counting both ranges at every cut"):
    val sizes = Vector(Layer(weights = 1, kv = 1), Layer(weights = 1, kv = 2), Layer(weights = 3, kv = 1))
    for
      a <- sizes
      b <- sizes
      c <- sizes
      d <- sizes
      left <- 1L to 15L
      right <- 1L to 15L
    do check(Room(free = left, fixed = 1), Room(free = right, fixed = 3), Vector(a, b, c, d), head = 2)

  test("one layer cannot be divided and an output head can change the device order"):
    val small = Layer(weights = 1, kv = 1)
    check(Room(2, 0), Room(2, 0), Vector(small), head = 1)
    check(Room(5, 0), Room(2, 0), Vector(small, small), head = 3)
    intercept[IllegalArgumentException](Room(-1, 0))
    intercept[IllegalArgumentException](Room(1, -1))

  test("overflow on either device rules out that placement alone"):
    val full = Room(free = Long.MaxValue, fixed = 1)
    val exact = Layer(weights = Long.MaxValue - 2, kv = 1)
    val large = Layer(weights = Long.MaxValue, kv = 1)
    val small = Layer(weights = 1, kv = 1)
    check(full, full, Vector(exact, exact), head = 0)
    check(full, full, Vector(exact, small, small), head = 0)
    check(full, full, Vector(small, small, exact), head = 0)
    check(full, full, Vector(small, large), head = 0)
    check(full, full, Vector(small, exact, small), head = 1)
    check(full, Room(Long.MaxValue, Long.MaxValue - 1), Vector(small, small), head = Long.MaxValue - 3)

  test("a nonmonotone allocation cost is evaluated separately on each device"):
    val a = Device(1, Room(10, 1), range => if range == (0 until 3) then 8 else 11)
    val b = Device(2, Room(7, 1), range => if range == (3 until 5) then 6 else 7)
    assertEquals(choose(5, a, b), Some(Pair(3, Use(1, 9), Use(2, 7))))

  private class Recorder(format: KvCacheType) extends CpuBackend(format):
    private val loaded = ArrayBuffer.empty[TensorInfo]
    val writes = ArrayBuffer.empty[Int]
    val allocations = ArrayBuffer.empty[Long]
    def bytes: Long = loaded.iterator.map(_.elems * 4L).sum
    def globals: List[String] = loaded.iterator.map(_.name).filterNot(_.startsWith("blk.")).toList.sorted
    override def weight(t: TensorInfo): Weight =
      loaded += t
      super.weight(t)
    override def write(dst: Buf, src: Array[Float], elems: Int): Unit =
      writes += elems
      super.write(dst, src, elems)
    override def kvCache(layout: KvLayout): KvCache =
      val cache = super.kvCache(layout)
      val bytes = cache.packed match
        case None => (cache.k.iterator ++ cache.v.iterator).map(_.length * 4L).sum
        case Some(q) => (q.k.iterator ++ q.v.iterator).map(_.length.toLong).sum
      allocations += bytes
      cache

  for
    format <- Seq(KvCacheType.Native, KvCacheType.Q8)
    paged <- Seq(false, true)
  do test(s"the $format budget fits exactly with two slots, a tied head and sharing set to $paged"):
    modelFile(17, everywhere = true, family = "qwen3", attentionShape = Some(2 -> 34), trained = 128) { original =>
      val file = original.presented(original.metadata, original.tensors.removed("output.weight"))
      Using.Manager { use =>
        val first = use(Recorder(format))
        val last = use(Recorder(format))
        val block = file.tensors.valuesIterator.filter(_.name.startsWith("blk.0.")).map(_.data.byteSize()).sum
        val head = List("output_norm.weight", "token_embd.weight")
        val globals = head.map(file.tensor(_).data.byteSize()).sum
        val rows = if paged then 128 else 65
        val rowBytes = if format == KvCacheType.Q8 then 2L * 34 else 4L * 34
        val layer = block + 2 * rows * 2 * rowBytes
        val a = Room(free = 2 * layer + 3, fixed = 3)
        val b = Room(free = 3 * layer + globals + 5, fixed = 5)
        val budget = LayerBudget(file, batch, context = 65, slots = 2, sharing = paged)
        assert(budget.load(first, last, a.copy(free = a.free - 1), b).isEmpty)
        assert(budget.load(first, last, a, b.copy(free = b.free - 1)).isEmpty)
        assertEquals((first.bytes, last.bytes), (0L, 0L))
        val split = budget.load(last, first, b, a).get
        assertEquals(split.model.placement.map(_.count), Some(2))
        val whole = Transformer(use(CpuBackend(format)), file, maxBatch = batch, positions = 65)
        val prompt = Input.tokens(tokens(batch, 3))
        val expected = use(whole.newSession(65)).eval(prompt)
        val session = use(split.newSession())
        assertEquals((session.contextSize, session.paged), (65, paged))
        val actual = session.eval(prompt)
        assert(expected.forall(_.isFinite))
        assert(java.util.Arrays.equals(actual, expected))
        assertEquals(file.tensor("blk.0.attn_q.weight").rows, 68)
        assertEquals(last.writes.toList, List(batch * dim))
        assertEquals(first.globals, List.empty[String])
        assertEquals(last.globals, head)
        assertEquals(first.bytes, 2 * block)
        assertEquals(last.bytes, 3 * block + globals)
        val other = use(split.newSession())
        session.eval(Input.tokens(tokens(65 - batch, 7)))
        other.eval(Input.tokens(tokens(65, 5)))
        assertEquals((session.position, other.position), (65, 65))
        val count = if paged then 4 else 2
        assertEquals(first.allocations.length, count)
        assertEquals(last.allocations.length, count)
        assertEquals(first.bytes + first.allocations.sum + a.fixed, a.free)
        assertEquals(last.bytes + last.allocations.sum + b.fixed, b.free)
      }.get
    }

  test("a shorter context fits a single device and leaves the other unloaded"):
    modelFile(19, everywhere = true, family = "qwen3") { file =>
      val block = 6336L
      val head = 1152L
      val room = Room(5 * (block + 8 * 8 * 32) + head, fixed = 0)
      for onPrimary <- Seq(true, false) do Using.Manager { use =>
        val first = use(Recorder(KvCacheType.Native))
        val last = use(Recorder(KvCacheType.Native))
        val a = if onPrimary then room else Room(0, 0)
        val small = LayerBudget(file, batch, context = 32, slots = 1, sharing = false)
        val loaded = small.load(first, last, a, room).get
        assert(loaded.model.placement.isEmpty)
        assertEquals(use(loaded.newSession()).contextSize, 32)
        assert(loaded.model.backend eq (if onPrimary then first else last))
        assertEquals((if onPrimary then last else first).bytes, 0L)
        val larger = LayerBudget(file, batch, context = 33, slots = 1, sharing = false)
        assert(larger.load(first, last, Room(0, 0), room).isEmpty)
      }.get
    }

  for format <- Seq(KvCacheType.Native, KvCacheType.Q8) do
    test(s"the $format estimate refuses a private KV plane too large for a CPU array"):
      val context = 1 << 28
      modelFile(29, everywhere = true, family = "qwen3", trained = context) { file =>
        Using.Manager { use =>
          val a = use(Recorder(format))
          val b = use(Recorder(format))
          val budget = LayerBudget(file, batch, context, slots = 1, sharing = false)
          val room = Room(60000000000L, 0)
          assert(budget.load(a, b, room, room).isEmpty)
          assertEquals((a.bytes, b.bytes), (0L, 0L))
        }.get
      }

  test("free bytes cannot make an oversized residual buffer addressable"):
    modelFile(39, everywhere = true, family = "llama") { file =>
      // A long pass has four batches of sixteen floats per row.
      intercept[IllegalArgumentException](LayerBudget(file, 1 << 25, context = 64, slots = 1, sharing = false))
    }
