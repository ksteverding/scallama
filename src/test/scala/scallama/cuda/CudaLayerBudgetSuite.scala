package scallama.cuda

import scallama.backend.KvCacheType.{Auto, Native, Q8}
import scallama.gguf.{GgmlType, GgufFile, MetaValue}
import scallama.model.{LayerBudget, SlidingWindowFixture}

class CudaLayerBudgetSuite extends munit.FunSuite:
  import CudaLayerBudget.Card
  import LayerBudget.{Pair, Room, Single, Use}
  import SlidingWindowFixture.{batch, modelFile}

  private val mib = 1L << 20
  private val slab = 128 * mib
  private val page = 2 * mib

  /** Scale the header alone. Both attention and feed-forward shapes agree
    * with the metadata. The budget must never read these tensor bodies.
    */
  private final case class Shape(dim: Int, ffn: Int, heads: Int, kvHeads: Int, headDim: Int, vocab: Int):
    def header(original: GgufFile, output: GgmlType = GgmlType.F32): GgufFile =
      val meta = original.metadata.updated("llama.embedding_length", MetaValue.Num(dim))
        .updated("llama.feed_forward_length", MetaValue.Num(ffn))
        .updated("llama.attention.head_count", MetaValue.Num(heads))
        .updated("llama.attention.head_count_kv", MetaValue.Num(kvHeads))
        .updated("llama.attention.key_length", MetaValue.Num(headDim))
      val tensors = original.tensors.map { (name, tensor) =>
        val shape =
          if name == "token_embd.weight" || name == "output.weight" then IArray(vocab, dim)
          else if name.endsWith("_norm.weight") then IArray(dim)
          else if name.endsWith("attn_k.weight") || name.endsWith("attn_v.weight") then IArray(kvHeads * headDim, dim)
          else if name.endsWith("attn_q.weight") then IArray(heads * headDim, dim)
          else if name.endsWith("attn_output.weight") then IArray(dim, heads * headDim)
          else if name.endsWith("ffn_down.weight") then IArray(dim, ffn)
          else if name.contains(".ffn_") then IArray(ffn, dim)
          else fail(s"unexpected tensor $name")
        name -> tensor.copy(shape = shape, tpe = if name == "output.weight" then output else tensor.tpe)
      }
      original.presented(meta, tensors)

  test("both ranges pay for private planes or whole pages and their address tables"):
    modelFile(29, everywhere = true, family = "llama", trained = 129, attentionShape = Some(2 -> 10)) { file =>
      // Four rows of 188 floats across the buffers and a single unused float.
      val common = slab + 4L * (4 * 188 + 1)
      val output = 4L * 32 * (17 + 16 + 16)
      // Two slots of 129 tokens each need six pages and two tables of four addresses.
      for (format, exact, sharing, left, right) <- Seq(
        (Native, false, false, 20736L, 31104L),
        (Native, true, false, 41280L, 61920L),
        (Q8, false, false, 35088L, 52632L),
        (Native, false, true, 30784L, 46144L),
        (Q8, false, true, 52288L, 78400L)
      ) do
        val request = LayerBudget(file, batch, context = 129, slots = 2, sharing = sharing)
        val plan = CudaLayerBudget(request, format, exact)
        val a = Card(0, Room(common + left + 123, fixed = 123), granule = 1)
        val b = Card(1, Room(common + right + output + 456, fixed = 456), granule = 1)
        val expected = Pair(2, Use(0, a.room.free), Use(1, b.room.free))
        assertEquals(plan.choose(a, b), Some(expected), clues(format, exact, sharing))
        def less(card: Card) = card.copy(room = card.room.copy(free = card.room.free - 1))
        assertEquals(plan.choose(less(a), b), None)
        assertEquals(plan.choose(a, less(b)), None)
    }

  test("each card packs its own page slabs and rounds each slot's table"):
    modelFile(31, everywhere = true, family = "llama", trained = 5825, attentionShape = Some(2 -> 10)) { file =>
      def prices(context: Int) = CudaLayerBudget(LayerBudget(file, batch, context, slots = 3, sharing = true), Native, exact = false)
      val a = Card(0, Room(slab + 3012 + 1400832, fixed = 0), granule = 1)
      // Ten common buffers, three for the output, three tables, one slab for 273 pages.
      val b = Card(1, Room(slab + 17 * page, fixed = 0), granule = page)
      val both = prices(5824)
      assertEquals(both.device(a).fit(0 until 2), Some(Use(0, a.room.free)))
      assertEquals(both.device(b).fit(2 until 5), Some(Use(1, b.room.free)))
      // Reversing the order saves three large output allocations on b.
      // Its fourth layer costs only one extra page slab.
      val first = slab + (10 + 3 + 2) * page
      val last = slab + 3012 + 6272 + 273 * 2560 + 3 * 1024
      assertEquals(both.choose(a, b), Some(Pair(4, Use(1, first), Use(0, last))))
      val more = prices(5825)
      assertEquals(more.device(a).bytes(0 until 2), slab + 3012 + 1416192)
      assertEquals(more.device(b).bytes(2 until 5), b.room.free + page)
      assertEquals(more.device(b).fit(2 until 5), None)
    }

  test("aligning every FP16 layer can force an extra granule per plane"):
    modelFile(33, everywhere = true, family = "llama", trained = 58254, attentionShape = Some(2 -> 6)) { file =>
      def prices(context: Int) = CudaLayerBudget(LayerBudget(file, batch, context, slots = 2, sharing = false), Native, exact = false)
      val a = Card(0, Room(slab + 14 * page, fixed = 0), granule = page)
      val b = Card(1, Room(slab + 17 * page, fixed = 0), granule = page)
      assertEquals(prices(58253).choose(a, b), Some(Pair(2, Use(0, a.room.free), Use(1, b.room.free))))
      // Three layers use 2,097,144 bytes before alignment and 2,097,168 after it.
      assertEquals(prices(58254).choose(a, b), None)
    }

  test("the device that can store the recoded output goes last"):
    modelFile(33, everywhere = true, family = "llama", trained = 58253, attentionShape = Some(2 -> 6)) { original =>
      // Only the shape and type are read. One million blocks of Q5_0 become
      // 34 MiB of Q8_0 or 128 MiB of floats, before padding.
      val shape = Shape(dim = 2048, ffn = 256, heads = 2, kvHeads = 1, headDim = 6, vocab = 16384)
      val file = shape.header(original, output = GgmlType.Q5_0)
      val head = file.tensor("output.weight")
      val request = LayerBudget(file, batch, context = 58253, slots = 2, sharing = false)
      assertEquals((head.rows, head.cols), (request.config.vocabSize, request.config.dim))
      val plan = CudaLayerBudget(request, Native, exact = false)
      val a = Card(0, Room(198 * mib, fixed = 0), granule = page)
      val b = Card(1, Room(156 * mib, fixed = 0), granule = page)
      assertEquals(plan.choose(a, b), Some(Pair(2, Use(1, b.room.free), Use(0, a.room.free))))
      val floats = a.copy(readable = _ == GgmlType.F32)
      assertEquals(plan.device(floats).bytes(2 until 5), 292 * mib)
      assertEquals(plan.choose(floats, b), None)
    }

  test("the estimate requires distinct cards and one resolved cache format"):
    modelFile(37, everywhere = true, family = "llama") { file =>
      val request = LayerBudget(file, batch, context = 64, slots = 1, sharing = false)
      intercept[IllegalArgumentException](CudaLayerBudget(request, Auto, exact = false))
      intercept[IllegalArgumentException](CudaLayerBudget(request, Q8, exact = true))
      val one = Card(0, Room(slab, 0), granule = page)
      intercept[IllegalArgumentException](CudaLayerBudget(request, Native, exact = false).choose(one, one))
    }

  test("free budgets from 4 to 128 GiB agree with counting how many complete layers each card can hold"):
    modelFile(47, everywhere = true, family = "llama", trained = 65536) { original =>
      val file = Shape(dim = 8192, ffn = 32768, heads = 64, kvHeads = 8, headDim = 128, vocab = 65536).header(original)
      val sizes = Seq(4, 6, 8, 10, 12, 16, 20, 22, 24, 32, 48, 64, 80, 96, 128)
      val reserve = 512 * mib
      def card(index: Int, gib: Int) = Card(index, Room(gib * 1024L * mib, reserve), granule = page)
      for context <- Seq(4096, 65536); slots <- Seq(1, 4, 16) do
        val model = LayerBudget(file, batch, context, slots, sharing = false)
        val prices = CudaLayerBudget(model, Native, exact = false)
        // The seven large matrices are exact multiples of 2 MiB. Each needs
        // another granule for padding. The norms fit in one slab per card.
        val block = (3 * 1024 + 2 * 256 + 2 * 32) * mib + 7 * page
        val layer = block + 2L * 2 * 1024 * context * slots
        val fixed = reserve + slab + 10 * page
        val head = 2048 * mib + page + 12 * mib
        val whole = fixed + 5 * layer + head
        def capacity(c: Card, extra: Long) = (c.room.free - fixed - extra).max(0L) / layer
        def fits(a: Card, b: Card) = capacity(a, 0).min(4L) + capacity(b, head).min(4L) >= 5
        for left <- sizes; right <- sizes do
          val a = card(0, left)
          val b = card(1, right)
          val single = Seq(a, b).find(_.room.free >= whole)
          val actual = prices.choose(a, b)
          val info = clues(left, right, context, slots)
          actual match
            case Some(Single(only)) => assertEquals(Some(only), single.map(c => Use(c.ordinal, whole)), info)
            case Some(Pair(cut, first, last)) =>
              assert(single.isEmpty, info)
              assertEquals(Set(first.owner, last.owner), Set(0, 1), info)
              assert(cut > 0 && cut < model.config.layers, info)
              assertEquals(first.bytes, fixed + cut * layer, info)
              assertEquals(last.bytes, fixed + (5 - cut) * layer + head, info)
              val cards = Seq(a, b)
              assert(first.bytes <= cards(first.owner).room.free && last.bytes <= cards(last.owner).room.free, info)
            case None => assert(single.isEmpty && !fits(a, b) && !fits(b, a), info)
    }
