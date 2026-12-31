package scallama.model

import scala.collection.mutable
import scala.util.Using
import scallama.{PrefixReuse, Top, argMax}
import scallama.backend.{CpuBackend, KvCacheType, KvLayout, KvPages, Span}
import scallama.gguf.TensorInfo

class LayerSplitSuite extends munit.FunSuite:
  import SlidingWindowFixture.{batch, context, dim, modelFile, tokens}

  private def bits(row: Array[Float]): List[Int] =
    assert(row.forall(_.isFinite))
    row.map(java.lang.Float.floatToRawIntBits).toList

  private class Device(format: KvCacheType = KvCacheType.Native) extends CpuBackend(format):
    private val tables = mutable.ArrayBuffer.empty[KvPages[KvCache]]
    override def pagedKvCache(layout: KvLayout): KvCache =
      val cache = super.pagedKvCache(layout)
      tables += cache.paging.get.table
      cache
    def pages: Int = KvPages.unique(tables.toSeq).size
    val loaded = mutable.ArrayBuffer.empty[String]
    val writes = mutable.ArrayBuffer.empty[Array[Float]]
    val widths = mutable.ArrayBuffer.empty[Seq[Int]]
    override def weight(t: TensorInfo): Weight =
      loaded += t.name
      super.weight(t)
    override def write(dst: Buf, src: Array[Float], elems: Int): Unit =
      writes += src.take(elems)
      super.write(dst, src, elems)
    override def kvCache(layout: KvLayout): KvCache =
      widths += layout.layers.map(_.width)
      super.kvCache(layout)

  test("each layer has one owner and only the last device loads the output weights"):
    modelFile(19, everywhere = true, family = "qwen3") { file =>
      Using.Manager { use =>
        val first = use(Device())
        val last = use(Device())
        val model = LayerSplit(file, first, last, 2, batch, context)
        val layers = file.tensors.keys.filter(_.startsWith("blk.")).toSet
        val prefix = layers.filter(name => name.startsWith("blk.0.") || name.startsWith("blk.1."))
        assertEquals(first.loaded.toList.sorted, prefix.toList.sorted)
        assertEquals(last.loaded.toList.sorted, ((layers -- prefix) ++ Set("output_norm.weight", "output.weight")).toList.sorted)
        assertEquals(model.config.layers, 5)
        val session = use(model.newSession())
        assertEquals(session.contextSize, context)
        session.eval(Array(Input.token(3)))
        assertEquals(first.widths.toList, List(Seq(8, 8, 0, 0, 0)))
        assertEquals(last.widths.toList, List(Seq(0, 0, 8, 8, 8)))
      }.get
    }

  for format <- Seq(KvCacheType.Native, KvCacheType.Q8) do
    test(s"$format every cut sends the residual once per pass and preserves every score"):
      modelFile(27, everywhere = true, family = "qwen3", trained = 128) { file =>
        for cut <- 1 until 5 do Using.Manager { use =>
          val first = use(Device(format))
          val last = use(Device(format))
          val split = LayerSplit(file, first, last, cut, batch = 9, context = 96)
          val tapped = mutable.ArrayBuffer.empty[Float]
          val reference = use(new CpuBackend(format):
            override def read(src: Buf, offset: Int, dst: Array[Float]): Unit =
              super.read(src, offset, dst)
              if dst.length == dim then tapped ++= dst: Unit)
          val whole = Transformer(reference, file, maxBatch = 9, positions = 96)
          val a = use(split.newSession())
          val b = use(split.newSession())
          val x = use(whole.newSession(96))
          val y = use(whole.newSession(96))
          assertEquals(a.contextSize, 96)
          // The lens on the whole model reads the same rows just after the cut layer.
          val prompt = Input.tokens(tokens(12, 5))
          val (expected, _) = whole.lensPass(y, prompt, prompt.indices.map(LensTap(cut - 1, _)))((_, _, scores) => bits(scores))
          assertEquals(bits(b.eval(prompt)), bits(expected))
          assertEquals(last.writes.size, 1)
          assertEquals(bits(last.writes.head), bits(tapped.toArray))
          last.writes.clear()
          val long = Input.tokens(tokens(69, 2))
          assertEquals(bits(a.eval(long)), bits(x.eval(long)))
          assertEquals(last.writes.map(_.length).toList, List(36 * dim, 33 * dim))
          val p = Input.tokens(tokens(7, 9))
          val q = Input.tokens(tokens(5, 6))
          def compare(one: Array[Input], two: Array[Input]) =
            val rows = split.evalTogether(Seq(a -> one, b -> two))
            assertEquals(rows.map(bits), whole.evalTogether(Seq(x -> one, y -> two)).map(bits))
            rows.map(row => Array(Input.token(argMax(row))))
          val next = compare(p, q)
          val decoded = (1 to 5).foldLeft(next)((pair, _) => compare(pair(0), pair(1)))
          val top = split.evalTogetherTop(Seq(b -> decoded(1), a -> decoded(0)), Sources.none, 5)
          val all = whole.evalTogether(Seq(y -> decoded(1), x -> decoded(0)))
          top.lazyZip(all).foreach { (got, row) =>
            val want = Top.of(row, 5)
            assertEquals(got.indices.toList, want.indices.toList)
            assertEquals(bits(got.values), bits(want.values))
          }
          assertEquals(last.writes.drop(2).map(_.length).toList, 12 * dim :: List.fill(6)(2 * dim))
          val verify = tokens(9, 4)
          assertEquals(a.evalEach(verify).map(bits), x.evalEach(verify).map(bits))
          assertEquals((a.position, b.position), (x.position, y.position))
        }.get
      }

  test("invalid ranges and dependencies are refused before either backend takes weights"):
    Using.Manager { use =>
      val first = use(Device())
      val last = use(Device())
      modelFile(1, everywhere = true, family = "llama") { file =>
        for cut <- Seq(-1, 0, 5, 6) do intercept[IllegalArgumentException](LayerSplit(file, first, last, cut, batch, context))
        intercept[IllegalArgumentException](LayerSplit(file, first, first, 2, batch, context))
        intercept[IllegalArgumentException](LayerSplit(file, first, last, 2, batch, context + 1))
      }
      modelFile(1, everywhere = true, family = "llama", routedFirst = true) { file =>
        intercept[IllegalArgumentException](LayerSplit(file, first, last, 2, batch, context))
      }
      modelFile(1) { file =>
        intercept[IllegalArgumentException](LayerSplit(file, first, last, 2, batch, context))
      }
      modelFile(1, everywhere = true, family = "qwen3", projection = Some(8), declareWidth = false) { file =>
        intercept[IllegalArgumentException](LayerSplit(file, first, last, 2, batch, context))
      }
      assert(first.loaded.isEmpty && last.loaded.isEmpty)
    }.get

  test("a refused batch takes no pages from either device"):
    modelFile(17, everywhere = true, family = "qwen3") { file =>
      Using.Manager { use =>
        val first = use(Device())
        val last = use(Device())
        val model = LayerSplit(file, first, last, 2, batch, context)
        def slot() = use(model.newSession(1, paged = true, first = 1, cuts = false, pages = false))
        val a = slot()
        val b = slot()
        val one = Array(Input.token(1))
        b.eval(one)
        assertEquals(List(first.pages, last.pages), List(1, 1))
        intercept[ContextOverflow](model.evalTogether(Seq(a -> one, b -> one)))
        assertEquals(List(a.position, b.position), List(0, 1))
        assertEquals(List(first.pages, last.pages), List(1, 1))
      }.get
    }

  test("both stages share a page, copy it on rewrite and drop new pages after a failed pass"):
    val page = KvPages.BlockSize
    modelFile(37, everywhere = true, family = "qwen3", trained = 160) { file =>
      Using.Manager { use =>
        val first = use(Device())
        val fault = IllegalStateException("failed after a KV write on the second stage")
        val last = use(new Device():
          private var armed = true
          override def kvStore(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf): Unit =
            super.kvStore(cache, layer, span, k, v)
            if armed && span.pos0 == page then
              armed = false
              assertEquals(List(first.pages, pages), List(4, 4))
              throw fault)
        val model = LayerSplit(file, first, last, cut = 2, batch = 4, context = 160)
        def slot() = use(model.newSession(160, paged = true, first = 4, cuts = false, pages = false))
        val donor = slot()
        val reader = slot()
        val slots = List(donor, reader)
        val common = Input.tokens(tokens(page - 1, 1))
        val prefix = common :+ Input.token(2)
        val next = Array(Input.token(4))
        donor.eval(prefix)
        assertEquals(PrefixReuse[model.type](model).borrow(reader, prefix ++ next, 0, slots), page)
        assertEquals(List(first.pages, last.pages), List(1, 1))
        assertEquals(reader.truncate(page - 1), page - 1)
        reader.eval(Array(Input.token(3)))
        assertEquals(List(first.pages, last.pages), List(2, 2))

        val pass = slots.map(_ -> next)
        assert(intercept[IllegalStateException](model.evalTogether(pass)) eq fault)
        assertEquals(slots.map(_.position), List(page, page))
        assertEquals(List(first.pages, last.pages), List(2, 2))
        intercept[IllegalArgumentException](reader.lastState)
        val whole = Transformer(use(CpuBackend()), file, maxBatch = 4, positions = 160)
        val expected = List(prefix, common :+ Input.token(3)).map { history =>
          bits(use(whole.newSession(160)).eval(history ++ next))
        }
        assertEquals(model.evalTogether(pass).map(bits).toList, expected)
        assertEquals(List(first.pages, last.pages), List(4, 4))
      }.get
    }

  test("sampling at a page boundary reserves no page before there is another token"):
    val page = KvPages.BlockSize
    modelFile(55, everywhere = true, family = "qwen3", trained = 2 * page) { file =>
      Using.Manager { use =>
        val first = use(Device())
        val last = use(Device())
        val model = LayerSplit(file, first, last, 2, batch, 2 * page)
        val slot = use(model.newSession(2 * page, paged = true, first = 1, cuts = false, pages = false))
        slot.eval(Input.tokens(tokens(page, 0)))
        assert(slot.capacity.roomForNext)
        assertEquals(List(first.pages, last.pages), List(1, 1))
        slot.eval(Array(Input.token(1)))
        assertEquals(List(first.pages, last.pages), List(2, 2))
      }.get
    }

  test("an oversized prompt reports the context even before any pages are acquired"):
    modelFile(55, everywhere = true, family = "qwen3") { file =>
      Using.Manager { use =>
        val model = LayerSplit(file, use(Device()), use(Device()), 2, batch, context)
        val slot = use(model.newSession(1, paged = true, first = 1, cuts = false, pages = false))
        val error = intercept[ContextOverflow](slot.eval(Input.tokens(tokens(2, 0))))
        assertEquals(error, ContextOverflow(2, 1))
      }.get
    }

  test("a failed rewrite of a shared page leaves both copies shared"):
    val page = KvPages.BlockSize
    val fault = IllegalStateException("refused suffix")
    modelFile(25, everywhere = true, family = "qwen3") { file =>
      Using.Manager { use =>
        val first = use(Device())
        val last = use(new Device():
          private var armed = true
          override def prepareKvAppend(cache: KvCache, from: Int, until: Int, optional: Boolean): Unit =
            super.prepareKvAppend(cache, from, until, optional)
            if armed && from == page - 1 then
              armed = false
              throw fault)
        val model = LayerSplit(file, first, last, 2, batch, page)
        def slot() = use(model.newSession(page, paged = true, first = 1, cuts = false, pages = false))
        val source = slot()
        val reader = slot()
        val prefix = Input.tokens(tokens(page, 0))
        source.eval(prefix)
        reader.borrow(source, prefix, page)
        assertEquals(reader.truncate(page - 1), page - 1)
        val next = Array(Input.token(2))
        assert(intercept[IllegalStateException](reader.eval(next)) eq fault)
        assertEquals(List(source.position, reader.position), List(page, page - 1))
        assertEquals(List(first.pages, last.pages), List(1, 1))
        val whole = Transformer(use(CpuBackend()), file, maxBatch = batch)
        assertEquals(bits(reader.eval(next)), bits(use(whole.newSession(page)).eval(prefix.init ++ next)))
        assertEquals(List(first.pages, last.pages), List(2, 2))
      }.get
    }

  test("a heap refusal on a new suffix page releases the prefix page too"):
    val page = KvPages.BlockSize
    val fault = OutOfMemoryError("no space for the second page")
    modelFile(27, everywhere = true, family = "qwen3", trained = 2 * page) { file =>
      Using.Manager { use =>
        val first = use(Device())
        val last = use(new Device():
          private var armed = true
          override def prepareKvAppend(cache: KvCache, from: Int, until: Int, optional: Boolean): Unit =
            if armed && from == page then
              armed = false
              throw fault
            super.prepareKvAppend(cache, from, until, optional))
        val model = LayerSplit(file, first, last, 2, batch, 2 * page)
        val reader = use(model.newSession(2 * page, paged = true, first = 1, cuts = false, pages = false))
        val prefix = Input.tokens(tokens(page, 0))
        val next = Array(Input.token(2))
        reader.eval(prefix)
        try
          reader.eval(next)
          fail("expected the injected allocation failure")
        catch case error: OutOfMemoryError => assert(error eq fault)
        assertEquals(reader.position, page)
        assertEquals(List(first.pages, last.pages), List(1, 1))
        val whole = Transformer(use(CpuBackend()), file, maxBatch = batch)
        assertEquals(bits(reader.eval(next)), bits(use(whole.newSession(2 * page)).eval(prefix ++ next)))
      }.get
    }

  test("a later verification chunk can still restore the borrowed tail"):
    val page = KvPages.BlockSize
    val fault = IllegalStateException("second verification chunk")
    modelFile(27, everywhere = true, family = "qwen3", trained = 2 * page) { file =>
      Using.Manager { use =>
        val first = use(Device())
        val last = use(new Device():
          private var armed = true
          override def prepareKvAppend(cache: KvCache, from: Int, until: Int, optional: Boolean): Unit =
            if armed && from > page then
              armed = false
              throw fault
            super.prepareKvAppend(cache, from, until, optional))
        val model = LayerSplit(file, first, last, 2, batch, 2 * page)
        def slot() = use(model.newSession(2 * page, paged = true, first = 1, cuts = false, pages = false))
        val source = slot()
        val reader = slot()
        val prefix = Input.tokens(tokens(page, 0))
        source.eval(prefix)
        reader.borrow(source, prefix, page)
        reader.truncate(page - 1)
        val next = tokens(model.maxPass + 1, 3)
        assert(intercept[IllegalStateException](reader.evalEach(next)) eq fault)
        assertEquals(reader.position, page - 1)
        assertEquals(List(first.pages, last.pages), List(1, 1))
        val whole = Transformer(use(CpuBackend()), file, maxBatch = batch)
        val reference = use(whole.newSession(2 * page))
        reference.eval(prefix.init)
        assertEquals(reader.evalEach(next).map(bits), reference.evalEach(next).map(bits))
      }.get
    }

  test("an interrupted batch releases both sets of pages and accepts a retry"):
    modelFile(41, everywhere = true, family = "qwen3") { file =>
      Using.Manager { use =>
        val first = use(Device())
        val last = use(Device())
        val model = LayerSplit(file, first, last, 2, batch, context)
        def slot() = use(model.newSession(context, paged = true, first = 1, cuts = false, pages = false))
        val a = slot()
        val b = slot()
        val one = Array(Input.token(3))
        val two = Array(Input.token(4))
        val requests = Seq(a -> one, b -> two)
        val stop = InterruptedException("interrupted while the batch held its pages")
        def cancel(): Unit =
          assertEquals((first.pages, last.pages), (2, 2))
          throw stop
        val interrupted = try
          model.evalTogether(requests, meanwhile = cancel)
          false
        catch case error: InterruptedException if error eq stop => true
        assert(interrupted)
        assertEquals((a.position, b.position), (0, 0))
        assertEquals((first.pages, last.pages), (0, 0))
        val whole = Transformer(use(CpuBackend()), file, maxBatch = batch)
        val expected = whole.evalTogether(Seq(use(whole.newSession(context)) -> one, use(whole.newSession(context)) -> two))
        assertEquals(model.evalTogether(requests).map(bits), expected.map(bits))
      }.get
    }
