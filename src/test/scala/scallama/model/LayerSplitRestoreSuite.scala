package scallama.model

import scala.util.Using
import scallama.{EngineOptions, Parking}
import scallama.backend.{CpuBackend, KvLayout, KvPages}

class LayerSplitRestoreSuite extends munit.FunSuite:
  import SlidingWindowFixture.{batch, modelFile, tokens}
  private val page = KvPages.BlockSize
  private val context = 3 * page

  test("parking a pair needs space for every layer and a session that keeps whole pages"):
    modelFile(36, everywhere = true, family = "qwen3", trained = context) { file =>
      Using.Manager { use =>
        val first = use(CpuBackend())
        val last = use(CpuBackend())
        val model = LayerSplit(file, first, last, 2, batch, context)
        val bytes = first.kvCacheBytes(KvLayout.dense(page, model.config.kvWidths.toIndexedSeq))
        val options = EngineOptions(contextSize = context, parkedBytes = Some(bytes))
        def check(opts: EngineOptions, drafts: Boolean = false) =
          Parking.of[model.type](model, opts, "test", drafting = drafts, sharing = false).get
        assert(check(options.copy(pastContext = true)).isLeft)
        assert(check(options, drafts = true).isLeft)
        assert(check(options.copy(parkedBytes = Some(bytes - 1))).isLeft)
        val parking = check(options).fold(fail(_), identity)
        try
          val text = Input.tokens(tokens(context, 2))
          parking.arrives("", text.take(page))
          parking.arrives("", text)
          val slot = use(model.newSession(context))
          slot.eval(text)
          parking.park(slot)
          assertEquals(parking.use.pages, 1L)
          assertEquals(parking.use.bytes, bytes)
        finally parking.close()
        assertEquals(parking.use.bytes, 0L)
      }.get
    }

  test("if the parked prefix shrinks during reservation both devices release the extra page"):
    modelFile(42, everywhere = true, family = "qwen3", trained = context) { file =>
      Using.Manager { use =>
        val model = LayerSplit(file, use(CpuBackend()), use(CpuBackend()), 3, batch, context)
        val rows = ParkedRows.paired[model.type](model)(ParkedRows.copies[model.type](model, None).fold(fail(_), identity))
        val full = use(model.newSession(context))
        val target = use(model.newSession(context, paged = true, first = page, cuts = false, pages = false))
        val text = Input.tokens(tokens(2 * page, 1))
        full.eval(text)
        val saved = Vector.tabulate(2) { i =>
          val allocated = rows.via.allocate().getOrElse(fail("no memory for the test page"))
          rows.out(full, i, allocated)
          allocated
        }
        val matches = Iterator(saved, saved.take(1))
        assertEquals(rows.back(target, text, fixed = 2 * page)(() => matches.next()), page)
        assertEquals(target.fixedPrefix, page)
        assertEquals(target.host.get.cache.paging.get.table.pages.size, 1)
        assertEquals(model.physicalKvBytes(Seq(target)), model.cacheBytes(page))
        val next = Array(Input.token(2))
        val reference = use(Transformer(use(CpuBackend()), file, maxBatch = batch).newSession(context))
        assertEquals(target.eval(text.drop(page) ++ next).toList, reference.eval(text ++ next).toList)
        saved.foreach(rows.via.free)
      }.get
    }

  test("a failed suffix reservation leaves only the previously held page and a retry restores both ranges"):
    val fault = OutOfMemoryError("no suffix page to restore into")
    modelFile(83, everywhere = true, family = "qwen3", trained = context) { file =>
      Using.Manager { use =>
        val first = use(CpuBackend())
        val last = use(new CpuBackend():
          private var armed = true
          override def prepareKvAppend(cache: KvCache, from: Int, until: Int, optional: Boolean): Unit =
            if from == page && armed then
              armed = false
              throw fault
            super.prepareKvAppend(cache, from, until, optional))
        val model = LayerSplit(file, first, last, 2, batch, context)
        val options = EngineOptions(contextSize = context, parkedBytes = None, adapting = false)
        val parking = Parking.of[model.type](model, options, "test", drafting = false, sharing = true).get.fold(fail(_), identity)
        try
          val text = Input.tokens(tokens(2 * page + 1, 6))
          val source = use(model.newSession(context))
          source.eval(text)
          parking.arrives("", text.take(page))
          parking.arrives("", text)
          parking.park(source)
          assertEquals(parking.use.pages, 2L)
          val slot = use(model.newSession(context, paged = true, first = page, cuts = false, pages = false))
          slot.eval(text.take(page))
          val command = scallama.Command.Probe(scallama.Encoded(text, Nil), 1, java.util.concurrent.CompletableFuture())
          def restore() = parking.bringBack(slot, command, "", kept = page, take = Parking.RestoreLimit.All)
          try assertEquals(restore(), Some(page))
          catch case error: OutOfMemoryError if error eq fault =>
            assertEquals(slot.host.get.cache.paging.get.table.pages.size, 1)
            fail("a refused page ended the scheduler")
          assertEquals(slot.position, page)
          assertEquals(slot.host.get.cache.paging.get.table.pages.size, 1)
          assertEquals(model.physicalKvBytes(Seq(slot)), model.cacheBytes(page))
          assertEquals(parking.use.hits, 0L)
          assertEquals(restore(), Some(2 * page))
          assertEquals(parking.use.hits, 1L)
          val expected = use(Transformer(use(CpuBackend()), file, maxBatch = batch).newSession(context))
          assertEquals(slot.eval(text.takeRight(1)).toList, expected.eval(text).toList)
        finally parking.close()
      }.get
    }
