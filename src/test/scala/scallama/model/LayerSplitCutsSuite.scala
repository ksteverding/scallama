package scallama.model

import scala.util.Using
import scallama.backend.{CpuBackend, KvCacheType}

class LayerSplitCutsSuite extends munit.FunSuite:
  import SlidingWindowFixture.{batch, modelFile, tokens}

  private val context = 32

  private def bits(row: Array[Float]): List[Int] =
    assert(row.forall(_.isFinite))
    row.map(java.lang.Float.floatToRawIntBits).toList

  for format <- Seq(KvCacheType.Native, KvCacheType.Q8) do
    test(s"$format both ranges cut, rewind and skip the same rows as the whole model"):
      modelFile(31, everywhere = true, family = "qwen3", trained = 128) { file =>
        Using.Manager { use =>
          val first = use(CpuBackend(format))
          val last = use(CpuBackend(format))
          def session(model: Transformer) =
            use(model.newSession(context, paged = false, first = 4, cuts = true, pages = false))
          val split = session(LayerSplit(file, first, last, 2, batch, context))
          val whole = session(Transformer(use(CpuBackend(format)), file, maxBatch = batch, positions = context))
          val both = List(split, whole)
          assert(both.forall(_.slides))

          def checkPosition(): Unit =
            assertEquals(split.position, whole.position)
            assertEquals(split.cutAway, whole.cutAway)
            assertEquals(split.row(split.position), whole.row(whole.position))

          def read(inputs: Array[Input]): Unit =
            val expected = bits(whole.eval(inputs))
            assertEquals(bits(split.eval(inputs)), expected, s"at position ${whole.position}")
            checkPosition()

          def rewind(to: Int, expected: Int): Unit =
            assertEquals(whole.truncate(to), expected)
            assertEquals(split.truncate(to), expected)
            checkPosition()

          for head <- Seq(0, 5) do
            both.foreach(_.keep(head))
            for _ <- 0 until 10; n <- Seq(4, 1, 3) do read(Input.tokens(tokens(n, whole.position)))
            assert(whole.cutAway > context)
            val recent = whole.position - 2
            rewind(recent, recent)
            read(Input.tokens(Array(3, 7)))
            // A rewind into the missing rows starts a new sequence.
            rewind(head + whole.cutAway - 1, 0)

          val prompt = Input.tokens(tokens(3 * context, 2))
          both.foreach(_.keep(prompt.length))
          val plan = whole.plan(prompt.length)
          assertEquals(split.plan(prompt.length), plan)
          val ends = plan.getOrElse(fail("expected to skip the middle of the prompt"))
          read(prompt.take(ends.lead))
          val middle = prompt.slice(ends.lead, ends.resume)
          both.foreach(_.skip(middle))
          checkPosition()
          assertEquals(split.cutAway, middle.length)
          prompt.drop(ends.resume).grouped(batch).foreach(read)
          read(Input.tokens(tokens(8, 5)))
          assert(split.cutAway > middle.length)
          rewind(0, 0)
          assertEquals(split.cutAway, 0)
          read(Input.tokens(tokens(batch, 6)))
        }.get
      }

    test(s"$format only the full sequence cuts rows in a shared pass"):
      modelFile(42, everywhere = true, family = "qwen3") { file =>
        Using.Manager { use =>
          val split = LayerSplit(file, use(CpuBackend(format)), use(CpuBackend(format)), cut = 3, batch = batch, context = context)
          val whole = Transformer(use(CpuBackend(format)), file, maxBatch = batch, positions = context)
          def slots(model: Transformer): List[model.Session] =
            def filled(n: Int, head: Int): model.Session =
              val session = use(model.newSession(context, paged = false, first = context, cuts = true, pages = false))
              session.keep(head)
              session.eval(Input.tokens(tokens(n, head)))
              session
            List(filled(context - 2, head = 8), filled(context, head = 4))
          val together = slots(split)
          val alone = slots(whole)

          def read(left: Int, right: Int, removed: List[Int]): Unit =
            val inputs = alone.zip(List(left, right)).map((s, n) => Input.tokens(tokens(n, s.position)))
            val expected = alone.zip(inputs).map((s, part) => bits(s.eval(part)))
            val actual = split.evalTogether(together.zip(inputs))
            assertEquals(actual.map(bits).toList, expected)
            assertEquals(together.map(_.position), alone.map(_.position))
            assertEquals(together.map(_.cutAway), removed)

          // After each of the first two cuts, the new rows span two batches.
          // A full cache drops a quarter of the rows after the retained prefix.
          read(left = 2, right = 6, removed = List(0, 7))
          read(left = 5, right = 1, removed = List(6, 7))
          read(left = 1, right = 1, removed = List(6, 14))
        }.get
      }

  test("a private pair forgets rows together and never creates a pool on just one side"):
    modelFile(8, everywhere = true, family = "qwen3", trained = 512) { file =>
      Using.Manager { use =>
        val model = LayerSplit(file, use(CpuBackend()), use(CpuBackend()), 2, batch, 512)
        def slot(shared: Boolean) = use(model.newSession(512, paged = shared, first = 4, cuts = true, pages = true))
        assert(!slot(true).slides)
        val pair = slot(false)
        assert(pair.plan(600).nonEmpty)
        pair.eval(Input.tokens(tokens(512, 0)))
        intercept[IllegalArgumentException](pair.makePool(1, 512))
        pair.eval(Array(Input.token(1)))
        assertEquals(pair.cutAway, 128)
        assertEquals(pair.pool, None)
      }.get
    }

  test("a failed move on the first device retires the session even if the last cache already moved"):
    val failure = IllegalStateException("cut failed")
    modelFile(9, everywhere = true, family = "qwen3") { file =>
      Using.Manager { use =>
        val first = use(new CpuBackend():
          override def cutKv(cache: KvCache, keep: Int, drop: Int, used: Int): Unit = throw failure)
        val model = LayerSplit(file, first, use(CpuBackend()), 2, batch, context)
        val session = use(model.newSession(context, paged = false, first = 4, cuts = true, pages = false))
        session.eval(Input.tokens(tokens(context, 0)))
        assert(intercept[IllegalStateException](session.eval(Array(Input.token(1)))) eq failure)
        assert(!session.usable)
        intercept[IllegalStateException](session.truncate(context))
      }.get
    }

  test("a later refusal in a batch leaves both ranges of the first session intact"):
    modelFile(5, everywhere = true, family = "qwen3") { file =>
      Using.Manager { use =>
        val model = LayerSplit(file, use(CpuBackend()), use(CpuBackend()), 2, batch, context)
        val a = use(model.newSession(context, paged = false, first = 4, cuts = true, pages = false))
        val b = use(model.newSession(context))
        val prompt = Input.tokens(tokens(context, 2))
        val next = Array(Input.token(1))
        List(a, b).foreach(_.eval(prompt))
        intercept[ContextOverflow](model.evalTogether(Seq(a -> next, b -> next)))
        assertEquals(a.cutAway, 0)
        assertEquals(a.truncate(1), 1)
        assertEquals(b.truncate(1), 1)
        assertEquals(bits(a.eval(next)), bits(b.eval(next)))
      }.get
    }

  test("an allocation failure during a cut cannot leave a usable session with mismatched rows"):
    val failure = OutOfMemoryError("no space for the move")
    modelFile(6, everywhere = true, family = "qwen3") { file =>
      Using.Manager { use =>
        val first = use(new CpuBackend():
          override def cutKv(cache: KvCache, keep: Int, drop: Int, used: Int): Unit = throw failure)
        val model = LayerSplit(file, first, use(CpuBackend()), 2, batch, context)
        val session = use(model.newSession(context, paged = false, first = 4, cuts = true, pages = false))
        session.eval(Input.tokens(tokens(context, 0)))
        val caught = try
          session.eval(Array(Input.token(1)))
          false
        catch case error: OutOfMemoryError if error eq failure => true
        assert(caught)
        assert(!session.usable)
      }.get
    }

  test("cancellation after removing rows restarts the cut sequence and keeps the intact one"):
    modelFile(45, everywhere = true, family = "qwen3") { file =>
      Using.Manager { use =>
        val model = LayerSplit(file, use(CpuBackend()), use(CpuBackend()), 2, batch, context)
        def slot() = use(model.newSession(context, paged = false, first = 4, cuts = true, pages = false))
        val a = slot()
        val b = slot()
        val prompt = Input.tokens(tokens(context, 2))
        val short = prompt.take(3)
        a.eval(prompt)
        b.eval(short)
        val one = Array(Input.token(7))
        val stop = java.util.concurrent.CancellationException("cancelled after a cut")
        def cancel(): Unit =
          assertEquals((a.cutAway, b.cutAway), (12, 0))
          throw stop
        val caught = intercept[java.util.concurrent.CancellationException] {
          model.evalTogether(Seq(a -> prompt.take(12), b -> one), meanwhile = cancel)
        }
        assert(caught eq stop)
        assertEquals((a.position, a.cutAway, b.position), (0, 0, 3))
        val whole = Transformer(use(CpuBackend()), file, maxBatch = batch)
        val x = use(whole.newSession(context, paged = false, first = 4, cuts = true, pages = false))
        val y = use(whole.newSession(context))
        assertEquals(bits(a.eval(prompt)), bits(x.eval(prompt)))
        y.eval(short)
        assertEquals(model.evalTogether(Seq(a -> one, b -> one)).map(bits), whole.evalTogether(Seq(x -> one, y -> one)).map(bits))
      }.get
    }

  test("a cancellation at the pass boundary cannot leave an unpublished cut in the next request"):
    modelFile(63, everywhere = true, family = "qwen3") { file =>
      Using.Manager { use =>
        val model = LayerSplit(file, use(CpuBackend()), use(CpuBackend()), 2, batch, context)
        val slot = use(model.newSession(context, paged = false, first = 4, cuts = true, pages = false))
        val prompt = Input.tokens(tokens(context, 1))
        val before = bits(slot.eval(prompt))
        intercept[java.util.concurrent.CancellationException] {
          scallama.EmbeddingCancellation.during(() => slot.cutAway > 0)(slot.eval(prompt.take(12)))
        }
        assertEquals((slot.position, slot.cutAway), (0, 0))
        assertEquals(bits(slot.eval(prompt)), before)
      }.get
    }

  for rows <- Seq(16, 17) do
    test(s"failure copying $rows verification rows after a cut allows a clean restart"):
      val fault = IllegalStateException("verification copy failed")
      modelFile(65, everywhere = true, family = "qwen3") { file =>
        Using.Manager { use =>
          val last = use(new CpuBackend():
            override def copy(src: Buf, srcOffset: Int, dst: Buf, dstOffset: Int, elems: Int): Unit =
              if elems == rows * SlidingWindowFixture.dim then throw fault
              super.copy(src, srcOffset, dst, dstOffset, elems))
          val model = LayerSplit(file, use(CpuBackend()), last, 2, batch, context)
          val slot = use(model.newSession(context, paged = false, first = 4, cuts = true, pages = false))
          val prompt = Input.tokens(tokens(context, 1))
          val before = bits(slot.eval(prompt))
          assertEquals(model.maxPass, 16)
          assert(intercept[IllegalStateException](slot.evalEach(tokens(17, 3))) eq fault)
          assertEquals((slot.position, slot.cutAway), (0, 0))
          assert(slot.usable)
          assertEquals(bits(slot.eval(prompt)), before)
        }.get
      }
