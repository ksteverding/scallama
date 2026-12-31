package scallama.model

import scala.collection.mutable
import scala.util.Using
import scallama.{CompletionRequest, Device, Engine, EngineOptions, Fixtures, Prompt, argMax}
import scallama.Fixtures.ok
import scallama.gguf.GgufFile
import scallama.sampling.{Sampler, SamplingParams}
import scallama.backend.{CpuBackend, CpuQ8Kv, Heads, ForeignRows, KvCacheType, KvLayout, OverRows, Span}
import java.lang.foreign.{Arena, ValueLayout}
import scallama.cpu.{DenseProducts, ExpertArithmetic}

class DenseLayersSuite extends munit.FunSuite:
  import SlidingWindowFixture.{dim, modelFile, tokens}

  test("pass accounting charges nested phase time once") {
    val ticks = Iterator(0L, 1000000L, 3000000L, 8000000L, 10000000L, 12000000L)
    val lines = mutable.ArrayBuffer.empty[String]
    val watch = new DenseTiming(() => (), msg => lines += msg: Unit, () => ticks.next())
    watch.pass(3, 7)(watch.timed("host-other", false)(watch.timed("host-products", false)(())))
    assert(lines.head.contains("rows=3 position=7 ms=12.00"))
    Seq("host-products=5.00", "host-other=4.00", "other=3.00").foreach(s => assert(lines.head.contains(s)))
  }

  /** The ordinary CPU reference stands in for the card. Real layer evaluation, session
    * ownership, batching and verification all pass through Transformer.
    */
  private def card(split: DensePlacement, format: KvCacheType = KvCacheType.Native, target: Option[GgufFile] = None): CpuBackend =
    new CpuBackend(format):
      override private[scallama] def densePlacement(file: GgufFile): Option[DensePlacement] =
        Option.when(target.forall(_ eq file))(split)

  /** A stand-in card that attends to rows the processor holds (`Backend.overRows`), as a card
    * does for the batches of a split's streamed layers. It takes the rows as they are stored,
    * those before a batch and those of the batch apart, and attends on a cache made for the call.
    *
    * @param calls the spans attended so, in order
    */
  private def attending(split: DensePlacement, format: KvCacheType, cap: Option[Float], calls: mutable.ArrayBuffer[Span]): CpuBackend =
    new CpuBackend(format):
      private val plain = CpuBackend(KvCacheType.Native)
      override private[scallama] def densePlacement(file: GgufFile): Option[DensePlacement] = Some(split)
      override private[scallama] def overRows: Option[OverRows[Buf, Weight]] = Some(new OverRows[Buf, Weight]:
        def supports(shape: Heads, cap: Option[Float], packed: Boolean): Boolean = packed == (format == KvCacheType.Q8)
        def attend(q: Buf, rows: ForeignRows, span: Span, shape: Heads, scale: Float, out: Buf, sinks: Option[Weight]): Unit =
          calls += span
          // A ring holds the rows from the window of the batch's first row on, no earlier ones.
          val start = if shape.window == Int.MaxValue then 0 else (span.pos0 - shape.window + 1).max(0)
          val (end, row) = (span.pos0 + span.n, rows.rowBytes)
          val planes = Seq.fill(2)(Arena.ofAuto().allocate((end - start) * row))
          for (first, count) <- Seq((start, span.pos0 - start), (span.pos0, span.n)) if count > 0 do
            val at = (first - start) * row
            rows.copy(first, count, planes(0).asSlice(at, count * row), planes(1).asSlice(at, count * row))
          val cache = plain.kvCache(KvLayout.dense(end - start, Seq(rows.width)))
          val Seq(keys, values) = planes.map { plane =>
            if rows.packed then CpuQ8Kv.floats(plane.toArray(ValueLayout.JAVA_BYTE), 0, end - start, rows.width) else plane.toArray(ValueLayout.JAVA_FLOAT_UNALIGNED)
          }
          plain.kvStore(cache, 0, Span(0, end - start, 0), keys, values)
          plain.attention(q, cache, 0, span.copy(pos0 = span.pos0 - start), shape.heads, shape.kvHeads, shape.headDim, scale, shape.window, out, sinks, cap))
      override def close(): Unit = try plain.close() finally super.close()

  /** A processor that says of how many rows each of its attention calls was. */
  private final class Counting(format: KvCacheType) extends CpuBackend(format, products = Some(DenseProducts(dim, 2, ExpertArithmetic.Float32))):
    val attended = mutable.ArrayBuffer.empty[Int]
    override def attention(q: Buf, cache: KvCache, layer: Int, span: Span, heads: Int, kvHeads: Int, headDim: Int, scale: Float, window: Int,
        out: Buf, sinks: Option[Weight], cap: Option[Float]): Unit =
      attended += span.n
      super.attention(q, cache, layer, span, heads, kvHeads, headDim, scale, window, out, sinks, cap)

  private def closeRows(a: Seq[Array[Float]], b: Seq[Array[Float]]): Unit =
    assertEquals(a.length, b.length)
    a.lazyZip(b).foreach { (x, y) =>
      val error = Fixtures.relativeError(x, y)
      assert(error < 3e-5, clues(error))
    }

  test("staging fills the residual with complete passes and leaves a processor tail on its measured route") {
    modelFile(19, everywhere = true, family = "qwen3") { file =>
      val selected = mutable.ArrayBuffer.empty[Int]
      val stage = new DenseStage:
        override def overlap = Vector(0)
        def prefers(rows: Int): Boolean = rows >= 4
        def select(layer: Int): Unit = selected += layer: Unit
      Using.Manager { use =>
        val host = use(CpuBackend())
        val gpu = use(card(DensePlacement(2, host, Some(stage), "fixture", residualRows = 40)))
        val model = Transformer(gpu, file, maxBatch = 4)
        val session = use(model.newSession(64))
        for (rows, pass, uploads, passes) <- Seq((39, 39, 1, 1), (34, 32, 1, 2), (33, 33, 1, 1), (45, 32, 2, 2), (50, 32, 2, 3)) do
          assertEquals(model.promptRows(rows), pass)
          selected.clear()
          session.eval(Input.tokens(tokens(rows, 1)))
          assertEquals(selected.count(_ == 0), uploads)
          assertEquals(selected.count(_ == 2), passes)
          session.truncate(0): Unit
      }.get
    }
  }

  test("admission can return the extra residual while preserving the layer boundary and both full slots") {
    modelFile(19, everywhere = true, family = "qwen3") { file =>
      val stage = new DenseStage:
        def prefers(rows: Int): Boolean = rows >= 4
        def select(layer: Int): Unit = ()
      val attempts = mutable.ArrayBuffer.empty[(Int, Boolean)]
      def reserve(n: Int, sharing: Boolean): Unit =
        attempts += n -> sharing
        if attempts.length == 1 then throw scallama.cuda.CudaError("short a slab", outOfMemory = true)
      Using.Manager { use =>
        val host = use(CpuBackend())
        val gpu = use(card(DensePlacement(2, host, Some(stage), "fixture", acquire = reserve, residualRows = 40)))
        val model = Transformer(gpu, file, maxBatch = 4)
        val prompt = Input.tokens(tokens(64, 1))
        val wide = use(model.newSession(64))
        val expected = wide.eval(prompt).clone()
        assertEquals(model.promptRows(prompt.length), 32)
        val slots = scallama.LoadParts.slots(model, 64, 2, false)(model.newSession(64))
        slots.foreach(s => use(s): Unit)
        assertEquals(attempts.toList, List.fill(2)(64 -> false))
        assertEquals(model.promptRows(prompt.length), 16)
        assertEquals(slots.size, 2)
        for slot <- slots do
          assertEquals(slot.eval(prompt).toSeq, expected.toSeq)
          assertEquals(slot.position, 64)
      }.get
    }
  }

  test("a long staged pass gives every row the product plan of a replay from a complete pass") {
    modelFile(19, everywhere = true, family = "qwen3") { file =>
      val stage = new DenseStage:
        def prefers(rows: Int): Boolean = rows >= 4
        def select(layer: Int): Unit = ()
      // A backend whose products follow the batch count of their pass, clamped as plans are: it holds
      // the Backend.repeating contract (the card already pins split prompt passes to one-batch plans).
      final class ByBatches(split: DensePlacement) extends CpuBackend(KvCacheType.Native):
        private var batches = 1
        override private[scallama] def densePlacement(file: GgufFile): Option[DensePlacement] = Some(split)
        override def repeating[A](count: Int)(pass: => A): A =
          val previous = batches
          batches = count
          try pass finally batches = previous
        override def matmul(x: Buf, n: Int)(products: (Weight, Buf)*): Unit =
          super.matmul(x, n)(products*)
          for (w, out) <- products do scale(out, 1f + 0.05f * batches.min(4), n * w.rows)
      Using.Manager { use =>
        val host = use(CpuBackend())
        val model = Transformer(use(ByBatches(DensePlacement(2, host, Some(stage), "fixture", residualRows = 40))), file, maxBatch = 4)
        val prompt = Input.tokens(tokens(37, 1))
        assertEquals(model.promptRows(prompt.length), prompt.length)
        val cold = use(model.newSession(64)).eval(prompt).clone()
        val seeded = use(model.newSession(64))
        seeded.eval(prompt.take(2 * model.maxPass)): Unit
        assertEquals(seeded.eval(prompt.drop(2 * model.maxPass)).toSeq, cold.toSeq)
      }.get
    }
  }

  test("resident input precedes the layer walk and a split uploads the residual after its host layers") {
    modelFile(19, everywhere = true, family = "qwen3") { file =>
      val events = mutable.ArrayBuffer.empty[String]
      class Recording(device: String, split: Option[DensePlacement] = None) extends CpuBackend():
        override private[scallama] def densePlacement(file: GgufFile) = split
        override def write(dst: Buf, src: Array[Float], elems: Int): Unit =
          events += s"$device write"
          super.write(dst, src, elems)
        override def repeating[A](batches: Int)(pass: => A): A =
          events += s"$device walk"
          pass
        override def rmsNorm(x: Buf, gain: Weight, n: Int, dim: Int, eps: Float, out: Buf, first: Int): Unit =
          events += s"$device norm"
          super.rmsNorm(x, gain, n, dim, eps, out, first)
      def run(split: Option[DensePlacement]) = Using.resource(new Recording("card", split)) { b =>
        val calls = mutable.ArrayBuffer.empty[String]
        val observed = RecordingBackend(b) { (name, _, delegate) =>
          calls += name
          delegate()
        }
        val model = Transformer(observed, file, maxBatch = 4)
        val session = model.newSession(16)
        try
          val logits = model.evalTogether(Seq(session -> Array(Input.token(3))), meanwhile = () => { events.clear(); calls.clear() }).head
          val beforeWrite = calls.takeWhile(_ != "write").toList
          assertEquals(beforeWrite, if split.isEmpty then Nil else List("repeating"))
          (events.toVector, logits.toList)
        finally session.release()
      }
      val (whole, expected) = run(None)
      assertEquals(whole.take(3), Vector("card write", "card walk", "card norm"))
      assertEquals(whole.count(_ == "card write"), 1)
      Using.resource(new Recording("host")) { host =>
        val (split, got) = run(Some(DensePlacement(2, host, None, "fixture")))
        assertEquals(split.head, "card walk")
        assert(split.indexOf("host norm") < split.indexOf("card write") && split.contains("host norm"), split)
        assertEquals(split.dropWhile(_ != "card write").take(2), Vector("card write", "card norm"))
        assertEquals(split.count(_ == "card write"), 1)
        assertEquals(got, expected)

        for streaming <- Seq(false, true) do
          val stage = new DenseStage:
            override def overlap = Vector(1)
            def prefers(rows: Int) = streaming
            def select(layer: Int): Unit = events += s"select $layer": Unit
          val (staged, logits) = run(Some(DensePlacement(3, host, Some(stage), "staged")))
          val entries = if streaming then Vector(0) else Vector(1, 3)
          for layer <- entries do
            val index = staged.indexOf(s"select $layer")
            assert(index > 0 && staged(index - 1) == "card write", clues(layer, staged))
          if streaming then assertEquals(staged.take(3), Vector("card walk", "card write", "select 0"))
          else assert(staged.takeWhile(_ != "card write").contains("host norm"))
          closeRows(Seq(logits.toArray), Seq(expected.toArray))
      }
    }
  }

  // `over`: the card attends for the batches of its streamed layers, to rows the processor holds.
  for format <- Seq(KvCacheType.Native, KvCacheType.Q8); (streaming, over) <- Seq((false, false), (true, false), (true, true)) do
    test(s"$format split layers with streaming=$streaming${if over then " and attention on the card" else ""} match every verification logit, shared prompt and rewind") {
      modelFile(12, everywhere = true, trained = 160) { file =>
        Using.resource(Counting(format)) { host =>
          val loader = mutable.ArrayBuffer.empty[Int]
          val prefetched = mutable.ArrayBuffer.empty[Int]
          val stage = Option.when(streaming)(new DenseStage:
            override def overlap = Vector(1)
            override def prefetch(layer: Int): Unit = prefetched += layer: Unit
            def select(layer: Int): Unit = loader += layer: Unit
            def prefers(rows: Int): Boolean = rows >= 3)
          val ref = Transformer(CpuBackend(format), file, maxBatch = 4)
          val onCard = mutable.ArrayBuffer.empty[Span]
          val placement = DensePlacement(2, host, stage, "fixture")
          val model = Transformer(if over then attending(placement, format, ModelConfig.fromGguf(file).attentionSoftCap, onCard) else card(placement, format), file, maxBatch = 4)
          def slots(m: Transformer) = Vector.fill(2)(m.newSession(160, paged = true, first = 4, cuts = false, pages = false))
          val a = slots(model)
          val b = slots(ref)
          val prompt = Input.tokens(tokens(66, 3))
          closeRows(Seq(a.head.eval(prompt)), Seq(b.head.eval(prompt)))
          // The first 64 rows are read in streamed passes and the last 2 in one that is not. In
          // a streamed pass each of the two processor layers attends on the card, batch by
          // batch, and the processor only keeps the rows. Without `over` it attends itself.
          if over then
            assertEquals(host.attended.toList, List(2, 2))
            assertEquals(onCard.toList.sortBy(_.pos0), (0 until 64 by 4).flatMap(at => List.fill(2)(Span(0, 4, at))).toList)
          else if streaming then assertEquals(host.attended.sum, 2 * 66)
          assertEquals(model.cacheBytes(64) * 5, ref.cacheBytes(64) * 3)
          if streaming then assert(loader.contains(0) && loader.contains(2))
          a(1).borrow(a.head, prompt, 64)
          b(1).borrow(b.head, prompt, 64)
          for batch <- Seq((1, 1), (3, 1), (8, 4), (2, 5)) do
            val aa = Input.tokens(tokens(batch(0), a(0).position % 10))
            val bb = Input.tokens(tokens(batch(1), a(1).position % 8))
            closeRows(model.evalTogether(Seq(a(0) -> aa, a(1) -> bb)), ref.evalTogether(Seq(b(0) -> aa, b(1) -> bb)))
          // Two sequences in a pass: a run of several rows attends on the card, and a single
          // row on the processor, also beside another sequence's rows in a streamed pass: of
          // the passes of 1 and 1 rows and of 3 and 1, six single rows in the two layers.
          if over then
            assert(onCard.size > 2 * 16 && onCard.forall(_.n > 1), clues(onCard))
            assertEquals(host.attended.drop(2).toList, List.fill(6)(1))
          val draft = tokens(6, 4)
          closeRows(a.head.evalEach(draft), b.head.evalEach(draft))
          assertEquals(a.head.truncate(a.head.position - 4), b.head.truncate(b.head.position - 4))
          closeRows(a.head.evalEach(tokens(3, 7)), b.head.evalEach(tokens(3, 7)))
          closeRows(Seq(a.head.eval(Input.tokens(tokens(1, 5)))), Seq(b.head.eval(Input.tokens(tokens(1, 5)))))
          if streaming then assertEquals(prefetched.takeRight(2).toList, List(1, 2))
          val check = model.newSession(160)
          assertEquals(check.reservedPositions, model.firstPositions)
          val draftSession = ref.newSession(160)
          val plain = ref.newSession(160)
          val start = tokens(9, 2)
          val greedy = Iterator.iterate(argMax(plain.eval(Input.tokens(start))))(id =>
            argMax(plain.eval(Array(Input.token(id))))).take(12).toList
          val stats = SpeculativeGenerator.Stats()
          val proposed = SpeculativeGenerator.tokens(check, draftSession, start, Sampler(SamplingParams.Greedy),
            12, Set.empty, 4, 0, stats).toList
          assertEquals(proposed, greedy)
          assert(stats.drafted > 0 && stats.accepted > 0 && stats.verifyPasses > 0)
          Seq(check, draftSession, plain).foreach(_.release())
          (a ++ b).foreach(_.release())
        }
      }
    }

  for family <- Seq("llama", "qwen3", "gemma4") do
    test(s"$family processor layers match the model across cache growth and window wrap") {
      modelFile(19, everywhere = family != "gemma4", trained = 80, family = family, independent = true) { file =>
        val ref = Transformer(CpuBackend(), file, maxBatch = 4)
        Using.resource(CpuBackend(products = Some(DenseProducts(dim, 2, ExpertArithmetic.Float32)))) { cpu =>
          val split = Transformer(card(DensePlacement(3, cpu, None, "fixture")), file, maxBatch = 4)
          val a = split.newSession(80, paged = false, first = 4, cuts = false, pages = false)
          val b = ref.newSession(80, paged = false, first = 4, cuts = false, pages = false)
          for n <- Seq(4, 1, 12, 17, 3) do
            val chunk = Input.tokens(tokens(n, b.position + 1))
            closeRows(Seq(a.eval(chunk)), Seq(b.eval(chunk)))
          Seq(a, b).foreach(_.release())
        }
      }
    }


  test("streamed layers attend on the card, those that see every position and those with a window, across cache growth and window wrap") {
    modelFile(19, trained = 80, independent = true) { file =>
      val config = ModelConfig.fromGguf(file)
      val seeing = (0 until 3).count(config.attention(_).window == ModelConfig.Unlimited)
      assert(seeing > 0 && seeing < 3, clues(seeing))
      val ref = Transformer(CpuBackend(), file, maxBatch = 4)
      Using.resource(Counting(KvCacheType.Native)) { host =>
        val stage = new DenseStage:
          def select(layer: Int): Unit = ()
          def prefers(rows: Int): Boolean = rows >= 3
        val onCard = mutable.ArrayBuffer.empty[Span]
        val card = attending(DensePlacement(3, host, Some(stage), "fixture"), KvCacheType.Native, config.attentionSoftCap, onCard)
        val split = Transformer(card, file, maxBatch = 4)
        val a = split.newSession(80, paged = false, first = 4, cuts = false, pages = false)
        val b = ref.newSession(80, paged = false, first = 4, cuts = false, pages = false)
        for n <- Seq(4, 1, 12, 17, 3) do
          val chunk = Input.tokens(tokens(n, b.position + 1))
          closeRows(Seq(a.eval(chunk)), Seq(b.eval(chunk)))
        // Passes of 4, 12, 16 and 3 rows are streamed: their rows attend on the card in every
        // layer, also in those whose rows lie in a ring. The two single rows attend on the
        // processor in all three layers.
        assertEquals(onCard.map(_.n).sum, 3 * 35)
        assertEquals(host.attended.sum, 3 * 2)
        Seq(a, b).foreach(_.release())
      }
    }
  }

  test("a split ring starts with the requested positions and grows independently of its layer count") {
    modelFile(34, trained = 8192, independent = true) { file =>
      val allocations = mutable.ArrayBuffer.empty[Int]
      val host = new CpuBackend():
        override def kvCache(layout: scallama.backend.KvLayout): KvCache =
          allocations += layout.positions
          super.kvCache(layout)
      val model = Transformer(card(DensePlacement(3, host, None, "rings")), file, maxBatch = 32)
      val s = model.newSession(8192)
      assertEquals(allocations.toList, List(model.firstPositions))
      // The first doubling that holds what is asked for, taken in one step.
      assert(s.room(3000))
      assertEquals(allocations.last, 4096)
      val grown = allocations.length
      assert(s.room(4000))
      assertEquals(allocations.length, grown, "a cache that had the room was made anew")
      assert(s.room(5000))
      assertEquals(allocations.last, 8192)
      s.release()
    }
  }

  test("the serving scheduler loads a standalone draft beside the split target and verifies its proposals") {
    modelFile(23, everywhere = true, assistant = true, family = "llama") { file =>
      val request = CompletionRequest(Prompt.Raw("abcdefghijkl"), SamplingParams.Greedy, 16, pastEnd = true)
      def completion(drafting: Boolean) =
        val target = GgufFile.open(file.path)
        val options = EngineOptions(device = Device.Cpu, exact = true, contextSize = 64, draftLength = 3,
          draftMinConfidence = 0, draftModel = Option.when(drafting)("fixture-draft"))
        Using.resource(CpuBackend(products = Some(DenseProducts(dim, 2, ExpertArithmetic.Float32, repeatable = true)))) { cpu =>
          val draftWeights = new java.util.concurrent.atomic.AtomicInteger
          val draftProducts = new java.util.concurrent.atomic.AtomicInteger
          val hostDraft = new CpuBackend():
            override def weight(t: scallama.gguf.TensorInfo): Weight =
              draftWeights.incrementAndGet()
              super.weight(t)
            override def matmul(x: Buf, n: Int)(products: (Weight, Buf)*): Unit =
              draftProducts.incrementAndGet()
              super.matmul(x, n)(products*)
          val price = Option.when(drafting)(DenseDraftCost(n => if n == 1 then 1e6 else 1, 1e6, 0))
          val delayed = new DenseStage:
            def select(layer: Int): Unit = ()
            def prefers(rows: Int) = false
            override def singleRow[A](run: => A): A = { Thread.sleep(8); run }
          val passes = mutable.ArrayBuffer.empty[String]
          val clock = new DenseTiming(() => (), msg => passes += msg: Unit)
          val split = DensePlacement(2, cpu, Some(delayed), "fixture split", partner = DensePlacement.Draft(cost = price, host = Option.when(drafting)(hostDraft)),
            timing = Some(clock))
          Using.resource(Engine("fixture", target, _ => Option.when(drafting)(GgufFile.open(file.path)), None,
            options, Some(() => card(split, target = Some(target))))) { engine =>
            assertEquals(engine.denseSaid, Some("fixture split"))
            assertEquals(engine.assistantMode, if drafting then "standalone" else "none")
            assertEquals(draftWeights.get() > 0, drafting)
            val result = engine.complete(request)().ok
            val repeated = engine.complete(request)().ok
            assertEquals(repeated.text, result.text)
            assertEquals(repeated.cachedTokens, result.promptTokens)
            passes.clear()
            val previous = draftProducts.get()
            val first = engine.complete(request.copy(maxTokens = 1))().ok
            assertEquals(first.cachedTokens, result.promptTokens)
            assertEquals(passes.toList, Nil)
            assertEquals(first.draftedTokens, 0)
            assertEquals(draftProducts.get(), previous)
            val changed = engine.complete(request.copy(prompt = Prompt.Raw("abcdefghijkm"), maxTokens = 1))().ok
            assertEquals(changed.cachedTokens, changed.promptTokens - 1)
            assert(passes.nonEmpty && passes.forall(_.startsWith("Dense pass rows=1 ")), clues(passes))
            passes.clear()
            val salted = engine.complete(request.copy(cacheSalt = "another", maxTokens = 1))().ok
            assertEquals(salted.cachedTokens, 0)
            assert(passes.nonEmpty)
            result
          }
        }
      val plain = completion(false)
      val checked = completion(true)
      assertEquals(checked.text, plain.text)
      assertEquals(checked.completionTokens, 16)
      assert(checked.acceptedDraftTokens > 0 && checked.draftedTokens >= checked.acceptedDraftTokens)
    }
  }

  test("a cold decline releases the paired backend before loading and serving the ordinary target") {
    modelFile(23, everywhere = true, assistant = true, family = "llama") { file =>
      val events = mutable.ArrayBuffer.empty[String]
      val options = EngineOptions(device = Device.Cuda, stableBatching = true, contextSize = 64, draftModel = Some("fixture-draft"))
      val request = CompletionRequest(Prompt.Raw("abc"), SamplingParams.Greedy, 6, pastEnd = true)
      def run(named: Boolean, saved: Boolean = false) =
        val target = GgufFile.open(file.path)
        val draftFile = Option.when(named)(GgufFile.open(file.path))
        def open() =
          val pairing = named && !saved && events.isEmpty
          events += (if pairing then "paired" else "plain")
          val price = Option.when(pairing)(DenseDraftCost(_ => 100, 100, 1))
          val split = DensePlacement(2, CpuBackend(), None, if pairing then "paired" else "plain", partner = DensePlacement.Draft(cost = price,
            host = Option.when(pairing)(CpuBackend()),
            decide = _ => throw scallama.LoadParts.WithoutPartner(IllegalArgumentException("measured decline")),
            declinedDraft = Option.when(saved)("measured decline")))
          new CpuBackend():
            override private[scallama] def densePlacement(f: GgufFile) = Option.when(f eq target)(split)
            override def close(): Unit = events += "closed": Unit
        Using.resource(Engine("fixture", target, _ => draftFile, None,
            if named then options else options.copy(draftModel = None), Some(() => open()))) { engine =>
          assertEquals(engine.assistantMode, "none")
          assertEquals(engine.assistantLeftOut, Option.when(named)("measured decline"))
          assertEquals(engine.denseSaid, Some("plain"))
          draftFile.foreach { f =>
            assert(!f.tensor("output.weight").data.scope().isAlive)
            f.close() // An outer owner can still unwind after a later load error.
          }
          assertEquals(engine.stableBatchingUnmet, Nil)
          (engine.kvCacheFormat, engine.prefixSharing, engine.complete(request)().ok.text)
        }
      val declined = run(true)
      assertEquals(events.toList, List("paired", "closed", "plain", "closed"))
      events.clear()
      assertEquals(declined, run(true, saved = true))
      assertEquals(events.toList, List("plain", "closed"))
      assertEquals(declined, run(false))
    }
  }

  test("a fully accepted split burst delivers the target bonus and honors stop, output and context limits") {
    modelFile(17, everywhere = true) { file =>
      val cpu = CpuBackend()
      // The gate weighs a round's real elapsed time against this synthetic price. Keep the
      // price far above any real five-row pass so that a loaded machine cannot make it
      // decline to verify the burst this test checks.
      val price = DenseDraftCost(_ => 1e12, 1e12, 0)
      val split = Transformer(card(DensePlacement(2, cpu, None, "split", partner = DensePlacement.Draft(cost = Some(price)))), file, maxBatch = 4)
      val ref = Transformer(CpuBackend(), file, maxBatch = 4)
      val start = tokens(4, 2)
      val plain = ref.newSession(32)
      val greedy = Iterator.iterate(argMax(plain.eval(Input.tokens(start))))(id =>
        argMax(plain.eval(Array(Input.token(id))))).take(9).toList
      def check(max: Int, context: Int, stop: Set[Int], includeStop: Boolean = false) =
        val stats = SpeculativeGenerator.Stats()
        val target = split.newSession(context)
        val draft = ref.newSession(context)
        val ids = SpeculativeGenerator.tokens(target, draft, start, Sampler(SamplingParams.Greedy),
          max, stop, 1, 0, stats, includeStop = includeStop).toList
        Seq(target, draft).foreach(_.release())
        val (before, rest) = greedy.take(max.min(context - start.length)).span(t => !stop(t))
        assertEquals(ids, if includeStop then before ++ rest.take(1) else before)
        stats
      val full = check(3, 32, Set.empty)
      assertEquals((full.drafted, full.accepted, full.verifyPasses), (1, 1, 1L))
      check(2, 32, Set.empty)
      check(9, 7, Set.empty)
      check(9, 32, Set(greedy(2)))
      for stop <- greedy.take(3) do check(9, 32, Set(stop), includeStop = true)
      plain.release()
      cpu.close()
    }
  }

  test("a rejected split proposal rewinds speculative KV and delivers the target continuation") {
    modelFile(23, everywhere = true) { file =>
      modelFile(51, everywhere = true) { other =>
        Using.resource(CpuBackend()) { cpu =>
          val split = DensePlacement(2, cpu, None, "split", partner = DensePlacement.Draft(cost = Some(DenseDraftCost(_ => 1e6, 1e6, 0))))
          val target = Transformer(card(split), file, maxBatch = 4).newSession(32)
          val draft = Transformer(cpu, other, maxBatch = 4).newSession(32)
          val ref = Transformer(cpu, file, maxBatch = 4).newSession(32)
          val start = tokens(4, 1)
          val greedy = Iterator.iterate(argMax(ref.eval(Input.tokens(start))))(id =>
            argMax(ref.eval(Array(Input.token(id))))).take(18).toList
          val stats = SpeculativeGenerator.Stats()
          val checked = SpeculativeGenerator.tokens(target, draft, start, Sampler(SamplingParams.Greedy),
            18, Set.empty, 4, 0, stats).toList
          assertEquals(checked, greedy)
          assert(stats.drafted > stats.accepted && stats.verifyPasses > 0)
          Seq(target, draft, ref).foreach(_.release())
        }
      }
    }
  }

  test("verification prefetches each chosen layer once and restores every residual row before the next host layer") {
    modelFile(19, everywhere = true, trained = 80, family = "qwen3", independent = true) { file =>
      Using.resource(CpuBackend(products = Some(DenseProducts(dim, 2, ExpertArithmetic.Float32)))) { cpu =>
        val copies = mutable.ArrayBuffer.empty[Int]
        val stage = new DenseStage:
          override def overlap = Vector(1)
          override def prefetch(layer: Int): Unit = copies += layer: Unit
          def select(layer: Int): Unit = ()
          def prefers(rows: Int) = rows > 1
        val model = Transformer(card(DensePlacement(3, cpu, Some(stage), "prefetch")), file, maxBatch = 4)
        val plain = model.newSession(80)
        val burst = model.newSession(80)
        val prefix = Input.tokens(tokens(12, 7))
        plain.eval(prefix)
        burst.eval(prefix)
        val ids = tokens(7, 9)
        val expected = ids.map(id => plain.eval(Array(Input.token(id))).clone())
        copies.clear()
        val actual = burst.decodeEach(ids)
        assertEquals(copies.toList, List(1, 3))
        actual.lazyZip(expected).foreach((a, b) => assert(java.util.Arrays.equals(a, b)))
        Seq(plain, burst).foreach(s => assertEquals(s.truncate(14), 14))
        assertEquals(argMax(plain.eval(Input.tokens(ids.take(1)))), argMax(burst.eval(Input.tokens(ids.take(1)))))
        Seq(plain, burst).foreach(_.release())
      }
    }
  }
