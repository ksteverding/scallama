package scallama.cuda

import java.nio.file.{Files, Path}
import scala.concurrent.duration.*
import scala.util.Using
import scallama.{Engine, EngineOptions, ExpertFixture, Fixtures, LoadParts, MadeUpGguf, argMax, withValue}
import scallama.backend.{CpuBackend, Foreseen, KvCacheType, KvWanted}
import scallama.gguf.{GgmlType, GgufFile}
import scallama.model.{DenseRequest, DeviceNeeds, Input, ModelConfig, ModelStore, SessionCache, SlidingWindowFixture, SpeculativeGenerator, Transformer}
import scallama.model.DenseRequest.{Overrides as SplitOverrides, Proposer, Route}
import scallama.tokenizer.Tokenizer
import scallama.sampling.{Sampler, SamplingParams}

/** Set SCALLAMA_TEST_MODEL to require the card and that checkpoint. Keep the three
  * placements in separate CUDA lifetimes so the reference has the whole device.
  */
class DenseCudaSuite extends munit.FunSuite:
  override val munitTimeout = 30.minutes

  /** Whether a split of `count` processor layers can stream: the layers it stages have a card
    * product for every stored type. A model without is a skip, not a failure, where streaming
    * is what the test checks.
    */
  private def streams(file: GgufFile, count: Int): Boolean =
    (0 to count).takeWhile(_ < ModelConfig.fromGguf(file).layers).forall(DenseBudget.stagesStored(file, _))

  private def withModel(check: (String, GgufFile) => Unit): Unit =
    withCheckpoint(sys.env.get("SCALLAMA_TEST_MODEL"))(check)

  private def withCheckpoint(requested: Option[String])(check: (String, GgufFile) => Unit): Unit =
    if requested.nonEmpty then assert(Fixtures.hasCuda, "a requested CUDA test checkpoint requires a card")
    else assume(Fixtures.hasCuda, "requires CUDA")
    val name = requested.getOrElse("qwen3:0.6b")
    val location = ModelStore.resolve(name)
    if requested.nonEmpty then assert(location.isRight, clues(location))
    else assume(location.isRight, s"requires cached $name")
    Using.resource(GgufFile.open(location.toOption.get))(file => check(name, file))

  test("the second full slot can reclaim the optional stream buffer before readiness") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val context = 256
    val batch = 8
    val budget = DeviceBudget()
    SlidingWindowFixture.modelFile(3, everywhere = true, family = "llama", trained = context) { file =>
      val config = ModelConfig.fromGguf(file)
      val need = DeviceNeeds(file, None, config, batch, context, _ * 4L)
      val request = DenseRequest(file, config, batch, context, 2,
        overrides = SplitOverrides(forced = Some(1), batches = Some(Route.Stream), overlap = Some(false)))
      val backend = CudaBackend.arenaDriver.withValue(budget.on(_)) {
        CudaBackend(exact = true, kvCacheType = KvCacheType.Native, footprint = Some(need), dense = Some(request))
      }
      Using.resource(backend) { gpu =>
        val model = Transformer(gpu, file, batch)
        model.calibrate(2, context)
        val split = model.placement.get
        split.acquire(context, false)
        val initial = budget.used
        val extra = 4L * (model.promptRows(context) - model.maxPass) * config.dim
        assert(extra > 0)
        val attempts = new java.util.concurrent.atomic.AtomicInteger()
        val slots = LoadParts.slots(model, context, 2, false) {
          val number = attempts.incrementAndGet()
          if number == 3 then assertEquals(budget.used, initial - extra)
          val slot = model.newSession(context, false, context, false, false, model.firstPositions)
          if number == 1 then budget.leave(budget.used - initial - 1)
          slot
        }
        assertEquals(attempts.get(), 4)
        assertEquals(model.promptRows(context), model.maxPass)
        assertEquals(split.count, 1)
        budget.lift()
        gpu.servingReady()
        val tokens = Input.tokens(SlidingWindowFixture.tokens(context, 1))
        val outputs = slots.map(s => s.eval(tokens).clone())
        assertEquals(outputs.size, 2)
        assert(outputs.head.forall(_.isFinite))
        assertEquals(outputs.head.toSeq, outputs.last.toSeq)
      }
      assertEquals(budget.used, 0L)
    }
  }

  test("a rival probe preserves a usable host draft with a negative draft BOS") {
    assume(Fixtures.hasCuda, "requires CUDA")
    assume(!sys.env.contains("SCALLAMA_DENSE_DRAFT_DEVICE"), "requires automatic proposer placement")
    SlidingWindowFixture.modelFile(1, everywhere = true, family = "llama", assistant = true, bos = Some(1)) { target =>
      SlidingWindowFixture.modelFile(2, everywhere = true, family = "llama", assistant = true, bos = Some(-1)) { draft =>
        val config = ModelConfig.fromGguf(target)
        val decoder = LoadParts.Decoder(Some(draft), target, EngineOptions(draftModel = Some(draft.path.toString)), config)
        val batch = 8
        val context = 16
        val request = DenseRequest(target, config, batch, context, 1, decoder.standalone,
          overrides = SplitOverrides(forced = Some(1), batches = Some(Route.CPU)),
          drafting = DenseRequest.Drafting(Proposer.Compare(reusePlain = false)))
        val need = DeviceNeeds(target, None, config, batch, context, _ * 4L)
        Using.resource(CudaBackend(scoreCap = config.attentionSoftCap, exact = true, kvCacheType = KvCacheType.Native, footprint = Some(need),
          dense = Some(request), measureExpertsAgain = true)) { gpu =>
          val host = Transformer(gpu, target, batch).placement.flatMap(_.proposer).getOrElse(fail("missing host proposer"))
          Using.resource(LoadParts.draft(host, draft, context, batch).session) { session =>
            val bos = Tokenizer.fromGguf(target).bos.get
            assertEquals(session.eval(Array(Input.token(bos))).length, config.vocabSize)
          }
        }
      }
    }
  }

  test("forced processor and streamed prefixes agree with all-card logits and independent greedy decoding") {
    withModel { (name, file) =>
      val tokenizer = Tokenizer.fromGguf(file)
      val config = ModelConfig.fromGguf(file)
      val prompt = tokenizer.encode("The capital city of France is")
      val other = tokenizer.encode("One plus one equals")
      val context = 128
      val batch = 8
      val need = DeviceNeeds(file, None, config, batch, context, _ * 4L)
      val count = (config.layers / 2).max(1)
      def run(forced: Int, streaming: Boolean) =
        val request = DenseRequest(file, config, batch, context, 2,
          overrides = SplitOverrides(forced = Some(forced), batches = Some(if streaming then Route.Stream else Route.CPU)))
        Using.resource(CudaBackend(scoreCap = config.attentionSoftCap, exact = true, kvCacheType = KvCacheType.Native, footprint = Some(need), dense = Some(request))) { gpu =>
          val model = Transformer(gpu, file, maxBatch = batch)
          assertEquals(model.placement.map(_.count), Option.when(forced > 0)(forced))
          assertEquals(model.placement.exists(_.stage.isDefined), forced > 0 && streaming)
          model.calibrate(2, context)
          val main = model.newSession(context)
          if forced == 0 then gpu.servingReady() // The resident path can still open its second slot on demand.
          val second = model.newSession(context)
          val first = model.evalTogether(Seq(main -> Input.tokens(prompt), second -> Input.tokens(other))).map(_.clone())
          val greedy = (0 until 8).foldLeft(Vector(first.head)) { (rows, _) =>
            rows :+ main.eval(Array(Input.token(argMax(rows.last)))).clone()
          }
          val proposals = second.evalEach(tokenizer.encode(" two three four five")).map(_.clone())
          second.truncate(other.length + 1)
          val after = second.eval(Input.tokens(other)).clone()
          (first ++ greedy.tail ++ proposals :+ after, greedy.map(argMax))
        }
      val (expected, greedy) = run(0, false)
      // Without card products for its layers the model is checked on the processor alone.
      for stream <- Seq(false) ++ Option.when(streams(file, count))(true) do
        val (actual, tokens) = run(count, stream)
        assertEquals(actual.size, expected.size)
        actual.lazyZip(expected).foreach { (a, b) =>
          val error = Fixtures.relativeError(a, b)
          assert(error < 1e-4, clues(name, stream, error))
        }
        assertEquals(tokens, greedy)
        assertEquals(tokenizer.decode(tokens), tokenizer.decode(greedy))
    }
  }

  test("streamed layers of NVFP4 matrices, each with a factor of its own, give the processor's logits") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val (dim, layers, context, batch) = (128, 3, 64, 8)
    val decoder = MadeUpGguf.denseDecoder(dim)
    val (inLayer, around) = decoder.partition(_.name.startsWith("blk.0."))
    def filled(t: MadeUpGguf.Tensor, seed: Int): Seq[MadeUpGguf.Tensor] =
      if t.dims.length == 1 then Seq(t.copy(f32 = Seq.fill(t.dims.head)(1f)))
      else if !t.name.startsWith("blk.") then Seq(t.copy(f32 = Fixtures.randomVector(t.dims.product, seed).toSeq))
      else
        ExpertFixture.stored(ExpertFixture.quantized(t.name, IArray.from(t.dims), GgmlType.NVFP4, seed))
    val tensors = around ++ (0 until layers).flatMap(l => inLayer.map(t => t.copy(name = t.name.replace("blk.0.", s"blk.$l."))))
    val metadata = MadeUpGguf.decoderMetadata("llama", dim, layers, "llama.context_length" -> MadeUpGguf.Meta.Num(context),
      "llama.attention.layer_norm_rms_epsilon" -> MadeUpGguf.Meta.Real(1e-5f))
    MadeUpGguf.withFile(metadata, tensors.zipWithIndex.flatMap(filled)) { file =>
      val config = ModelConfig.fromGguf(file)
      val tokens = Input.tokens(Array.tabulate(24)(i => (3 + 5 * i) % config.vocabSize))
      val expected = Transformer(CpuBackend(), file, batch).newSession(context).eval(tokens).clone()
      val need = DeviceNeeds(file, None, config, batch, context, _ * 4L)
      val request = DenseRequest(file, config, batch, context, 1,
        overrides = SplitOverrides(forced = Some(2), batches = Some(Route.Stream)))
      Using.resource(CudaBackend(exact = true, kvCacheType = KvCacheType.Native, footprint = Some(need), dense = Some(request))) { gpu =>
        val model = Transformer(gpu, file, batch)
        model.calibrate(1, context)
        val stage = model.placement.flatMap(_.stage).getOrElse(fail("no layer is streamed"))
        val before = stage.uploadedLayers
        val error = Fixtures.relativeError(model.newSession(context).eval(tokens), expected)
        assert(stage.uploadedLayers > before)
        assert(error < 1e-4, clues(error))
      }
    }
  }

  test("a staged prompt uploads each processor layer once and keeps the greedy continuation of separate passes") {
    withCheckpoint(None) { (_, file) =>
      val config = ModelConfig.fromGguf(file)
      val batch = 16
      val context = 160
      val count = 2
      val request = DenseRequest(file, config, batch, context, 1,
        overrides = SplitOverrides(forced = Some(count), batches = Some(Route.Stream)))
      val need = DeviceNeeds(file, None, config, batch, context, KvCacheType.q8RowBytes)
      val tokens = Tokenizer.fromGguf(file).encode("First a bicycle had two wheels and a wooden frame. " * 16).take(141)
      assertEquals(tokens.length, 141)
      Using.resource(CudaBackend(scoreCap = config.attentionSoftCap, footprint = Some(need), dense = Some(request), kvCacheType = KvCacheType.Q8)) { gpu =>
        val model = Transformer(gpu, file, maxBatch = batch)
        model.calibrate(1, context)
        val stage = model.placement.flatMap(_.stage).get
        Using.resource(model.newSession(context)) { session =>
          def read(parts: Iterator[Array[Int]]) =
            val before = stage.uploadedLayers
            val first = parts.map(ids => argMax(session.eval(Input.tokens(ids)))).toVector.last
            val copies = stage.uploadedLayers - before
            val answer = Iterator.iterate(first)(id => argMax(session.eval(Array(Input.token(id))))).take(8).toList
            answer -> copies
          val (expected, previous) = read(tokens.grouped(4 * batch))
          assertEquals(previous, 3L * count)
          session.truncate(0): Unit
          val (answer, copies) = read(Iterator.single(tokens))
          assertEquals(answer, expected)
          assertEquals(copies, count.toLong)
        }
      }
    }
  }

  test("fast streamed batches reuse a slot safely with FP16 products") {
    withModel { (name, file) =>
      val config = ModelConfig.fromGguf(file)
      assume(streams(file, config.layers / 2), s"$name has layers the card cannot stage as stored")
      val tokens = Tokenizer.fromGguf(file).encode("First a bicycle had two wheels and a wooden frame. " * 3).take(24)
      val batch = 16
      val need = DeviceNeeds(file, None, config, batch, 64, _ * 2L)
      def run(n: Int) =
        val request = DenseRequest(file, config, batch, 64, 1,
          overrides = SplitOverrides(forced = Some(n), batches = Some(Route.Stream), overlap = Some(true)))
        Using.resource(CudaBackend(scoreCap = config.attentionSoftCap, footprint = Some(need), dense = Some(request), kvCacheType = KvCacheType.Native,
          productsBy = Some("float16"), gemmMinBatch = 2)) { gpu =>
          val model = Transformer(gpu, file, maxBatch = batch)
          model.calibrate(1, 64)
          if n > 0 then assert(model.placement.flatMap(_.stage).exists(_.overlap.nonEmpty))
          val session = model.newSession(64)
          def scores() =
            val batchRows = session.evalEach(tokens).map(_.clone())
            val singles = tokens.take(3).map(id => session.eval(Array(Input.token(id))).clone())
            batchRows ++ singles ++ session.evalEach(tokens.take(4)).map(_.clone())
          val first = scores()
          assertEquals(session.truncate(0), 0)
          val second = scores()
          first.lazyZip(second).foreach((a, b) => assert(Fixtures.relativeError(a, b) < 1e-5))
          first
        }
      val reference = run(0)
      run(config.layers / 2).lazyZip(reference).foreach { (a, b) =>
        val error = Fixtures.relativeError(a, b)
        assert(error < 0.05, clues(name, error))
      }
    }
  }

  for format <- Seq(KvCacheType.Native, KvCacheType.Q8) do
    test(s"streamed runs of several rows attend on the card to the processor's rows beside a $format cache and a single row on the processor, with no device allocation after readiness") {
      withModel { (name, file) =>
        val config = ModelConfig.fromGguf(file)
        assume(streams(file, config.layers / 2), s"$name has layers the card cannot stage as stored")
        val tokens = Tokenizer.fromGguf(file).encode("First a bicycle had two wheels and a wooden frame. " * 6).take(40)
        val batch = 16
        val need = DeviceNeeds(file, None, config, batch, 64, if format == KvCacheType.Q8 then KvCacheType.q8RowBytes else _ * 2L)
        def run(n: Int) =
          val request = DenseRequest(file, config, batch, 64, 2,
            overrides = SplitOverrides(forced = Some(n), batches = Some(Route.Stream)))
          Using.resource(CudaBackend(scoreCap = config.attentionSoftCap, footprint = Some(need), dense = Some(request), kvCacheType = format, productsBy = Some("float16"), gemmMinBatch = 2)) { gpu =>
            val model = Transformer(gpu, file, maxBatch = batch)
            model.calibrate(2, 64)
            // The slots as the engine makes them: the split's work blocks, and caches of the whole
            // context. A model that is whole on the card has one slot there.
            def fresh = model.newSession(64, false, 64, false, false, model.firstPositions)
            val slots = LoadParts.slots(model, 64, 2, false)(fresh)
            val (session, other) = (slots.head, slots.lift(1).getOrElse(fresh))
            // From here on an allocation on the card fails the pass (R45), and so does growth found at close.
            if n > 0 then gpu.servingReady()
            val read = session.eval(Input.tokens(tokens)).clone()
            val singles = tokens.take(3).map(id => session.eval(Array(Input.token(id))).clone())
            val more = session.evalEach(tokens.take(4)).map(_.clone())
            // Another sequence's prompt beside a token of this one, then rows of both in one batch.
            val beside = model.evalTogether(Seq(other -> Input.tokens(tokens.take(24)), session -> Array(Input.token(tokens(4))))).map(_.clone())
            val both = model.evalTogether(Seq(session -> Input.tokens(tokens.slice(5, 13)), other -> Input.tokens(tokens.slice(24, 32)))).map(_.clone())
            // Every streamed layer, with a window or without, attended on the card for the rows of
            // each run of several rows, and for no single row (the first n layers are the processor's).
            assertEquals(gpu.overRows.map(_.attended.sum()), Some(n.toLong * (tokens.length + 4 + 24 + 16)))
            (read +: (singles ++ more)) ++ beside ++ both
          }
        val reference = run(0)
        // Where the first layer has a window, one layer on the processor leaves only windowed
        // layers staged: their copy of the rows is in the budget too (Gemma 2).
        val counts = config.layers / 2 +: Option.when(config.attention(0).window != ModelConfig.Unlimited)(1).toSeq
        for n <- counts do run(n).lazyZip(reference).foreach { (a, b) =>
          val error = Fixtures.relativeError(a, b)
          assert(error < 0.05, clues(name, format, n, error))
        }
      }
    }

  test("fast split drafted and ordinary greedy decoding emit identical tokens and text") {
    assume(Fixtures.ownDeviceMemory, Fixtures.SharedMemoryReason)
    val large = sys.env.get("SCALLAMA_TEST_DENSE_TARGET")
    withCheckpoint(large.orElse(sys.env.get("SCALLAMA_TEST_MODEL"))) { (name, targetFile) =>
      // A separate mapping matters even for self-drafting. Only the target is split.
      val partner = sys.env.get("SCALLAMA_TEST_DRAFT").getOrElse {
        assert(large.isEmpty, "supply SCALLAMA_TEST_DRAFT for the oversized target")
        name
      }
      val path = ModelStore.resolve(partner).fold(msg => fail(msg), identity)
      Using.resource(GgufFile.open(path)) { draftFile =>
        val config = ModelConfig.fromGguf(targetFile)
        val context = large.fold(96)(_ => 8192)
        val batch = large.fold(16)(_ => Transformer.DefaultBatch)
        def need(row: Int => Long) = DeviceNeeds(targetFile, None, config, batch, context.min(SessionCache.First), row)
        val native = need(_ * 2L)
        val wanted = large.map(_ => KvWanted(context, 1, native, need(KvCacheType.q8RowBytes), config.attention.toSeq.filter(_.borrowed.isEmpty).map(_.headDim).toSet, None))
        // This parity case needs a real proposer even on a machine where admission
        // selects plain. Default to CUDA here and honor the card command's forced side.
        val forcedDevice = large.nonEmpty && sys.env.contains("SCALLAMA_DENSE_DRAFT_DEVICE")
        val split = DenseRequest(targetFile, config, batch, context, 1, Some(draftFile),
          overrides = SplitOverrides(forced = Option.when(large.isEmpty)(config.layers / 2)),
          drafting = DenseRequest.Drafting(
            if forcedDevice then Proposer.Compare(reusePlain = false) else Proposer.CUDA))
        def open(minimum: Int) = CudaBackend(scoreCap = config.attentionSoftCap, footprint = Some(native), dense = Some(split.copy(minimum = minimum)),
          kvWanted = wanted, kvCacheType = KvCacheType.Native)
        var loading = true
        scallama.DenseLoading(open(0), open, loading) { gpu =>
          val model = Transformer(gpu, targetFile, maxBatch = batch)
          assert(model.placement.exists(_.count > 0))
          val kv = Engine.cacheBudget(context, 1, gpu.deviceMemory.map(_.free), model.cacheBytes,
            grows = gpu.growsKv, first = model.firstPositions)
          gpu.reserve(kv.reserved, kv.lending)
          model.calibrate(1, context)
          val tokenizer = Tokenizer.fromGguf(targetFile)
          val placement = model.placement.get
          if forcedDevice then assertEquals(placement.proposer.isDefined, sys.env("SCALLAMA_DENSE_DRAFT_DEVICE") == "cpu")
          val small = LoadParts.draft(placement.proposer.getOrElse(gpu), draftFile, context, model.maxBatch).session
          placement.draft.foreach { c =>
            c.measure(small, tokenizer.bos.getOrElse(0))
            placement.confirmDraft(c, model.newSession(context.min(Transformer.MaxLogitRows)))
          }
          loading = false
          assert(small.splitDraft.isEmpty)
          val prompt = tokenizer.encode(large.fold("Count in order: one, two, three, four, five,")(_ =>
            Files.readString(Path.of("tools/measure/prompts/short.txt"))))
          val plain = model.newSession(context)
          val limit = large.fold(24)(_ => 100)
          val burst = large.fold(7)(_ => Transformer.MaxLogitRows - 1)
          val expected = try
            Iterator.iterate(argMax(plain.eval(Input.tokens(prompt))))(id =>
              argMax(plain.eval(Array(Input.token(id))))).take(limit).toVector
          finally plain.release()
          val target = LoadParts.slots(model, context, 1, false)(model.newSession(context, false, context, false, false, model.firstPositions)).head
          gpu.servingReady()
          // Exercise a pending token plus a maximum-width burst at the longest history.
          val width = Transformer.MaxLogitRows.min(context - prompt.length)
          target.eval(Array.fill(context - width)(Input.token(prompt.head)))
          assertEquals(target.evalEachTop(Array.fill(width)(prompt.head), 1, decode = true).size, width)
          assertEquals(target.position, context)
          target.truncate(0)
          target.eval(Input.tokens(prompt))
          for ids <- expected.take(12).grouped(4) do
            val off = target.position - prompt.length
            val top = target.evalEachTop(ids.toArray, 1, decode = true).map(_.indices.head)
            assertEquals(top, expected.slice(off + 1, off + 1 + ids.size), clues(name, off))
          target.truncate(0)
          def run() =
            val stats = SpeculativeGenerator.Stats()
            SpeculativeGenerator.tokens(target, small, prompt, Sampler(SamplingParams.Greedy), limit,
              Set.empty, burst, 0, stats).toVector
          val actual = run()
          assertEquals(actual, expected, clues(name, partner, actual.lazyZip(expected).map(_ != _).indexOf(true)))
          assertEquals(tokenizer.decode(actual), tokenizer.decode(expected))
          assertEquals(run(), actual, clues(name, "same drafted server"))
          assertEquals(gpu.foreseenPasses, Some(Foreseen(0L, 0L)), "the CUDA proposer cannot create a serving graph on a split")
          target.release()
          small.release()
        }
      }
    }
  }

  for format <- Seq(KvCacheType.Native, KvCacheType.Q8) do
    test(s"both admitted $format page tables can fork and fill at the first direct decode") {
      assume(Fixtures.ownDeviceMemory, Fixtures.SharedMemoryReason)
      val installed = sys.env.get("SCALLAMA_TEST_DENSE_TARGET")
      withCheckpoint(installed.orElse(sys.env.get("SCALLAMA_TEST_MODEL"))) { (_, file) =>
        val context = installed.fold(512)(_ => 8192)
        if installed.nonEmpty then Console.err.println(s"Checking two $format slots of $context positions with a shared prefix.")
        val config = ModelConfig.fromGguf(file)
        val batch = Transformer.DefaultBatch
        // A fixed route keeps the two-slot trial from warming the page tables.
        // Stream the 8K fills when possible. The short fixture covers processor batches.
        val stream = installed.isDefined && streams(file, config.layers)
        val r = DenseRequest(file, config, batch, context, 2, sharing = true,
          overrides = SplitOverrides(forced = Option.when(installed.isEmpty)(config.layers / 2),
            batches = Some(if stream then Route.Stream else Route.CPU), overlap = Some(false)))
        val row: Int => Long = if format == KvCacheType.Q8 then KvCacheType.q8RowBytes else _ * 2L
        val footprint = DeviceNeeds(file, None, config, batch, context.min(SessionCache.First), row).withSharing(true)
        val ready = new java.util.concurrent.atomic.AtomicBoolean
        // A live driver can refuse a slab inside its reported free space. Retry
        // the layer boundary just like a served load, never the context or a request.
        scallama.DenseLoading.place(context, !ready.get(), r.retryLayers, automatic = false)((minimum, _) =>
          CudaBackend(scoreCap = config.attentionSoftCap, kvCacheType = format, footprint = Some(footprint), dense = Some(r.copy(minimum = minimum)),
            pagedAttentionBy = Some("direct"), attentionBy = Some("rows"))
        ) { (backend, _, _) =>
          val gpu = backend match
            case card: CudaBackend => card
            case _ => fail("a CUDA backend was required")
          val model = Transformer(gpu, file, batch)
          assert(model.placement.isDefined)
          // A model that cannot share prefixes (a sliding window), or whose heads the card does
          // not read from pages directly (phi3's 96 wide), has no such tables to fork and fill.
          assume(model.canSharePrefixes, "the model does not share prefixes")
          val shapes = config.attention.toSeq.filter(_.kvHeads > 0).map(a => scallama.backend.Heads(config.heads, a.kvHeads, a.headDim, a.window)).distinct
          assume(shapes.forall(gpu.setup.pageReads.supports(_, 2)), s"the card reads no pages directly for $shapes")
          // Leave paged execution cold until both serving slots exist.
          model.calibrate(2, context)
          val slots = LoadParts.slots(model, context, 2, true)(model.newSession(context, true, context, false, false, model.firstPositions))
          try
            gpu.servingReady()
            ready.set(true)
            val prefix = Array.fill(128)(Input.token(0))
            slots.head.eval(prefix)
            slots.last.borrow(slots.head, prefix, prefix.length)
            def fill() =
              def uploads = model.placement.flatMap(_.stage).fold(0L)(_.uploadedLayers)
              val start = uploads
              slots.zipWithIndex.foreach { (s, i) => s.eval(Array.fill(context - 1 - s.position)(Input.token(i))) }
              val filled = uploads
              assertEquals(filled > start, stream)
              val before = gpu.pagedAttentionUsage.batches
              model.evalTogether(slots.toVector.map(_ -> Array(Input.token(0))))
              assertEquals(uploads > filled, stream)
              assert(gpu.pagedAttentionUsage.batches > before)
              assert(slots.forall(_.position == context))
              gpu.arena.checkReady()
            fill()
            slots.foreach(_.truncate(0))
            fill()
          finally scallama.IdleHistories.release(slots.toVector, () => ())
        }
      }
    }

  test("an oversized explicit context is refused before the first target tensor is uploaded") {
    val ref = sys.env.get("SCALLAMA_TEST_DENSE_TARGET")
    assume(ref.nonEmpty, "set SCALLAMA_TEST_DENSE_TARGET on the 24 GB card")
    val bytes = new java.util.concurrent.atomic.AtomicLong
    val uploads = new scallama.backend.Preparing:
      import scallama.backend.Preparing.Step
      def started(step: Step, total: Option[Long]): Unit = ()
      def finished(step: Step): Unit = ()
      def advanced(step: Step, by: Long): Unit = if step == Step.Weights then { val _ = bytes.addAndGet(by) }
    val requested = 131072
    val options = scallama.EngineOptions(device = scallama.Device.Cuda, contextSize = requested, parallel = 32,
      kvCacheType = KvCacheType.Native, preparing = uploads)
    val error = intercept[IllegalArgumentException](Using.resource(Engine.load(ref.get, options))(_ => ()))
    assertEquals(bytes.get(), 0L)
    val fit = """Largest fitting --context (\d+)""".r.findFirstMatchIn(error.getMessage).map(_.group(1).toInt)
    assert(fit.exists(n => n > 0 && n < requested), error.getMessage)
  }

  test("automatic placement serves its published capacity with an extra 50 MiB held after budgeting") {
    val ref = sys.env.get("SCALLAMA_TEST_DENSE_PRESSURE")
    assume(ref.isDefined, "set SCALLAMA_TEST_DENSE_PRESSURE on the 24 GB card")
    withCheckpoint(ref) { (_, file) =>
      val config = ModelConfig.fromGguf(file)
      val batch = Transformer.DefaultBatch
      val first = config.trainedContext.min(SessionCache.First)
      val need = DeviceNeeds(file, None, config, batch, first, KvCacheType.q8RowBytes)
      val attempts = scala.collection.mutable.ArrayBuffer.empty[(Int, Int)]
      val ready = new java.util.concurrent.atomic.AtomicBoolean
      scallama.DenseLoading.place(first, !ready.get(), config.layers)((minimum, ceiling) => {
        val r = DenseRequest(file, config, batch, ceiling.getOrElse(first), 1, minimum = minimum, context = if ceiling.isEmpty then DenseRequest.Context.Automatic else DenseRequest.Context.Fixed)
        CudaBackend(scoreCap = config.attentionSoftCap, footprint = Some(need), dense = Some(r), kvCacheType = KvCacheType.Q8)
      }) { (gpu, _, ceiling) =>
        val model = Transformer(gpu, file, batch)
        val split = model.placement.getOrElse(fail("the pressure test requires a dense split"))
        val context = split.context
        attempts += split.count -> context
        assert(ceiling.forall(context <= _), clues(attempts))
        val _ = gpu.alloc(50 * 1024 * 1024 / 4)
        val kv = Engine.cacheBudget(context, 1, gpu.deviceMemory.map(_.free), model.cacheBytes, grows = gpu.growsKv)
        gpu.reserve(kv.reserved, kv.lending)
        model.calibrate(1, context)
        val slots = LoadParts.slots(model, context, 1, false)(model.newSession(context, false, context, false, false, model.firstPositions))
        try
          gpu.servingReady()
          ready.set(true)
          slots.head.eval(Array.fill(context)(Input.token(0)))
          assertEquals(slots.head.position, context)
          println(s"50 MiB admission pressure, processor layers and context per target load: ${attempts.mkString(", ")}")
        finally slots.head.release()
      }
    }
  }
