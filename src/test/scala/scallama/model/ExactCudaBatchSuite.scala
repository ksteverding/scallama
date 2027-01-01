package scallama.model

import java.util.concurrent.LinkedBlockingQueue
import scallama.{CardSuite, Command, CompletionRequest, Device, Encoded, EngineOptions, Fixtures, Job, Metrics, Prepared, Prompt, PromptEncoder, Scheduler}
import scallama.Fixtures.ok
import scallama.backend.{CpuBackend, Span}
import scallama.cuda.CudaBackend
import scallama.gguf.GgufFile
import scallama.sampling.SamplingParams
import scallama.tokenizer.{ChatTemplate, Message, Role, Tokenizer}
import scallama.vision.{Image, ImageEncoder, PreparedImage}
import scala.collection.mutable.ArrayBuffer
import scala.util.{Failure, Success, Try, Using}

class ExactCudaBatchSuite extends CardSuite:
  test("G12-022 a failed second chunk resets the session after overwriting wrapped keys") {
    import SlidingWindowFixture.{batch, context, modelFile, tokens}
    val prefix = Input.tokens(tokens(13, 8))
    val append = Input.tokens(tokens(2 * batch, 2))
    val fault = new RuntimeException("second chunk wrote its keys")
    val cpu = new CpuBackend():
      override def kvStore(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf): Unit =
        val before = Option.when(layer == 0 && span.pos0 == prefix.length + batch)(cache.k(layer).clone())
        super.kvStore(cache, layer, span, k, v)
        before.foreach { keys =>
          assert(span.pos0 >= cache.layout.layers(layer).capacity)
          assert(!keys.sameElements(cache.k(layer)))
          throw fault
        }
    Using.resource(cpu) { backend =>
      modelFile(17) { file =>
        val model = Transformer(backend, file, maxBatch = batch)
        val session = model.newSession(context)
        session.eval(prefix)
        val error = intercept[RuntimeException](model.evalTogether(Seq(session -> append)))
        assert(error eq fault)
        assertEquals(session.position, 0)
        val fresh = model.newSession(context)
        assertEquals(session.eval(append).toList, fresh.eval(append).toList)
        assertEquals(session.position, fresh.position)
      }
    }
  }

  test("G12-007 cache admission passes every row of an image to attention together") {
    SlidingWindowFixture.modelFile(17, family = "gemma3", independent = true, trained = 6000, pooling = Some(1)) { file =>
      val observed = ArrayBuffer.empty[Int]
      val cpu = new CpuBackend():
        override def kvStore(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf): Unit =
          super.kvStore(cache, layer, span, k, v)
          if layer == 0 && !span.causal then observed += span.n: Unit
      Using.resource(cpu) { backend =>
        val model = Transformer(backend, file)
        val source = SourceId(1, Reading.Together)
        val picture = PreparedImage(Image(2, 2, new Array[Byte](12)), 2, 2, "cut-image")
        // With 6000 context positions the initial room clamp lands at 2250,
        // between these four source rows. The whole prompt is still within context.
        val prefix = Input.tokens(Array.fill(2248)(1))
        val image = Array.tabulate(picture.tokens)(Input.row(source, _))
        val tail = Input.tokens(Array.fill(2748)(2))
        val inputs = prefix ++ image ++ tail
        assert(model.firstPositions < inputs.length, "the prompt must exceed the initial KV reservation")
        val encoded = Encoded(inputs, Seq(source -> Prepared.Picture(picture, 0)))
        val pixels = Fixtures.randomVector(picture.tokens * model.config.dim, 27)
        val encoder: ImageEncoder = _ => pixels
        val options = EngineOptions(device = Device.Cpu, contextSize = 6000, pastContext = true, pagesOut = Some(false))
        val metrics = Metrics()
        val inbox = new LinkedBlockingQueue[Command]
        val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 1, pastEnd = true)
        val job = Job(request, encoded, _ => (), metrics, Tokenizer.fromGguf(file))
        inbox.put(Command.Generate(job))
        val _ = job.result.whenComplete((_, _) => { inbox.add(Command.Shutdown): Unit })
        Scheduler(model, None, Some(encoder), None, None, options, false, metrics, Set.empty, inbox).run()
        assertEquals(job.result.join().ok.promptTokens, inputs.length)
        assertEquals(observed.toList, List(picture.tokens))
      }
    }
  }

  test("G12-009 turned vocabulary output handles more verification rows than a layer batch") {
    SlidingWindowFixture.modelFile(17, turned = Some("output.weight")) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 1)
        val ids = Array(1, 7)
        val reference = model.newSession(16)
        val expected = ids.map { token =>
          val logits = reference.eval(Array(Input.token(token))).clone()
          logits -> reference.lastState
        }
        val actual = model.newSession(16).evalEach(ids)
        assertEquals(actual.length, expected.length)
        for i <- actual.indices do
          assert(Fixtures.relativeError(actual(i), expected(i)._1) < 1e-5)
          assertEquals(model.stateOf(i).toList, expected(i)._2.toList)
      }
    }
  }

  test("G12-010 hidden rows are available only for the pass and session that produced them") {
    SlidingWindowFixture.modelFile(17) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 4)
        val (a, b) = (model.newSession(16), model.newSession(16))
        def unavailable(error: Throwable): Boolean = error match
          case _: IllegalStateException | _: IllegalArgumentException | _: IndexOutOfBoundsException => true
          case _ => false
        def rejected(read: => Array[Float]): Boolean = Try(read).failed.toOption.exists(unavailable)
        val beforeAnyPass = rejected(model.stateOf(0))
        a.eval(Array(Input.token(1)))
        val expected = a.lastState
        val fresh = rejected(b.lastState)
        b.evalEach(Array(7, 8))
        assert(!model.stateOf(0).sameElements(expected), "the sessions must produce distinguishable states")
        Try(a.lastState) match
          case Success(actual) => assertEquals(actual.toList, expected.toList)
          case Failure(error) if unavailable(error) => ()
          case Failure(error) => throw error
        assert(beforeAnyPass && fresh, "an unpublished state was readable")
        b.eval(Array(Input.token(9)))
        assert(rejected(model.stateOf(1)), "row one survived a singleton pass")
      }
    }
  }

  test("G12-012 adjacent whole sources keep their left convolution context across batches") {
    RecurrentModelFile.file(delta = false) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val (left, right) = (SourceId(1, Reading.Together), SourceId(2, Reading.Together))
        val inputs = Array(Input.row(left, 0), Input.row(left, 1), Input.row(right, 0), Input.row(right, 1))
        val width = ModelConfig.fromGguf(file).dim
        val rows = Map(left -> Rows(Fixtures.randomVector(2 * width, 11)), right -> Rows(Fixtures.randomVector(2 * width, 19)))
        def evaluate(batch: Int) = Transformer(cpu, file, maxBatch = batch).newSession(16).eval(inputs, rows)
        val expected = evaluate(4)
        val error = Fixtures.relativeError(evaluate(2), expected)
        assert(error < 1e-5, s"logit relative error across the batch seam $error")
      }
    }
  }

  test("G12-015 fixed prefill publishes the normalized hidden row of every lane") {
    import SlidingWindowFixture.{modelFile, tokens}
    modelFile(17, family = "qwen3", everywhere = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 8)
        val (left, right) = (Input.tokens(tokens(2, 2)), Input.tokens(tokens(3, 7)))
        def fixed(parts: (model.Session, Array[Input])*): Unit =
          model.evalPromptBlock(parts, 8, None, () => ()): Unit
        def isolated(inputs: Array[Input]) =
          fixed(model.newSession(16) -> inputs)
          model.stateOf(0).toList
        val expected = List(isolated(left), isolated(right))
        val poison = (model.newSession(16), model.newSession(16))
        model.evalTogether(Seq(poison._1 -> Array(Input.token(3)), poison._2 -> Array(Input.token(4))))
        assertNotEquals(model.stateOf(1).toList, expected(1))
        fixed(model.newSession(16) -> left, model.newSession(16) -> right)
        assertEquals(List(model.stateOf(0).toList, model.stateOf(1).toList), expected)
      }
    }
  }

  test("G12-016 a verification publication failure leaves no committed verification suffix") {
    import SlidingWindowFixture.{dim, modelFile}
    modelFile(17, everywhere = true) { file =>
      val fault = new RuntimeException("injected state publication failure")
      var armed = false
      val cpu = new CpuBackend():
        override def copy(src: Buf, srcOffset: Int, dst: Buf, dstOffset: Int, elems: Int): Unit =
          if armed && elems == 2 * dim then
            armed = false
            throw fault
          super.copy(src, srcOffset, dst, dstOffset, elems)
      Using.resource(cpu) { backend =>
        val model = Transformer(backend, file, maxBatch = 1, longPasses = Some(false))
        val (session, reference) = (model.newSession(16), model.newSession(16))
        val prefix = Array(Input.token(1))
        session.eval(prefix)
        reference.eval(prefix)
        val next = Array(7, 8)
        val expected = reference.evalEach(next).map(_.toList)
        val expectedStates = next.indices.map(i => model.stateOf(i).toList)
        armed = true
        Try(session.evalEach(next)) match
          case Failure(error) =>
            assert(error eq fault)
            if session.usable then
              assertEquals(session.position, prefix.length)
              assertEquals(session.evalEach(next).map(_.toList), expected)
          case Success(result) =>
            assertEquals(result.map(_.toList), expected)
            assertEquals(next.indices.map(i => model.stateOf(i).toList), expectedStates)
            assertEquals(session.position, prefix.length + next.length)
      }
    }
  }

  test("G12-017 a failed repair does not hide the pass error or skip later lanes") {
    SlidingWindowFixture.modelFile(17, family = "qwen3", everywhere = true) { file =>
      val compute = new RuntimeException("injected compute failure")
      val cleanup = new RuntimeException("injected first-lane repair failure")
      val writes = ArrayBuffer.empty[AnyRef]
      val repairs = ArrayBuffer.empty[AnyRef]
      var armed = false
      val cpu = new CpuBackend():
        override def kvStore(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf): Unit =
          super.kvStore(cache, layer, span, k, v)
          if armed && layer == 0 then writes += cache: Unit
        override def read(src: Buf, offset: Int, dst: Array[Float]): Unit =
          if armed then throw compute
          super.read(src, offset, dst)
        override def truncateKv(cache: KvCache, keep: Int): Unit =
          if armed then
            repairs += cache
            if repairs.size == 1 then throw cleanup
          super.truncateKv(cache, keep)
      Using.resource(cpu) { backend =>
        val model = Transformer(backend, file, maxBatch = 4)
        def slot() = model.newSession(16, paged = true, first = 16, cuts = false, pages = false)
        val (a, b) = (slot(), slot())
        try
          val inputs = Input.tokens(Array(2, 3))
          armed = true
          val error = intercept[RuntimeException](model.evalTogether(Seq(a -> inputs, b -> inputs)))
          assertEquals(writes.size, 2)
          assertEquals(repairs.toList, writes.toList)
          assert(error eq compute)
          assert(error.getSuppressed.contains(cleanup))
        finally
          armed = false
          a.release()
          b.release()
      }
    }
  }

  test("G12-018 a public session close releases only its own cache and checkpoints once") {
    RecurrentModelFile.file(delta = false) { file =>
      var caches = 0
      var states = 0
      val cpu = new CpuBackend():
        override def releaseKv(cache: KvCache): Unit =
          caches += 1
          super.releaseKv(cache)
        override def releaseMemory(memory: Memory): Unit =
          states += 1
          super.releaseMemory(memory)
      Using.resource(cpu) { backend =>
        val model = Transformer(backend, file, maxBatch = 4)
        val (a, b) = (model.newSession(16), model.newSession(16))
        try
          a.eval(Array(Input.token(2)))
          a.mark()
          val publicSession: Any = a
          val closeable = publicSession match
            case owned: AutoCloseable => owned
            case _ => fail("the session offers no public close")
          closeable.close()
          closeable.close()
          assertEquals((caches, states), (1, 2))
          val next = Array(Input.token(7))
          intercept[IllegalStateException](a.eval(next))
          assertEquals(b.eval(next).toList, model.newSession(16).eval(next).toList)
        finally
          a.release()
          b.release()
      }
    }
  }

  // Recorded continuations from EngineSuite. Feed them back regardless of the logits so
  // every comparison reaches the decision between " our" and " bodily" on the same tokens.
  private val examples = Vector(
    "copper"   -> "Copper is a metal that has been used for thousands of years, known for",
    "rivers"   -> "Rivers are vital natural resources that shape the landscape and support ecosystems, playing a",
    "bicycles" -> "Bicycles are a popular mode of transportation that allows people to travel efficiently and",
    "glass"    -> "Glass is a material that has been used for thousands of years, known for its",
    "wool"     -> "Wool is a natural fiber known for its warmth, durability, and versatility,",
    "tides"    -> "The tides are caused by the gravitational pull of the moon and the sun on",
    "bridges"  -> "Bridges are structures that span natural or man-made landscapes, connecting different regions",
    "salt"     -> "Salt is a natural mineral that plays a crucial role in maintaining the balance of",
    "clocks"   -> "A clock is a timepiece that measures and displays the current time.<|im_end|>\n",
    "paper"    -> "Paper is a material used in various applications, such as writing, printing, and",
    "maps"     -> "Maps are tools that help us navigate and understand the world by providing a visual representation",
    "bees"     -> "Bees are essential to the survival of many species, as they pollinate flowers",
  )

  test("exact CUDA preserves every salt logit across batch widths, prompt reuse and staggered admissions") {
    val modelName = "qwen3:0.6b"
    val path = ModelStore.resolve(modelName)
    assume(path.isRight, s"$modelName unavailable")
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resources(GgufFile.open(path.toOption.get), CudaBackend(exact = true)) { (gguf, cuda) =>
      val model = Transformer(cuda, gguf)
      val all = examples.indices.toVector
      val salt = examples.indexWhere(_._1 == "salt")
      val solo = Vector(salt)
      val tokenizer = Tokenizer.fromGguf(gguf)
      val encoder = PromptEncoder(modelName, tokenizer, Some(ChatTemplate.Qwen3), None, None, stableHistory = false, videoRoom = 0)
      val prompts = examples.map((topic, _) => encoder.encode(Prompt.Chat(Seq(Message(Role.User, s"Say one sentence about $topic.")))).ok.inputs)
      val forced = examples.map((_, text) => Input.tokens(tokenizer.encode(text)))
      val history = prompts(salt) ++ forced(salt)
      cuda.reserve(model.cacheBytes(512) * (all.size - 1))
      model.calibrate(all.size, 512)
      val slots = all.map(_ => model.newSession(512))

      def advance(rows: Vector[Int], inputs: Int => Array[Input]): Unit =
        model.evalTogetherTop(rows.map(i => slots(i) -> inputs(i)), Sources.none, 1): Unit
      def next(i: Int): Array[Input] = Array(forced(i)(slots(i).position - prompts(i).length))
      def decode(rows: Vector[Int]): Unit =
        for _ <- slots(salt).position until history.length - 1 do advance(rows, next)
      def decision(rows: Vector[Int]): Array[Float] =
        val before = rows.map(slots(_).position)
        val logits = model.evalTogether(rows.map(i => slots(i) -> next(i)))(rows.indexOf(salt)).clone()
        assertEquals(slots(salt).commonPrefix(history), history.length)
        rows.zip(before).foreach((i, position) => assertEquals(slots(i).truncate(position), position))
        logits
      def reset(): Unit = slots.foreach(slot => assertEquals(slot.truncate(0), 0))

      advance(solo, prompts)
      decode(solo)
      val reference = decision(solo)
      assertEquals(reference.length, model.config.vocabSize)
      assert(reference.forall(java.lang.Float.isFinite))
      val differences = Vector.newBuilder[String]
      def compare(label: String, rows: Vector[Int]): Unit =
        val actual = decision(rows)
        assertEquals(actual.length, reference.length)
        reference.indices.find(i => java.lang.Float.floatToRawIntBits(reference(i)) != java.lang.Float.floatToRawIntBits(actual(i))).foreach { i =>
          differences += s"$label (${rows.size} rows), logit $i: ${actual(i)} vs isolated ${reference(i)}"
        }

      reset()
      // Eight prompts finish prefill, then their first decode shares a pass with four new
      // prompts. Salt is the first of those four, at row eight for subsequent decode passes.
      val early = all.filterNot(_ == salt).take(8)
      val order = early ++ all.filterNot(early.contains)
      advance(early, prompts)
      advance(order, i => if early.contains(i) then next(i) else prompts(i))
      decode(order)
      compare("staggered", order)

      for together <- Seq(true, false) do
        reset()
        if together then advance(all, prompts) else all.foreach(i => advance(Vector(i), prompts))
        decode(all)
        val label = if together then "joint prefill" else "isolated prefills"
        for rows <- Seq(solo, all.take(8), all.take(9), all) do compare(label, rows)
        if together then
          // Scheduler reuses an identical prompt up to its penultimate token.
          val keep = prompts(salt).length - 1
          assertEquals(slots(salt).truncate(keep), keep)
          advance(solo, i => Array(prompts(i).last))
          decode(solo)
          compare("cached prompt", solo)
      val failures = differences.result()
      assert(failures.isEmpty, failures.mkString("\n"))
    }
  }
