package scallama

import scallama.sampling.SamplingParams
import Fixtures.ok
import scallama.server.OpenAiServer
import scallama.tokenizer.{Message, Role}
import java.net.URI
import java.net.http.{HttpClient, HttpRequest, HttpResponse}
import scala.concurrent.{Await, Future}
import scala.concurrent.ExecutionContext.Implicits.global
import scala.concurrent.duration.Duration
import scala.util.Using

/** End-to-end checks on a small local model. Skipped without the model or a CUDA device. */
class EngineSuite extends munit.FunSuite:
  override val munitTimeout = Duration(5, "min")

  private val Model  = "qwen3:0.6b"
  private val prompt = Prompt.Chat(Seq(Message(Role.User, "What is the capital of France? Answer in one sentence.")))
  private val greedy = SamplingParams.Greedy

  private def ready(): Unit =
    assume(Fixtures.quantized.isDefined, s"model $Model is not available locally")
    assume(Fixtures.hasCuda, "no CUDA device")

  private val gpu = new Fixture[Engine]("gpu engine"):
    private var engine: Engine  = null
    def apply(): Engine         = { ready(); if engine == null then engine = Engine.load(Model); engine }
    override def afterAll(): Unit = if engine != null then engine.close()

  override def munitFixtures = List(gpu)

  private def bothCaches(name: String)(body: Option[Boolean] => Unit): Unit =
    for sharing <- Seq(None, Some(false)) do
      test(s"$name (prefix sharing ${sharing.fold("auto")(_ => "off")})")(body(sharing))

  test("exact GPU logits match the CPU reference") {
    ready()
    val reference = Using.resource(Engine.load(Model, EngineOptions(device = Device.Cpu)))(_.nextTokenLogProbs(prompt, 5).ok)
    val exact     = Using.resource(Engine.load(Model, EngineOptions(exact = true)))(_.nextTokenLogProbs(prompt, 5).ok)
    assertEquals(exact.map(_._1), reference.map(_._1))
    exact.zip(reference).foreach { case ((_, a), (_, b)) => assertEqualsDouble(a, b, 2e-2) }

    // The default integer path is approximate: same ranking at the top, close distributions. Its
    // inputs are rounded to 8 bits in every layer, so a rounding change anywhere moves a
    // less likely token's log-probability by tenths (0.55 on one of eight prompts with the
    // tiles of 9 December, 0.54 on this one after a reordered sum, on the RTX 4090); the
    // divergence over the reference's five tokens is what stays small (below 0.01 for both).
    val fast = gpu().nextTokenLogProbs(prompt, 5).ok
    assertEquals(fast.head._1, reference.head._1)
    assertEquals(fast.map(_._1).toSet, reference.map(_._1).toSet)
    val byToken = fast.toMap
    val divergence = reference.map((token, b) => math.exp(b) * (b - byToken(token))).sum
    assert(math.abs(divergence) < 0.05, clues(divergence, fast, reference))
  }

  test("a request that goes on past the end of its text makes the tokens it was asked for") {
    val made = gpu().complete(CompletionRequest(Prompt.Raw("The end."), greedy, 300, pastEnd = true))().ok
    assertEquals(made.completionTokens, 300)
    assertEquals(made.finish, FinishReason.Length)
  }

  test("a zero-row tuning request cannot erase a valid saved row choice") {
    ready()
    val options = EngineOptions(device = Device.Cuda, parallel = 2, prefixSharing = Some(false))
    val (choice, taken) = Using.resource(Engine.load(Model, options)) { engine =>
      val choice = engine.tunables.find(c => c.what.startsWith("rows of ") && c.rows == 2 && c.ways.exists(_ != c.chosen))
        .getOrElse(fail("no alternative row product for two rows"))
      val taken = choice.ways.find(_ != choice.chosen).get
      engine.take(choice.what, choice.rows, taken)
      assertEquals(engine.tunables.find(c => c.what == choice.what && c.rows == choice.rows).map(_.chosen), Some(taken))
      engine.keepTaken()
      try engine.take(choice.what, 0, taken)
      catch case _: IllegalArgumentException => ()
      engine.keepTaken()
      (choice, taken)
    }
    Using.resource(Engine.load(Model, options)) { engine =>
      try assertEquals(engine.tunables.find(c => c.what == choice.what && c.rows == choice.rows).map(_.chosen), Some(taken))
      finally
        engine.take(choice.what, choice.rows, choice.chosen)
        engine.keepTaken()
    }
  }

  bothCaches("a choice of the backend's is taken at work, kept, and found by the next start") { sharing =>
    ready()
    def together(engine: Engine): Seq[String] =
      Using.resource(java.util.concurrent.Executors.newFixedThreadPool(2)) { pool =>
        Seq("rivers", "engines").map(topic => pool.submit(() => engine.complete(CompletionRequest(Prompt.Raw(s"A note on $topic:"), greedy, 12))().ok.text)).map(_.get())
      }
    // (What the test took is put back and kept, for the tests after it.)
    val (choice, other) = Using.resource(Engine.load(Model, EngineOptions(prefixSharing = sharing, parallel = 2))) { engine =>
      val choice = engine.tunables.find(c => c.rows == 2 && c.ways.sizeIs > 1).getOrElse(fail("nothing to choose for two requests"))
      val other  = choice.ways.filter(_ != choice.chosen).head
      val repeat = CompletionRequest(Prompt.Raw("An apple is"), greedy, maxTokens = 1)
      val prime = engine.complete(repeat)().ok
      assertEquals(engine.complete(repeat)().ok.cachedTokens, prime.promptTokens)
      engine.take(choice.what, 2, other)
      assertEquals(engine.complete(repeat)().ok.cachedTokens, prime.promptTokens - 1)
      assertEquals(engine.tunables.find(c => c.what == choice.what && c.rows == 2).map(_.chosen), Some(other))
      assert(together(engine).forall(_.nonEmpty))
      // What `tune` watches beside the rate while it brings the card to work.
      assert(engine.temperature.exists(degrees => degrees > 0 && degrees < 120), engine.temperature)
      engine.keepTaken()
      (choice, other)
    }
    // It is kept under the format, the width and the rows of the matrices.
    import scala.jdk.CollectionConverters.*
    import java.nio.file.{Files, Path}
    for dir <- sys.env.get("SCALLAMA_CACHE_DIR").filter(_.nonEmpty).map(Path.of(_, "measured")).filter(Files.isDirectory(_)) do
      val lines = Using.resource(Files.list(dir))(_.iterator.asScala.toSeq).flatMap(Files.readAllLines(_).asScala)
      assert(lines.exists(_.matches("""row warps \S+ \d+, \d+ rows, at work, by row\t[0-9 ]+:.*""")), lines.filter(_.startsWith("row warps")).mkString("\n"))
    Using.resource(Engine.load(Model, EngineOptions(prefixSharing = sharing, parallel = 2))) { engine =>
      assertEquals(engine.tunables.find(c => c.what == choice.what && c.rows == 2).map(_.chosen), Some(other))
      assert(engine.backendDescription.exists(_.contains("as tried at work")), engine.backendDescription.mkString("\n"))
      engine.take(choice.what, 2, choice.chosen)
      engine.keepTaken()
    }
  }

  // One test per additional model family, run when the model is in the local Ollama store.
  for model <- Seq("llama3.2:1b", "granite4.2:8b", "gemma4:12b", "qwen3:0.6b-q8_0") do
    test(s"$model answers a simple question") {
      assume(scallama.model.ModelStore.resolve(model).isRight, s"model $model is not available locally")
      assume(Fixtures.hasCuda, "no CUDA device")
      val result = Using.resource(Engine.load(model))(_.complete(CompletionRequest(prompt, greedy, maxTokens = 40))().ok)
      assert(result.text.contains("Paris"), result.text)
      assertEquals(result.finish, FinishReason.Stop)
    }

  test("speculative decoding reproduces plain greedy decoding") {
    ready()
    val draft = "qwen3:0.6b-q8_0"
    assume(scallama.model.ModelStore.resolve(draft).isRight, s"draft model $draft is not available locally")
    val story   = Prompt.Chat(Seq(Message(Role.User, "Explain in three sentences why the sky is blue.")))
    val request = CompletionRequest(story, greedy, maxTokens = 80)
    // The prompt and all 80 output tokens fit within 128 positions in each model.
    val options = EngineOptions(contextSize = 128, exact = true)
    // Requesting the chosen token's log probability also disables prompt-lookup drafts for the reference.
    val plain = Using.resource(Engine.load(Model, options))(_.complete(request.copy(logProbs = Some(0)))().ok)
    assertEquals(plain.draftedTokens, 0)
    Using.resource(Engine.load(Model, options.copy(draftModel = Some(draft), draftMinConfidence = 0.2))) { engine =>
      // If placement declined the named model, the draft counters can belong to prompt lookup.
      assume(engine.assistantLeftOut.isEmpty, engine.assistantLeftOut.getOrElse(""))
      assertEquals(engine.assistantMode, "standalone")
      val speculative = engine.complete(request)().ok
      assertEquals(speculative.text, plain.text)
      assertEquals(speculative.completionTokens, plain.completionTokens)
      assert(speculative.acceptedDraftTokens >= 0 && speculative.acceptedDraftTokens <= speculative.draftedTokens, speculative)
      // This resident model pair both agrees and disagrees on this prompt. A split can decline verification on cost.
      if engine.denseSaid.isEmpty then
        assert(speculative.acceptedDraftTokens > 0 && speculative.acceptedDraftTokens < speculative.draftedTokens, speculative)
      // sampling runs to completion and the engine keeps working across requests
      val sampled = engine.complete(CompletionRequest(story, SamplingParams(seed = Some(7)), maxTokens = 40))().ok
      assert(sampled.completionTokens > 0)
      assertEquals(engine.complete(request)().ok.text, plain.text)
    }
  }

  bothCaches("concurrent requests are decoded together and give the answers they give alone") { sharing =>
    ready()
    val questions = Seq("Explain in two sentences why the sky is blue.", "Name three uses of copper.", "Describe a bicycle in one paragraph.")
    val requests  = questions.map(q => CompletionRequest(Prompt.Chat(Seq(Message(Role.User, q))), greedy, maxTokens = 60))
    // Exact mode, so that results do not depend on how rows are batched.
    // The longest padded prompt and its completion fit in 256 positions per request.
    val options = EngineOptions(prefixSharing = sharing, exact = true, parallel = 4, contextSize = 256)
    Using.resource(Engine.load(Model, options)) { engine =>
      val alone = requests.map(engine.complete(_)().ok)
      val warm = engine.metrics.occupancy
      // Started together; the long first prompt is still being read while the others generate.
      val padded   = requests.head.copy(prompt = Prompt.Chat(Seq(Message(Role.User, "Ignore this padding. " * 40 + questions.head))))
      val together = (padded +: requests).map(r => Future(engine.complete(r)().ok)).map(Await.result(_, Duration(2, "min")))
      assertEquals(together.tail.map(_.text), alone.map(_.text))
      assert(together.head.completionTokens > 0)
      if !engine.prefixSharing then
        // Private exact caches reserve a full slot. Use the allocation before the batch
        // so a failure to reuse an affordable slot still fails the test.
        val perSlot = warm.cacheBytes / warm.slotsCreated
        val missing = options.parallel - warm.slotsCreated
        assume(warm.deviceMemory.forall(_.free >= perSlot * missing), s"room for $missing more private slots of $perSlot bytes: $warm")
      // Each repeated prompt found the slot that already held it; the new one got the fourth.
      together.tail.foreach(r => assertEquals(r.cachedTokens, r.promptTokens))
      assert(together.head.cachedTokens < 10, together.head)
    }
  }

  test("an embedding model turns texts into vectors that lie close for related texts") {
    val model = "qwen3-embedding:0.6b"
    assume(scallama.model.ModelStore.resolve(model).isRight, s"model $model is not available locally")
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(Engine.load(model)) { engine =>
      assert(engine.embeds)
      val Seq(sky, why, bread) = Seq("The sky is blue.", "Why is the sky blue during the day?", "A recipe for sourdough bread with rye flour.").map(engine.embed(_).ok.vector)
      def cosine(a: Array[Float], b: Array[Float]) = sumOf(a.length)(i => a(i).toDouble * b(i))
      assertEqualsDouble(cosine(sky, sky), 1.0, 1e-4) // of length one
      assert(cosine(sky, why) > cosine(sky, bread) + 0.1, (cosine(sky, why), cosine(sky, bread)))
      // The same text gives the same vector whatever was embedded before it.
      assertEqualsDouble(cosine(engine.embed("The sky is blue.").ok.vector, sky), 1.0, 1e-4)
      assertEquals(engine.embed("").ok.tokens, 1) // only the token that closes a text
    }
  }

  test("an embedding model that reads a text in both directions, with a projection of its own") {
    val model = "embeddinggemma-2:740m"
    assume(scallama.model.ModelStore.resolve(model).isRight, s"model $model is not available locally")
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(Engine.load(model)) { engine =>
      // Short texts too: a few tokens are as much a whole as many.
      val Seq(sky, why, bread) = Seq("The sky is blue.", "Why is the sky blue during the day?", "A recipe for sourdough bread with rye flour.").map(engine.embed(_).ok.vector)
      def cosine(a: Array[Float], b: Array[Float]) = sumOf(a.length)(i => a(i).toDouble * b(i))
      assertEquals(sky.length, engine.config.projected.get)
      assertEqualsDouble(cosine(sky, sky), 1.0, 1e-4)
      // What Ollama's vectors give for the same pairs: 0.806 and 0.554.
      assertEqualsDouble(cosine(sky, why), 0.806, 0.01)
      assertEqualsDouble(cosine(sky, bread), 0.554, 0.01)
      assert(engine.embed("word " * 600).ok.tokens > 512)
      assert(engine.complete(CompletionRequest(Prompt.Raw("Hello")))().isLeft)
    }
  }

  test("a model that generates text has no embeddings") {
    ready()
    Using.resource(Engine.load(Model)) { engine =>
      assert(!engine.embeds)
      assertEquals(engine.embed("The sky is blue.").left.map(_.code), Left("unsupported"))
    }
  }

  bothCaches("more requests together than the row-wise kernels take in one pass") { sharing =>
    ready()
    val topics   = Seq("copper", "rivers", "bicycles", "glass", "wool", "tides", "bridges", "salt", "clocks", "paper", "maps", "bees")
    val requests = topics.map(t => CompletionRequest(Prompt.Chat(Seq(Message(Role.User, s"Say one sentence about $t."))), greedy, maxTokens = 24))
    def together(engine: Engine) = requests.map(r => Future(engine.complete(r)().ok)).map(Await.result(_, Duration(2, "min"))).map(_.text)
    // In exact mode the answers do not depend on how rows are batched.
    Using.resource(Engine.load(Model, EngineOptions(prefixSharing = sharing, exact = true, parallel = 12, contextSize = 512))) { engine =>
      assertEquals(together(engine), requests.map(engine.complete(_)().ok.text))
    }
    // In the default mode a batch of twelve goes where the calibration sends it, which may be
    // the tensor cores; rounding differs with the route, so a near-tie may fall the other way
    // and an answer go on in other words from there. How many do depends on which requests
    // happen to share a pass (in one run of nine only five of twelve stayed the same), so what
    // is asked of every answer is that it is one to its own question, and begins as it does alone.
    Using.resource(Engine.load(Model, EngineOptions(prefixSharing = sharing, parallel = 12, contextSize = 512))) { engine =>
      val alone = requests.map(engine.complete(_)().ok.text)
      val all   = together(engine)
      for ((answer, topic), single) <- all.zip(topics).zip(alone) do
        assert(answer.toLowerCase.contains(topic.dropRight(1)), s"$topic: $answer")
        assertEquals(answer.split(' ').take(2).toSeq, single.split(' ').take(2).toSeq, s"$topic: $answer")
    }
  }

  bothCaches("a request that waited for a slot runs when all running ones end in the same pass") { sharing =>
    ready()
    Using.resource(Engine.load(Model, EngineOptions(prefixSharing = sharing, parallel = 2))) { engine =>
      // Three identical requests on two slots: the first two end together, and nothing else
      // arrives to wake the scheduler for the third.
      val request = CompletionRequest(Prompt.Raw("One two three four five six seven"), greedy, maxTokens = 12)
      val results = Seq.fill(3)(Future(engine.complete(request)().ok)).map(Await.result(_, Duration(1, "min")))
      assertEquals(results.map(_.completionTokens), Seq(12, 12, 12))
      assert(results.exists(_.queueMillis > 1), results.map(_.queueMillis))
    }
  }

  bothCaches("a failing consumer ends only its own request") { sharing =>
    ready()
    Using.resource(Engine.load(Model, EngineOptions(prefixSharing = sharing, parallel = 2))) { engine =>
      val request = CompletionRequest(prompt, greedy, maxTokens = 40)
      val broken  = Future(engine.complete(request)(_ => throw java.io.IOException("client went away")))
      val healthy = Future(engine.complete(request)().ok)
      intercept[java.io.IOException](Await.result(broken, Duration(2, "min")))
      assert(Await.result(healthy, Duration(2, "min")).text.contains("Paris"))
      assert(engine.complete(request)().ok.text.contains("Paris"))
    }
    val closed = Engine.load(Model)
    closed.close()
    assertEquals(closed.complete(CompletionRequest(prompt, greedy, maxTokens = 1))(), Left(Rejection.Closed))
  }

  test("greedy completion answers and reports usage") {
    val result = gpu().complete(CompletionRequest(prompt, greedy, maxTokens = 40))().ok
    assert(result.text.contains("Paris"), result.text)
    assertEquals(result.finish, FinishReason.Stop)
    assert(result.completionTokens > 0 && result.promptTokens > 10)
  }

  test("a pass longer than a batch goes through each layer batch by batch, with the same result") {
    ready()
    val backend = scallama.cuda.CudaBackend()
    try layerByLayer(backend)
    finally backend.close()
  }

  private def layerByLayer(backend: scallama.cuda.CudaBackend): Unit = {
    val whole   = scallama.model.Transformer(backend, Fixtures.quantized.get, maxBatch = 256)
    val pieces  = scallama.model.Transformer(backend, Fixtures.quantized.get, maxBatch = 40, longPasses = Some(true))
    assertEquals(pieces.maxPass, 160)
    val (a, b)  = (Array.tabulate(90)(i => 1000 + 37 * i), Array.tabulate(60)(i => 5000 + 11 * i))
    def logits(model: scallama.model.Transformer): Seq[Array[Float]] =
      // Two sequences in one pass; the first ends inside the third batch of the pass.
      val (first, second) = (model.newSession(256), model.newSession(256))
      import scallama.model.Input
      model.evalTogether(Seq(first -> Input.tokens(a), second -> Input.tokens(b))).map(_.clone) :+ first.eval(Input.tokens(b)).clone
    for (actual, expected) <- logits(pieces).zip(logits(whole)) do
      assertEquals(actual.indices.maxBy(actual(_)), expected.indices.maxBy(expected(_)))
      assert(Fixtures.relativeError(actual, expected) < 1e-2, Fixtures.relativeError(actual, expected))

    // States are read in long passes too: 150 rows in four batches against one.
    def states(model: scallama.model.Transformer) = model.newSession(256).states(scallama.model.Input.tokens(a ++ b))
    val (inPieces, atOnce) = (states(pieces), states(whole))
    assertEquals(inPieces.length, 150 * whole.config.dim)
    assert(Fixtures.relativeError(inPieces, atOnce) < 1e-2, Fixtures.relativeError(inPieces, atOnce))

    // An image, whose rows see each other in both directions, is not cut where a batch would
    // end: rows 30 to 49 of a pass in batches of 40.
    import scallama.model.{Input, Reading, Rows, SourceId}
    val picture = SourceId(1, Reading.Together)
    val random  = new scala.util.Random(9)
    val rows    = Rows(Array.fill(20 * whole.config.dim)(random.nextGaussian().toFloat * 0.05f))
    val shown   = Input.tokens(a.take(30)) ++ Array.tabulate(20)(Input.row(picture, _)) ++ Input.tokens(b.take(30))
    def seen(model: scallama.model.Transformer) = model.newSession(256).eval(shown, _ => rows).clone
    val (cut, uncut) = (seen(pieces), seen(whole))
    assertEquals(cut.indices.maxBy(cut(_)), uncut.indices.maxBy(uncut(_)))
    assert(Fixtures.relativeError(cut, uncut) < 1e-2, Fixtures.relativeError(cut, uncut))
  }

  test("a prompt longer than a batch is read by a model that takes an input for every layer") {
    val model = "gemma4:e2b"
    assume(scallama.model.ModelStore.resolve(model).isRight && Fixtures.hasCuda, s"needs a CUDA device and $model")
    Using.resource(Engine.load(model, EngineOptions(contextSize = 4096))) { engine =>
      val text   = Iterator.continually("The quick brown fox jumps over the lazy dog.").take(200).mkString(" ")
      val prompt = Prompt.Chat(Seq(Message(Role.User, s"$text\n\nWhich animal jumps? Answer with one word.")))
      val read   = engine.complete(CompletionRequest(prompt, greedy, maxTokens = 8))().ok
      assert(read.promptTokens > 1500, read.promptTokens)
      assert(read.text.toLowerCase.contains("fox"), read.text)
    }
  }

  test("a repeated prompt resumes generation from its batched final row") {
    val long   = Prompt.Chat(Seq(Message(Role.User, "Repeat the word 'echo' once. " + "This sentence is padding. " * 30)))
    val first  = gpu().complete(CompletionRequest(long, greedy, maxTokens = 12))().ok
    val second = gpu().complete(CompletionRequest(long, greedy, maxTokens = 12))().ok
    assert(first.cachedTokens < 10, "only the template prefix can be shared with the previous test")
    assertEquals(second.cachedTokens, second.promptTokens)
    assertEquals(second.text, first.text)
    gpu().nextTokenLogProbs(long, 1).ok
    val afterProbe = gpu().complete(CompletionRequest(long, greedy, maxTokens = 12))().ok
    assertEquals(afterProbe.cachedTokens, first.promptTokens - 1)
    assertEquals(afterProbe.text, first.text)
  }

  test("max tokens and stop strings end generation") {
    val counting = Prompt.Chat(Seq(Message(Role.User, "Count from 1 to 20, separated by commas.")))
    val limited  = gpu().complete(CompletionRequest(counting, greedy, maxTokens = 5))().ok
    assertEquals(limited.finish, FinishReason.Length)
    assertEquals(limited.completionTokens, 5)
    val stopped = gpu().complete(CompletionRequest(counting, greedy, maxTokens = 100, stop = Seq("7")))().ok
    assertEquals(stopped.finish, FinishReason.Stop)
    assert(stopped.text.contains("6") && !stopped.text.contains("7"), stopped.text)
  }

  test("a full context ends an answer, and the reason says that it was the context") {
    val long  = Prompt.Raw("word " * 3000)
    val taken = gpu().promptLength(long).ok
    val room  = gpu().contextSize - taken
    assert(room > 0 && room < 2000, room)
    val filled = gpu().complete(CompletionRequest(long, greedy, pastEnd = true))().ok
    assertEquals((filled.promptTokens, filled.completionTokens, filled.finish), (taken, room, FinishReason.Context))
    val limited = gpu().complete(CompletionRequest(long, greedy, maxTokens = room, pastEnd = true))().ok
    assertEquals((limited.completionTokens, limited.finish), (room, FinishReason.Length))
  }

  test("a prompt longer than the context is rejected") {
    val huge = Prompt.Raw("word " * 5000)
    assert(gpu().complete(CompletionRequest(huge, greedy, maxTokens = 1))().left.exists(_.isInstanceOf[Rejection.ContextOverflow]))
    // the engine still works afterwards
    assert(gpu().complete(CompletionRequest(prompt, greedy, maxTokens = 20))().ok.text.contains("Paris"))
  }

  test("OpenAI-compatible server: plain and streamed chat completions") {
    Using.resource(OpenAiServer(gpu(), new java.net.InetSocketAddress("127.0.0.1", 0))) { server =>
      server.start()
      val client = HttpClient.newHttpClient()
      def post(path: String, body: String): HttpResponse[String] =
        client.send(
          HttpRequest.newBuilder(URI.create(s"http://127.0.0.1:${server.address.getPort}$path")).POST(HttpRequest.BodyPublishers.ofString(body)).build(),
          HttpResponse.BodyHandlers.ofString(),
        )
      val request = """{"messages":[{"role":"user","content":"What is the capital of France? Answer in one sentence."}],"temperature":0,"max_tokens":40"""

      val plain = post("/v1/chat/completions", request + "}")
      assertEquals(plain.statusCode, 200)
      val json = ujson.read(plain.body)
      assert(json("choices")(0)("message")("content").str.contains("Paris"))
      assertEquals(json("choices")(0)("finish_reason").str, "stop")
      assert(json("usage")("completion_tokens").num > 0)

      // A tool call comes back as structured data, both plain and streamed, and reasoning
      // has its own field.
      val tools = ""","tools":[{"type":"function","function":{"name":"get_weather","description":"Get the current weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"""
      val ask   = """{"messages":[{"role":"user","content":"What is the weather in Paris? Use the tool."}],"temperature":0,"max_tokens":300"""
      val call  = ujson.read(post("/v1/chat/completions", ask + tools + ""","think":true}""").body)("choices")(0)
      assertEquals(call("finish_reason").str, "tool_calls")
      assertEquals(call("message")("tool_calls")(0)("function")("name").str, "get_weather")
      assertEquals(ujson.read(call("message")("tool_calls")(0)("function")("arguments").str)("city").str, "Paris")
      assert(call("message")("reasoning_content").str.nonEmpty)
      val callEvents = post("/v1/chat/completions", ask + tools + ""","stream":true}""").body.split("\n\n").map(_.stripPrefix("data: ")).filter(_.startsWith("{")).map(ujson.read(_))
      val deltas     = callEvents.flatMap(_("choices").arr.headOption)
      assert(deltas.exists(_("delta").obj.get("tool_calls").exists(_(0)("function")("name").str == "get_weather")))
      assertEquals(deltas.last("finish_reason").str, "tool_calls")
      val tooLong = post("/v1/chat/completions", s"""{"messages":[{"role":"user","content":"${"word " * 5000}"}],"max_tokens":5}""")
      assertEquals(tooLong.statusCode, 400)
      assertEquals(ujson.read(tooLong.body)("error")("code").str, "context_length_exceeded")
      // A forced call is made even when the question does not ask for one.
      val chat = """{"messages":[{"role":"user","content":"Say hello to Lisbon."}],"temperature":0,"max_tokens":100"""
      for choice <- Seq(""""required"""", """{"type":"function","function":{"name":"get_weather"}}""") do
        val forced = ujson.read(post("/v1/chat/completions", chat + tools + s""","tool_choice":$choice}""").body)("choices")(0)
        assertEquals(forced("finish_reason").str, "tool_calls", choice)
        assertEquals(forced("message")("tool_calls")(0)("function")("name").str, "get_weather")
        assert(ujson.read(forced("message")("tool_calls")(0)("function")("arguments").str).obj.contains("city"))
      assertEquals(ujson.read(post("/v1/chat/completions", chat + tools + "}").body)("choices")(0)("finish_reason").str, "stop")
      for bad <- Seq(""""always"""", """{"type":"function","function":{"name":"get_time"}}""") do
        assertEquals(post("/v1/chat/completions", chat + tools + s""","tool_choice":$bad}""").statusCode, 400)
      assertEquals(post("/v1/chat/completions", chat + ""","tool_choice":"required"}""").statusCode, 400)

      // Monitoring: the JSON summary and the Prometheus text reflect the requests made so far.
      def get(path: String) = client.send(HttpRequest.newBuilder(URI.create(s"http://127.0.0.1:${server.address.getPort}$path")).build(), HttpResponse.BodyHandlers.ofString())
      val stats = ujson.read(get("/stats").body)
      assert(stats("requests")("completed").num >= 3 && stats("requests")("rejected").num >= 1, stats)
      assert(stats("tokens")("completion").num > 0 && stats("tokens")("prompt").num > 0)
      assert(stats("tokens")("cache_hit_ratio").num > 0 && stats("tokens")("cache_hit_ratio").num < 1)
      assert(stats("seconds")("time_to_first_token")("p50").num > 0)
      assert(stats("seconds")("time_to_first_token")("p50").num <= stats("seconds")("request_duration")("p50").num)
      assert(stats("slots")("cache_positions_used").num > 0 && stats("slots")("cache_bytes").num > 0)
      assert(stats("passes")("count").num > 0 && stats("device_memory")("total_bytes").num > 0)
      val readable = scallama.server.MetricsReport.text(stats)
      assert(readable.contains("time to first token") && readable.contains("qwen3:0.6b") && !readable.contains("no requests yet"), readable)
      val lookup = gpu().promptLookup
      assertEquals(stats("tokens").obj.contains("lookup_drafted"), lookup)
      assertEquals(stats("tokens").obj.contains("lookup_accepted"), lookup)
      val scrape = get("/metrics")
      assert(scrape.headers.firstValue("Content-Type").get.startsWith("text/plain"))
      assert(scrape.body.contains("# TYPE scallama_time_to_first_token_seconds histogram"))
      assert(scrape.body.linesIterator.exists(_.matches("scallama_completion_tokens_total [1-9][0-9]*")), scrape.body)
      assert(scrape.body.contains("scallama_time_to_first_token_seconds_bucket{le=\"+Inf\"}"))
      assertEquals(scrape.body.contains("scallama_lookup_draft_tokens_total"), lookup)
      assertEquals(scrape.body.contains("scallama_lookup_draft_tokens_accepted_total"), lookup)
      assertEquals(scrape.body.linesIterator.contains("# HELP scallama_draft_tokens_total Tokens proposed by the draft model."), !lookup)
      assert(json("timings")("first_token_ms").num > 0)

      val streamed = post("/v1/chat/completions", request + ""","stream":true}""")
      val events   = streamed.body.split("\n\n").map(_.stripPrefix("data: ")).filter(_.nonEmpty)
      assertEquals(events.last, "[DONE]")
      val text = events.init.map(ujson.read(_)).flatMap(_("choices").arr.headOption).flatMap(_("delta").obj.get("content")).map(_.str).mkString
      assertEquals(text, json("choices")(0)("message")("content").str)

      assertEquals(post("/v1/chat/completions", "not json").statusCode, 400)
      assertEquals(post("/v1/chat/completions", """{"messages":[]}""").statusCode, 400)
    }
  }

  test("twelve requests share a decode pass and produce their isolated answers") {
    import java.util.concurrent.{CountDownLatch, Executors, TimeUnit}
    model.SlidingWindowFixture.modelFile(51, everywhere = true, assistant = true) { file =>
      val requests = ('b' to 'm').map(c =>
        CompletionRequest(Prompt.Raw(c.toString * 3), greedy, maxTokens = 6, pastEnd = true))
      val queued = CountDownLatch(requests.size)
      val widths = scala.collection.mutable.ArrayBuffer.empty[Int]
      val backend = new scallama.backend.CpuBackend():
        override def foreseen[A](of: Any, sequences: Seq[(KvCache, Int)], meanwhile: () => Unit)(pass: => A): A =
          // Hold the first single-row-per-sequence pass until every caller has submitted.
          require(queued.await(30, TimeUnit.SECONDS), "requests did not reach the queue")
          widths += sequences.size
          super.foreseen(of, sequences, meanwhile)(pass)
      val options = EngineOptions(device = Device.Cpu, contextSize = 64, parallel = requests.size, prefixSharing = Some(false))
      Using.resource(new Engine("wide decode", file, _ => None, None, options, Some(() => backend))) { engine =>
        engine.submitHook.set { case "after" => queued.countDown(); case _ => () }
        val queue = WorkQueue(engine.servingLimits.copy(queuedCommands = requests.size))
        val together = Using.resource(Executors.newVirtualThreadPerTaskExecutor()) { pool =>
          val replies = requests.map(r => pool.submit(() => WorkQueue.listener.withValue(queue)(engine.complete(r)().ok.text)))
          replies.map(_.get(30, TimeUnit.SECONDS))
        }
        assert(widths.contains(requests.size), widths.toList)
        val alone = requests.map(r => engine.complete(r.copy(cacheSalt = "isolated"))().ok.text)
        assertEquals(together, alone)
      }
    }
  }
