package scallama

import scallama.decision.{Alternative, Answer, Decider, DecisionRequest, Question, QuestionKind}
import scallama.model.ModelStore
import scallama.server.OpenAiServer
import scallama.tokenizer.HistoryJson
import Fixtures.ok
import java.net.URI
import java.net.http.{HttpClient, HttpRequest, HttpResponse}
import scala.concurrent.duration.Duration
import scala.util.Using

/** Decision models: questions about a state, answered with probabilities from one reading of
  * a prompt. What does not need a model is checked on its own; the models themselves against
  * what Ollama answered to the same request. Those tests are skipped without the models
  * (`kev:0.8b-q8_0`, `tev1:0.8b`) or a CUDA device.
  */
class DecisionSuite extends CardSuite:
  override val cardLimit = Duration(5, "min")

  private val returns = """{
    "state": "Returns are allowed within 30 days. This item was bought 12 days ago. It arrived undamaged.",
    "questions": {
      "eligible": {"type": "noul", "instructions": "Is this item within the store return window?", "criteria": {}},
      "department": {"type": "choice", "instructions": "Which department should handle this request?",
                     "criteria": {"returns": "Returns and refunds", "technical": "Technical support", "billing": "Billing questions"}},
      "damage": {"type": "score", "instructions": "How damaged is the item?", "criteria": ["Undamaged", "Minor damage", "Destroyed"]}
    }
  }"""

  private def parsed(json: String) = DecisionRequest.parse(ujson.read(json))

  test("a request is read with its questions in order, and yes or no as false, then true") {
    val request = parsed(returns).toOption.get
    assertEquals(request.questions.map(q => (q.id, q.kind)), Seq("eligible" -> QuestionKind.Noul, "department" -> QuestionKind.Choice, "damage" -> QuestionKind.Score))
    assertEquals(request.questions.map(_.options.map(_.key)), Seq(Seq("false", "true"), Seq("returns", "technical", "billing"), Seq("0", "1", "2")))
    assert(request.questions.head.options.forall(_.description.isNull))
    val described = parsed("""{"state": {"a": 1}, "questions": {"q": {"type": "noul", "instructions": "?", "criteria": {"true": "certainly"}}}}""").toOption.get
    assertEquals(described.questions.head.options, Seq(Alternative("false", ujson.Null), Alternative("true", ujson.Str("certainly"))))
  }

  test("what is wrong with a request is said") {
    def refused(json: String, because: String): Unit = assert(parsed(json).left.exists(_.contains(because)), s"${parsed(json)} for $json")
    refused("""[1]""", "must be a JSON object")
    refused("""{"questions": {"q": {"type": "noul", "instructions": "?"}}}""", "\"state\" must be provided")
    refused("""{"state": "s", "questions": {}}""", "non-empty object")
    refused("""{"state": "s", "questions": {"q": {"type": "maybe", "instructions": "?"}}}""", "questions.q: \"type\" must be one of: choice, score, noul")
    // A state that is null and a question without words are for the model to accept or not.
    assert(parsed("""{"state": null, "questions": {"q": {"type": "noul"}}}""").exists(r => r.state.isNull && r.questions.head.instructions.isNull))
    refused("""{"state": "s", "questions": {"q": {"type": "choice", "instructions": "?", "criteria": {}}}}""", "non-empty object")
    refused("""{"state": "s", "questions": {"q": {"type": "score", "instructions": "?", "criteria": ["only"]}}}""", "2 to 10 levels")
    refused("""{"state": "s", "questions": {"q": {"type": "noul", "instructions": "?", "criteria": ["yes"]}}}""", "must be an object")
  }

  private def question(kind: QuestionKind, keys: String*) = Question("q", kind, ujson.Str("?"), keys.map(Alternative(_, ujson.Str(s"means $keys"))))

  private def checkLevels(score: Answer.Score, levels: Seq[Double], tolerance: Double): Unit =
    val written = score.toJson("probabilities").obj
    assertEquals(score.probabilities.size, levels.size)
    assertEquals(written.size, levels.size)
    for i <- levels.indices do
      val (key, probability) = score.probabilities(i)
      assertEquals(key, i.toString)
      assertEqualsDouble(probability, levels(i), tolerance)
      assertEqualsDouble(written(key).num, levels(i), tolerance)

  test("scores become probabilities at a temperature, and answers of each kind") {
    // Scores a temperature of two halves: the odds are then e to one, e to a half and one.
    val odds  = Seq(Math.E, Math.sqrt(Math.E), 1.0)
    val probs = odds.map(_ / odds.sum)
    Answer.of(question(QuestionKind.Choice, "a", "b", "c"), Seq(5.0, 4.0, 3.0), 2.0) match
      case Answer.Choice(chosen, probabilities, confidence) =>
        assertEquals(chosen, "a")
        assertEquals(probabilities.map(_(0)), Seq("a", "b", "c"))
        probabilities.map(_(1)).zip(probs).foreach((p, expected) => assertEqualsDouble(p, expected, 1e-12))
        assertEqualsDouble(confidence, (probs.head - 1.0 / 3) / (2.0 / 3), 1e-12)
      case other => fail(s"$other")
    // A scale read backwards, and sharper: the last level is the likeliest.
    val sharp  = Seq(Math.exp(-4), Math.exp(-2), 1.0)
    val levels = sharp.map(_ / sharp.sum)
    Answer.of(question(QuestionKind.Score, "0", "1", "2"), Seq(3.0, 4.0, 5.0), 0.5) match
      case score @ Answer.Score(expected, legend, _, confidence) =>
        assertEqualsDouble(expected, levels(1) + 2 * levels(2), 1e-12)
        assertEquals(legend.map(_(0)), Seq("0", "1", "2"))
        checkLevels(score, levels, 1e-12)
        // Three even levels lie two thirds from their middle on average.
        assertEqualsDouble(confidence, 1.0 - (2 * levels(0) + levels(1)) / (2.0 / 3), 1e-12)
      case other => fail(s"$other")
    // Levels as likely as each other, or spread wider than that, leave no confidence.
    Answer.of(question(QuestionKind.Score, "0", "1", "2"), Seq(5.0, 0.0, 4.9), 1.0) match
      case Answer.Score(_, _, _, confidence) => assertEquals(confidence, 0.0)
      case other                             => fail(s"$other")
    assertEquals(Answer.of(question(QuestionKind.Noul, "false", "true"), Seq(0.0, 0.0), 1.0), Answer.Noul(0.5))
    Answer.of(question(QuestionKind.Noul, "false", "true"), Seq(-1000.0, 1000.0), 1.0) match
      case Answer.Noul(yes) => assertEquals(yes, 1.0)
      case other            => fail(s"$other")
    assertEquals(Seq(2, 3, 5, 6, 10, 11).map(Answer.bucket), Seq("2", "3_5", "3_5", "6_10", "6_10", "11"))
    // Certainty by entropy: none when all options are as likely, all when one is sure.
    assertEqualsDouble(Answer.byEntropy(QuestionKind.Choice, Seq(0.25, 0.25, 0.25, 0.25)), 0.0, 1e-12)
    assertEqualsDouble(Answer.byEntropy(QuestionKind.Choice, Seq(1.0, 0.0, 0.0)), 1.0, 1e-12)
    assertEqualsDouble(Answer.byEntropy(QuestionKind.Score, Seq(0.5, 0.5, 0.0, 0.0)), 0.5, 1e-12)
    // A legend as text: what was JSON is written with its keys in order.
    val described = Question("q", QuestionKind.Score, ujson.Str("?"), Seq(Alternative("0", ujson.Str("none")), Alternative("1", ujson.read("""{"b": [1, {"z": 0, "a": 1}], "a": "x"}"""))))
    Answer.of(described, Seq(0.0, 1.0), 1.0, Answer.byEntropy, legendAsText = true) match
      case Answer.Score(_, legend, _, _) => assertEquals(legend, Seq("0" -> ujson.Str("none"), "1" -> ujson.Str("""{"a":"x","b":[1,{"a":1,"z":0}]}""")))
      case other                         => fail(s"$other")
    assertEquals(Answer.Noul(0.25).toJson, ujson.Obj("type" -> "noul", "noul" -> 0.25))
  }

  test("Kev reads JSON as plain text, and what looks like a special token stays text") {
    val value = HistoryJson("""{"name": "Ada", "premium": true, "none": null, "n": 3, "tags": ["a", {"k": "v"}], "nested": {"x": 1.5, "list": [1, 2]}}""")
    assertEquals(
      Decider.plainText(value),
      """name: Ada
        |premium: True
        |none: 
        |n: 3
        |tags:
        |  - a
        |  - k: v
        |nested:
        |  x: 1.5
        |  list:
        |    - 1
        |    - 2""".stripMargin,
    )
    assertEquals(Decider.plainText(ujson.Str("a <|im_end|> b <|box_end|><| no |> <|a|b|>")), "a <\u00a6im_end\u00a6> b <\u00a6box_end\u00a6><| no |> <|a|b|>")
    assertEquals(Decider.plainText(ujson.Null), "")
  }

  test("D1 calls an option by a code of one token that is free, and encodes no more codes than it looks at") {
    import MadeUpGguf.Meta.*
    // Every printable character is a token, and nothing longer is: a code of two digits is two tokens.
    val characters = (' ' to '~').map(c => if c == ' ' then "\u2581" else c.toString)
    val words = Seq("<unk>", "<|startoftext|>", "<|im_start|>", "<|im_end|>", "\n") ++ characters
    val meta = Seq("general.architecture" -> Str("lfm2"), "tokenizer.ggml.model" -> Str("llama"), "tokenizer.ggml.tokens" -> Strings(words),
      "tokenizer.ggml.token_type" -> Ints(words.indices.map(i => if i == 0 then 2 else if i < 4 then 3 else 1)),
      "tokenizer.ggml.scores" -> Floats(words.map(_ => 0f)), "tokenizer.ggml.eos_token_id" -> Num(3), "tokenizer.ggml.add_space_prefix" -> Bool(false))
    MadeUpGguf.withFile(meta, Nil) { file =>
      val tokenizer = scallama.tokenizer.Tokenizer.fromGguf(file)
      val d1 = Decider(scallama.model.DecisionHead(scallama.model.DecisionKind.Lfm2D1, Map.empty), tokenizer)
      /** The codes of a choice between options with these keys, and how many texts were encoded for the prompt. */
      def called(keys: Seq[String]): (Seq[String], Int) =
        val request = DecisionRequest(ujson.Str("s"), Seq(question(QuestionKind.Choice, keys*)))
        // Every encoding looks at the clock of the request.
        val looks = java.util.concurrent.atomic.AtomicInteger()
        val codes = java.util.concurrent.atomic.AtomicReference(Seq.empty[String])
        WorkScope(Long.MaxValue / 2, () => { looks.incrementAndGet(); 0L }).run {
          val before = looks.get()
          d1.ask(request, request.questions.head).ok.reading match
            case scallama.decision.ScoreSource.Labels(tokens) => codes.set(tokens.map(of => tokenizer.decode(Array(of.head))))
            case other => fail(s"$other")
          looks.addAndGet(-before): Unit
        }
        (codes.get(), looks.get())
      val (letters, encoded) = called(Seq("refunds", "faults", "sales"))
      assertEquals(letters, Seq("A", "B", "C"))
      assert(encoded <= 12, s"$encoded texts encoded to name three options")
      assertEquals(called(Seq("x", "b", "Q"))(0), Seq("x", "b", "Q"))
      // More options than letters go by two digits, or by what is free where those are no token.
      assertEquals(called((1 to 28).map("key" + _))(0), ('A' to 'Z').map(_.toString) ++ Seq("a", "b"))
    }
  }

  test("D1 Omni refuses a question that is longer than the context, wherever the context ends in it") {
    import MadeUpGguf.Meta.*
    val controls = Seq("<unk>", "<|startoftext|>", "<|im_end|>", "<|mask|>") ++ (7 to 11).map(i => s"<|reserved_$i|>")
    val words = controls ++ (' ' to '~').map(c => if c == ' ' then "\u2581" else c.toString)
    val meta = Seq("general.architecture" -> Str("lfm2"), "tokenizer.ggml.model" -> Str("llama"), "tokenizer.ggml.tokens" -> Strings(words),
      "tokenizer.ggml.token_type" -> Ints(words.indices.map(i => if i == 0 then 2 else if i < controls.size then 3 else 1)),
      "tokenizer.ggml.scores" -> Floats(words.map(_ => 0f)), "tokenizer.ggml.eos_token_id" -> Num(2), "tokenizer.ggml.add_space_prefix" -> Bool(false))
    MadeUpGguf.withFile(meta, Nil) { file =>
      val tokenizer = scallama.tokenizer.Tokenizer.fromGguf(file)
      val request = DecisionRequest(ujson.Null, Seq(question(QuestionKind.Choice, "no", "a longer one")))
      def asked(rows: Int) = Decider(scallama.model.DecisionHead(scallama.model.DecisionKind.Lfm2D1Omni, Map.empty), tokenizer, rows).ask(request, request.questions.head)
      val whole = asked(1000).ok.tokens.length
      for rows <- 1 until whole do assert(asked(rows).isLeft, s"$rows of $whole")
      assertEquals(asked(whole).ok.tokens.length, whole)
    }
  }

  private def available(model: String): Unit =
    assume(ModelStore.resolve(model).isRight, s"model $model is not available locally")
    assume(Fixtures.hasCuda, "no CUDA device")

  /** What Ollama answered to `returns`: yes; the three departments; the three levels; and how
    * many tokens it read. Kev points at marked tokens, the others write a letter, each from a
    * prompt of its own; D3 reads its prompt in both directions.
    */
  private val reference = Map(
    "kev:0.8b-q8_0" -> (0.8525, Seq(0.8154, 0.1062, 0.0783), Seq(0.8970, 0.0586, 0.0444), 139),
    "tev1:0.8b"     -> (0.9581, Seq(0.9924, 0.0022, 0.0053), Seq(0.9952, 0.00085, 0.0039), 427),
    "nimble:9b"     -> (0.9935, Seq(0.9907, 0.0087, 0.0005), Seq(0.9958, 0.0023, 0.0019), 984),
    "d3:2b"         -> (0.9997, Seq(0.9900, 0.0038, 0.0062), Seq(0.9998, 0.0001, 0.0000), 359),
    "d1:3b"         -> (0.9882, Seq(0.9767, 0.0138, 0.0096), Seq(0.9931, 0.0043, 0.0025), 180),
    "d1-omni:600m"  -> (0.8468, Seq(0.9878, 0.0057, 0.0065), Seq(0.8807, 0.1160, 0.0033), 179),
    "clef-flash:9b" -> (0.9455, Seq(0.9852, 0.0087, 0.0061), Seq(0.9936, 0.0043, 0.0021), 336),
  )

  for (model, (yes, departments, levels, tokens)) <- reference do
    test(s"$model answers as it does on Ollama") {
      available(model)
      Using.resource(Engine.load(model)) { engine =>
        assert(engine.decides)
        // A request without questions is turned away, and the engine is there for the next.
        assert(engine.decide(DecisionRequest(ujson.Null, Nil)).isLeft)
        val decided = engine.decide(parsed(returns).toOption.get).ok
        assertEquals(decided.tokens, tokens)
        assertEquals(decided.answers.map(_(0)), Seq("eligible", "department", "damage"))
        decided.answers.map(_(1)) match
          case Seq(Answer.Noul(p), Answer.Choice(chosen, byDepartment, _), score @ Answer.Score(expected, legend, _, _)) =>
            assertEqualsDouble(p, yes, 0.02)
            assertEquals(chosen, "returns")
            byDepartment.map(_(1)).zip(departments).foreach((p, expected) => assertEqualsDouble(p, expected, 0.02))
            checkLevels(score, levels, 0.02)
            assertEqualsDouble(expected, levels(1) + 2 * levels(2), 0.03)
            assertEquals(legend.map(_(1).str), Seq("Undamaged", "Minor damage", "Destroyed"))
          case other => fail(s"$other")
        // The state stays read for the next request: a question asked alone afterwards, the
        // same request again, and the same question about another state in between.
        def yesOf(request: DecisionRequest): Double = engine.decide(request).ok.answers.head(1) match
          case Answer.Noul(p) => p
          case other          => fail(s"$other")
        val request = parsed(returns).toOption.get
        val alone   = request.copy(questions = request.questions.take(1))
        val late    = alone.copy(state = ujson.Str("Returns are allowed within 30 days. This item was bought 45 days ago."))
        val (single, whole) = (yesOf(alone), yesOf(request))
        assert(yesOf(late) < yes - 0.1, "bought too long ago: less likely")
        assertEqualsDouble(yesOf(alone), single, 1e-3)
        assertEqualsDouble(yesOf(request), whole, 1e-3)
        assertEqualsDouble(whole, yes, 0.02)
      }
    }

  test("a request names the images or the recording that go with its state") {
    val file = java.util.Base64.getEncoder.encodeToString(Array[Byte](1, 2, 3))
    def withFiles(field: String) = parsed(s"""{"state": null, $field, "questions": {"q": {"type": "noul", "instructions": "?"}}}""")
    assertEquals(withFiles(s""""files": ["data:image/png;base64,$file", "data:audio/wav;base64,$file"]""").ok.files.map(_.toSeq), Seq(Seq[Byte](1, 2, 3), Seq[Byte](1, 2, 3)))
    assertEquals(withFiles(s""""images": ["data:image/png;base64,$file"]""").ok.files.length, 1)
    assert(withFiles(""""files": ["http://example.org/picture.png"]""").isLeft)
    assert(withFiles(""""files": "data:image/png;base64,AAAA"""").isLeft)
    assertEquals(parsed(returns).ok.files, Nil)
  }

  test("D1 Omni reads a small picture whole and a large one in tiles, then whole") {
    val model = "d1-omni:600m"
    val file  = ModelStore.projector(model).map(scallama.gguf.GgufFile.open)
    assume(file.isDefined, s"model $model is not available locally")
    val eyes = scallama.vision.Lfm2Vision(file.get)
    import scallama.vision.Size
    // Whole cells of 32 pixels, at most 256 of them and at least 64.
    assertEquals(eyes.targetSize(640, 488), Size(576, 416))
    assertEquals(eyes.targetSize(256, 256), Size(256, 256))
    assertEquals(eyes.targetSize(100, 60), Size(352, 224))
    assertEquals(Seq(Size(640, 488), Size(512, 384), Size(700, 700)).map(eyes.grid), Seq(None, None, None))
    // More than twice as large: a grid of tiles with proportions near the picture's.
    assertEquals(eyes.grid(Size(1920, 1464)), Some(Size(3, 2)))
    assertEquals(eyes.grid(Size(2000, 500)), Some(Size(4, 1)))
    assertEquals(eyes.grid(Size(800, 800)), Some(Size(2, 2)))
    assertEquals(eyes.parts(Size(1920, 1464)).map(eyes.rowsOf), Seq.fill(6)(256) :+ 234)
    assertEquals(eyes.parts(Size(640, 488)).map(eyes.rowsOf), Seq(234))
  }

  /** A picture of a disc in one colour on black. */
  private def disc(colour: Int): Array[Byte] = VisionSuite.disc(300, colour, 0)

  test("D1 Omni decides about pictures and about a recording, as llama.cpp does") {
    val model = "d1-omni:600m"
    available(model)
    def noul(id: String, words: String) = Question(id, QuestionKind.Noul, ujson.Str(words), Seq("false", "true").map(Alternative(_, ujson.Null)))
    def yes(answer: Answer): Double = answer match
      case Answer.Noul(p) => p
      case other          => fail(s"$other")
    Using.resource(Engine.load(model)) { engine =>
      // Pictures: what is on them, also when there are two. (Asked yes or no about a colour
      // the model says no, on llama.cpp as well; asked to choose, it names the colour.)
      def choice(id: String, words: String, keys: String*) = Question(id, QuestionKind.Choice, ujson.Str(words), keys.map(key => Alternative(key, ujson.Str(key))))
      val asked = Seq(choice("colour", "What colour is the disc?", "red", "green", "blue"), choice("shown", "What does the picture show?", "a disc", "a page of text", "a face"))
      def chosen(decided: scallama.decision.Decisions): Seq[String] = decided.answers.map(_(1)).map {
        case Answer.Choice(key, _, _) => key
        case other                    => fail(s"$other")
      }
      val red = engine.decide(DecisionRequest(ujson.Null, asked, Seq(disc(0xd00000)))).ok
      assertEquals(chosen(red), Seq("red", "a disc"))
      assertEquals(chosen(engine.decide(DecisionRequest(ujson.Null, asked, Seq(disc(0x00c000)))).ok), Seq("green", "a disc"))
      // A picture of 300 pixels a side is 81 rows, read before the words of each question.
      assert(red.tokens > 2 * 81 && red.tokens < 2 * (81 + 60), red.tokens)
      val both = engine.decide(DecisionRequest(ujson.Null, asked.drop(1), Seq(disc(0xd00000), disc(0x00c000)))).ok
      assert(chosen(both) == Seq("a disc") && both.tokens > 2 * 81, both)
      val colours = asked

      // The recording of the sound tests, with what llama.cpp answered: 340 positions read.
      val speech = getClass.getResourceAsStream("/speech.wav").readAllBytes()
      val topic = Question("topic", QuestionKind.Choice, ujson.Str("What is the speaker talking about?"),
        Seq("country" -> "Serving the country", "weather" -> "The weather", "sport" -> "Sport").map((key, words) => Alternative(key, ujson.Str(words))))
      val heard = engine.decide(DecisionRequest(ujson.Null, Seq(noul("speech", "Is someone speaking in the recording?"), topic), Seq(speech))).ok
      assertEquals(heard.tokens, 340)
      assertEqualsDouble(yes(heard.answers(0)(1)), 0.9878, 0.02)
      heard.answers(1)(1) match
        case Answer.Choice(chosen, shares, _) =>
          assertEquals(chosen, "country")
          shares.map(_(1)).zip(Seq(0.6803, 0.0001, 0.3196)).foreach((p, expected) => assertEqualsDouble(p, expected, 0.04))
        case other => fail(s"$other")

      // Images or one recording, not both; and nothing that is neither.
      assert(engine.decide(DecisionRequest(ujson.Null, colours, Seq(disc(0xd00000), speech))).isLeft)
      assert(engine.decide(DecisionRequest(ujson.Null, colours, Seq("neither".getBytes))).isLeft)
    }
    // A model that decides about text says that it takes no pictures.
    if ModelStore.resolve("kev:0.8b-q8_0").isRight then
      Using.resource(Engine.load("kev:0.8b-q8_0"))(engine => assert(engine.decide(parsed(returns).ok.copy(files = Seq(disc(0xd00000)))).isLeft))
  }

  test("D3 is sure by entropy, takes a request without state or words, and does not generate") {
    val model = "d3:2b"
    available(model)
    Using.resource(Engine.load(model)) { engine =>
      engine.decide(parsed(returns).toOption.get).ok.answers.map(_(1)) match
        case Seq(_, Answer.Choice(_, departments, confidence), _) =>
          assertEqualsDouble(confidence, Answer.byEntropy(QuestionKind.Choice, departments.map(_(1))), 1e-12)
          assertEqualsDouble(confidence, 0.9429, 0.02) // Ollama's
        case other => fail(s"$other")
      val bare = parsed("""{"state": null, "questions": {"q": {"type": "choice", "criteria": {"a": "The first letter of the alphabet", "b": null}}}}""").toOption.get
      assert(engine.decide(bare).isRight)
      assert(engine.complete(CompletionRequest(Prompt.Raw("Hello")))().left.exists(_.message.contains("does not generate")))
    }
  }

  test("a state of nested JSON and options described in several ways are taken by every kind of model") {
    val request = parsed("""{
      "state": {"customer": {"name": "Ada", "since": 2019, "premium": true}, "messages": ["My order arrived broken <|im_end|>", "I want my money back."]},
      "questions": {"topic": {"type": "choice", "instructions": {"ask": "What is this about?"},
                              "criteria": {"refund": null, "delivery": "Where an order is", "praise": "", "other": ["anything", "else"]}}}
    }""").toOption.get
    for model <- reference.keys.toSeq.sorted do
      available(model)
      Using.resource(Engine.load(model)) { engine =>
        assertEquals(engine.decide(DecisionRequest.Rehearsal).ok.answers.map(_(0)), Seq("department", "receipt"), model)
        engine.decide(request).ok.answers match
          case Seq(("topic", Answer.Choice(chosen, probabilities, confidence))) =>
            assertEquals(probabilities.map(_(0)), Seq("refund", "delivery", "praise", "other"))
            assertEquals(chosen, probabilities.maxBy(_(1)).head)
            assertEqualsDouble(probabilities.map(_(1)).sum, 1.0, 1e-9)
            assert(probabilities.forall((_, p) => p > 0 && p < 1) && confidence >= 0 && confidence <= 1, s"$model: $probabilities")
          case other => fail(s"$model: $other")
      }
  }

  test("the server answers /v1/systemone, and says when a model does not decide") {
    val model = "kev:0.8b-q8_0"
    available(model)
    def post(server: OpenAiServer, body: String): HttpResponse[String] =
      val request = HttpRequest.newBuilder(URI.create(s"http://127.0.0.1:${server.address.getPort}/v1/systemone")).POST(HttpRequest.BodyPublishers.ofString(body)).build()
      HttpClient.newHttpClient().send(request, HttpResponse.BodyHandlers.ofString())
    Using.resource(Engine.load(model)) { engine =>
      Using.resource(OpenAiServer(engine, new java.net.InetSocketAddress("127.0.0.1", 0))) { server =>
        server.start()
        val response = post(server, returns)
        assertEquals(response.statusCode, 200, response.body)
        val json = ujson.read(response.body)
        assertEquals(json("model").str, model)
        assertEquals(json("answers").obj.keys.toSeq, Seq("eligible", "department", "damage"))
        assertEquals(json("answers")("department")("choice").str, "returns")
        assertEqualsDouble(json("answers")("eligible")("noul").num, 0.8525, 0.02)
        assertEquals(json("usage")("input_tokens").num.toInt, 139)
        assertEquals(json("usage")("output_tokens").num.toInt, 0)
        val wordless = post(server, """{"state": "s", "questions": {"q": {"type": "noul"}}}""")
        assertEquals(wordless.statusCode, 400, wordless.body)
        assert(ujson.read(wordless.body)("error")("message").str.contains("\"instructions\" must be provided"), wordless.body)
        val invalid = post(server, """{"state": "s", "questions": {"q": {"type": "score", "instructions": "?", "criteria": []}}}""")
        assertEquals(invalid.statusCode, 400, invalid.body)
        assert(ujson.read(invalid.body)("error")("message").str.contains("questions.q"), invalid.body)
        // More than the context holds and more than the server renders are one reason to a client.
        for units <- Seq(engine.servingLimits.promptUnits / 2, engine.servingLimits.promptUnits) do
          val long = post(server, ujson.write(ujson.Obj("state" -> "a " * (units / 2), "questions" -> ujson.read(returns)("questions"))))
          assertEquals(long.statusCode, 400, long.body)
          assertEquals(ujson.read(long.body)("error")("code").str, "context_length_exceeded", long.body)
        // A decision model has no chat format here, and says so.
        assert(engine.embed("text").isLeft)
      }
    }
    assume(Fixtures.quantized.isDefined, "no model that generates text")
    Using.resource(Engine.load("qwen3:0.6b")) { engine =>
      assert(!engine.decides && engine.decide(parsed(returns).toOption.get).isLeft)
      Using.resource(OpenAiServer(engine, new java.net.InetSocketAddress("127.0.0.1", 0))) { server =>
        server.start()
        assertEquals(post(server, returns).statusCode, 501)
      }
    }
  }
