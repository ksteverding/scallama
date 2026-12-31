package scallama.server

import java.nio.charset.StandardCharsets.UTF_8
import scallama.*
import scallama.MadeUpGguf.Meta
import scallama.sampling.{GrammarVocabulary, Sampler, SamplingParams}
import scallama.tokenizer.{ChatTemplate, PromptText, SampledText, Tokenizer}

/** NemoChonk behind the three chat protocols, with a Tekken vocabulary of single characters and controls. */
class NemoChonkFlowSuite extends munit.FunSuite:
  import Fixtures.ok

  private val vocabulary =
    val controls = Seq("<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
      "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]")
    val letters = (33 to 126).map(_.toChar.toString) ++ Seq("Ġ", "Ċ")
    val words = letters ++ controls
    Seq(
      "tokenizer.ggml.model" -> Meta.Str("gpt2"),
      "tokenizer.ggml.pre" -> Meta.Str("tekken-num3"),
      "tokenizer.ggml.tokens" -> Meta.Strings(words),
      "tokenizer.ggml.token_type" -> Meta.Ints(letters.map(_ => 1) ++ controls.map(_ => 3)),
      "tokenizer.ggml.bos_token_id" -> Meta.Num(words.indexOf("<s>")),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(words.indexOf("</s>")),
    )
  private val tokenizer = MadeUpGguf.withFile(vocabulary, Nil)(Tokenizer.fromGguf)
  private val template = ChatTemplate.select("nemochonk", tokenizer.specialToken(_).isDefined).get
  private val encoder = PromptEncoder("nemo", tokenizer, Some(template), None, None, false, 0)
  private val format = StrictToolFormat.from(template)
  private val parser = RequestParser("nemo", encoder.supportsTools, false, false, toolFormat = format,
    reasonsBeforeCall = encoder.reasonsBeforeCall, thinksUnasked = template.thinksUnasked, defaultEffort = template.defaultEffort)

  private def prompt(request: CompletionRequest): String =
    val encoded = encoder.encode(request.prompt, request.automaticNativeTools, request.jsonAnswer).ok
    tokenizer.decode(encoded.inputs.map(_.fold(identity)((_, _) => fail("unexpected media"))))

  private val user = ujson.Obj("role" -> "user", "content" -> "Look")
  private def chat(fields: (String, ujson.Value)*): Parsed =
    val body = ujson.Obj.from(Seq[(String, ujson.Value)]("messages" -> ujson.Arr(user)) ++ fields)
    parser.parse(body.render().getBytes(UTF_8), chat = true).ok

  test("the chat history replays argument strings verbatim and puts parallel results in call order"):
    val raw = """{ "city":"Bern" }"""
    def call(id: String, args: ujson.Value) = ujson.Obj("id" -> id, "function" -> ujson.Obj("name" -> "weather", "arguments" -> args))
    def result(id: String, text: String) = ujson.Obj("role" -> "tool", "tool_call_id" -> id, "content" -> text)
    val assistant = ujson.Obj("role" -> "assistant", "reasoning_content" -> "Both.", "tool_calls" ->
      ujson.Arr(call("a", raw), call("b", ujson.Obj("city" -> "Rome"))))
    val history = ujson.Arr(user, assistant, result("b", "Sun"), result("a", "Rain"))
    val request = chat("messages" -> history).request
    val said = prompt(request)
    assert(said.endsWith(s"""[THINK]Both.[/THINK][TOOL_CALLS]weather[ARGS]$raw[TOOL_CALLS]weather[ARGS]{"city": "Rome"}</s>""" +
      "[TOOL_RESULTS]Rain[/TOOL_RESULTS][TOOL_RESULTS]Sun[/TOOL_RESULTS]"), said)
    request.prompt match
      case turn: Prompt.Chat =>
        val guard = IdenticalCall.Guard(turn.messages(1).toolCalls, Nil)
        assert(IdenticalCall.isRepeat(guard, "weather", """{"city":"Bern"}"""))
      case _ => fail("expected a chat")

  private val caps = AgentHistory.Capabilities(images = false, commentary = false)
  private val vocab = GrammarVocabulary(tokenizer, encoder.stopTokens)
  private val constraints = RequestConstraints(encoder, Some(template), format, vocab)
  private val schema = ujson.Obj("type" -> "object", "properties" -> ujson.Obj("city" -> ujson.Obj("type" -> "string")),
    "required" -> ujson.Arr("city"), "additionalProperties" -> false)
  private val city = """{"city":"Bern"}"""
  private val thought = "[THINK]Which?[/THINK]"
  private val weatherCall = "[TOOL_CALLS]weather[ARGS]" + city
  private val tools = ujson.Arr(ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "weather", "parameters" -> schema, "strict" -> true)))
  private val bern = ujson.read(schema.render())
  bern("properties")("city")("enum") = ujson.Arr("Bern")
  private val strictWeather = ujson.Obj("name" -> "weather", "parameters" -> bern, "strict" -> true)
  private val offeredWeather = ujson.Arr(ujson.Obj("type" -> "function", "function" -> strictWeather))

  private def messages(fields: (String, ujson.Value)*): MessagesRequest.ParsedRequest =
    val body = ujson.Obj.from(Seq[(String, ujson.Value)]("messages" -> ujson.Arr(user)) ++ fields)
    MessagesRequest.parse(body.render().getBytes(UTF_8), parser, caps).ok

  private def responses(fields: (String, ujson.Value)*): ResponsesRequest.ParsedRequest =
    val body = ujson.Obj.from(Seq[(String, ujson.Value)]("input" -> "Look") ++ fields)
    ResponsesRequest.parse(body.render().getBytes(UTF_8), parser, caps).ok

  test("only Mistral keeps the original argument string alongside the parsed object"):
    val other = RequestParser("qwen", true, false, false, toolFormat = StrictToolFormat.QwenJson)
    val raw = """{ "id":9007199254740993 }"""
    val fn = ujson.Obj("name" -> "lookup", "arguments" -> raw)
    val assistant = ujson.Obj("role" -> "assistant", "tool_calls" -> ujson.Arr(ujson.Obj("function" -> fn)))
    val body = ujson.Obj("messages" -> ujson.Arr(user, assistant)).render().getBytes(UTF_8)
    val item = ujson.Obj("type" -> "function_call", "name" -> "lookup", "arguments" -> raw)
    val input = ujson.Obj("input" -> ujson.Arr(user, item)).render().getBytes(UTF_8)
    for (reader, spelling) <- Seq(parser -> Some(raw), other -> None) do
      val history = Seq(reader.parse(body, chat = true).ok, ResponsesRequest.parse(input, reader, caps).ok.parsed)
      for parsed <- history do
        parsed.request.prompt match
          case turn: Prompt.Chat =>
            val call = turn.messages.last.toolCalls.head
            assertEquals(call.rawArguments, spelling)
            assertEquals(call.argumentsJson, """{"id":9007199254740993}""")
          case _ => fail("expected a chat")

  /** A completion with sampled controls. If the request has a grammar, every token has to pass it. */
  private def written(request: CompletionRequest, text: String): CompletionResult =
    val held = encoder.afterReasoning(request, constraints.sampler(request).ok, vocab)
    val wanted = tokenizer.encode(PromptText.template(text))
    val greedy = Sampler(SamplingParams.Greedy)
    held.foreach { grammar =>
      def write(token: Int): Unit =
        assert(!grammar.closed, s"the grammar closed early in $text")
        val scores = Array.fill(tokenizer.vocabSize)(0f)
        scores(token) = 1f
        assertEquals(grammar.sample(scores, greedy), token, text)
      wanted.foreach(write)
      if !grammar.closed then write(tokenizer.specialToken("</s>").get)
    }
    CompletionResult(SampledText.opening(PromptText.template(text), tokenizer), FinishReason.Stop, 1, 0, wanted.length, 0, 0,
      stoppedBy = tokenizer.specialToken("</s>"))

  test("all three protocols state low, high or max before the first user turn and default to high"):
    for effort <- Seq("low", "high", "max") do
      val fields = ujson.Obj("effort" -> effort)
      val requests = Seq(chat("reasoning_effort" -> effort), messages("output_config" -> fields).parsed, responses("reasoning" -> fields).parsed)
      for parsed <- requests do
        val said = prompt(parsed.request)
        assertEquals(said, s"""<s>[MODEL_SETTINGS]{"reasoning_effort": "$effort"}[/MODEL_SETTINGS][INST]Look[/INST]""")
    for parsed <- Seq(chat(), messages().parsed, responses().parsed) do
      assertEquals(prompt(parsed.request), """<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Look[/INST]""")

  test("unknown efforts and unsupported levels are client errors"):
    val invalid = ujson.Obj("messages" -> ujson.Arr(user), "reasoning_effort" -> "huge")
    assertEquals(parser.parse(invalid, chat = true).left.toOption.map(_.status), Some(400))
    val medium = ujson.Obj("effort" -> "medium")
    val chatBody = ujson.Obj("messages" -> ujson.Arr(user), "reasoning_effort" -> "medium")
    val blocks = ujson.Obj("messages" -> ujson.Arr(user), "output_config" -> medium)
    val items = ujson.Obj("input" -> "Look", "reasoning" -> medium)
    for error <- Seq(parser.parse(chatBody, chat = true).left.toOption,
        MessagesRequest.parse(blocks.render().getBytes(UTF_8), parser, caps).left.toOption,
        ResponsesRequest.parse(items.render().getBytes(UTF_8), parser, caps).left.toOption,
        encoder.encode(chat("reasoning_effort" -> "xhigh").request.prompt).left.toOption.map(HttpError.of)) do
      assertEquals(error.map(_.status), Some(400))
      assert(error.exists(_.message.contains("max")), error)

  test("chat separates a thought from the answer and from strict calls, whether chosen or demanded"):
    val ordinary = chat().request
    val simple = ChatEvents.answered(ordinary, written(ordinary, thought + "Rain."), encoder.reader).ok
    assertEquals(simple("message")("reasoning_content").str, "Which?")
    assertEquals(simple("message")("content").str, "Rain.")
    assertEquals(simple("finish_reason").str, "stop")
    val named = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "weather"))
    for choice <- Seq[ujson.Value]("auto", "required", named) do
      val request = chat("tools" -> tools, "tool_choice" -> choice).request
      assert(request.constrainedNativeTools, choice)
      val opening = if choice.strOpt.contains("auto") then "" else "[THINK]"
      val said = prompt(request)
      assert(said.endsWith("[INST]Look[/INST]" + opening), said)
      val answer = written(request, thought.stripPrefix(opening) + weatherCall)
      val choiceJson = ChatEvents.answered(request, answer, encoder.reader).ok
      assertEquals(choiceJson("finish_reason").str, "tool_calls")
      val message = choiceJson("message")
      assertEquals(message("reasoning_content").str, "Which?")
      assert(message("content").isNull, message)
      val called = message("tool_calls")(0)("function")
      assertEquals(called("name").str, "weather")
      assertEquals(ujson.read(called("arguments").str), ujson.read(city))

  test("the schema of a strict tool rules out a number where the city must be a string"):
    val request = chat("tools" -> tools).request
    val held = constraints.sampler(request).ok.get
    val greedy = Sampler(SamplingParams.Greedy)
    def write(token: Int): Int =
      val scores = Array.fill(tokenizer.vocabSize)(0f)
      scores(token) = 1f
      held.sample(scores, greedy)
    val prefix = PromptText.template("""[TOOL_CALLS]weather[ARGS]{"city":""")
    tokenizer.encode(prefix).foreach(token => assertEquals(write(token), token))
    val digit = tokenizer.encode("7").head
    assertNotEquals(write(digit), digit)

  test("a schema goes into the settings and the answer is JSON on all three protocols"):
    val spec = ujson.Obj("name" -> "place", "schema" -> schema)
    val format = ujson.Obj("type" -> "json_schema", "name" -> "place", "schema" -> schema)
    val completion = chat("response_format" -> ujson.Obj("type" -> "json_schema", "json_schema" -> spec))
    val blocks = messages("output_config" -> ujson.Obj("format" -> format))
    val items = responses("text" -> ujson.Obj("format" -> format))
    for parsed <- Seq(completion, blocks.parsed, items.parsed) do
      val said = prompt(parsed.request)
      val settings = said.stripPrefix("<s>[MODEL_SETTINGS]").stripSuffix("[/MODEL_SETTINGS][INST]Look[/INST]")
      assertEquals(ujson.read(settings)("json_schema"), schema)
      assert(parsed.request.bareJson)
    val choice = ChatEvents.answered(completion.request, written(completion.request, city), encoder.reader).ok
    assertEquals(choice("message")("content").str, city)
    def answer(parsed: Parsed, writer: AnswerStream.WholeWriter) =
      AnswerStream.answer(writer, parsed.request, encoder.reader)(request => Right(written(request, city))).ok
    val message = answer(blocks.parsed, MessagesEvents.Writer(MessagesEvents.Reply("nemo", blocks.display, 1)))
    assertEquals(message("content")(0)("text").str, city)
    val response = answer(items.parsed, ResponsesEvents.Writer(ResponsesEvents.Reply("nemo"), items.table))
    assertEquals(response("output")(0)("content")(0)("text").str, city)

  /** The event writers see every split inside a control token as well as those between tokens. */
  private def stream(parsed: Parsed, writer: AnswerStream.LiveWriter, text: String): Seq[ujson.Value] =
    val result = written(parsed.request, text)
    val sent = Vector.newBuilder[ujson.Value]
    val events = new AnswerStream.Events:
      def apply(data: String): Unit = if data != "[DONE]" then sent += ujson.read(data)
    AnswerStream.streamEvents(parsed, encoder.reader, writer, events) { feed =>
      text.indices.foreach(at => feed(result.sampled.slice(at, at + 1)))
      Right(result)
    }
    sent.result()

  test("chat streams two strict calls with separate argument deltas after the thought"):
    val parsed = chat("tools" -> tools, "parallel_tool_calls" -> true, "stream" -> true)
    val text = thought + weatherCall + weatherCall.replace("Bern", "Rome")
    val events = stream(parsed, ChatEvents.Writer(ChatEvents.Reply("nemo", chat = true)), text)
    val choices = events.map(_("choices")(0))
    assertEquals(choices.last("finish_reason").str, "tool_calls")
    val deltas = choices.map(_("delta"))
    assertEquals(deltas.flatMap(_.obj.get("reasoning_content").map(_.str)).mkString, "Which?")
    val calls = deltas.flatMap(_.obj.get("tool_calls").toSeq.flatMap(_.arr)).groupBy(_("index").num.toInt)
    assertEquals(calls.keySet, Set(0, 1))
    for (index, name) <- Seq(0 -> "Bern", 1 -> "Rome") do
      val parts = calls(index).map(_("function"))
      assertEquals(parts.head("name").str, "weather")
      assertEquals(ujson.read(parts.map(_("arguments").str).mkString), ujson.Obj("city" -> name))

  test("Messages streams a thought and a strict tool use as separate blocks"):
    val offered = ujson.Arr(ujson.Obj("name" -> "weather", "input_schema" -> schema, "strict" -> true))
    val reading = messages("tools" -> offered, "stream" -> true)
    assert(reading.parsed.request.constrainedNativeTools)
    val writer = MessagesEvents.Writer(MessagesEvents.Reply("nemo", reading.display, 1))
    val events = stream(reading.parsed, writer, thought + weatherCall)
    assertEquals(events.last("type").str, "message_stop")
    val deltas = events.filter(_("type").str == "content_block_delta").map(_("delta"))
    assertEquals(deltas.flatMap(_.obj.get("thinking").map(_.str)).mkString, "Which?")
    assertEquals(ujson.read(deltas.flatMap(_.obj.get("partial_json").map(_.str)).mkString), ujson.read(city))
    val answer = writer.answer.get.ok
    assertEquals(answer("stop_reason").str, "tool_use")
    val blocks = answer("content").arr.toSeq
    assertEquals(blocks.map(_("type").str), Seq("thinking", "tool_use"))
    assertEquals(blocks(1)("name").str, "weather")
    assertEquals(blocks(1)("input"), ujson.read(city))

  test("Responses streams a thought followed by a strict function call and replays its argument string"):
    val offered = ujson.Arr(ujson.Obj("type" -> "function", "name" -> "weather", "parameters" -> schema, "strict" -> true))
    val reading = responses("tools" -> offered, "stream" -> true)
    assert(reading.parsed.request.constrainedNativeTools)
    val writer = ResponsesEvents.Writer(ResponsesEvents.Reply("nemo"), reading.table)
    val events = stream(reading.parsed, writer, thought + weatherCall)
    CodexStream.check(events.map(e => CodexStream.Event(e("type").str, e)))
    val items = events.last("response")("output").arr.toSeq
    assertEquals(items.map(_("type").str), Seq("reasoning", "function_call"))
    assertEquals(items.head("content")(0)("text").str, "Which?")
    assertEquals(items(1)("name").str, "weather")
    assertEquals(ujson.read(items(1)("arguments").str), ujson.read(city))
    val result = ujson.Obj("type" -> "function_call_output", "call_id" -> items(1)("call_id"), "output" -> "Rain")
    val history = ujson.Arr(user, items.head, items(1), result)
    val said = prompt(responses("input" -> history).parsed.request)
    assert(said.endsWith(thought + weatherCall + "</s>[TOOL_RESULTS]Rain[/TOOL_RESULTS]"), said)

  test("the three routes use NemoChonk's template on a small CPU decoder") {
    import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
    import scala.util.Using
    // The zero weights tie every logit, so greedy decoding writes the first token.
    val dim = 4
    val meta = MadeUpGguf.decoderMetadata("llama", dim, 1).filterNot(_._1 == "llama.context_length") ++ vocabulary ++ Seq(
      "llama.context_length" -> Meta.Num(512),
      "tokenizer.chat_template" -> Meta.Str(scallama.tokenizer.NemoChonkPromptSuite.source))
    val tensors = MadeUpGguf.denseDecoder(dim).map {
      case t if t.name == "token_embd.weight" => t.copy(dims = Seq(tokenizer.vocabSize, dim))
      case t => t
    }
    MadeUpGguf.withFile(meta, tensors) { file =>
      Using.resource(new Engine("nemo", file, _ => None, None, EngineOptions(device = Device.Cpu, contextSize = 512))) { engine =>
        assertEquals(engine.strictToolFormat, StrictToolFormat.Mistral)
        val routes = OpenAiRoutes(engine, None, HttpIngress(engine.servingLimits), WorkQueue(engine.servingLimits))
        def post(path: String, body: ujson.Obj): ujson.Value =
          val out = ByteArrayOutputStream()
          val ex = HttpIngressSuite.Exchange(path, ByteArrayInputStream(body.render().getBytes(UTF_8)), out)
          routes.route(ex)
          assertEquals(ex.status, 200, out.toString(UTF_8))
          ujson.read(out.toByteArray)
        val body = ujson.Obj("model" -> "nemo", "max_tokens" -> 3, "temperature" -> 0, "messages" -> ujson.Arr(user))
        val reply = post("/v1/chat/completions", body)
        assertEquals(reply("choices")(0)("message")("content").str, "!!!")
        assertEquals(reply("usage")("prompt_tokens").num.toInt, tokenizer.encode(prompt(chat().request)).length)
        assertEquals(post("/v1/messages", body)("content")(0)("text").str, "!!!")
        val input = ujson.Obj("model" -> "nemo", "input" -> "Look", "max_output_tokens" -> 3, "temperature" -> 0)
        assertEquals(post("/v1/responses", input)("output")(0)("content")(0)("text").str, "!!!")

        // With the same tied logits, only the grammar can supply the answer.
        body("max_tokens") = 128
        body("tools") = offeredWeather
        body("tool_choice") = "required"
        body("think") = false
        val fn = post("/v1/chat/completions", body)("choices")(0)("message")("tool_calls")(0)("function")
        assertEquals(fn("name").str, "weather")
        assertEquals(ujson.read(fn("arguments").str), ujson.read(city))
        val blocks = ujson.Obj("model" -> "nemo", "messages" -> ujson.Arr(user), "temperature" -> 0, "max_tokens" -> 128,
          "tools" -> ujson.Arr(ujson.Obj("name" -> "weather", "input_schema" -> bern, "strict" -> true)),
          "tool_choice" -> ujson.Obj("type" -> "any", "disable_parallel_tool_use" -> true), "thinking" -> ujson.Obj("type" -> "disabled"))
        val use = post("/v1/messages", blocks)("content")(0)
        assertEquals(use("name").str, "weather")
        assertEquals(use("input"), ujson.read(city))
        input("max_output_tokens") = 128
        input("tools") = ujson.Arr(ujson.Obj("type" -> "function", "name" -> "weather", "parameters" -> bern, "strict" -> true))
        input("tool_choice") = "required"
        input("parallel_tool_calls") = false
        input("reasoning") = ujson.Obj("effort" -> "none")
        val item = post("/v1/responses", input)("output")(0)
        assertEquals(item("name").str, "weather")
        assertEquals(ujson.read(item("arguments").str), ujson.read(city))
      }
    }
  }

  test("Responses replays a malformed argument string as the model wrote it") {
    val item = ujson.Obj("type" -> "function_call", "name" -> "lookup", "arguments" -> "oops")
    val request = responses("input" -> ujson.Arr(user, item)).parsed.request
    assert(prompt(request).endsWith("[TOOL_CALLS]lookup[ARGS]oops</s>"))
  }

  test("turning thinking off leaves the template's default effort and none asks for low") {
    assertEquals(prompt(chat("think" -> false).request), prompt(chat().request))
    assertEquals(prompt(chat("reasoning_effort" -> "none").request), prompt(chat("reasoning_effort" -> "low").request))
  }

  test("NemoChonk generates a required strict call on a card") {
    val model = "mistral-5-nano:latest"
    assume(Fixtures.hasCuda && scallama.model.ModelStore.resolve(model).isRight, s"requires CUDA and $model")
    scala.util.Using.resource(Engine.load(model, EngineOptions(device = Device.Cuda, contextSize = 1024))) { engine =>
      assertEquals(engine.strictToolFormat, StrictToolFormat.Mistral)
      val request = chat("tools" -> offeredWeather, "tool_choice" -> "required", "think" -> false,
        "temperature" -> 0, "max_tokens" -> 128).request
      val generated = engine.complete(request)().ok
      val answer = ChatEvents.answered(request, generated, engine.reader).ok
      assertEquals(answer("finish_reason").str, "tool_calls", answer)
      val call = answer("message")("tool_calls")(0)("function")
      assertEquals(call("name").str, "weather")
      assertEquals(ujson.read(call("arguments").str), ujson.read(city))
    }
  }

  test("an answer schema cannot let a non-object tool grammar through the Scala API") {
    val string = scallama.sampling.JsonGrammar.compile(ujson.Obj("type" -> "string")).ok
    val request = chat("tools" -> tools).request.copy(autoTools = Map("weather" -> string), grammar = Some(string))
    assert(constraints.sampler(request).isLeft)
  }

  // Replay a bad suffix directly. The sampler should never allow it through.
  for choice <- Seq("auto", "required"); parallel <- Seq(false, true) do
    test(s"a strict $choice call rejects trailing text and ordinary openers with parallel=$parallel"):
      val sibling = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "clock", "parameters" -> schema))
      val parsed = chat("tools" -> ujson.Arr(tools(0), sibling), "tool_choice" -> choice, "parallel_tool_calls" -> parallel, "think" -> false)
      val request = parsed.request
      assert(request.constrainedNativeTools)
      val body = if choice == "required" then weatherCall.stripPrefix("[TOOL_CALLS]") else weatherCall
      val good = written(request, body)
      assertEquals(ChatEvents.answered(request, good, encoder.reader).ok("finish_reason").str, "tool_calls")
      for suffix <- Seq(" prose", "\n" + weatherCall, " [TOOL_") do
        val sampled = SampledText.opening(PromptText.template(body) ++ PromptText.caller(suffix), tokenizer)
        assertEquals(sampled.specials, good.sampled.specials)
        val result = good.copy(sampled = sampled)
        assertEquals(ChatEvents.answered(request, result, encoder.reader).left.toOption.map(_.status), Some(500), suffix)
        val events = Vector.newBuilder[String]
        ChatEvents.streamEvents(parsed, ChatEvents.Reply("nemo", chat = true), encoder.reader, line => events += line) { feed =>
          feed(good.sampled)
          feed(SampledText(suffix))
          Right(result)
        }
        assert(ujson.read(events.result().last).obj.contains("error"), suffix)

  test("Messages cannot replace strict arguments beyond the server depth limit with unparsed text"):
    val params = ujson.Obj("type" -> "object", "properties" -> ujson.Obj("x" -> ujson.Obj()), "required" -> ujson.Arr("x"))
    val offered = ujson.Arr(ujson.Obj("name" -> "weather", "input_schema" -> params, "strict" -> true))
    Preparation.during(ServingLimits.resolve().copy(jsonDepth = 8), 0) {
      val reading = messages("tools" -> offered)
      val request = reading.parsed.request
      assert(request.constrainedNativeTools)
      def answer(depth: Int) =
        val writer = MessagesEvents.Writer(MessagesEvents.Reply("nemo", reading.display, 1))
        val args = """{"x":""" + "[" * depth + "]" * depth + "}"
        val result = written(request, "[TOOL_CALLS]weather[ARGS]" + args)
        AnswerStream.answer(writer, request, encoder.reader)(_ => Right(result))
      assert(answer(7).ok("content")(0)("input").obj.contains("x"))
      assertEquals(answer(8).left.toOption.map(_.status), Some(500))
    }

  test("a blank function name cannot open a tool block on any route"):
    val offered = ujson.Obj("name" -> "weather", "parameters" -> schema)
    val chatTurn = chat("tools" -> ujson.Arr(ujson.Obj("type" -> "function", "function" -> offered)))
    val blocks = messages("tools" -> ujson.Arr(ujson.Obj("name" -> "weather", "input_schema" -> schema)))
    val items = responses("tools" -> ujson.Arr(ujson.Obj("type" -> "function", "name" -> "weather", "parameters" -> schema)))
    for name <- Seq("", "  ") do
      val text = s"""[TOOL_CALLS]${name}[ARGS]{"city":"[TOOL_CALLS]weather[ARGS]{}"}"""
      val message = MessagesEvents.Writer(MessagesEvents.Reply("nemo", blocks.display, 1))
      val sent = stream(blocks.parsed, message, text)
      assertEquals(message.answer.get.ok("stop_reason").str, "end_turn")
      assert(!sent.flatMap(_.obj.get("content_block")).exists(_("type").str == "tool_use"))
      val response = ResponsesEvents.Writer(ResponsesEvents.Reply("nemo"), items.table)
      val events = stream(items.parsed, response, text)
      assert(!events.flatMap(_.obj.get("item")).exists(_("type").str == "function_call"))
      val result = written(chatTurn.request, text)
      val reply = ChatEvents.answered(chatTurn.request, result, encoder.reader).ok
      assertEquals(reply("message")("content").str, text)
      assert(!reply("message").obj.contains("tool_calls"))

  test("a Scala request with an answer schema still needs NemoChonk's native argument grammar"):
    import scallama.sampling.{CoderToolGrammar, GemmaToolGrammar, JsonGrammar}
    val request = chat("tools" -> tools).request.copy(grammar = Some(JsonGrammar.anyObject))
    assert(constraints.sampler(request).isRight)
    val empty = request.copy(autoTools = Map.empty)
    val coder = empty.copy(coderTools = Map("weather" -> CoderToolGrammar.compile(schema).ok))
    val gemma = empty.copy(gemmaTools = Map("weather" -> GemmaToolGrammar.compile(schema).ok))
    for other <- Seq(coder, gemma) do assert(constraints.sampler(other).isLeft)

  test("a rejected argument object invalidates a required parallel turn in either position"):
    val params = ujson.Obj("type" -> "object", "properties" -> ujson.Obj("x" -> ujson.Obj()), "required" -> ujson.Arr("x"))
    val fn = ujson.Obj("name" -> "weather", "parameters" -> params, "strict" -> true)
    val offered = ujson.Arr(ujson.Obj("type" -> "function", "function" -> fn))
    Preparation.during(ServingLimits.resolve().copy(jsonDepth = 8), 0) {
      val parsed = chat("tools" -> offered, "tool_choice" -> "required", "parallel_tool_calls" -> true, "think" -> false)
      assert(parsed.request.parallelToolCalls && parsed.request.constrainedNativeTools)
      val good = """[TOOL_CALLS]weather[ARGS]{"x":0}"""
      val deep = """[TOOL_CALLS]weather[ARGS]{"x":""" + "[" * 8 + "]" * 8 + "}"
      for (calls, valid) <- Seq((good + good, true), (good + deep, false), (deep + good, false)) do
        val body = calls.stripPrefix("[TOOL_CALLS]")
        val result = written(parsed.request, body)
        assertEquals(ChatEvents.answered(parsed.request, result, encoder.reader).isRight, valid, calls)
        val events = stream(parsed, ChatEvents.Writer(ChatEvents.Reply("nemo", chat = true)), body)
        assertEquals(events.last.obj.contains("error"), !valid, calls)
    }

  test("whitespace before a schema answer or tool does not create a text block"):
    val format = ujson.Obj("type" -> "json_schema", "name" -> "place", "schema" -> schema)
    val offered = ujson.Arr(ujson.Obj("type" -> "function", "name" -> "weather", "parameters" -> schema, "strict" -> true))
    val reading = responses("tools" -> offered, "text" -> ujson.Obj("format" -> format), "stream" -> true)
    for (body, kind) <- Seq(weatherCall -> "function_call", city -> "message") do
      val wire = "\n[THINK] Plan[/THINK]\n" + body
      val writer = ResponsesEvents.Writer(ResponsesEvents.Reply("nemo"), reading.table)
      val events = stream(reading.parsed, writer, wire)
      val items = events.last("response")("output").arr.toSeq
      assertEquals(items.map(_("type").str), Seq("reasoning", kind))
      assertEquals(items.head("content")(0)("text").str, " Plan")
      val choice = ChatEvents.answered(reading.parsed.request, written(reading.parsed.request, wire), encoder.reader).ok
      assertEquals(choice("message")("content"), if body == city then ujson.Str(city) else ujson.Null)

  test("barring calls in a Scala request preserves the answer grammar"):
    val turn = Prompt.Chat(Seq(scallama.tokenizer.Message(scallama.tokenizer.Role.User, "Look")), tools = tools.arr.toSeq, choice = scallama.tokenizer.ToolChoice.Never)
    val request = CompletionRequest(turn, grammar = Some(scallama.sampling.JsonGrammar.anyObject))
    val sampler = encoder.afterReasoning(request, constraints.sampler(request).ok, vocab).get
    val scores = Array.fill(tokenizer.vocabSize)(0f)
    scores(tokenizer.encode("!").head) = 1f
    assertEquals(sampler.sample(scores, Sampler(SamplingParams.Greedy)), tokenizer.encode("{").head)

  test("whole and streamed Messages keep the strict call's integer beyond double precision"):
    import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
    val params = ujson.Obj("type" -> "object", "properties" -> ujson.Obj("id" -> ujson.Obj("type" -> "integer")), "required" -> ujson.Arr("id"))
    val reading = messages("tools" -> ujson.Arr(ujson.Obj("name" -> "lookup", "input_schema" -> params, "strict" -> true)))
    val args = """{"id":9007199254740993}"""
    val text = "[TOOL_CALLS]lookup[ARGS]" + args
    def writer = MessagesEvents.Writer(MessagesEvents.Reply("nemo", reading.display, 1))
    val events = stream(reading.parsed, writer, text)
    assertEquals(events.flatMap(_.obj.get("delta")).flatMap(_.obj.get("partial_json")).map(_.str).mkString, args)
    val answer = AnswerStream.answer(writer, reading.parsed.request, encoder.reader)(r => Right(written(r, text))).ok
    val out = ByteArrayOutputStream()
    val ex = HttpIngressSuite.Exchange("/v1/messages", ByteArrayInputStream(Array.emptyByteArray), out)
    HttpIngress(ServingLimits.resolve()).respond(ex, 200, answer)
    assert(out.toString(UTF_8).contains(args), out.toString(UTF_8))
