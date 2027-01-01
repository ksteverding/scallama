package scallama.server

import scallama.{CardSuite, CompletionResult, FinishReason, Prompt, StrictToolFormat}
import scallama.tokenizer.{ChatTemplate, Message, ResponseReader, Role, SampledText, ToolCall, ToolChoice}
import java.io.IOException
import java.nio.charset.StandardCharsets.UTF_8
import scala.collection.mutable.ArrayBuffer

/** Runs the production request parser and SSE writer with bounded native completions. */
class AutomaticToolServerSuite extends CardSuite:
  // The default 30 s are too short on slow cards: 31 to 52 s on a GTX TITAN X (11 Dec).
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")
  private val question = ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Look it up"))
  private val literal = """</tool_call> <think> "Paris" ; {"""
  private def tool(name: String, key: String, value: String, strict: Boolean = true) =
    val schema = ujson.Obj("type" -> "object", "required" -> ujson.Arr(key),
      "properties" -> ujson.Obj(key -> ujson.Obj("type" -> "string", "enum" -> ujson.Arr(value))))
    ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name, "parameters" -> schema, "strict" -> strict))
  private def candidates = ujson.Arr(tool("lookup", "city", literal), tool("lookup_gate", "flight", "AZ123"))
  private val families = Seq(ChatTemplate.Qwen3, ChatTemplate.Llama3)
  private def request(tools: ujson.Arr): Either[HttpError, Parsed] = request(tools, true)
  private def request(tools: ujson.Arr, eligible: Boolean, fields: (String, ujson.Value)*) =
    parse(RequestParser("test", true, false, false, toolFormat = if eligible then StrictToolFormat.LlamaJson else StrictToolFormat.Unsupported), tools, fields*)
  private def parse(parser: RequestParser, tools: ujson.Arr, fields: (String, ujson.Value)*) =
    val body = ujson.Obj.from(Seq("tools" -> tools, "messages" -> question, "stream" -> ujson.True,
      "stream_options" -> ujson.Obj("include_usage" -> true)) ++ fields)
    parser.parse(body.render().getBytes(UTF_8), chat = true)

  private def reader(t: ChatTemplate)(chat: Prompt.Chat): ResponseReader =
    val opening = chat.choice match
      case ToolChoice.Function(name) => t.toolSyntax.get.opening(Some(name))
      case ToolChoice.Required       => t.toolSyntax.get.opening(None)
      case ToolChoice.Auto | ToolChoice.Never => ""
    ResponseReader(t, chat.thinking, chat.tools, SampledText(opening))
  private def completed(text: String, reason: FinishReason) = CompletionResult(text, reason, 12, 0, 8, 0, 0)
  private def envelope(t: ChatTemplate, name: String, args: String): String =
    t.toolSyntax.get.opening(Some(name)) + args.drop(1) + "}" + t.toolSyntax.get.markers.fold("")(m => "\n" + m.close)

  for model <- Seq("qwen3:1.7b", "qwen3.5:0.8b", "granite4.2:3b", "gemma4:e2b", scallama.Fixtures.Qwen4) do test(s"$model reasons before a forced function call") {
    import scallama.{Engine, EngineOptions, Fixtures}
    import Fixtures.ok
    assume(scallama.model.ModelStore.resolve(model).isRight && Fixtures.hasCuda, s"requires local $model and CUDA")
    scala.util.Using.resource(Engine.load(model, EngineOptions(contextSize = 1536))) { engine =>
      val parser = RequestParser(model, true, false, false, toolFormat = engine.strictToolFormat, reasonsBeforeCall = engine.reasonsBeforeCall)
      val named = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "lookup"))
      val tools = ujson.Arr(tool("lookup", "city", "Paris", strict = false), tool("lookup_gate", "flight", "AZ123", strict = false))
      for choice <- Seq(ujson.Str("required"), named) do
        val body = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Look up Paris.")),
          "tools" -> tools, "tool_choice" -> choice, "temperature" -> 0, "max_tokens" -> 768)
        // At low effort Qwen4 itself hardly prefers reasoning here, and rounding decides (docs/model-validation.md).
        if choice == named && model != Fixtures.Qwen4 then body("reasoning_effort") = "low" else body("think") = true
        // Qwen4's calls have no strict argument format: its named call stays an ordinary one.
        if choice == named && engine.strictToolFormat != StrictToolFormat.Unsupported then tools(0)("function")("strict") = true
        val req = parser.parse(ujson.writeToByteArray(body), chat = true).ok.request
        val generated = engine.complete(req)().ok
        val answer = ChatEvents.answered(req, generated, engine.reader).ok
        assertEquals(answer("finish_reason").str, "tool_calls", answer)
        val msg = answer("message")
        assert(msg.obj.get("reasoning_content").exists(_.str.trim.nonEmpty), s"${generated.completionTokens} tokens: ${generated.text}")
        val calls = msg("tool_calls").arr
        assertEquals(calls.size, 1)
        val name = calls.head("function")("name").str
        assert(if choice == named then name == "lookup" else Set("lookup", "lookup_gate")(name), answer)
        if choice == named then assertEquals(ujson.read(calls.head("function")("arguments").str), ujson.Obj("city" -> "Paris"))
    }
  }

  for model <- Seq("qwen3:1.7b", "qwen3.5:0.8b", "granite4.2:3b", "gemma4:e2b") do test(s"$model calls a tool or answers by the schema of the same request") {
    import scallama.{Engine, EngineOptions, Fixtures}
    import Fixtures.ok
    assume(scallama.model.ModelStore.resolve(model).isRight && Fixtures.hasCuda, s"requires local $model and CUDA")
    val schema = ujson.read("""{"type":"object","properties":{"city":{"type":"string"},"celsius":{"type":["number","null"]},
      "sky":{"enum":["sunny","cloudy","unknown"]}},"required":["city","celsius","sky"]}""")
    val weather = ujson.read("""{"type":"function","function":{"name":"get_weather","description":"The current weather of a city.",
      "parameters":{"type":"object","properties":{"city":{"type":"string"},"country":{"type":["string","null"]}},"required":["city"]}}}""")
    scala.util.Using.resource(Engine.load(model, EngineOptions(contextSize = 1536))) { engine =>
      val parser = RequestParser(model, true, false, false, toolFormat = engine.strictToolFormat, reasonsBeforeCall = engine.reasonsBeforeCall)
      def ask(messages: ujson.Value, think: Boolean): ujson.Value =
        val body = ujson.Obj("messages" -> messages, "tools" -> ujson.Arr(weather), "temperature" -> 0, "max_tokens" -> 768, "think" -> think,
          "response_format" -> ujson.Obj("type" -> "json_schema", "json_schema" -> ujson.Obj("name" -> "weather", "schema" -> schema)))
        val req = parser.parse(ujson.writeToByteArray(body), chat = true).ok.request
        ChatEvents.answered(req, engine.complete(req)().ok, engine.reader).ok
      // Granite starts a call with a line break, which a turn held to a schema allows. The question below is kept from
      // a measurement made when the turn refused one: asked as the others are, the call led by 0.34 (exact; fast: 0.31
      // on an RTX 4080, 0.08 on an RTX A4000, -0.04 on an RTX PRO 4000), which rounding decides. Asked like this it led
      // by 6.0 (exact) and 6.7 (fast). The others' lead with the first question was 5.7 or more. llama.cpp gives
      // Granite 0.9 and 6.0 for the two questions.
      val asked = if model == "granite4.2:3b" then "Call get_weather for Paris, then answer in JSON."
        else "What is the weather in Paris now? Use the tool, then answer in JSON."
      val question = ujson.Obj("role" -> "user", "content" -> asked)
      for think <- Seq(false, true) do
        val first = ask(ujson.Arr(question), think)
        assertEquals(first("finish_reason").str, "tool_calls", first)
        val call = first("message")("tool_calls")(0)
        assert(ujson.read(call("function")("arguments").str)("city").str.contains("Paris"), first)
        val result = ujson.Obj("role" -> "tool", "tool_call_id" -> call("id"), "content" -> """{"city":"Paris","celsius":18.5,"sky":"sunny"}""")
        // After thinking, qwen3:1.7b mostly calls the tool again though it has the result (30 of 30 requests on six starts).
        if !think || model != "qwen3:1.7b" then
          val second = ask(ujson.Arr(question, first("message"), result), think)
          assertEquals(second("finish_reason").str, "stop", second)
          assertEquals(ujson.read(second("message")("content").str), ujson.read("""{"city":"Paris","celsius":18.5,"sky":"sunny"}"""), second)
    }
  }

  private class Events:
    val data = ArrayBuffer.empty[String]
    def events = data.filter(_ != "[DONE]").map(ujson.read(_))
    def choices = events.flatMap(_("choices").arr)
    def calls = choices.flatMap(_("delta").obj.get("tool_calls").toSeq.flatMap(_.arr))
    def content = choices.flatMap(_("delta").obj.get("content")).map(_.str).mkString
    def finish = choices.last("finish_reason").str
    def args = calls.map(_("function")("arguments").str).mkString

    def run(parsed: Parsed, template: ChatTemplate, chunks: Seq[String], reason: FinishReason = FinishReason.Stop)(after: String => Unit = _ => ()): Unit =
      ChatEvents.streamEvents(parsed, ChatEvents.Reply("test", chat = true), reader(template), event => { data += event; after(event) }) { feed =>
        chunks.foreach(s => feed(SampledText(s)))
        Right(completed(chunks.mkString, reason))
      }

  test("auto validates every offered strict schema and binds it to its own name before streaming") {
    for fields <- Seq(Seq.empty, Seq("tool_choice" -> ujson.Str("auto"))) do
      val req = request(candidates, true, fields*).toOption.get.request
      assertEquals(req.autoTools.keys.toSeq, Seq("lookup", "lookup_gate"))
      assertEquals(req.prompt, Prompt.Chat(Seq(scallama.tokenizer.Message(scallama.tokenizer.Role.User, "Look it up")),
        tools = candidates.arr.toVector, choice = ToolChoice.Auto))
      assertEquals(req.strictTool, None)
      assertEquals(req.grammar, None)
      val bytes = ujson.Obj("city" -> literal).render().getBytes(UTF_8)
      assert(req.autoTools("lookup").start.step(bytes).exists(_.complete))
      assert(req.autoTools("lookup_gate").start.step(bytes).isEmpty)

    val mixed = ujson.Arr(candidates(0), tool("free", "flight", "AZ123", strict = false))
    assert(request(mixed).toOption.get.request.autoTools("free").start.step("""{"any":[false,3]}""".getBytes(UTF_8)).exists(_.complete))
    val badSchema = candidates
    badSchema(1)("function")("parameters")("properties")("flight")("pattern") = ".*"
    val badFlag = candidates
    badFlag(1)("function")("strict") = "yes"
    for bad <- Seq(badSchema, badFlag, ujson.Arr(candidates(0), candidates(0)), ujson.Arr(candidates(0), tool("bad name", "q", "x"))) do
      assertEquals(request(bad).left.toOption.map(_.status), Some(400))
    assert(request(candidates, false).isLeft)
    for (key, value) <- Seq("stop" -> ujson.Str("x"), "video_parts" -> ujson.True,
      "modalities" -> ujson.Arr("audio"), "response_format" -> ujson.Obj("type" -> "json_object")) do
      assert(request(candidates, true, key -> value).isLeft)
    assert(request(candidates, true, "tool_choice" -> ujson.Str("required")).isLeft)
    assert(request(candidates, true, "tool_choice" -> ujson.Str("none")).toOption.get.request.autoTools.isEmpty)
  }

  test("either candidate streams one header and the same raw arguments as the whole answer") {
    val parsed = request(candidates).toOption.get
    for family <- families; (name, args) <- Seq("lookup" -> ujson.Obj("city" -> literal).render(indent = 2), "lookup_gate" -> """{ "flight": "AZ123" }""") do
      val text = envelope(family, name, args)
      val stream = Events()
      stream.run(parsed, family, text.grouped(1).toVector)()
      assertEquals(stream.finish, "tool_calls")
      assertEquals(stream.data.last, "[DONE]")
      assert(stream.events.last("choices").arr.isEmpty)
      assertEquals(stream.events.last("usage")("completion_tokens").num, 8.0)
      assertEquals(stream.calls.flatMap(_.obj.get("id")).size, 1)
      assertEquals(stream.calls.flatMap(_("function").obj.get("name")).map(_.str).toList, List(name))
      assert(stream.calls.forall(_("index").num == 0))
      assertEquals(stream.args, args)
      assertEquals(stream.content, "")
      val plain = ChatEvents.answerChoice(parsed.request, completed(text, FinishReason.Stop), reader(family))
      assertEquals(plain("finish_reason").str, "tool_calls")
      assertEquals(plain("message")("tool_calls")(0)("function")("arguments").str, args)
      assert(plain("message")("content").isNull)
  }

  test("beside tools an answer held to a schema is content, whole and streamed, and a call is a call") {
    val parsed = parse(RequestParser("test", true, false, false, toolFormat = StrictToolFormat.QwenJson), candidates,
      "response_format" -> ujson.Obj("type" -> "json_object")).toOption.get
    val family = ChatTemplate.Qwen3
    for (text, call) <- Seq("""{"note":"a <b> {\"name\":1}"}""" -> false, envelope(family, "lookup_gate", """{ "flight": "AZ123" }""") -> true) do
      val stream = Events()
      stream.run(parsed, family, text.grouped(1).toVector)()
      val plain = ChatEvents.answerChoice(parsed.request, completed(text, FinishReason.Stop), reader(family))
      assertEquals(stream.finish, if call then "tool_calls" else "stop")
      assertEquals(plain("finish_reason").str, stream.finish)
      assertEquals(stream.content, if call then "" else text)
      assertEquals(plain("message")("content"), if call then ujson.Null else ujson.Str(text))
      assertEquals(stream.args, if call then """{ "flight": "AZ123" }""" else "")
  }

  test("ordinary text is forwarded before generation ends and never becomes a tool") {
    val parsed = request(candidates).toOption.get
    for family <- families do
      val chunks = Seq("Hello", " there.")
      val stream = Events()
      ChatEvents.streamEvents(parsed, ChatEvents.Reply("test", true), reader(family), data => stream.data += data) { feed =>
        feed(SampledText(chunks.head))
        assertEquals(stream.content, "Hello")
        feed(SampledText(chunks.last))
        Right(completed(chunks.mkString, FinishReason.Stop))
      }
      assertEquals(stream.content, chunks.mkString)
      assertEquals(stream.finish, "stop")
      assert(stream.calls.isEmpty)
    for text <- Seq("""{"year":2026,"name":"lookup","parameters":{}}""", """{"year":1}; {"name":"lookup","parameters":{}}""",
      "{\"" + '\\' + """u006eame":"lookup","parameters":{}}""", """hello <think>hi</think>{"name":"lookup","parameters":{}}""", " { \"na") do
      val stream = Events()
      stream.run(parsed, ChatTemplate.Llama3, text.grouped(1).toVector)()
      assertEquals(stream.content, text)
      assert(stream.calls.isEmpty)
      assertEquals(stream.finish, "stop")
  }

  private val coder = ChatTemplate.select("qwen3moe", _ => true, Some("<function=f> <parameter=p>")).get
  private val coderParser = RequestParser("coder", true, false, false, toolFormat = StrictToolFormat.CoderXml)
  private val named = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "lookup"))

  private val qwen = ChatTemplate.Qwen3
  private val firstArgs = """{"city":"Paris"}"""
  private val nextArgs = """{"city":"Bern"}"""
  private val firstCall = envelope(qwen, "lookup", firstArgs)
  private val nextCall = envelope(qwen, "lookup", nextArgs)
  // Its argument object is complete. Only the reader knows the envelope never closed.
  private val unclosed = nextCall.stripSuffix("</tool_call>")

  for choice <- Seq(ujson.Str("required"), named) do
    val label = if choice == named then "named" else "required"
    val opening = qwen.toolSyntax.get.opening(Option.when(choice == named)("lookup"))
    val offered = ujson.Arr(tool("lookup", "city", "Paris", strict = false), tool("gate", "flight", "AZ123", strict = false))
    // A custom stop leaves these ordinary calls to the native reader.
    val parsed = request(offered, true, "tool_choice" -> choice, "stop" -> ujson.Str("END")).toOption.get
    def result(calls: String, reason: FinishReason) = completed(calls.stripPrefix(opening), reason)
    def stream(calls: String, reason: FinishReason) =
      val events = Events()
      events.run(parsed, qwen, calls.stripPrefix(opening).grouped(5).toVector, reason)()
      events

    for (scenario, ending, reason, expectedFinish, expectedArgs) <- Seq(
      ("an unclosed second call", unclosed, FinishReason.Stop, "tool_calls", List(firstArgs)),
      ("a length cutoff", unclosed, FinishReason.Length, "length", List(firstArgs, nextArgs)),
      ("two complete calls", nextCall, FinishReason.Stop, "tool_calls", List(firstArgs, nextArgs))) do
      test(s"a whole $label turn with $scenario finishes with $expectedFinish") {
        val answer = ChatEvents.answered(parsed.request, result(firstCall + ending, reason), reader(qwen))
        assert(answer.isRight, answer)
        val whole = answer.toOption.get
        assertEquals(whole("finish_reason").str, expectedFinish)
        val functions = whole("message")("tool_calls").arr.map(_("function")).toList
        assertEquals(functions.map(_("name").str), expectedArgs.map(_ => "lookup"))
        assertEquals(functions.map(_("arguments").str), expectedArgs)
      }

      test(s"a streamed $label turn with $scenario finishes with $expectedFinish") {
        val events = stream(firstCall + ending, reason)
        assertEquals(events.data.last, "[DONE]")
        assertEquals(events.finish, expectedFinish)
        val starts = events.calls.filter(_.obj.contains("id"))
        assertEquals(starts.map(_("index").num.toInt).toList, expectedArgs.indices.toList)
        assertEquals(starts.map(_("function")("name").str).toList, expectedArgs.map(_ => "lookup"))
        assertEquals(events.calls.groupBy(_("index").num).toList.sortBy(_._1).map { (_, parts) =>
          parts.map(_("function")("arguments").str).mkString
        }, expectedArgs)
      }

    test(s"an unclosed $label call alone ends in tool_call_missing") {
      val refusal = ChatEvents.answered(parsed.request, result(unclosed, FinishReason.Stop), reader(qwen)).left.toOption.get
      assertEquals((refusal.status, refusal.code), (500, "tool_call_missing"))
      val events = stream(unclosed, FinishReason.Stop)
      assertEquals(ujson.read(events.data.last)("error")("code").str, "tool_call_missing")
      assert(!events.data.contains("[DONE]"))
      assert(events.events.init.flatMap(_("choices").arr).forall(_("finish_reason").isNull))
    }

  test("a parallel required turn keeps a buffered call after a rejected envelope") {
    val offered = ujson.Arr(tool("lookup", "city", "Paris", strict = false), tool("gate", "flight", "AZ123", strict = false))
    val parsed = request(offered, true, "tool_choice" -> ujson.Str("required"), "parallel_tool_calls" -> ujson.True).toOption.get
    val invalid = envelope(qwen, "lookup", """{"city":}""")
    val buffered = """<tool_call>{"arguments":{},"name":"gate"}</tool_call>"""
    val text = (invalid + buffered).stripPrefix(qwen.toolSyntax.get.opening(None))
    val whole = ChatEvents.answered(parsed.request, completed(text, FinishReason.Stop), reader(qwen)).toOption.get
    assertEquals(whole("finish_reason").str, "tool_calls")
    val expected = ujson.Obj("name" -> "gate", "arguments" -> "{}")
    assertEquals(whole("message")("tool_calls").arr.map(_("function")).toList, List[ujson.Value](expected))
    val events = Events()
    events.run(parsed, qwen, text.grouped(1).toVector)()
    assertEquals(events.finish, "tool_calls")
    assertEquals(events.calls.map(_("index").num.toInt).toList, List(0))
    assertEquals(events.calls.map(_("function")).toList, List[ujson.Value](expected))
  }

  test("parallel calls keep independent IDs, indices and argument fragments in both HTTP paths") {
    val offered = ujson.Arr(tool("lookup", "city", "Zürich"), tool("gate", "flight", "AZ123"))
    val expected = List(ujson.Obj("city" -> "Zürich"), ujson.Obj("flight" -> "AZ123"))
    for family <- Seq(ChatTemplate.Qwen3, coder, ChatTemplate.Granite4, ChatTemplate.Gemma4) do
      val parser = RequestParser("test", true, false, false, toolFormat = StrictToolFormat.from(family))
      val syntax = family.toolSyntax.get
      def call(name: String, key: String, value: String): String =
        val start = syntax.opening(Some(name))
        if family == ChatTemplate.Qwen3 then envelope(family, name, ujson.Obj(key -> value).render())
        else if family == ChatTemplate.Gemma4 then start + key + ":<|\"|>" + value + "<|\"|>}<tool_call|>"
        else start + s"<parameter=$key>\n$value\n</parameter>\n</function>\n</tool_call>"
      val first = call("lookup", "city", "Zürich")
      val second = call("gate", "flight", "AZ123")
      for choice <- Seq("auto", "required") do
        val parsed = parse(parser, offered, "parallel_tool_calls" -> ujson.True, "tool_choice" -> ujson.Str(choice)).toOption.get
        val prefix = if choice == "required" then syntax.opening(None) else ""
        val body = first.stripPrefix(prefix) + "\n" + second
        val stream = Events()
        stream.run(parsed, family, body.grouped(1).toVector)()
        val whole = ChatEvents.answerChoice(parsed.request, completed(body, FinishReason.Stop), reader(family))
        assertEquals(whole("finish_reason").str, "tool_calls")
        val calls = whole("message")("tool_calls").arr
        assertEquals(calls.map(_("id").str).distinct.size, 2)
        val starts = stream.calls.filter(_.obj.contains("id")).toList
        assertEquals(starts.map(_("index").num.toInt), List(0, 1))
        assertEquals(starts.map(_("id").str).distinct.size, 2)
        assertEquals(starts.map(_("function")("name").str), List("lookup", "gate"))
        for index <- expected.indices do
          val pieces = stream.calls.filter(_("index").num == index)
          val args = pieces.map(_("function")("arguments").str).mkString
          assertEquals(args, calls(index)("function")("arguments").str)
          assertEquals(ujson.read(args), expected(index): ujson.Value)
        assertEquals(stream.finish, "tool_calls")
        assertEquals(stream.content, "")

        for tail <- Seq("", "\n" + syntax.markers.get.open.take(4), "\n" + second.take(second.indexOf("AZ123") + 2)) do
          val cut = first.stripPrefix(prefix) + tail
          val limited = Events()
          limited.run(parsed, family, cut.grouped(2).toVector, FinishReason.Length)()
          val buffered = ChatEvents.answerChoice(parsed.request, completed(cut, FinishReason.Length), reader(family))
          assertEquals(limited.finish, "length")
          assertEquals(buffered("finish_reason").str, "length")
          assertEquals(limited.content, "")
          assert(buffered("message")("content").isNull)
          assertEquals(limited.calls.filter(_("index").num == 0).map(_("function")("arguments").str).mkString,
            buffered("message")("tool_calls")(0)("function")("arguments").str)
  }

  test("named strict calls reject ambiguous schemas regardless of declaration order") {
    val strict = tool("lookup", "city", "Paris")
    val ordinary = tool("lookup", "key", "x", strict = false)
    for p <- Seq(coderParser, RequestParser("json", true, false, false, toolFormat = StrictToolFormat.LlamaJson)) do
      for offered <- Seq(ujson.Arr(strict, ordinary), ujson.Arr(ordinary, strict)) do
        assertEquals(parse(p, offered, "tool_choice" -> named).left.toOption.map(_.status), Some(400))
      val legacy = parse(p, ujson.Arr(ordinary, ordinary), "tool_choice" -> named).toOption.get
      assert(!legacy.request.constrainedNativeTools && legacy.request.grammar.isEmpty)
  }

  test("Coder collects and streams typed arguments from automatic, named and single-required calls") {
    val fn = tool("lookup", "city", "Zürich")
    val spec = fn("function")("parameters")
    spec("properties")("days") = ujson.Obj("type" -> "array", "items" -> ujson.Obj("type" -> "integer"))
    spec("required").arr += ujson.Str("days")
    val prefill = coder.toolSyntax.get.opening(Some("lookup"))
    val members = "<parameter=city>\nZürich\n</parameter>\n<parameter=days>\n[1,2]\n</parameter>\n</function>\n</tool_call>"
    for choice <- Seq(ujson.Str("auto"), named, ujson.Str("required")) do
      val offered = if choice == ujson.Str("required") then ujson.Arr(fn) else ujson.Arr(fn, tool("other", "flight", "AZ123"))
      val parsed = parse(coderParser, offered, "tool_choice" -> choice).toOption.get
      val body = if choice == ujson.Str("auto") then prefill + members else members
      val result = completed(body, FinishReason.Stop)
      val whole = ChatEvents.answerChoice(parsed.request, result, reader(coder))
      val stream = Events()
      stream.run(parsed, coder, body.grouped(1).toVector)()
      assertEquals(whole("finish_reason").str, "tool_calls")
      assertEquals(stream.finish, "tool_calls")
      assertEquals(stream.calls.count(_.obj.contains("id")), 1)
      assertEquals(stream.calls.head("function")("name").str, "lookup")
      assert(stream.calls.forall(_("index").num == 0))
      assertEquals(stream.args, whole("message")("tool_calls")(0)("function")("arguments").str)
      assertEquals(ujson.read(stream.args), ujson.Obj("city" -> "Zürich", "days" -> ujson.Arr(1, 2)): ujson.Value)
      assertEquals(stream.content, "")
      assertEquals(stream.data.last, "[DONE]")

      val cut = body.take(body.indexOf("Zürich") + 2)
      val limited = Events()
      limited.run(parsed, coder, Seq(cut), FinishReason.Length)()
      assertEquals(limited.finish, "length")
      val partial = ChatEvents.answerChoice(parsed.request, completed(cut, FinishReason.Length), reader(coder))
      assertEquals(partial("finish_reason").str, "length")
      assertEquals(limited.args, partial("message")("tool_calls")(0)("function")("arguments").str)
  }

  test("Coder refuses an unrepresentable strict schema at admission and keeps ordinary chat available") {
    for choice <- Seq(ujson.Str("auto"), named, ujson.Str("required")) do
      val bad = tool("lookup", "city", "fine")
      bad("function")("parameters")("properties")("city")("pattern") = ".*"
      assertEquals(parse(coderParser, ujson.Arr(bad), "tool_choice" -> choice).left.toOption.map(_.status), Some(400))
    val offered = ujson.Arr(tool("lookup", "city", "Paris"), tool("ordinary", "key", "x", strict = false))
    val automatic = parse(coderParser, offered).toOption.get
    for text <- Seq("Hello!", "Your gate is A12.\n<tool_call>\n") do
      val stream = Events()
      stream.run(automatic, coder, text.grouped(2).toVector)()
      assertEquals(stream.finish, "stop")
      assert(stream.calls.isEmpty)
      assertEquals(stream.content.strip(), text.takeWhile(_ != '<').strip())
    assert(parse(coderParser, offered, "stop" -> ujson.Str("END")).isLeft)
    assert(parse(coderParser, offered, "tool_choice" -> ujson.Str("none")).toOption.get.request.coderTools.isEmpty)
  }

  test("strict auto keeps native call history and encodes Llama ipython results as JSON strings") {
    val turns = Seq(Message(Role.User, "Find the code."), Message(Role.Assistant, "", Seq(ToolCall("lookup", ujson.Obj("city" -> "Paris")))),
      Message(Role.Tool, "4837"))
    val tools = candidates.arr.toVector
    val llama = ChatTemplate.Llama3
    val original = llama.render(turns, false, tools)
    val automatic = llama.renderAutomaticParts(turns, false, tools, stableHistory = false).text
    val question = turns.head.content
    val user = "<|start_header_id|>user<|end_header_id|>\n\n"
    assert(automatic.indexOf("lookup") < automatic.indexOf(user))
    assert(automatic.contains(user + question))
    assertEquals(automatic.substring(automatic.indexOf(question)), original.substring(original.indexOf(question)))
    assert(automatic.contains("use the result to answer the user in plain text"))
    assert(original.contains("please respond with a JSON for a function call"))
    assertEquals(ChatTemplate.Qwen3.renderAutomaticParts(turns, false, tools, false).text, ChatTemplate.Qwen3.render(turns, false, tools))
  }

  test("a result turn keeps both candidates available when another lookup is needed") {
    val history = ujson.Arr(
      ujson.Obj("role" -> "user", "content" -> "Find my booking and then its gate."),
      ujson.Obj("role" -> "assistant", "content" -> ujson.Null, "tool_calls" -> ujson.Arr(ujson.Obj(
        "id" -> "call_first", "type" -> "function", "function" -> ujson.Obj("name" -> "lookup", "arguments" -> """{"city":"Paris"}""")))),
      ujson.Obj("role" -> "tool", "tool_call_id" -> "call_first", "content" -> """{"flight":"AZ123"}"""),
    )
    val parsed = request(candidates, true, "messages" -> history).toOption.get
    assertEquals(parsed.request.autoTools.keySet, Set("lookup", "lookup_gate"))
    for family <- families do
      val stream = Events()
      stream.run(parsed, family, Seq(envelope(family, "lookup_gate", """{"flight":"AZ123"}""")))()
      assertEquals(stream.calls.head("function")("name").str, "lookup_gate")
      assertEquals(stream.finish, "tool_calls")
  }

  test("a leading reasoning block can precede a call and tool syntax inside reasoning remains literal") {
    val parsed = request(candidates).toOption.get
    for family <- families do
      val raw = "<think>try <tool_call> later</think>" + envelope(family, "lookup_gate", """{"flight":"AZ123"}""")
      val stream = Events()
      stream.run(parsed, family, raw.grouped(1).toVector)()
      assertEquals(stream.finish, "tool_calls")
      assertEquals(stream.choices.flatMap(_("delta").obj.get("reasoning_content")).map(_.str).mkString, "try <tool_call> later")
      assertEquals(stream.calls.head("function")("name").str, "lookup_gate")
  }

  test("a canceled argument stream unwinds immediately and a retry starts with a fresh ID and index") {
    val parsed = request(candidates).toOption.get
    for family <- families do
      val args = ujson.Obj("city" -> literal).render()
      val text = envelope(family, "lookup", args)
      val canceled = Events()
      intercept[IOException] {
        canceled.run(parsed, family, text.grouped(2).toVector) { _ =>
          if canceled.args == "{" then throw IOException("client closed the SSE stream")
        }
      }
      assertEquals(canceled.calls.count(_.obj.contains("id")), 1)
      assert(!canceled.data.contains("[DONE]"))
      assert(canceled.choices.forall(_("finish_reason").isNull))
      val retry = Events()
      retry.run(parsed, family, text.grouped(3).toVector)()
      assertEquals(retry.finish, "tool_calls")
      assertEquals(retry.args, args)
      assertEquals(retry.calls.head("index").num, 0.0)
      assert(retry.calls.head("id") != canceled.calls.head("id"))
      val cut = text.take(text.indexOf(args) + 3)
      val limited = Events()
      limited.run(parsed, family, Seq(cut), FinishReason.Length)()
      assertEquals(limited.finish, "length")
      assertEquals(limited.args, args.take(3))
      val plain = ChatEvents.answerChoice(parsed.request, completed(cut, FinishReason.Length), reader(family))
      assertEquals(plain("finish_reason").str, "length")
      assertEquals(plain("message")("tool_calls")(0)("function")("arguments").str, limited.args)
  }
