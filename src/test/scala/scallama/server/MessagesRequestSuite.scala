package scallama.server

import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import scallama.{CompletionRequest, CompletionResult, FinishReason, Prompt, Rejection, StrictToolFormat}
import scallama.sampling.SamplingParams
import scallama.tokenizer.{ChatTemplate, ReasoningEffort, ResponseReader, Role, ToolChoice}
import scallama.tokenizer.templates.Harmony

class MessagesRequestSuite extends munit.FunSuite:
  private val caps = AgentHistory.Capabilities(images = false, template = None)
  private val gptCaps = AgentHistory.Capabilities(images = false, template = Some(Harmony.fromTemplate(None)))

  private def parser(format: StrictToolFormat = StrictToolFormat.Unsupported, thinksUnasked: Boolean = false,
      images: Boolean = false): RequestParser =
    RequestParser("test", true, images, false, toolFormat = format, thinksUnasked = thinksUnasked)

  private def parse(obj: ujson.Obj, p: RequestParser = parser(), capabilities: AgentHistory.Capabilities = caps): Either[HttpError, MessagesRequest.ParsedRequest] =
    MessagesRequest.parse(obj.render().getBytes(UTF_8), p, capabilities)

  private def asChat(reading: MessagesRequest.ParsedRequest): Prompt.Chat = reading.parsed.request.prompt match
    case chat: Prompt.Chat => chat
    case other => fail(s"expected a chat prompt, got $other")

  private def recording(name: String): ujson.Obj =
    val path = Path.of("src/test/resources/agent-requests/claude-code", name)
    ujson.read(Files.readString(path))("body").obj

  private def body(fields: (String, ujson.Value)*): ujson.Obj =
    ujson.Obj.from(Seq("model" -> ujson.Str("test"), "messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "hi"))) ++ fields)

  private def tool(name: String, extra: (String, ujson.Value)*): ujson.Value =
    ujson.Obj.from(Seq[(String, ujson.Value)](
      "name" -> ujson.Str(name), "description" -> ujson.Str(s"the $name tool"),
      "input_schema" -> ujson.Obj("type" -> "object", "properties" -> ujson.Obj("q" -> ujson.Obj("type" -> "string")))) ++ extra)

  private def functionNames(chat: Prompt.Chat): Seq[String] =
    chat.tools.flatMap(_.objOpt.flatMap(_.get("function")).flatMap(_.objOpt).flatMap(_.get("name")).flatMap(_.strOpt))

  test("a Claude Code first request keeps the system prompt, joined text blocks, thinking and deferred tools") {
    val reading = parse(recording("first.json"), capabilities = gptCaps).fold(error => fail(error.message), identity)
    val chat = asChat(reading)
    assertEquals(reading.display, Some("updates"))
    assert(chat.thinking)
    assertEquals(chat.reasoningEffort, Some(ReasoningEffort.High))
    assertEquals(reading.parsed.request.maxTokens, 32000)
    assert(reading.parsed.stream)
    assertEquals(chat.messages.map(_.role), Seq(Role.System, Role.User, Role.System))
    assert(!chat.messages.head.content.contains("x-anthropic-billing-header"))
    assert(chat.messages.head.content.contains("filler"))
    assert(chat.messages(1).content.endsWith("What does sums.py do?"))
    assert(chat.messages(1).content.contains("\n\n"))
    assertEquals(functionNames(chat).contains("DeferredToolPlaceholder"), false)
    assertEquals(functionNames(chat).size, 11)
    val read = chat.tools.flatMap(_.objOpt.flatMap(_.get("function")).flatMap(_.objOpt)).find(_("name").str == "Read").get
    assertEquals(read("parameters")("type").str, "object")
  }

  test("a second turn keeps thinking, tool calls, results by id and late system messages") {
    val reading = parse(recording("second-turn.json"), capabilities = gptCaps).fold(error => fail(error.message), identity)
    val chat = asChat(reading)
    assertEquals(chat.messages.map(_.role), Seq(Role.System, Role.User, Role.System, Role.Assistant, Role.Tool, Role.Assistant, Role.User))
    val first = chat.messages(3)
    assertEquals(first.reasoning, Some("The user wants the file explained, so I read it."))
    assertEquals(first.content, "")
    assertEquals(first.toolCalls.map(_.name), Seq("Read"))
    assertEquals(first.toolCalls.head.arguments, ujson.Obj("file_path" -> "/project/sums.py"))
    val result = chat.messages(4)
    val rawResult = recording("second-turn.json")("messages")(3)("content")(0)("content").str
    assertEquals(result.content, rawResult)
    val second = chat.messages(5)
    assertEquals(second.reasoning, Some("It subtracts, though it is named add."))
    assertEquals(second.content, "It subtracts.")
  }

  test("a deferred tool is written behind the others once the conversation has loaded it, and not before") {
    def names(request: ujson.Obj) =
      functionNames(asChat(parse(request, capabilities = caps).fold(error => fail(error.message), identity)))
    val loaded = recording("tool-loaded.json")
    val before = recording("tool-loaded.json")
    before("messages") = ujson.Arr.from(before("messages").arr.take(1))
    assertEquals(names(loaded), names(before) :+ "CronList")
    assertEquals((names(before).size, names(before).contains("DeferredToolPlaceholder")), (11, false))
    val chat = asChat(parse(loaded, capabilities = caps).fold(error => fail(error.message), identity))
    assertEquals(chat.messages.find(_.role == Role.Tool).get.content, "CronList is loaded and can be called now.")
  }

  test("a call of a deferred tool is read by the types its definition declares") {
    val note = ujson.Obj("name" -> "Note", "defer_loading" -> true, "input_schema" -> ujson.Obj("type" -> "object",
      "properties" -> ujson.Obj("id" -> ujson.Obj("type" -> "string"))))
    val reading = parse(body("tools" -> ujson.Arr(tool("Read"), note))).fold(error => fail(error.message), identity)
    val written = CompletionResult("<tool_call>\n<function=Note>\n<parameter=id>\n5\n</parameter>\n</function>\n</tool_call>", FinishReason.Stop, 1, 0, 1, 0, 0)
    val reader = reading.reader(chat => ResponseReader(ChatTemplate.Qwen35, false, chat.tools))
    val whole = AnswerStream.answer(MessagesEvents.Writer(MessagesEvents.Reply("test", None, 0)), reading.parsed.request, reader)(_ => Right(written))
      .fold(error => fail(error.message), identity)
    assertEquals(whole("content")(0)("input"), ujson.Obj("id" -> "5"))
  }

  test("server-run tools are dropped beside functions and refused alone or named by tool_choice") {
    val search = parse(recording("search.json")).left.toOption.get
    assertEquals((search.status, search.code), (400, "invalid_request"))
    val withFunction = parse(body("tools" -> ujson.Arr(tool("Read"), ujson.Obj("type" -> "web_search_20250305", "name" -> "web_search"))))
    assertEquals(functionNames(asChat(withFunction.fold(error => fail(error.message), identity))), Seq("Read"))
    val named = parse(body(
      "tools" -> ujson.Arr(tool("Read"), ujson.Obj("type" -> "web_search_20250305", "name" -> "web_search")),
      "tool_choice" -> ujson.Obj("type" -> "tool", "name" -> "web_search")))
    assertEquals(named.left.toOption.map(_.status), Some(400))
    for kind <- Seq("bash_20250124", "text_editor_20250124", "memory_20250818") do
      val refused = parse(body("tools" -> ujson.Arr(ujson.Obj("type" -> kind, "name" -> kind))))
      assertEquals(refused.left.toOption.map(_.status), Some(400), kind)
  }

  test("request fields become chat fields and a response schema keeps one reader") {
    val reasoning = parse(body("thinking" -> ujson.Obj("type" -> "disabled", "budget_tokens" -> 1000, "display" -> "omitted")))
    assertEquals(asChat(reasoning.fold(error => fail(error.message), identity)).thinking, false)
    for (kind, expected) <- Seq("enabled" -> true, "adaptive" -> true, "between_tools" -> true) do
      assertEquals(asChat(parse(body("thinking" -> ujson.Obj("type" -> kind))).fold(error => fail(error.message), identity)).thinking, expected, kind)
    assert(parse(body("thinking" -> ujson.Obj("type" -> "other"))).isLeft)

    for (effort, expected) <- Seq("minimal" -> ReasoningEffort.Low, "low" -> ReasoningEffort.Low,
        "medium" -> ReasoningEffort.Medium, "high" -> ReasoningEffort.High, "xhigh" -> ReasoningEffort.Max, "max" -> ReasoningEffort.Max) do
      val got = asChat(parse(body("output_config" -> ujson.Obj("effort" -> effort))).fold(error => fail(error.message), identity))
      assertEquals(got.reasoningEffort, Some(expected), effort)

    val schema = ujson.Obj("type" -> "json_schema", "schema" -> ujson.Obj("type" -> "object", "properties" -> ujson.Obj()))
    val formatted = parse(body("output_config" -> ujson.Obj("effort" -> "high", "format" -> schema))).fold(error => fail(error.message), identity)
    assertEquals(asChat(formatted).thinking, false)
    assert(formatted.parsed.request.grammar.isDefined)
    assertEquals(asChat(formatted).reasoningEffort, Some(ReasoningEffort.High))

    val chosen = parse(body("tools" -> ujson.Arr(tool("Read"), tool("Write")), "tool_choice" -> ujson.Obj("type" -> "any", "disable_parallel_tool_use" -> true)), parser(StrictToolFormat.QwenJson)).fold(error => fail(error.message), identity)
    assertEquals(asChat(chosen).choice, ToolChoice.Required)
    val named = parse(body("tools" -> ujson.Arr(tool("Read")), "tool_choice" -> ujson.Obj("type" -> "tool", "name" -> "Read"))).fold(error => fail(error.message), identity)
    assertEquals(asChat(named).choice, ToolChoice.Function("Read"))
    val none = parse(body("tools" -> ujson.Arr(tool("Read")), "tool_choice" -> ujson.Obj("type" -> "none"))).fold(error => fail(error.message), identity)
    assertEquals((asChat(none).tools.size, asChat(none).choice), (1, ToolChoice.Never))

    val strictTools = ujson.Arr(tool("Read", "strict" -> ujson.True), tool("Write", "strict" -> ujson.True))
    val parallel = parse(body("tools" -> strictTools, "tool_choice" -> ujson.Obj("type" -> "any")), parser(StrictToolFormat.QwenJson)).fold(error => fail(error.message), identity)
    assertEquals(asChat(parallel).choice, ToolChoice.Required)
    assert(parallel.parsed.request.parallelToolCalls && parallel.parsed.request.constrainedNativeTools)
    val serial = parse(body("tools" -> strictTools, "tool_choice" -> ujson.Obj("type" -> "any", "disable_parallel_tool_use" -> true)), parser(StrictToolFormat.QwenJson)).fold(error => fail(error.message), identity)
    assert(!serial.parsed.request.parallelToolCalls && serial.parsed.request.constrainedNativeTools)

    val jsonFormat = parse(body("output_config" -> ujson.Obj("format" -> ujson.Obj("type" -> "json_object"))), parser(thinksUnasked = true)).fold(error => fail(error.message), identity)
    assertEquals(asChat(jsonFormat).thinking, false)
    val thinkingFormat = parse(body("thinking" -> ujson.Obj("type" -> "enabled"), "output_config" -> ujson.Obj("format" -> ujson.Obj("type" -> "json_object"))), parser(thinksUnasked = true)).fold(error => fail(error.message), identity)
    assertEquals(asChat(thinkingFormat).thinking, false)
    val thinkingTools = parse(body("thinking" -> ujson.Obj("type" -> "enabled"), "tools" -> ujson.Arr(tool("Read")), "output_config" -> ujson.Obj("format" -> ujson.Obj("type" -> "json_object"))), parser(StrictToolFormat.QwenJson)).fold(error => fail(error.message), identity)
    assert(asChat(thinkingTools).tools.nonEmpty)
    assertEquals(asChat(thinkingTools).thinking, false)

    assertEquals(parse(body("max_tokens" -> ujson.Num(0))).left.toOption.map(_.status), Some(400))
    assertEquals(parse(body("max_tokens" -> ujson.Num(32000))).toOption.get.parsed.request.maxTokens, 32000)
    val sampling = parse(body("temperature" -> ujson.Num(0.5), "top_p" -> ujson.Num(0.8), "top_k" -> ujson.Num(20), "stop_sequences" -> ujson.Arr("END"),
      "metadata" -> ujson.Obj("user_id" -> "x"), "cache_control" -> ujson.Obj("type" -> "ephemeral"), "store" -> true)).fold(error => fail(error.message), identity)
    assertEquals(sampling.parsed.request.sampling, SamplingParams(0.5f, 20, 0.8f))
    assertEquals(sampling.parsed.request.stop, Seq("END"))
    for name <- Seq("previous_response_id", "conversation", "prompt", "mcp_servers") do
      assertEquals(parse(body(name -> ujson.Str("x"))).left.toOption.map(_.status), Some(400), name)
    assert(parse(body("mcp_servers" -> ujson.Arr())).isRight)
    assertEquals(parse(body("mcp_servers" -> ujson.Arr(ujson.Obj("name" -> "m")))).left.toOption.map(_.status), Some(400))
  }

  test("messages blocks become chat messages: media, placeholders, errors and ordering") {
    val image = ujson.Obj("type" -> "image", "source" -> ujson.Obj("type" -> "base64", "media_type" -> "image/png", "data" -> "aGk="))
    val withImage = parse(body("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> ujson.Arr(image)))), parser(images = true), AgentHistory.Capabilities(images = true, template = None)).fold(error => fail(error.message), identity)
    assertEquals(asChat(withImage).messages.head.media.size, 1)
    val noImage = parse(body("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> ujson.Arr(image)))), parser(images = false), caps).fold(error => fail(error.message), identity)
    assertEquals(asChat(noImage).messages.head.content, AgentHistory.ImagePlaceholder)
    val document = ujson.Obj("type" -> "document", "source" -> ujson.Obj("type" -> "base64", "media_type" -> "application/pdf", "data" -> "aGk="))
    val pdf = parse(body("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> ujson.Arr(document))))).fold(error => fail(error.message), identity)
    assertEquals(asChat(pdf).messages.head.content, AgentHistory.DocumentPlaceholder)
    for source <- Seq(ujson.Obj("type" -> "url", "url" -> "https://example.test/a.png"), ujson.Obj("type" -> "file", "file_id" -> "f1")) do
      val refused = parse(body("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> ujson.Arr(ujson.Obj("type" -> "image", "source" -> source))))))
      assertEquals(refused.left.toOption.map(_.status), Some(400))

    val blocks = ujson.Arr(
      ujson.Obj("type" -> "text", "text" -> "one"),
      ujson.Obj("type" -> "text", "text" -> "two", "cache_control" -> ujson.Obj("type" -> "ephemeral")),
    )
    val joined = parse(body("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> blocks)))).fold(error => fail(error.message), identity)
    assertEquals(asChat(joined).messages.head.content, "one\n\ntwo")

    val call = ujson.Obj("type" -> "tool_use", "id" -> "t1", "name" -> "Read", "input" -> ujson.Arr(1))
    val result = ujson.Obj("type" -> "tool_result", "tool_use_id" -> "t1", "content" -> "bad", "is_error" -> true)
    val history = parse(body("messages" -> ujson.Arr(
      ujson.Obj("role" -> "assistant", "content" -> ujson.Arr(call)),
      ujson.Obj("role" -> "user", "content" -> ujson.Arr(result)),
    ))).fold(error => fail(error.message), identity)
    val assistant = asChat(history).messages.head
    assertEquals(assistant.toolCalls.head.arguments, ujson.Obj("unparsed" -> "[1]"))
    val tool = asChat(history).messages(1)
    assertEquals((tool.role, tool.content), (Role.Tool, "Error: bad"))

    def toolHistory(blocks: ujson.Value*): Either[HttpError, MessagesRequest.ParsedRequest] =
      parse(body("messages" -> ujson.Arr(
        ujson.Obj("role" -> "assistant", "content" -> ujson.Arr(call)),
        ujson.Obj("role" -> "user", "content" -> ujson.Arr(ujson.Obj("type" -> "tool_result", "tool_use_id" -> "t1", "content" -> ujson.Arr.from(blocks)))),
      )))
    val imageUrl = ujson.Obj("type" -> "image", "source" -> ujson.Obj("type" -> "url", "url" -> "https://example.test/a.png"))
    assertEquals(toolHistory(imageUrl).left.toOption.map(_.status), Some(400))
    val textDocument = ujson.Obj("type" -> "document", "source" -> ujson.Obj("type" -> "text", "media_type" -> "text/plain", "data" -> "plain words"))
    assertEquals(asChat(toolHistory(textDocument).fold(error => fail(error.message), identity)).messages(1).content, "plain words")
    val documentUrl = ujson.Obj("type" -> "document", "source" -> ujson.Obj("type" -> "url", "url" -> "https://example.test/a.txt"))
    assertEquals(toolHistory(documentUrl).left.toOption.map(_.status), Some(400))

    val gptAssistant = parse(body("messages" -> ujson.Arr(ujson.Obj("role" -> "assistant", "content" -> ujson.Arr(
      ujson.Obj("type" -> "thinking", "thinking" -> "why", "signature" -> "x"),
      ujson.Obj("type" -> "text", "text" -> "before"),
      ujson.Obj("type" -> "tool_use", "id" -> "t1", "name" -> "Read", "input" -> ujson.Obj()),
    )))), capabilities = gptCaps).fold(error => fail(error.message), identity)
    val gpt = asChat(gptAssistant).messages.head
    assertEquals(gpt.commentary, Some("before"))
    assertEquals(gpt.content, "")
    val plainAssistant = parse(body("messages" -> ujson.Arr(ujson.Obj("role" -> "assistant", "content" -> ujson.Arr(
      ujson.Obj("type" -> "thinking", "thinking" -> "why", "signature" -> "x"),
      ujson.Obj("type" -> "text", "text" -> "before"),
      ujson.Obj("type" -> "tool_use", "id" -> "t1", "name" -> "Read", "input" -> ujson.Obj()),
    )))), capabilities = caps).fold(error => fail(error.message), identity)
    assertEquals(asChat(plainAssistant).messages.head.content, "before")
    assertEquals(asChat(plainAssistant).messages.head.commentary, None)
  }

  test("results stand behind the turn that made their calls, wherever the client put them") {
    def text(words: String) = ujson.Obj("type" -> "text", "text" -> words)
    def use(id: String) = ujson.Obj("type" -> "tool_use", "id" -> id, "name" -> "Read", "input" -> ujson.Obj("file" -> id))
    def result(id: String) = ujson.Obj("type" -> "tool_result", "tool_use_id" -> id, "content" -> s"result $id")
    def roles(turns: (String, Seq[ujson.Value])*): Seq[(Role, String)] =
      val messages = turns.map((role, blocks) => ujson.Obj("role" -> role, "content" -> ujson.Arr.from(blocks)))
      asChat(parse(body("messages" -> ujson.Arr.from(messages))).fold(error => fail(error.message), identity)).messages.map(m => m.role -> m.content)
    // Text between two calls makes two messages of the turn, and one message brings both results.
    assertEquals(roles("assistant" -> Seq(text("a"), use("1"), text("b"), use("2")), "user" -> Seq(result("2"), result("1"), text("go on"))),
      Seq(Role.Assistant -> "a", Role.Tool -> "result 1", Role.Assistant -> "b", Role.Tool -> "result 2", Role.User -> "go on"))
    // A hook's message stands before the results.
    assertEquals(roles("assistant" -> Seq(use("1"), use("2")), "system" -> Seq(text("hook")), "user" -> Seq(result("1"), result("2"))),
      Seq(Role.Assistant -> "", Role.Tool -> "result 1", Role.Tool -> "result 2", Role.System -> "hook"))
    // A client that numbers its calls anew in each turn.
    assertEquals(roles("assistant" -> Seq(use("1")), "user" -> Seq(result("1"), text("next")), "assistant" -> Seq(use("1")), "user" -> Seq(result("1"))),
      Seq(Role.Assistant -> "", Role.Tool -> "result 1", Role.User -> "next", Role.Assistant -> "", Role.Tool -> "result 1"))
  }

  test("a tool_result whose call is not in the history becomes plain user text") {
    val result = ujson.Obj("type" -> "tool_result", "tool_use_id" -> "missing", "content" -> "answer")
    val chat = asChat(parse(body("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> ujson.Arr(result)))))
      .fold(error => fail(error.message), identity))
    assertEquals(chat.messages.map(_.role), Seq(Role.User))
    assert(chat.messages.head.content.contains("missing"))
    assert(chat.messages.head.content.contains("answer"))
  }

  test("the system prompt drops the attribution block and joins its text blocks") {
    val system = ujson.Arr(
      ujson.Obj("type" -> "text", "text" -> "x-anthropic-billing-header: cc_version=1"),
      ujson.Obj("type" -> "text", "text" -> "Lead"),
      ujson.Obj("type" -> "text", "text" -> "More", "cache_control" -> ujson.Obj("type" -> "ephemeral")),
    )
    val reading = parse(body("system" -> system, "messages" -> ujson.Arr(
      ujson.Obj("role" -> "system", "content" -> "Also"),
      ujson.Obj("role" -> "user", "content" -> "hi"),
    ))).fold(error => fail(error.message), identity)
    assertEquals(asChat(reading).messages.map(_.content), Seq("Lead\n\nMore\n\nAlso", "hi"))
    val stringSystem = parse(body("system" -> "x-anthropic-billing-header: cc_version=1\n\nLead")).fold(error => fail(error.message), identity)
    assertEquals(asChat(stringSystem).messages.head.content, "Lead")
  }

  test("recorded requests render in Qwen3.5 and GPT-OSS, and a loaded tool changes nothing before the end of the tools") {
    for name <- Seq("first.json", "second-turn.json", "tool-loaded.json") do
      val reading = parse(recording(name), capabilities = gptCaps).fold(error => fail(error.message), identity)
      val chat = asChat(reading)
      for template <- Seq(ChatTemplate.Qwen35, Harmony.fromTemplate(None)) do
        val prompt = template.render(chat.messages, chat.thinking, chat.tools)
        assert(prompt.contains("filler text"), name)
        assert(prompt.contains("Read"), name)
        assert(!prompt.contains("x-anthropic-billing-header"), name)
      if name == "tool-loaded.json" then
        def tools(offered: Seq[ujson.Value]) = ChatTemplate.Qwen35.render(chat.messages, chat.thinking, offered).split("</tools>").head
        val (before, loaded) = (tools(chat.tools.init), tools(chat.tools))
        assert(loaded.startsWith(before.stripTrailing) && loaded.drop(before.length).contains("CronList"), loaded)
  }

  test("a late system message changes no token before it in Qwen3.5 and GPT-OSS") {
    def rendered(messages: Seq[ujson.Value]): Prompt.Chat =
      asChat(parse(body("messages" -> ujson.Arr.from(messages))).fold(error => fail(error.message), identity))
    val base = rendered(Seq(ujson.Obj("role" -> "user", "content" -> "hi"),
      ujson.Obj("role" -> "assistant", "content" -> "Done. PREFIX-END"),
      ujson.Obj("role" -> "user", "content" -> "next")))
    val late = rendered(Seq(ujson.Obj("role" -> "user", "content" -> "hi"),
      ujson.Obj("role" -> "assistant", "content" -> "Done. PREFIX-END"),
      ujson.Obj("role" -> "system", "content" -> "Late instruction."),
      ujson.Obj("role" -> "user", "content" -> "next")))
    for template <- Seq(ChatTemplate.Qwen35, Harmony.fromTemplate(None)) do
      val before = template.render(base.messages, base.thinking, base.tools)
      val after = template.render(late.messages, late.thinking, late.tools)
      val marker = "PREFIX-END"
      val at = after.indexOf(marker)
      assert(at >= 0)
      val shared = before.zip(after).takeWhile((a, b) => a == b).length
      assert(shared >= at + marker.length, template.toString)
      assert(after.indexOf("Late instruction.") > at, template.toString)
  }

  test("Messages errors use the protocol's type names and the prompt-too-long words") {
    assertEquals(HttpError.of(Rejection.ContextOverflow(100, 64)).messages,
      ujson.Obj("type" -> "error", "error" -> ujson.Obj("type" -> "invalid_request_error", "message" -> "prompt is too long: 100 tokens > 64 maximum")))
    assertEquals(HttpError.of(Rejection.PromptOverflow(100, 64)).messages("error")("message").str,
      "prompt is too long: 100 tokens > 64 maximum")
    // Crush reads the two numbers out of just these words, and compacts; it does not look at the code.
    val words = """maximum context length is (\d+) tokens.*?resulted in (\d+) tokens""".r.unanchored
    for reason <- Seq(Rejection.ContextOverflow(100, 64), Rejection.ImageContextOverflow(100, 64)) do
      val error = HttpError.of(reason).json()("error")
      assertEquals(error("code").str, "context_length_exceeded")
      error("message").str match
        case words(most, needed) => assertEquals((most, needed), ("64", "100"))
        case other               => fail(other)
    assertEquals(HttpError(404, "model_not_found", "no").messages("error")("type").str, "not_found_error")
    assertEquals(HttpError(413, "request_too_large", "big").messages("error")("type").str, "request_too_large")
    assertEquals(HttpError(504, "request_timeout", "slow").messages("error")("type").str, "timeout_error")
    assertEquals(HttpError(405, "method_not_allowed", "use POST").messages("error")("type").str, "invalid_request_error")
    assertEquals(HttpError(503, "server_busy", "busy").messages("error")("type").str, "overloaded_error")
    assertEquals(HttpError(500, "tool_call_missing", "none").messages("error")("type").str, "api_error")
  }

  test("whole Messages answers are built from the collected blocks with usage and stop reasons") {
    def answer(text: String, finish: FinishReason = FinishReason.Stop, stopSequence: Option[String] = None,
        display: Option[String] = None, prompt: Prompt.Chat = Prompt.Chat(Nil)): ujson.Obj =
      val request = CompletionRequest(prompt)
      val result = CompletionResult(text, finish, 10, 4, 3, 0, 0, stopSequence = stopSequence)
      val reader = (chat: Prompt.Chat) => ResponseReader(ChatTemplate.Qwen3, chat.thinking, chat.tools)
      AnswerStream.answer(MessagesEvents.Writer(MessagesEvents.Reply("test", display, 0)), request, reader)(_ => Right(result))
        .fold(error => fail(error.message), identity)

    val plain = answer("Hello")
    assertEquals(plain("type").str, "message")
    assertEquals(plain("role").str, "assistant")
    assertEquals(plain("content").arr.toSeq.map(_("type").str), Seq("text"))
    assertEquals(plain("content")(0)("text").str, "Hello")
    assertEquals(plain("stop_reason").str, "end_turn")
    assertEquals(plain("usage")("input_tokens").num.toInt, 6)
    assertEquals(plain("usage")("cache_read_input_tokens").num.toInt, 4)
    assertEquals(plain("usage")("cache_creation_input_tokens").num.toInt, 0)
    assertEquals(plain("usage")("output_tokens").num.toInt, 3)
    assertEquals(answer("cut", FinishReason.Length)("stop_reason").str, "max_tokens")
    assertEquals(answer("cut", FinishReason.Context)("stop_reason").str, "model_context_window_exceeded")
    val stopped = answer("Hello", stopSequence = Some("END"))
    assertEquals((stopped("stop_reason").str, stopped("stop_sequence").str), ("stop_sequence", "END"))

    val thinking = answer("<think>why</think>Hello", prompt = Prompt.Chat(Nil, thinking = true))
    assertEquals(thinking("content").arr.toSeq.map(_("type").str), Seq("thinking", "text"))
    assertEquals(thinking("content")(0)("thinking").str, "why")
    assertEquals(thinking("content")(0)("signature").str, "scallama")
    val hidden = answer("<think>why</think>Hello", display = Some("updates"), prompt = Prompt.Chat(Nil, thinking = true))
    assertEquals(hidden("content")(0)("thinking").str, "")
    assertEquals(hidden("content")(0)("signature").str, java.util.Base64.getEncoder.encodeToString("why".getBytes(UTF_8)))
  }

  test("a result without its call keeps its image behind the text that names the call") {
    val image = ujson.Obj("type" -> "image", "source" -> ujson.Obj("type" -> "base64", "media_type" -> "image/png", "data" -> "aGk="))
    val result = ujson.Obj("type" -> "tool_result", "tool_use_id" -> "gone", "content" -> ujson.Arr(ujson.Obj("type" -> "text", "text" -> "A plot."), image))
    val messages = ujson.Arr(ujson.Obj("role" -> "user", "content" -> ujson.Arr(result, ujson.Obj("type" -> "text", "text" -> "What is in it?"))))
    val chat = asChat(parse(ujson.Obj("messages" -> messages), parser(images = true), AgentHistory.Capabilities(images = true, template = None))
      .fold(error => fail(error.message), identity))
    assertEquals(chat.messages.map(m => (m.role, m.media.size)), Seq((Role.User, 1), (Role.User, 0)))
    val said = chat.messages.head.content
    assert(said.contains("gone") && said.contains("A plot."), said)
  }

  test("a Messages tool field left null counts as absent") {
    val open = ujson.Obj("name" -> "Read", "input_schema" -> ujson.Obj("type" -> "object"),
      "strict" -> ujson.Null, "description" -> ujson.Null)
    val chat = asChat(parse(body("tools" -> ujson.Arr(open))).fold(error => fail(error.message), identity))
    assertEquals(chat.tools.head("function").obj.keySet.toSet, Set("name", "parameters"))
    val schemaOpen = ujson.Obj("name" -> "Read", "input_schema" -> ujson.Null)
    val schemaChat = asChat(parse(body("tools" -> ujson.Arr(schemaOpen))).fold(error => fail(error.message), identity))
    assertEquals(schemaChat.tools.head("function").obj.keySet.toSet, Set("name"))
  }

  test("a Messages tool input_schema must be an object") {
    val bad = ujson.Obj("name" -> "Read", "input_schema" -> ujson.Str("bad"))
    val refused = parse(body("tools" -> ujson.Arr(bad)))
    assertEquals(refused.left.toOption.map(_.status), Some(400))
    assert(refused.left.toOption.exists(_.message.contains("input_schema")), refused.toString)
  }

  test("the billing header line is stripped from a system string and a system block alike") {
    val text = "x-anthropic-billing-header: cc_version=1\nLead"
    val asString = asChat(parse(body("system" -> ujson.Str(text))).fold(error => fail(error.message), identity))
    val asBlock = asChat(parse(body("system" -> ujson.Arr(ujson.Obj("type" -> "text", "text" -> text))))
      .fold(error => fail(error.message), identity))
    for chat <- Seq(asString, asBlock) do
      assertEquals(chat.messages.map(_.role), Seq(Role.System, Role.User))
      assertEquals(chat.messages.head.content, "Lead")
    val mixed = parse(body("system" -> ujson.Arr(ujson.Obj("type" -> "text", "text" -> "First"), ujson.Obj("type" -> "text", "text" -> text))))
      .fold(error => fail(error.message), identity)
    assertEquals(asChat(mixed).messages.head.content, "First\n\nLead")
  }

  test("a wrong-typed Messages request field gets 400 naming it") {
    val effort = parse(body("output_config" -> ujson.Obj("effort" -> ujson.Num(5))))
    assertEquals(effort.left.toOption.map(_.status), Some(400))
    assert(effort.left.toOption.exists(_.message.contains("effort")), effort.toString)
    val parallel = parse(body("tools" -> ujson.Arr(tool("Read"), tool("Write")),
      "tool_choice" -> ujson.Obj("type" -> "any", "disable_parallel_tool_use" -> ujson.Str("true"))))
    assertEquals(parallel.left.toOption.map(_.status), Some(400))
    assert(parallel.left.toOption.exists(_.message.contains("disable_parallel_tool_use")), parallel.toString)
    val kind = parse(body("tools" -> ujson.Arr(ujson.Obj("type" -> ujson.Num(5), "name" -> "Read",
      "input_schema" -> ujson.Obj("type" -> "object")))))
    assertEquals(kind.left.toOption.map(_.status), Some(400))
    assert(kind.left.toOption.exists(_.message.contains("type")), kind.toString)
  }

  test("a non-boolean is_error in the history is treated as absent") {
    val result = ujson.Obj("type" -> "tool_result", "tool_use_id" -> "t1", "content" -> "bad", "is_error" -> ujson.Str("true"))
    val call = ujson.Obj("type" -> "tool_use", "id" -> "t1", "name" -> "Read", "input" -> ujson.Obj())
    val chat = asChat(parse(body("messages" -> ujson.Arr(
      ujson.Obj("role" -> "assistant", "content" -> ujson.Arr(call)),
      ujson.Obj("role" -> "user", "content" -> ujson.Arr(result)),
    ))).fold(error => fail(error.message), identity))
    assertEquals(chat.messages.find(_.role == Role.Tool).map(_.content), Some("bad"))
  }
