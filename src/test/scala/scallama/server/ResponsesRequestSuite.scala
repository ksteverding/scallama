package scallama.server

import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import scallama.{CompletionResult, FinishReason, Prompt, StrictToolFormat}
import scallama.sampling.SamplingParams
import scallama.tokenizer.{ChatTemplate, ReasoningEffort, ResponseReader, Role, ToolChoice}
import scallama.tokenizer.templates.Harmony

class ResponsesRequestSuite extends munit.FunSuite:
  private val caps = AgentHistory.Capabilities(images = false, template = None)
  private val gptCaps = AgentHistory.Capabilities(images = false, template = Some(Harmony.fromTemplate(None)))

  private def parser(format: StrictToolFormat = StrictToolFormat.Unsupported, thinksUnasked: Boolean = false,
      images: Boolean = false): RequestParser =
    RequestParser("test", true, images, false, toolFormat = format, thinksUnasked = thinksUnasked)

  private def parse(obj: ujson.Obj, p: RequestParser = parser(), capabilities: AgentHistory.Capabilities = caps): Either[HttpError, ResponsesRequest.ParsedRequest] =
    ResponsesRequest.parse(obj.render().getBytes(UTF_8), p, capabilities)

  private def asChat(reading: ResponsesRequest.ParsedRequest): Prompt.Chat = reading.parsed.request.prompt match
    case chat: Prompt.Chat => chat
    case other => fail(s"expected a chat prompt, got $other")

  private def recording(name: String): ujson.Obj =
    val path = Path.of("src/test/resources/agent-requests/codex", name)
    ujson.read(Files.readString(path))("body").obj

  private def body(fields: (String, ujson.Value)*): ujson.Obj =
    ujson.Obj.from(Seq("model" -> ujson.Str("test"), "input" -> ujson.Arr(ujson.Obj("type" -> "message", "role" -> "user", "content" -> "hi"))) ++ fields)

  private def tool(name: String, extra: (String, ujson.Value)*): ujson.Value =
    ujson.Obj.from(Seq[(String, ujson.Value)](
      "type" -> ujson.Str("function"), "name" -> ujson.Str(name), "description" -> ujson.Str(s"the $name tool"),
      "parameters" -> ujson.Obj("type" -> "object", "properties" -> ujson.Obj("q" -> ujson.Obj("type" -> "string")))) ++ extra)

  /** Codex sends its tools so, not as a field of the request. */
  private def additional(tools: ujson.Value*): ujson.Value =
    ujson.Obj("type" -> "additional_tools", "id" -> "at_1", "role" -> "developer", "tools" -> ujson.Arr.from(tools))

  private val question = ujson.Obj("type" -> "message", "role" -> "user", "content" -> "hi")

  private def functionNames(chat: Prompt.Chat): Seq[String] =
    chat.tools.flatMap(_.objOpt.flatMap(_.get("function")).flatMap(_.objOpt).flatMap(_.get("name")).flatMap(_.strOpt))

  test("a Codex first request keeps the developer prompt, function, custom and namespace tools, and drops web_search") {
    val reading = parse(recording("first.json"), capabilities = gptCaps).fold(error => fail(error.message), identity)
    val chat = asChat(reading)
    assertEquals(chat.messages.map(_.role), Seq(Role.System, Role.User, Role.User))
    assert(chat.messages.head.content.contains("filler"))
    assert(chat.messages.head.content.contains("\n\n"))
    val names = functionNames(chat)
    assertEquals(names.head, "exec_command")
    assert(names.contains("mcp__goals__get_goal"))
    assert(names.contains("mcp__multi_agent_v1__spawn_agent"))
    assertEquals(names.contains("web_search"), false)
    assertEquals(names.size, 13)
    assertEquals(reading.table("mcp__goals__get_goal"), ResponsesTools.Tool.Function("get_goal", Some("goals")))
    assertEquals(chat.choice, ToolChoice.Auto)
    assert(reading.parsed.stream)
  }

  test("a second turn keeps reasoning items, function call and result by id") {
    val reading = parse(recording("second-turn.json"), capabilities = gptCaps).fold(error => fail(error.message), identity)
    val chat = asChat(reading)
    assertEquals(chat.messages.map(_.role), Seq(Role.System, Role.User, Role.User, Role.Assistant, Role.Tool, Role.Assistant, Role.User))
    val first = chat.messages(3)
    assertEquals(first.reasoning, Some("The user wants the file explained, so I read it."))
    assertEquals(first.toolCalls.map(_.name), Seq("exec_command"))
    assertEquals(first.toolCalls.head.arguments, ujson.Obj("cmd" -> "cat sums.py"))
    val result = chat.messages(4)
    assertEquals(result.role, Role.Tool)
    assertEquals(result.content, recording("second-turn.json")("input")(6)("output").str)
    val second = chat.messages(5)
    assertEquals(second.reasoning, Some("It subtracts, though it is named add."))
    assertEquals(second.content, "It subtracts.")
    for template <- Seq(ChatTemplate.Qwen35, Harmony.fromTemplate(None)) do
      val prompt = template.render(chat.messages, chat.thinking, chat.tools)
      assert(prompt.contains("filler"))
      assert(prompt.contains("exec_command"))
  }

  test("custom and namespace tools become chat functions and their calls come back as items") {
    val reading = parse(recording("custom-tool.json")).fold(error => fail(error.message), identity)
    val chat = asChat(reading)
    assertEquals(reading.table("apply_patch"), ResponsesTools.Tool.Custom("apply_patch", None))
    assertEquals(reading.table.get("tool_search"), None)
    assertEquals(reading.table.get("web_search"), None)
    val fn = chat.tools.flatMap(_.objOpt.flatMap(_.get("function")).flatMap(_.objOpt)).find(_("name").str == "apply_patch").get
    assertEquals(fn("parameters")("properties")("input")("type").str, "string")
    assertEquals(fn("parameters")("required").arr.map(_.str).toSeq, Seq("input"))
    assert(fn("description").str.contains("grammar"))
    assert(fn("description").str.contains("filler"))
    val call = chat.messages.find(_.toolCalls.nonEmpty).get.toolCalls.head
    assertEquals(call.name, "apply_patch")
    assert(call.arguments.obj("input").str.startsWith("*** Begin Patch"))
    val result = chat.messages.find(_.role == Role.Tool).get
    assertEquals(result.content, recording("custom-tool.json")("input")(5)("output").str)
  }

  test("the tools of an additional_tools item stand behind the tools and a call of one is read by its types") {
    val extra = tool("Note", "parameters" -> ujson.Obj("type" -> "object",
      "properties" -> ujson.Obj("id" -> ujson.Obj("type" -> "string"))))
    val reading = parse(body("tools" -> ujson.Arr(tool("Read")), "input" -> ujson.Arr(additional(extra), question)))
      .fold(error => fail(error.message), identity)
    val chat = asChat(reading)
    assertEquals(functionNames(chat), Seq("Read", "Note"))
    assertEquals(reading.table("Note"), ResponsesTools.Tool.Function("Note", None))
    val rendered = ChatTemplate.Qwen3.render(chat.messages, chat.thinking, chat.tools)
    assert(rendered.indexOf("Read") < rendered.indexOf("Note"))
    val reader = (prompt: Prompt.Chat) => ResponseReader(ChatTemplate.Llama3, prompt.thinking, prompt.tools)
    val written = CompletionResult("""{"name": "Note", "parameters": {"id": "5"}}""", FinishReason.Stop, 1, 0, 1, 0, 0)
    val whole = AnswerStream.answer(ResponsesEvents.Writer(ResponsesEvents.Reply("test"), reading.table), reading.parsed.request, reader)(_ => Right(written))
      .fold(error => fail(error.message), identity)
    val item = whole("output")(0)
    assertEquals((item("type").str, item("name").str), ("function_call", "Note"))
    assertEquals(ujson.read(item("arguments").str), ujson.Obj("id" -> "5"))
  }

  test("a request whose tools all stand in items of its input offers them, and a later item replaces a tool it names again") {
    val shell = ujson.Obj("type" -> "namespace", "name" -> "functions", "tools" -> ujson.Arr(tool("exec_command"), tool("write_stdin")))
    val rules = ujson.Obj("type" -> "message", "role" -> "developer", "content" -> "Rules.")
    val first = asChat(parse(ujson.Obj("input" -> ujson.Arr(additional(shell), rules, question))).fold(error => fail(error.message), identity))
    assertEquals(functionNames(first), Seq("exec_command", "write_stdin"))
    assertEquals(first.messages.map(_.role), Seq(Role.System, Role.User))

    val changed = tool("exec_command", "description" -> ujson.Str("changed"))
    val later = asChat(parse(ujson.Obj("input" -> ujson.Arr(additional(shell), rules, question, additional(changed, tool("view_image")), question)))
      .fold(error => fail(error.message), identity))
    assertEquals(functionNames(later), Seq("exec_command", "write_stdin", "view_image"))
    assertEquals(later.tools.head("function")("description").str, "changed")

    val twice = parse(ujson.Obj("input" -> ujson.Arr(additional(tool("a"), tool("a")), question)))
    assert(twice.left.exists(_.message.contains("two tools have the same name 'a'")))
    val wrong = parse(ujson.Obj("input" -> ujson.Arr(question, additional(ujson.Obj("name" -> "a")))))
    assertEquals(wrong.left.toOption.map(_.message), Some("input[1].tools[0].type is required"))
  }

  test("of several faults in the tools the first is named: a list that is none, then the entries in their order") {
    def message(fields: (String, ujson.Value)*) = parse(ujson.Obj.from(fields)).left.toOption.map(_.message)
    val noList = ujson.Obj("type" -> "additional_tools", "tools" -> false)
    assertEquals(message("tools" -> ujson.Arr(ujson.Null), "input" -> ujson.Arr(noList, question)), Some("'input[0].tools' must be a list"))
    assertEquals(message("tools" -> ujson.Arr(tool("a"), tool("a"), ujson.Null), "input" -> "hi"), Some("two tools have the same name 'a'"))
    val space = ujson.Obj("type" -> "namespace", "name" -> "functions", "tools" -> ujson.Arr(tool("a")))
    assertEquals(message("tools" -> ujson.Arr(tool("a"), space, ujson.Null), "input" -> "hi"), Some("two tools have the same name 'a'"))
  }

  test("the namespace of an MCP server keeps its own prefix, in tools, calls and the choice") {
    val server = ujson.Obj("type" -> "namespace", "name" -> "mcp__github", "tools" -> ujson.Arr(tool("search")))
    val call = ujson.Obj("type" -> "function_call", "call_id" -> "c1", "name" -> "search", "namespace" -> "mcp__github", "arguments" -> "{}")
    val output = ujson.Obj("type" -> "function_call_output", "call_id" -> "c1", "output" -> "done")
    val reading = parse(body("tools" -> ujson.Arr(server), "input" -> ujson.Arr(question, call, output),
      "tool_choice" -> ujson.Obj("type" -> "function", "name" -> "search", "namespace" -> "mcp__github"))).fold(error => fail(error.message), identity)
    val chat = asChat(reading)
    assertEquals(functionNames(chat), Seq("mcp__github__search"))
    assertEquals(reading.table, Map("mcp__github__search" -> ResponsesTools.Tool.Function("search", Some("mcp__github"))))
    assertEquals(chat.messages(1).toolCalls.map(_.name), Seq("mcp__github__search"))
    assertEquals(chat.choice, ToolChoice.Function("mcp__github__search"))
  }

  test("null leaves a field of a tool or a format open") {
    val open = tool("a", "strict" -> ujson.Null, "description" -> ujson.Null)
    val format = ujson.Obj("type" -> "json_schema", "name" -> "answer", "schema" -> ujson.Obj("type" -> "object", "properties" -> ujson.Obj()), "strict" -> ujson.Null)
    for toolFormat <- StrictToolFormat.values do
      val chat = asChat(parse(body("tools" -> ujson.Arr(open)), parser(toolFormat)).fold(error => fail(error.message), identity))
      assertEquals(chat.tools.map(_("function").obj.keySet.toSet), Seq(Set("name", "parameters")))
    assert(parse(body("text" -> ujson.Obj("format" -> format))).exists(_.parsed.request.grammar.isDefined))
  }

  test("a tool_choice that names a function the request does not offer is refused") {
    val choice = ujson.Obj("type" -> "function", "name" -> "b")
    assertEquals(parse(body("tools" -> ujson.Arr(tool("a")), "tool_choice" -> choice)).left.toOption.map(_.status), Some(400))
  }

  test("a client that polls a running command gets its next poll as a call") {
    def poll(id: String) = ujson.Obj("type" -> "function_call", "call_id" -> id, "name" -> "write_stdin", "arguments" -> """{"session_id":1,"chars":""}""")
    def output(id: String, text: String) = ujson.Obj("type" -> "function_call_output", "call_id" -> id, "output" -> text)
    val reading = parse(body("tools" -> ujson.Arr(tool("write_stdin", "parameters" -> ujson.Obj("type" -> "object"))),
      "input" -> ujson.Arr(question, poll("p1"), output("p1", "20 of 90"), poll("p2"), output("p2", "40 of 90")))).fold(error => fail(error.message), identity)
    val reader = (prompt: Prompt.Chat) => ResponseReader(ChatTemplate.Llama3, prompt.thinking, prompt.tools)
    val written = CompletionResult("""{"name": "write_stdin", "parameters": {"session_id": 1, "chars": ""}}""", FinishReason.Stop, 1, 0, 1, 0, 0)
    val whole = AnswerStream.answer(ResponsesEvents.Writer(ResponsesEvents.Reply("test"), reading.table), reading.parsed.request, reader) { asked =>
      asked.prompt match
        case chat: Prompt.Chat if chat.tools.nonEmpty => Right(written)
        case _ => Right(CompletionResult("Still compiling.", FinishReason.Stop, 1, 0, 1, 0, 0))
    }.fold(error => fail(error.message), identity)
    assertEquals(whole("output").arr.toSeq.map(_("type").str), Seq("function_call"))
  }

  test("namespace tools are unpacked, joined names must be unique, and server-run tools are dropped or refused") {
    val namespace = ujson.Obj("type" -> "namespace", "name" -> "goals",
      "tools" -> ujson.Arr(tool("get_goal"), tool("create_goal")))
    val parsed = parse(body("tools" -> ujson.Arr(namespace, ujson.Obj("type" -> "web_search")))).fold(error => fail(error.message), identity)
    val chat = asChat(parsed)
    assertEquals(functionNames(chat), Seq("mcp__goals__get_goal", "mcp__goals__create_goal"))
    assertEquals(parsed.table("mcp__goals__get_goal"), ResponsesTools.Tool.Function("get_goal", Some("goals")))

    val plain = ujson.Obj("type" -> "namespace", "name" -> "functions", "tools" -> ujson.Arr(tool("get_goal")))
    assertEquals(functionNames(asChat(parse(body("tools" -> ujson.Arr(plain))).fold(error => fail(error.message), identity))), Seq("get_goal"))

    val duplicate = parse(body("tools" -> ujson.Arr(tool("mcp__goals__get_goal"), namespace)))
    assertEquals(duplicate.left.toOption.map(_.status), Some(400))

    val withExtra = parse(body("tools" -> ujson.Arr(tool("Read")), "input" -> ujson.Arr(additional(tool("Write")), question))).fold(error => fail(error.message), identity)
    assertEquals(functionNames(asChat(withExtra)), Seq("Read", "Write"))

    val onlyServer = parse(body("tools" -> ujson.Arr(ujson.Obj("type" -> "web_search"))))
    assertEquals(onlyServer.left.toOption.map(_.status), Some(400))
    val withFunction = parse(body("tools" -> ujson.Arr(tool("Read"), ujson.Obj("type" -> "web_search")))).fold(error => fail(error.message), identity)
    assertEquals(functionNames(asChat(withFunction)), Seq("Read"))
    val namedServer = parse(body("tools" -> ujson.Arr(tool("Read"), ujson.Obj("type" -> "web_search")),
      "tool_choice" -> ujson.Obj("type" -> "web_search")))
    assertEquals(namedServer.left.toOption.map(_.status), Some(400))
    val namedCustom = parse(body("tools" -> ujson.Arr(ujson.Obj("type" -> "custom", "name" -> "apply_patch")),
      "tool_choice" -> ujson.Obj("type" -> "custom", "name" -> "apply_patch"))).fold(error => fail(error.message), identity)
    assertEquals(asChat(namedCustom).choice, ToolChoice.Function("apply_patch"))
    val onlyShell = parse(body("tools" -> ujson.Arr(ujson.Obj("type" -> "local_shell"))))
    assertEquals(onlyShell.left.toOption.map(_.status), Some(400))
    assert(onlyShell.left.toOption.exists(_.message.contains("leaves out")))
    assert(onlyShell.left.toOption.exists(!_.message.contains("server would run")))
    val withShell = parse(body("tools" -> ujson.Arr(tool("Read"), ujson.Obj("type" -> "local_shell"))))
      .fold(error => fail(error.message), identity)
    assertEquals(functionNames(asChat(withShell)), Seq("Read"))
    val namedShell = parse(body("tools" -> ujson.Arr(tool("Read"), ujson.Obj("type" -> "local_shell")),
      "tool_choice" -> ujson.Str("local_shell")))
    assertEquals(namedShell.left.toOption.map(_.status), Some(400))
    val namedNamespace = parse(body("tools" -> ujson.Arr(namespace),
      "tool_choice" -> ujson.Obj("type" -> "function", "name" -> "get_goal", "namespace" -> "goals"))).fold(error => fail(error.message), identity)
    assertEquals(asChat(namedNamespace).choice, ToolChoice.Function("mcp__goals__get_goal"))
  }

  test("request fields become chat fields and RequestParser reads schemas, sampling and media") {
    val reasoning = parse(body("reasoning" -> ujson.Obj("effort" -> "none", "summary" -> "auto"))).fold(error => fail(error.message), identity)
    assertEquals((asChat(reasoning).thinking, asChat(reasoning).reasoningEffort), (false, Some(ReasoningEffort.Low)))
    for (effort, expected) <- Seq("minimal" -> ReasoningEffort.Low, "low" -> ReasoningEffort.Low, "medium" -> ReasoningEffort.Medium,
        "high" -> ReasoningEffort.High, "xhigh" -> ReasoningEffort.Max, "max" -> ReasoningEffort.Max) do
      val got = parse(body("reasoning" -> ujson.Obj("effort" -> effort))).fold(error => fail(error.message), identity)
      assertEquals(asChat(got).thinking, true, effort)
      assertEquals(asChat(got).reasoningEffort, Some(expected), effort)
    val schema = ujson.Obj("type" -> "json_schema", "name" -> "answer", "schema" -> ujson.Obj("type" -> "object", "properties" -> ujson.Obj()), "strict" -> true)
    val formatted = parse(body("reasoning" -> ujson.Obj("effort" -> "high"), "text" -> ujson.Obj("format" -> schema, "verbosity" -> "low"))).fold(error => fail(error.message), identity)
    assertEquals(asChat(formatted).thinking, false)
    assert(formatted.parsed.request.grammar.isDefined)
    assertEquals(asChat(formatted).reasoningEffort, Some(ReasoningEffort.High))
    val objectFormat = parse(body("text" -> ujson.Obj("format" -> ujson.Obj("type" -> "json_object")))).fold(error => fail(error.message), identity)
    assert(objectFormat.parsed.request.grammar.isDefined)

    val fields = parse(body("max_output_tokens" -> ujson.Num(5), "temperature" -> ujson.Num(0.5), "top_p" -> ujson.Num(0.8),
      "stream" -> ujson.True, "parallel_tool_calls" -> ujson.False, "store" -> ujson.True, "prompt_cache_key" -> "k",
      "include" -> ujson.Arr("reasoning.encrypted_content"), "metadata" -> ujson.Obj("x" -> 1), "service_tier" -> "auto",
      "truncation" -> "auto", "client_metadata" -> ujson.Obj("a" -> 1))).fold(error => fail(error.message), identity)
    assertEquals(fields.parsed.request.maxTokens, 5)
    assertEquals(fields.parsed.request.sampling, SamplingParams(0.5f, 20, 0.8f))
    assert(fields.parsed.stream)
    assertEquals(fields.parsed.request.stop, Nil)
    assertEquals(parse(body("max_output_tokens" -> ujson.Num(0))).left.toOption.map(_.status), Some(400))
    assertEquals(parse(body("temperature" -> ujson.Num(3))).left.toOption.map(_.status), Some(400))
    val badSchema = tool("bad", "parameters" -> ujson.Obj("type" -> "object", "required" -> "x"))
    assert(parse(body("tools" -> ujson.Arr(badSchema))).left.exists(_.message.contains("tool 'bad'")))
    for name <- Seq("previous_response_id", "conversation", "item_reference", "prompt", "container", "mcp_servers", "tool_addition", "tool_removal") do
      assertEquals(parse(body(name -> ujson.Str("x"))).left.toOption.map(_.status), Some(400), name)
    assert(parse(body("mcp_servers" -> ujson.Arr())).isRight)
    assertEquals(parse(body("mcp_servers" -> ujson.Arr(ujson.Obj("name" -> "m")))).left.toOption.map(_.status), Some(400))
    assertEquals(parse(body("background" -> ujson.True)).left.toOption.map(_.status), Some(400))
  }

  test("instructions, leading system items and message parts become chat messages") {
    val parsed = parse(ujson.Obj("instructions" -> "Rules.", "input" -> ujson.Arr(
      ujson.Obj("type" -> "message", "role" -> "developer", "content" -> ujson.Arr(ujson.Obj("type" -> "input_text", "text" -> "one"), ujson.Obj("type" -> "input_text", "text" -> "two"))),
      ujson.Obj("type" -> "message", "role" -> "user", "content" -> ujson.Str("hi")),
      ujson.Obj("type" -> "compaction"),
      ujson.Obj("type" -> "web_search_call"),
      ujson.Obj("type" -> "agent_message", "content" -> "from an agent"),
    ))).fold(error => fail(error.message), identity)
    val chat = asChat(parsed)
    assertEquals(chat.messages.map(_.role), Seq(Role.System, Role.User, Role.User))
    assertEquals(chat.messages.head.content, "Rules.\n\none\n\ntwo")
    assertEquals(chat.messages(1).content, "hi")
    assertEquals(chat.messages(2).content, "from an agent")

    val stringInput = parse(ujson.Obj("input" -> "just text")).fold(error => fail(error.message), identity)
    assertEquals(asChat(stringInput).messages.map(message => (message.role, message.content)), Seq((Role.User, "just text")))

    val image = ujson.Obj("type" -> "input_image", "image_url" -> "data:image/png;base64,aGk=")
    val withImage = parse(ujson.Obj("input" -> ujson.Arr(ujson.Obj("type" -> "message", "role" -> "user", "content" -> ujson.Arr(image)))), parser(images = true), AgentHistory.Capabilities(images = true, template = None)).fold(error => fail(error.message), identity)
    assertEquals(asChat(withImage).messages.head.media.size, 1)
    val noImage = parse(ujson.Obj("input" -> ujson.Arr(ujson.Obj("type" -> "message", "role" -> "user", "content" -> ujson.Arr(image))))).fold(error => fail(error.message), identity)
    assertEquals(asChat(noImage).messages.head.content, AgentHistory.ImagePlaceholder)
    for source <- Seq(ujson.Obj("type" -> "input_image", "image_url" -> "https://example.test/a.png"),
        ujson.Obj("type" -> "input_image", "file_id" -> "f1")) do
      val message = ujson.Obj("type" -> "message", "role" -> "user", "content" -> ujson.Arr(source))
      val refused = parse(ujson.Obj("input" -> ujson.Arr(message)))
      assertEquals(refused.left.toOption.map(_.status), Some(400))
    val documentUrl = ujson.Obj("type" -> "input_file", "file_url" -> "https://example.test/a.pdf")
    val fileMessage = ujson.Obj("type" -> "message", "role" -> "user", "content" -> ujson.Arr(documentUrl))
    assertEquals(parse(ujson.Obj("input" -> ujson.Arr(fileMessage))).left.toOption.map(_.status), Some(400))
    val fileResult = ujson.Obj("type" -> "function_call_output", "call_id" -> "c1", "output" -> ujson.Arr(documentUrl))
    val call = ujson.Obj("type" -> "function_call", "call_id" -> "c1", "name" -> "lookup", "arguments" -> "{}")
    assertEquals(parse(ujson.Obj("input" -> ujson.Arr(call, fileResult))).left.toOption.map(_.status), Some(400))
    val plainDocument = ujson.Obj("type" -> "input_file", "file_data" -> "aGk=")
    val documentMessage = ujson.Obj("type" -> "message", "role" -> "user", "content" -> ujson.Arr(plainDocument))
    assertEquals(asChat(parse(ujson.Obj("input" -> ujson.Arr(documentMessage))).fold(error => fail(error.message), identity)).messages.head.content,
      AgentHistory.DocumentPlaceholder)
  }

  test("a local_shell_call is a call named local_shell and an orphan result becomes user text") {
    val shell = ujson.Obj("type" -> "local_shell_call", "call_id" -> "c1", "status" -> "completed",
      "action" -> ujson.Obj("type" -> "exec", "command" -> ujson.Arr("ls")))
    val output = ujson.Obj("type" -> "function_call_output", "call_id" -> "c1", "output" -> "file.txt")
    val chat = asChat(parse(ujson.Obj("input" -> ujson.Arr(shell, output))).fold(error => fail(error.message), identity))
    assertEquals(chat.messages.map(_.role), Seq(Role.Assistant, Role.Tool))
    assertEquals(chat.messages.head.toolCalls.map(_.name), Seq("local_shell"))
    assertEquals(chat.messages.head.toolCalls.head.arguments, ujson.Obj("type" -> "exec", "command" -> ujson.Arr("ls")))
    assertEquals(chat.messages(1).content, "file.txt")

    val skipped = ujson.Obj("type" -> "web_search_call", "call_id" -> "w1")
    val orphan = ujson.Obj("type" -> "function_call_output", "call_id" -> "w1", "output" -> "found it")
    val history = asChat(parse(ujson.Obj("input" -> ujson.Arr(skipped, orphan))).fold(error => fail(error.message), identity))
    assertEquals(history.messages.map(_.role), Seq(Role.User))
    assert(history.messages.head.content.contains("w1"))
    assert(history.messages.head.content.contains("found it"))
  }

  test("tool results stand behind the message holding their call when text separates calls") {
    def call(id: String) = ujson.Obj("type" -> "function_call", "call_id" -> id, "name" -> "lookup", "arguments" -> "{}")
    def output(id: String) = ujson.Obj("type" -> "function_call_output", "call_id" -> id, "output" -> s"done $id")
    val text = ujson.Obj("type" -> "message", "role" -> "assistant", "content" -> "between")
    val two = asChat(parse(ujson.Obj("input" -> ujson.Arr(call("a"), text, call("b"), output("a"), output("b"))))
      .fold(error => fail(error.message), identity))
    assertEquals(two.messages.map(_.role), Seq(Role.Assistant, Role.Tool, Role.Assistant, Role.Tool))
    assertEquals(two.messages.map(_.content), Seq("", "done a", "between", "done b"))
    assertEquals(two.messages(2).toolCalls.map(_.name), Seq("lookup"))
    val one = asChat(parse(ujson.Obj("input" -> ujson.Arr(call("a"), text, output("a"))))
      .fold(error => fail(error.message), identity))
    assertEquals(one.messages.map(_.role), Seq(Role.Assistant, Role.Tool, Role.Assistant))
    assertEquals(one.messages.map(_.content), Seq("", "done a", "between"))
  }

  test("a result that stands before its call is moved behind it") {
    def call(id: String) = ujson.Obj("type" -> "function_call", "call_id" -> id, "name" -> "lookup", "arguments" -> "{}")
    def output(id: String) = ujson.Obj("type" -> "function_call_output", "call_id" -> id, "output" -> s"done $id")
    def read(items: ujson.Value*) =
      asChat(parse(ujson.Obj("input" -> ujson.Arr.from(question +: items))).fold(error => fail(error.message), identity)).messages.map(m => (m.role, m.content))
    val asked = (Role.User, "hi")
    assertEquals(read(output("a"), call("a"), question), Seq(asked, (Role.Assistant, ""), (Role.Tool, "done a"), asked))
    assertEquals(read(output("b"), call("a"), call("b"), output("a")), Seq(asked, (Role.Assistant, ""), (Role.Tool, "done a"), (Role.Tool, "done b")))
    // A client that counts its calls anew in each turn uses an id again.
    assertEquals(read(call("a"), output("a"), question, call("a"), output("a")),
      Seq(asked, (Role.Assistant, ""), (Role.Tool, "done a"), asked, (Role.Assistant, ""), (Role.Tool, "done a")))
  }

  test("commentary in the history is commentary for GPT-OSS and content for other formats") {
    val said = ujson.Obj("type" -> "message", "role" -> "assistant", "phase" -> "commentary",
      "content" -> ujson.Arr(ujson.Obj("type" -> "output_text", "text" -> "Looking.")))
    def read(capabilities: AgentHistory.Capabilities) =
      asChat(parse(ujson.Obj("input" -> ujson.Arr(question, said, question)), capabilities = capabilities).fold(error => fail(error.message), identity)).messages(1)
    assertEquals((read(gptCaps).commentary, read(gptCaps).content), (Some("Looking."), ""))
    assertEquals((read(caps).commentary, read(caps).content), (None, "Looking."))
  }

  test("reading a long history costs in proportion to its length") {
    val items = 10_000
    def cost(sent: Seq[ujson.Value]): Long =
      val bean = java.lang.management.ManagementFactory.getPlatformMXBean(classOf[com.sun.management.ThreadMXBean])
      val bytes = ujson.Obj("input" -> ujson.Arr.from(sent)).render().getBytes(UTF_8)
      val before = bean.getCurrentThreadAllocatedBytes
      assert(ResponsesRequest.parse(bytes, parser(), caps).isRight)
      (bean.getCurrentThreadAllocatedBytes - before) / items
    val parts = Seq.fill(items)(ujson.Obj("type" -> "input_text", "text" -> "a line of some thirty-six characters."))
    val perPart = cost(Seq(ujson.Obj("type" -> "message", "role" -> "user", "content" -> ujson.Arr.from(parts))))
    assert(perPart < 20_000, s"$perPart bytes for each part of a message")
    val perCall = cost((0 until items).flatMap(at => Seq(
      ujson.Obj("type" -> "function_call", "call_id" -> s"c$at", "name" -> "lookup", "arguments" -> "{}"),
      ujson.Obj("type" -> "function_call_output", "call_id" -> s"c$at", "output" -> "done"))))
    assert(perCall < 40_000, s"$perCall bytes for each call")

    // Text before a later call is commentary for GPT-OSS; whether there is one is looked up once.
    var reads = 0
    val turn = new IndexedSeq[AgentHistory.AssistantPart]:
      def length = items
      def apply(at: Int) =
        reads += 1
        AgentHistory.AssistantPart.Text("a")
    AgentHistory.assistant(turn, gptCaps): Unit
    assert(reads < 20 * items, s"$reads reads of $items parts")
  }

  test("merging alternating text and media costs in proportion to their number") {
    val items = 20_000
    val part = AgentHistory.ContentPiece.Part(ujson.Obj("type" -> "image_url", "image_url" -> ujson.Obj("data" -> "aGk=")))
    val pieces = Vector.tabulate(items)(at =>
      if at % 2 == 0 then AgentHistory.ContentPiece.Text(s"text $at") else part)
    val bean = java.lang.management.ManagementFactory.getPlatformMXBean(classOf[com.sun.management.ThreadMXBean])
    val before = bean.getCurrentThreadAllocatedBytes
    val merged = AgentHistory.mergeContent(pieces)
    val perPiece = (bean.getCurrentThreadAllocatedBytes - before) / items
    assertEquals(merged.length, items)
    assert(perPiece < 2_000, s"$perPiece bytes for each content piece")
  }

  test("history keeps old calls and results and a late developer item changes no token before it") {
    val call = ujson.Obj("type" -> "function_call", "call_id" -> "c1", "name" -> "lookup", "arguments" -> "[1]")
    val output = ujson.Obj("type" -> "function_call_output", "call_id" -> "c1", "output" -> "done")
    val summary = ujson.Obj("type" -> "reasoning", "summary" -> ujson.Arr(ujson.Obj("type" -> "summary_text", "text" -> "because")))
    val history = parse(ujson.Obj("input" -> ujson.Arr(call, output, summary, call))).fold(error => fail(error.message), identity)
    val chat = asChat(history)
    assertEquals(chat.messages.head.toolCalls.head.arguments, ujson.Obj("unparsed" -> "[1]"))
    assertEquals(chat.messages(1).role, Role.Tool)
    assertEquals(chat.messages(1).content, "done")
    assertEquals(chat.messages(2).reasoning, Some("because"))
    assertEquals(chat.messages(2).toolCalls.head.name, "lookup")

    def rendered(input: Seq[ujson.Value]): Prompt.Chat =
      asChat(parse(ujson.Obj("input" -> ujson.Arr.from(input))).fold(error => fail(error.message), identity))
    val base = rendered(Seq(ujson.Obj("type" -> "message", "role" -> "user", "content" -> "hi"),
      ujson.Obj("type" -> "message", "role" -> "assistant", "content" -> ujson.Arr(ujson.Obj("type" -> "output_text", "text" -> "Done. PREFIX-END"))),
      ujson.Obj("type" -> "message", "role" -> "user", "content" -> "next")))
    val late = rendered(Seq(ujson.Obj("type" -> "message", "role" -> "user", "content" -> "hi"),
      ujson.Obj("type" -> "message", "role" -> "assistant", "content" -> ujson.Arr(ujson.Obj("type" -> "output_text", "text" -> "Done. PREFIX-END"))),
      ujson.Obj("type" -> "message", "role" -> "developer", "content" -> "Late instruction."),
      ujson.Obj("type" -> "message", "role" -> "user", "content" -> "next")))
    for template <- Seq(ChatTemplate.Qwen35, Harmony.fromTemplate(None)) do
      val before = template.render(base.messages, base.thinking, base.tools)
      val after = template.render(late.messages, late.thinking, late.tools)
      val at = after.indexOf("PREFIX-END")
      assert(at >= 0)
      val shared = before.zip(after).takeWhile((a, b) => a == b).length
      assert(shared >= at + "PREFIX-END".length, template.toString)
      assert(after.indexOf("Late instruction.") > at, template.toString)
  }

  test("deeply nested call arguments and shell actions get 400") {
    val deep = "{\"a\":" * 65 + "1" + "}" * 65
    val call = ujson.Obj("type" -> "function_call", "call_id" -> "c1", "name" -> "lookup", "arguments" -> deep)
    val refused = parse(ujson.Obj("input" -> ujson.Arr(question, call)))
    assertEquals(refused.left.toOption.map(_.status), Some(400))
    assert(refused.left.toOption.exists(_.message.contains("arguments")), refused.toString)
    val shell = ujson.Obj("type" -> "local_shell_call", "call_id" -> "c2", "action" -> deep)
    val shellRefused = parse(ujson.Obj("input" -> ujson.Arr(question, shell)))
    assertEquals(shellRefused.left.toOption.map(_.status), Some(400))
    assert(shellRefused.left.toOption.exists(_.message.contains("action")), shellRefused.toString)
  }

  test("a reasoning item with no text in content is read from its summary") {
    val item = ujson.Obj("type" -> "reasoning",
      "content" -> ujson.Arr(ujson.Obj("type" -> "reasoning_text", "text" -> "")),
      "summary" -> ujson.Arr(ujson.Obj("type" -> "summary_text", "text" -> "why")))
    val chat = asChat(parse(ujson.Obj("input" -> ujson.Arr(item, question))).fold(error => fail(error.message), identity))
    assertEquals(chat.messages.find(_.role == Role.Assistant).flatMap(_.reasoning), Some("why"))
  }

  test("a wrong-typed Responses history field gets 400 naming it") {
    for input <- Seq(ujson.Obj("patch" -> "x"), ujson.Num(5)) do
      val call = ujson.Obj("type" -> "custom_tool_call", "call_id" -> "c1", "name" -> "apply_patch", "input" -> input)
      val refused = parse(ujson.Obj("input" -> ujson.Arr(question, call)))
      assertEquals(refused.left.toOption.map(_.status), Some(400))
      assert(refused.left.toOption.exists(_.message.contains("input")), refused.toString)
    val numeric = ujson.Obj("type" -> 5, "name" -> "f", "arguments" -> "{}")
    val wrongType = parse(ujson.Obj("input" -> ujson.Arr(question, numeric)))
    assertEquals(wrongType.left.toOption.map(_.status), Some(400))
    assert(wrongType.left.toOption.exists(_.message.contains("type")), wrongType.toString)
  }
