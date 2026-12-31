package scallama.tokenizer

import scallama.tokenizer.templates.Mistral
import scallama.tokenizer.templates.Mistral.Generation

object MistralToolSuite:
  val controls = Set("[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]", "[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]")
  val source = "[SYSTEM_PROMPT][/SYSTEM_PROMPT][INST][/INST][AVAILABLE_TOOLS]{{ tools }}[/AVAILABLE_TOOLS]" +
    "{{- '[TOOL_CALLS]' }}{{- name ~ '[ARGS]' ~ arguments }}[TOOL_RESULTS]{{ result }}[/TOOL_RESULTS]"

class MistralToolSuite extends munit.FunSuite:
  private val template = Mistral(Generation.V7)
  private val tool1 = ujson.read(
    """{"type":"function","function":{"name":"get_weather","description":"Weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}"""
  )
  private val tool2 = ujson.read("""{"type":"function","function":{"name":"lookup","description":"","parameters":{}}}""")

  private val systemUser =
    "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]" +
      """[{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}]""" +
      "[/AVAILABLE_TOOLS][INST]Weather in Paris?[/INST]"

  test("the rendered prompt is what the publisher's template writes: system, tools, turns, calls and results") {
    val turns = Seq(
      Message(Role.System, "Be brief."),
      Message(Role.User, "Weather in Paris?"),
      Message(Role.Assistant, "Let me look.", Seq(
        ToolCall("get_weather", HistoryJson("""{"city": "Paris", "days": 2}""")),
        ToolCall("get_weather", ujson.Obj()),
      )),
      Message(Role.Tool, """{"temp_c": 21}"""),
      Message(Role.Tool, "rain"),
      Message(Role.User, "Thanks"),
    )
    val expected = systemUser + "Let me look.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"days\": 2}[TOOL_CALLS]get_weather[ARGS]{}" +
      "</s>[TOOL_RESULTS]{\"temp_c\": 21}[/TOOL_RESULTS][TOOL_RESULTS]rain[/TOOL_RESULTS][INST]Thanks[/INST]"
    assertEquals(template.render(turns, thinking = false, tools = Seq(tool1)), expected)
  }

  test("the tools block is written at the first user turn and each tool has its default fields") {
    val expected = "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]" +
      """[{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}, {"type": "function", "function": {"name": "lookup", "description": "", "parameters": {}}}]""" +
      "[/AVAILABLE_TOOLS][INST]Weather in Paris?[/INST]"
    assertEquals(template.render(Seq(Message(Role.System, "Be brief."), Message(Role.User, "Weather in Paris?")), thinking = false, tools = Seq(tool1, tool2)), expected)
  }

  test("the text of a tool stays as it is: no letters escaped, the fields in the order they came") {
    val tool = ujson.read("""{"type":"function","function":{"name":"wetter","description":"Für <Köln> & 'Bonn'","parameters":{"type":"object","properties":{"z":{},"a":{}}}}}""")
    assertEquals(
      template.render(Seq(Message(Role.User, "Hi")), thinking = false, tools = Seq(tool)),
      "[AVAILABLE_TOOLS]" +
        """[{"type": "function", "function": {"name": "wetter", "description": "Für <Köln> & 'Bonn'", "parameters": {"type": "object", "properties": {"z": {}, "a": {}}}}}]""" +
        "[/AVAILABLE_TOOLS][INST]Hi[/INST]",
    )
  }

  test("a conversation without tools is unchanged, and no default system message with dates is inserted") {
    assertEquals(
      template.render(Seq(Message(Role.System, "Be brief."), Message(Role.User, "Hi")), thinking = false),
      "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Hi[/INST]",
    )
    assertEquals(
      template.render(Seq(Message(Role.User, "Hi")), thinking = false, tools = Seq(tool2)),
      "[AVAILABLE_TOOLS]" +
        """[{"type": "function", "function": {"name": "lookup", "description": "", "parameters": {}}}]""" +
        "[/AVAILABLE_TOOLS][INST]Hi[/INST]",
    )
  }

  test("the generations of the template are told apart, and only the new one with its own template gets tools") {
    val form1 = MistralToolSuite.source
    val form2 = form1 + " [CALL_ID] [TOOL_CONTENT]" // Small 3.2
    val list  = "[TOOL_CALLS] [TOOL_RESULTS] [AVAILABLE_TOOLS]" // Small 3
    val v7 = MistralToolSuite.controls
    val v3 = Set("[INST]", "[/INST]")
    assertEquals(ChatTemplate.select("mistral3", v7.contains, Some(form1)), Some(Mistral(Generation.V7, tools = true)))
    assertEquals(ChatTemplate.select("llama", v7.contains, Some(form1)), Some(Mistral(Generation.V7, tools = true)))
    assertEquals(ChatTemplate.select("llama", v7.contains, Some(form2)), Some(Mistral(Generation.V7, tools = false)))
    assertEquals(ChatTemplate.select("llama", v7.contains, Some(list)), Some(Mistral(Generation.V7, tools = false)))
    assertEquals(ChatTemplate.select("llama", v7.contains, None), Some(Mistral(Generation.V7, tools = false)))
    assertEquals(ChatTemplate.select("mistral3", v7.contains, None), Some(Mistral(Generation.V7, tools = false)))
    assertEquals(ChatTemplate.select("mistral3", v3.contains, Some(form1)), Some(Mistral(Generation.V3, tools = false)))
    assertEquals(ChatTemplate.select("llama", v3.contains, None), Some(Mistral(Generation.V3, tools = false)))
    assertEquals(ChatTemplate.select("mistral3", v7.contains, Some(form2)), Some(Mistral(Generation.V7, tools = false)))
  }

  test("a generation without this form of tools refuses them, and an earlier assistant answer without text is refused") {
    val third = Mistral(Generation.V3)
    val user = Message(Role.User, "Hi")
    assert(third.unfit(Seq(user, Message(Role.Tool, "4")), Nil).exists(_.contains("tool")))
    assert(third.unfit(Seq(user), Seq(tool1)).isDefined)
    val noTemplate = ChatTemplate.select("mistral3", Set("[INST]", "[/INST]", "[SYSTEM_PROMPT]").contains, None).get
    assert(noTemplate.unfit(Seq(user), Seq(tool1)).isDefined)
    assert(third.unfit(Seq(user, Message(Role.Assistant, ""), user), Nil).isDefined)
    assertEquals(third.unfit(Seq(user, Message(Role.Assistant, "")), Nil), None)
    assertEquals(template.unfit(Seq(user, Message(Role.Assistant, "", Seq(ToolCall("lookup", ujson.Obj()))), Message(Role.Tool, "ok")), Seq(tool1)), None)
  }

  test("a call opens with the name and an argument brace, and the tool syntax advertises JSON arguments") {
    val syntax = template.toolSyntax.get
    assert(syntax.jsonArguments)
    assertEquals(syntax.opening(Some("get_weather")), "[TOOL_CALLS]get_weather[ARGS]")
    assertEquals(syntax.opening(None), "[TOOL_CALLS]")
  }

  private val wire = """[TOOL_CALLS]get_weather[ARGS]{"city":"Paris"}"""
  private val second = """[TOOL_CALLS]lookup[ARGS]{"q":"x"}"""

  private def pieces(chunks: Seq[String], stream: Boolean = true, offered: Seq[ujson.Value] = Seq(tool1, tool2)): Seq[ResponseEvent] =
    val reader = ResponseReader(template, thinking = false, offered, streamArguments = stream)
    chunks.flatMap(reader.feed) ++ reader.finish()

  private def calls(found: Seq[ResponseEvent]): Seq[ToolCall] =
    found.collect { case ResponseEvent.Calls(cs) => cs }.flatten

  private def started(found: Seq[ResponseEvent]): Seq[(String, String)] =
    val out = Vector.newBuilder[(String, String)]
    var name = ""
    val args = new StringBuilder
    found.foreach {
      case ResponseEvent.CallStart(n) => name = n; args.clear()
      case ResponseEvent.Arguments(s) => args ++= s
      case ResponseEvent.CallEnd(_)   => out += name -> args.result()
      case _                  => ()
    }
    out.result()

  test("a call is parsed whole and streamed, one character at a time") {
    for chunks <- Seq(Seq(wire), wire.map(_.toString), Seq(wire.take(7), wire.drop(7))) do
      val streamed = pieces(chunks)
      assertEquals(streamed.collect { case ResponseEvent.CallStart(n) => n }, Seq("get_weather"))
      assertEquals(streamed.collect { case ResponseEvent.CallEnd(ok) => ok }, Seq(true))
      assertEquals(streamed.collect { case ResponseEvent.Arguments(s) => s }.mkString, """{"city":"Paris"}""")
      val whole = pieces(chunks, stream = false)
      assertEquals(calls(whole), Seq(ToolCall("get_weather", ujson.Obj("city" -> "Paris"))))
  }

  test("several calls in one turn are parsed and streamed in order") {
    for chunks <- Seq(Seq(wire + second), (wire + second).map(_.toString)) do
      val streamed = pieces(chunks)
      assertEquals(streamed.collect { case ResponseEvent.CallStart(n) => n }, Seq("get_weather", "lookup"))
      assertEquals(streamed.collect { case ResponseEvent.CallEnd(ok) => ok }, Seq(true, true))
      assertEquals(started(streamed), Seq("get_weather" -> """{"city":"Paris"}""", "lookup" -> """{"q":"x"}"""))
      assertEquals(calls(pieces(chunks, stream = false)), Seq(
        ToolCall("get_weather", ujson.Obj("city" -> "Paris")),
        ToolCall("lookup", ujson.Obj("q" -> "x")),
      ))
    assertEquals(template.toolSyntax.get.parse(wire + second, Seq(tool1, tool2)), Seq(
      ToolCall("get_weather", ujson.Obj("city" -> "Paris")),
      ToolCall("lookup", ujson.Obj("q" -> "x")),
    ))
  }

  test("a call without the marker before its arguments is read where its name is an offered function") {
    val body = """{"city": "Oslo", "days": 2}"""
    for (name, called) <- Seq("get_weather" -> true, "get_weathe" -> false, "" -> false); size <- Seq(1, 5, 100) do
      val chunks = s"[TOOL_CALLS]$name$body".grouped(size).toSeq
      val want = if called then Seq(ToolCall(name, ujson.read(body))) else Nil
      assertEquals(calls(pieces(chunks, stream = false)), want, (name, size))
      assertEquals(started(pieces(chunks)).filter(_._1.nonEmpty), want.map(_.name -> body), (name, size))
  }

  test("a call cut off before its arguments object closes is not a complete call") {
    val cut = """[TOOL_CALLS]get_weather[ARGS]{"city":"Par"""
    val streamed = pieces(Seq(cut))
    assertEquals(streamed.collect { case ResponseEvent.CallStart(n) => n }, Seq("get_weather"))
    assertEquals(streamed.collect { case ResponseEvent.CallEnd(ok) => ok }, Seq(false))
    assert(streamed.collect { case ResponseEvent.Arguments(s) => s }.mkString.startsWith("""{"city":"Par"""))
    val whole = pieces(Seq(cut), stream = false)
    assert(!whole.exists { case ResponseEvent.Calls(_) => true; case _ => false })
    assertEquals(whole.collect { case ResponseEvent.CallEnd(ok) => ok }, Seq(false))
    assertEquals(whole.collect { case ResponseEvent.CallStart(n) => n }, Seq("get_weather"))
    assertEquals(whole.collect { case ResponseEvent.Arguments(s) => s }.mkString, """{"city":"Par""")
    val beforeArgs = pieces(Seq("[TOOL_CALLS]get_weather[AR"))
    assertEquals(beforeArgs.collect { case ResponseEvent.CallEnd(ok) => ok }, Seq(false))
    assertEquals(beforeArgs.collect { case ResponseEvent.Content(s) => s }.mkString, "[TOOL_CALLS]get_weather[AR")
    assertEquals(pieces(Seq("[TOOL_CALLS]get_weather[AR"), stream = false).collect { case ResponseEvent.Content(s) => s }.mkString,
      "[TOOL_CALLS]get_weather[AR")
  }

  test("a call whose arguments are no JSON reaches the client as written, whole and streamed") {
    val cases = Seq(
      """[TOOL_CALLS]get_weather[ARGS]not json""" -> "not json",
      """[TOOL_CALLS]get_weather[ARGS]{"city":}""" -> """{"city":}""",
    )
    for (text, args) <- cases; chunks <- Seq(Seq(text), text.map(_.toString)) do
      val streamed = pieces(chunks)
      assertEquals(streamed.collect { case ResponseEvent.CallStart(n) => n }, Seq("get_weather"), text)
      assertEquals(streamed.collect { case ResponseEvent.CallEnd(ok) => ok }, Seq(false), text)
      assertEquals(streamed.collect { case ResponseEvent.Arguments(s) => s }.mkString, args, text)
      assert(!streamed.exists { case ResponseEvent.Calls(_) => true; case _ => false }, text)
      val whole = pieces(chunks, stream = false)
      assertEquals(whole.collect { case ResponseEvent.CallStart(n) => n }, Seq("get_weather"), text)
      assertEquals(whole.collect { case ResponseEvent.CallEnd(ok) => ok }, Seq(false), text)
      assertEquals(whole.collect { case ResponseEvent.Arguments(s) => s }.mkString, args, text)
      assert(!whole.exists { case ResponseEvent.Calls(_) => true; case _ => false }, text)
  }

  test("prose stays content around calls, and markers inside a JSON string do not split the call") {
    val text = """Let me check. [TOOL_CALLS]get_weather[ARGS]{"city":"[TOOL_CALLS]"} Done."""
    val found = pieces(Seq(text))
    assertEquals(found.collect { case ResponseEvent.Content(s) => s }.mkString.trim, "Let me check. Done.")
    assertEquals(started(found), Seq("get_weather" -> """{"city":"[TOOL_CALLS]"}"""))
    assertEquals(calls(pieces(Seq(text), stream = false)), Seq(ToolCall("get_weather", ujson.Obj("city" -> "[TOOL_CALLS]"))))
  }

  test("nested arguments and escaped braces and quotes are read across chunks") {
    val text = """[TOOL_CALLS]get_weather[ARGS]{"a":{"b":"}\"{"},"n":[1,2]}"""
    val found = pieces(text.grouped(3).toVector)
    assertEquals(started(found), Seq("get_weather" -> """{"a":{"b":"}\"{"},"n":[1,2]}"""))
    assertEquals(calls(pieces(text.grouped(3).toVector, stream = false)),
      Seq(ToolCall("get_weather", ujson.read("""{"a":{"b":"}\"{"},"n":[1,2]}"""))))
  }

  test("requests for a Mistral model parse strict and required tool choices") {
    import scallama.Fixtures.ok
    import scallama.StrictToolFormat
    import scallama.server.RequestParser
    import java.nio.charset.StandardCharsets.UTF_8
    val parser = RequestParser("test", true, false, false, toolFormat = StrictToolFormat.MistralCall)
    val strictTool = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "get_weather", "strict" -> true,
      "parameters" -> ujson.Obj("type" -> "object", "properties" -> ujson.Obj("city" -> ujson.Obj("type" -> "string")), "required" -> ujson.Arr("city"))))
    def parse(choice: ujson.Value, parallel: Option[Boolean] = None) =
      val body = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Weather?")),
        "tools" -> ujson.Arr(strictTool), "tool_choice" -> choice)
      parallel.foreach(p => body("parallel_tool_calls") = p)
      parser.parse(body.render().getBytes(UTF_8), chat = true).ok.request
    assertEquals(parse(ujson.Str("auto")).autoTools.keySet, Set("get_weather"))
    val named = parse(ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "get_weather")))
    // The whole call is held, for the prompt ends before the brace of the arguments.
    assertEquals((named.strictTool, named.grammar, named.autoTools.keySet), (None, None, Set("get_weather")))
    assertEquals(parse(ujson.Str("required"), Some(true)).autoTools.keySet, Set("get_weather"))
  }
