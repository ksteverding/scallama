package scallama.server

import scallama.{CompletionRequest, CompletionResult, FinishReason, Prompt}
import scallama.sampling.JsonGrammar
import scallama.tokenizer.{ChatTemplate, ResponseEvent, ResponseReader, SampledText, ToolChoice}
import scala.collection.mutable.ArrayBuffer

class ToolStreamSuite extends munit.FunSuite:
  private val tools = Seq[ujson.Value](ujson.Obj("name" -> "lookup"))
  private val chat  = CompletionRequest(Prompt.Chat(Nil, tools = tools))
  private val grammar = JsonGrammar.compile(ujson.Obj("type" -> "object", "properties" -> ujson.Obj("q" -> ujson.Obj("type" -> "string")))).toOption.get
  private val json = chat.copy(grammar = Some(grammar))
  private val strict = json.copy(strictTool = Some("lookup"))
  private val noReader: Prompt.Chat => ResponseReader = _ => fail("structured output went through the native reader")
  private def reader(template: ChatTemplate, opening: String = ""): Prompt.Chat => ResponseReader =
    chat => ResponseReader(template, chat.thinking, chat.tools, SampledText(opening))

  private class Capture(request: CompletionRequest, makeReader: Prompt.Chat => ResponseReader):
    val deltas = ArrayBuffer.empty[ujson.Obj]
    val output = StreamDeltas.output(request, makeReader, (d, _) => deltas += d)

    def feed(text: String): Unit = output.feed(SampledText(text))
    def calls = deltas.flatMap(_.obj.get("tool_calls").toSeq.flatMap(_.arr))
    def text(field: String): String = deltas.flatMap(_.obj.get(field)).map(_.str).mkString
    def args(index: Int): String = calls.filter(_("index").num == index).map(_("function")("arguments").str).mkString

    def checkCall(index: Int, name: String, arguments: String): Unit =
      val parts = calls.filter(_("index").num == index)
      val first = parts.head
      assert(first("id").str.startsWith("call_"))
      assertEquals(first("type").str, "function")
      assertEquals(first("function")("name").str, name)
      parts.tail.foreach { part =>
        assertEquals(part.obj.keySet.toSet, Set("index", "function"))
        assertEquals(part("function").obj.keySet.toSet, Set("arguments"))
      }
      assertEquals(args(index), arguments)

  private def whole(request: CompletionRequest, text: String, reason: FinishReason, makeReader: Prompt.Chat => ResponseReader): ujson.Obj =
    ChatEvents.answerChoice(request, CompletionResult(text, reason, 1, 0, 1, 0, 0), makeReader)

  test("forced calls and XML parameters count the argument root before whole or streamed success") {
    val limits = scallama.ServingLimits.resolve().copy(jsonDepth = 2)
    val schema = ujson.read("""{"name":"lookup","parameters":{"properties":{"q":{"type":["array","string"]}}}}""")
    val xml = CompletionRequest(Prompt.Chat(Nil, tools = Seq(schema), choice = ToolChoice.Required))
    scallama.Preparation.during(limits, 0) {
      for (request, make, value) <- Seq(
        (strict, noReader, """{"q":[[]]}"""),
        (xml, reader(scallama.tokenizer.templates.Qwen3Coder("")), "<tool_call><function=lookup><parameter=q>[[]]</parameter></function></tool_call>"),
        (xml, reader(scallama.tokenizer.templates.Qwen3Coder("")), "<tool_call><function=lookup><parameter=q>[[[]]]</parameter></function></tool_call>")) do
        val result = CompletionResult(value, FinishReason.Stop, 1, 0, 1, 0, 0)
        val stream = Capture(request, make)
        value.grouped(4).foreach(stream.feed)
        assertNotEquals(stream.output.finish(result), "tool_calls")
        assert(stream.output.lacksCall(result.finish))
        assert(ChatEvents.answered(request, result, make).isLeft)
    }
  }

  private val native = Seq(
    (ChatTemplate.Qwen3, """<tool_call>{"name":"lookup","arguments":""", "}\n</tool_call>"),
    (ChatTemplate.Llama3, """{"name":"lookup","parameters":""", "}"),
  )

  test("both native formats emit named, indexed argument fragments before the argument string closes") {
    val args = ujson.Obj("q" -> "a \"quoted\" } { and backslash \\", "nested" -> ujson.Arr(ujson.Obj("x" -> 1))).render(indent = 2)
    for (template, prefix, suffix) <- native do
      for chunk <- Seq(1, 3, 13, 1000) do
        val stream = Capture(chat, reader(template))
        val split = args.indexOf("quoted") + 2
        (prefix + args.take(split)).grouped(chunk).foreach(stream.feed)
        stream.checkCall(0, "lookup", args.take(split))
        (args.drop(split) + suffix).grouped(chunk).foreach(stream.feed)
        assertEquals(stream.output.finish(FinishReason.Stop), "tool_calls")
        stream.checkCall(0, "lookup", args)
        assertEquals(stream.text("content"), "")
        val choice = whole(chat, prefix + args + suffix, FinishReason.Stop, reader(template))
        assertEquals(ujson.read(choice("message")("tool_calls")(0)("function")("arguments").str), ujson.read(args))
        assertEquals(choice("finish_reason").str, "tool_calls")
  }

  test("Qwen3 JSON calls accept parameters as the arguments name whole and streamed") {
    val wire = """<tool_call>{"name":"lookup","parameters":{"city":"Paris"}}</tool_call>"""
    val args = """{"city":"Paris"}"""
    for chunk <- Seq(1, 3, 1000) do
      val stream = Capture(chat, reader(ChatTemplate.Qwen3))
      wire.grouped(chunk).foreach(stream.feed)
      assertEquals(stream.output.finish(FinishReason.Stop), "tool_calls")
      stream.checkCall(0, "lookup", args)
      assertEquals(stream.text("content"), "")
    val choice = whole(chat, wire, FinishReason.Stop, reader(ChatTemplate.Qwen3))
    assertEquals(choice("finish_reason").str, "tool_calls")
    assertEquals(ujson.read(choice("message")("tool_calls")(0)("function")("arguments").str), ujson.read(args))
    val buffered = ResponseReader(ChatTemplate.Qwen3, false, tools)
    val calls = (buffered.feed(wire) ++ buffered.finish()).collect { case ResponseEvent.Calls(found) => found }.flatten
    assertEquals(calls.map(call => call.name -> call.arguments), Seq("lookup" -> ujson.read(args)))
  }

  test("the native reader keeps the request depth when a call closes outside its request thread") {
    import scallama.tokenizer.ResponseEvent
    val limits = scallama.ServingLimits.resolve().copy(jsonDepth = 3)
    def read(streaming: Boolean, value: String) =
      val reader = scallama.Preparation.during(limits, 0) {
        val whole = ResponseReader(ChatTemplate.Qwen3, false, tools)
        if streaming then whole.streaming else whole
      }
      val call = s"""<tool_call>{"name":"lookup","arguments":{"x":$value}}</tool_call>"""
      reader.feed(call) ++ reader.finish()
    assert(read(false, "[]").exists { case ResponseEvent.Calls(_) => true; case _ => false })
    assert(!read(false, "[[[]]]").exists { case ResponseEvent.Calls(_) => true; case _ => false })
    assert(read(true, "[[[]]]").contains(ResponseEvent.CallEnd(false)))
  }

  test("Qwen reasoning, content and adjacent calls survive any chunk boundary, including marker text inside arguments") {
    val args = """{"q":"</tool_call> <think> <tool_call>"}"""
    val first = s"""<tool_call>{"name":"lookup","arguments":$args}</tool_call>"""
    val text = "<think>reason</think>checking" + first + """<tool_call>{"name":"next","arguments":{}}</tool_call> done"""
    for split <- 0 to text.length do
      val stream = Capture(chat, reader(ChatTemplate.Qwen3))
      stream.feed(text.take(split))
      stream.feed(text.drop(split))
      assertEquals(stream.output.finish(FinishReason.Stop), "tool_calls")
      assertEquals(stream.text("reasoning_content"), "reason")
      assertEquals(stream.text("content"), "checkingdone")
      stream.checkCall(0, "lookup", args)
      stream.checkCall(1, "next", "{}")
      assertEquals(stream.calls.flatMap(_.obj.get("id")).distinct.size, 2)
  }

  test("ordinary Gemma and Granite calls keep closing marker text in arguments") {
    val quote = ChatTemplate.Gemma4.quoteMarker
    val gemmaValue = "before<tool_call|>after"
    val graniteValue = "before</tool_call>after"
    val gemma = s"<|tool_call>call:lookup{q:$quote$gemmaValue$quote}<tool_call|>"
    val granite = s"<tool_call><function=lookup><parameter=q>$graniteValue</parameter></function></tool_call>"
    for (template, wire, value) <- Seq((ChatTemplate.Gemma4, gemma, gemmaValue), (ChatTemplate.Granite4, granite, graniteValue)) do
      val stream = Capture(chat, reader(template))
      wire.grouped(1).foreach(stream.feed)
      assertEquals(stream.output.finish(FinishReason.Stop), "tool_calls", template.toString)
      assertEquals(stream.calls.count(_.obj.contains("id")), 1)
      assertEquals(stream.calls.head("function")("name").str, "lookup")
      assertEquals(ujson.read(stream.args(0))("q").str, value)
      assertEquals(stream.text("content"), "")
  }

  test("ordinary Llama JSON with a name and no arguments remains answer content") {
    val text = """{"name":"Alice","age":30}"""
    val choice = whole(chat, text, FinishReason.Stop, reader(ChatTemplate.Llama3))
    val message = choice("message")
    assertEquals(message("content").strOpt, Option(text))
    assert(!message.obj.contains("tool_calls"))
    assertEquals(choice("finish_reason").str, "stop")
  }

  test("Llama tagged and semicolon-separated calls keep consecutive indexes across token boundaries") {
    val args = """{"q":"; { </think> }"}"""
    val text = s""" <|python_tag|>{"type":"function","function":"lookup","parameters":$args}; {"name":"next","arguments":{}}"""
    for chunk <- Seq(1, 2, 7, text.length) do
      val stream = Capture(chat, reader(ChatTemplate.Llama3))
      text.grouped(chunk).foreach(stream.feed)
      assertEquals(stream.output.finish(FinishReason.Stop), "tool_calls")
      stream.checkCall(0, "lookup", args)
      stream.checkCall(1, "next", "{}")
      assertEquals(stream.text("content"), "")
  }

  test("prompt-prefilled tool names and argument braces are emitted once") {
    for (template, _, suffix) <- native; forced <- Seq(None, Some("lookup")) do
      val opening = template.toolSyntax.get.opening(forced)
      val named   = template.toolSyntax.get.opening(Some("lookup"))
      val stream  = Capture(chat, reader(template, opening))
      val rest    = named.stripPrefix(opening) + """"q":"hello"}""" + suffix
      rest.grouped(2).foreach(stream.feed)
      assertEquals(stream.output.finish(FinishReason.Stop), "tool_calls")
      stream.checkCall(0, "lookup", """{"q":"hello"}""")
  }

  test("whole-call fallback preserves alternate JSON key order, XML parameters and malformed text") {
    val granite = """<tool_call><function=lookup><parameter=q>7</parameter></function></tool_call>"""
    val args = """{"q":7}"""
    for (template, text) <- Seq(
      ChatTemplate.Qwen3 -> s"""<tool_call>{"arguments":$args,"name":"lookup"}</tool_call>""",
      ChatTemplate.Llama3 -> s"""{"parameters":$args,"name":"lookup"}""",
      ChatTemplate.Granite4 -> granite,
    ) do
      val stream = Capture(chat, reader(template))
      text.grouped(1).foreach(stream.feed)
      assertEquals(stream.output.finish(FinishReason.Stop), "tool_calls")
      stream.checkCall(0, "lookup", args)
      assertEquals(stream.calls.size, 1)
    for (template, text) <- Seq(ChatTemplate.Qwen3 -> "<tool_call>oops</tool_call>", ChatTemplate.Llama3 -> "Just {an} answer.") do
      val stream = Capture(chat, reader(template))
      text.grouped(1).foreach(stream.feed)
      assertEquals(stream.output.finish(FinishReason.Stop), "stop")
      assertEquals(stream.text("content"), text)
      assert(stream.calls.isEmpty)
  }

  test("a native argument object cut off mid-string retains its fragments and length finish") {
    for (template, prefix, _) <- native do
      val stream = Capture(chat, reader(template))
      stream.feed(prefix + """{"q":"part""")
      assertEquals(stream.output.finish(FinishReason.Length), "length")
      stream.checkCall(0, "lookup", """{"q":"part""")
  }

  test("balanced invalid arguments and malformed or truncated native envelopes never finish as tool_calls") {
    for (template, prefix, suffix) <- native do
      val end = if template == ChatTemplate.Qwen3 then "</tool_call>" else ""
      val rejected = Seq(
        "{bad}" + suffix, """{"q":}""" + suffix, """{"q":[1,]}""" + suffix,
        """{"q":01}""" + suffix, "{\"q\":\"a\nb\"}" + suffix, """{"q":"\z"}""" + suffix,
        """{"q":"ok"},"extra":}""" + end, """{"q":"ok"},"name":"other"}""" + end,
        "{}" + end, """{"q":"unterminated""" + suffix, "{}garbage" + suffix,
        "{} } junk" + end,
      ) ++ Option.when(end.nonEmpty)("{} }")
      for tail <- rejected; chunk <- Seq(1, 4, 1000); reason <- FinishReason.values do
        val stream = Capture(chat, reader(template))
        (prefix + tail).grouped(chunk).foreach(stream.feed)
        assertEquals(stream.output.finish(reason), reason.tag, s"$template, $tail, chunk $chunk")
        assertEquals(stream.calls.count(_.obj.contains("id")), 1)
  }

  test("Qwen preserves prose between a completed JSON object and its tool closing marker") {
    val prose = "I will look it up."
    val stream = Capture(chat, reader(ChatTemplate.Qwen3))
    stream.feed("""<tool_call>{"name":"lookup","arguments":{}}""" + prose)
    stream.feed("</tool_call>")
    assertEquals(stream.output.finish(FinishReason.Stop), "stop")
    assert(stream.text("content").contains(prose))
  }

  test("a malformed Qwen call releases the next content and call without recycling its index") {
    val bad = """<tool_call>{"name":"first","arguments":{"q":1</tool_call>"""
    val good = """<tool_call>{"name":"second","arguments":{}}</tool_call>"""
    for chunk <- Seq(1, 3, 1000) do
      val stream = Capture(chat, reader(ChatTemplate.Qwen3))
      (bad + "after" + good + "done").grouped(chunk).foreach(stream.feed)
      assertEquals(stream.output.finish(FinishReason.Stop), "stop")
      assertEquals(stream.text("content"), "afterdone")
      stream.checkCall(0, "first", """{"q":1""")
      stream.checkCall(1, "second", "{}")
      for malformed <- Seq("<tool_call>oops</tool_call>", "<tool_call>{", """<tool_call>{"name":"cut"}""") do
        val mixed = Capture(chat, reader(ChatTemplate.Qwen3))
        (good + malformed).grouped(chunk).foreach(mixed.feed)
        assertEquals(mixed.output.finish(FinishReason.Length), "length")
        assertEquals(mixed.text("content"), malformed)
  }

  test("Llama validates the remainder after a call and preserves trailing prose and alternate spellings") {
    val first = """{"name":"first","parameters":{"q":3},"extra":"} here"}"""
    val second = """{"arguments":{},"function":"second"}"""
    for chunk <- Seq(1, 3, 1000) do
      val valid = Capture(chat, reader(ChatTemplate.Llama3))
      (first + "; " + second).grouped(chunk).foreach(valid.feed)
      assertEquals(valid.output.finish(FinishReason.Stop), "tool_calls")
      valid.checkCall(0, "first", """{"q":3}""")
      valid.checkCall(1, "second", "{}")
      for tail <- Seq(" trailing prose", "; not a call", ";") do
        val invalid = Capture(chat, reader(ChatTemplate.Llama3))
        (first + tail).grouped(chunk).foreach(invalid.feed)
        assertEquals(invalid.output.finish(FinishReason.Stop), "stop", tail)
        assertEquals(invalid.text("content").trim, tail.stripPrefix(";").trim)
  }

  test("buffered Llama objects keep marker strings and require a JSON object on each side of a separator") {
    val args = """{"q":"; { <think>data</think>"}"""
    val first = s"""{"parameters":$args,"name":"first"}"""
    val second = """{"function":"second","arguments":{}}"""
    for chunk <- Seq(1, 1000) do
      val stream = Capture(chat, reader(ChatTemplate.Llama3))
      (first + "; " + second).grouped(chunk).foreach(stream.feed)
      assertEquals(stream.output.finish(FinishReason.Stop), "tool_calls")
      stream.checkCall(0, "first", args)
      stream.checkCall(1, "second", "{}")
      for invalid <- Seq(";" + first, first + ";", first + ";;" + second, """{"parameters":<think>x</think>{},"name":"first"}""") do
        val rejected = Capture(chat, reader(ChatTemplate.Llama3))
        invalid.grouped(chunk).foreach(rejected.feed)
        assertEquals(rejected.output.finish(FinishReason.Stop), "stop", invalid)
        assert(rejected.calls.isEmpty)
  }

  test("buffered Qwen arguments keep literal closing tags and both formats reject scalar arguments") {
    val args = """{"q":"</tool_call>"}"""
    for chunk <- Seq(1, 5, 1000) do
      val text = s"""<tool_call>{"arguments":$args,"name":"lookup"}</tool_call>after"""
      val stream = Capture(chat, reader(ChatTemplate.Qwen3))
      text.grouped(chunk).foreach(stream.feed)
      assertEquals(stream.output.finish(FinishReason.Stop), "tool_calls")
      assertEquals(stream.text("content"), "after")
      stream.checkCall(0, "lookup", args)
      for (template, prefix, suffix) <- native do
        val invalid = Capture(chat, reader(template))
        val scalar = prefix + "false" + suffix
        scalar.grouped(chunk).foreach(invalid.feed)
        assertEquals(invalid.output.finish(FinishReason.Stop), "stop")
        assertEquals(invalid.text("content"), scalar)
        assert(invalid.calls.isEmpty)
  }

  test("buffered and incremental calls share one sequence of indexes") {
    val first = """<tool_call>{"arguments":{},"name":"first"}</tool_call>"""
    val next  = """<tool_call>{"name":"next","arguments":{"q":3}}</tool_call>"""
    val third = """<tool_call>{"name":"last"}</tool_call>"""
    val stream = Capture(chat, reader(ChatTemplate.Qwen3))
    (first + next + third).grouped(3).foreach(stream.feed)
    assertEquals(stream.output.finish(FinishReason.Stop), "tool_calls")
    stream.checkCall(0, "first", "{}")
    stream.checkCall(1, "next", """{"q":3}""")
    stream.checkCall(2, "last", "{}")
    assertEquals(stream.calls.flatMap(_.obj.get("id")).distinct.size, 3)
  }

  test("chat without tools and raw completions keep literal call markers") {
    val text = """<tool_call>{"name":"lookup","arguments":{}}</tool_call>"""
    val plain = chat.copy(prompt = Prompt.Chat(Nil))
    for request <- Seq(plain, CompletionRequest(Prompt.Raw("raw"))) do
      val stream = Capture(request, reader(ChatTemplate.Qwen3))
      text.grouped(2).foreach(stream.feed)
      assertEquals(stream.output.finish(FinishReason.Stop), "stop")
      assertEquals(stream.text("content"), text)
      assert(stream.calls.isEmpty)
  }

  test("strict responses preserve JSON text verbatim in both API modes") {
    val body = """  { "q" : "<think>x</think><tool_call></tool_call>\n" }  """
    for reason <- FinishReason.values do
      val stream = Capture(json, noReader)
      body.grouped(2).foreach(stream.feed)
      assertEquals(stream.output.finish(reason), reason.tag)
      assertEquals(stream.deltas.map(_("content").str).toList, body.grouped(2).toList)
      val choice = whole(json, body, reason, noReader)
      assertEquals(choice("message"), ujson.Obj("role" -> "assistant", "content" -> body): ujson.Value)
      assertEquals(choice("finish_reason").str, reason.tag)
  }

  test("strict tools send the selected name once and expose raw argument JSON even at a length cutoff") {
    val body = """{ "q" : "</tool_call>;<think>abc</think>" }"""
    for (reason, text, expected) <- Seq((FinishReason.Stop, body, "tool_calls"), (FinishReason.Length, body.take(20), "length")) do
      val stream = Capture(strict, noReader)
      text.grouped(3).foreach(stream.feed)
      assertEquals(stream.output.finish(reason), expected)
      stream.checkCall(0, "lookup", text)
      assertEquals(stream.calls.head("function")("arguments").str, "")
      assertEquals(stream.calls.tail.map(_("function")("arguments").str).toList, text.grouped(3).toList)
      val choice = whole(strict, text, reason, noReader)
      assertEquals(choice("finish_reason").str, expected)
      assert(choice("message")("content").isNull)
      val call = choice("message")("tool_calls")(0)
      assertEquals(call("function"), ujson.Obj("name" -> "lookup", "arguments" -> text): ujson.Value)
      assertEquals(call("type").str, "function")
      assert(call("id").str.startsWith("call_"))
      assert(!call.obj.contains("index"))
  }

  private def demanding(choice: ToolChoice) = CompletionRequest(Prompt.Chat(Nil, tools = tools, choice = choice))
  private def streamed(request: CompletionRequest, text: String, reason: FinishReason, opening: String): Seq[String] =
    val events = ArrayBuffer.empty[String]
    ChatEvents.streamEvents(Parsed(request, stream = true, includeUsage = true), ChatEvents.Reply("test", chat = true), reader(ChatTemplate.Qwen3, opening), events += _) { feed =>
      text.grouped(5).foreach(s => feed(SampledText(s)))
      Right(CompletionResult(text, reason, 1, 0, 1, 0, 0))
    }
    events.toSeq

  test("a demanded call that the model does not make is an error, whole and streamed, and not an answer") {
    val syntax = ChatTemplate.Qwen3.toolSyntax.get
    val prose  = "I would rather not call anything."
    for (choice, opening) <- Seq(ToolChoice.Required -> syntax.opening(None), ToolChoice.Function("lookup") -> syntax.opening(Some("lookup")), ToolChoice.Required -> "") do
      val request = demanding(choice)
      val refusal = ChatEvents.answered(request, CompletionResult(prose, FinishReason.Stop, 1, 0, 1, 0, 0), reader(ChatTemplate.Qwen3, opening)).left.toOption.get
      assertEquals((refusal.status, refusal.code), (500, "tool_call_missing"))
      assert(refusal.message.contains(prose), refusal.message)
      val events = streamed(request, prose, FinishReason.Stop, opening)
      val error  = ujson.read(events.last)("error")
      assertEquals((error("code").str, error("type").str), ("tool_call_missing", "server_error"))
      // Neither a finish reason nor the end mark of a stream that went well.
      assert(!events.contains("[DONE]") && events.init.forall(e => ujson.read(e)("choices").arr.forall(_("finish_reason").isNull)), events)
  }

  for (name, template, tail) <- Seq(
    ("Flint", scallama.tokenizer.templates.Flint, "<arg_key>city</arg_key><arg_value>Paris</arg_value>"),
    ("Granite", ChatTemplate.Granite4, "</function>\n"),
    ("Gemma", ChatTemplate.Gemma4, "}"),
  ) do test(s"a forced $name call without its closing mark is tool_call_missing") {
    val request = CompletionRequest(Prompt.Chat(Nil, tools = tools, choice = ToolChoice.Function("lookup")))
    val opening = template.toolSyntax.get.opening(Some("lookup"))
    val result = CompletionResult(tail, FinishReason.Stop, 1, 0, 1, 0, 0)
    val refusal = ChatEvents.answered(request, result, reader(template, opening)).left.toOption.get
    assertEquals((refusal.status, refusal.code), (500, "tool_call_missing"))
    val events = ArrayBuffer.empty[String]
    ChatEvents.streamEvents(Parsed(request, stream = true, includeUsage = true), ChatEvents.Reply("test", chat = true), reader(template, opening), events += _) { feed =>
      tail.grouped(5).foreach(s => feed(SampledText(s)))
      Right(result)
    }
    val error = ujson.read(events.last)("error")
    assertEquals((error("code").str, error("type").str), ("tool_call_missing", "server_error"))
    assert(!events.contains("[DONE]"), events)
  }

  test("a demanded call whose closing mark the model left out is the same answer whole and streamed") {
    val syntax = ChatTemplate.Qwen3.toolSyntax.get
    val made   = """lookup", "arguments": {"q": "x"}}"""
    for choice <- Seq(ToolChoice.Required, ToolChoice.Function("lookup")) do
      val opening = syntax.opening(Option.when(choice != ToolChoice.Required)("lookup"))
      val whole   = ChatEvents.answered(demanding(choice), CompletionResult(made, FinishReason.Stop, 1, 0, 1, 0, 0), reader(ChatTemplate.Qwen3, opening))
      val events  = streamed(demanding(choice), made, FinishReason.Stop, opening)
      assertEquals(whole.isRight, events.last == "[DONE]", s"$choice: whole $whole, streamed ${events.last}")
  }

  test("an automatic call cut off before its closing mark is not a tool call, whole or streamed") {
    val made = """<tool_call>{"name":"lookup","arguments":{"q":"x"}}"""
    for reason <- Seq(FinishReason.Length, FinishReason.Context) do
      val choice = whole(chat, made, reason, reader(ChatTemplate.Qwen3))
      assertEquals(choice("finish_reason").str, reason.tag, s"whole: $reason")
      val events = streamed(chat, made, reason, "")
      assertEquals(events.last, "[DONE]")
      assert(events.exists(e => e != "[DONE]" && ujson.read(e)("choices").arr.exists(_("finish_reason") == ujson.Str(reason.tag))), events)
  }

  test("an analysis function ended by end leaves a following Harmony call as tool_calls in chat") {
    import scallama.tokenizer.templates.Harmony
    import scallama.tokenizer.HarmonySamples
    val h = Harmony.fromTemplate(None)
    val offered = Seq[ujson.Value](ujson.Obj("name" -> "exec_command"))
    val request = CompletionRequest(Prompt.Chat(Nil, tools = offered))
    val make: Prompt.Chat => ResponseReader = chat => ResponseReader(h, chat.thinking, chat.tools, controls = HarmonySamples.controls)
    val first = """{"cmd":"first"}"""
    val second = """{"cmd":"second"}"""
    val wire = HarmonySamples.sampled(Seq(Harmony.Start -> true, "assistant" -> false, Harmony.Channel -> true,
      "analysis to=functions.exec_command" -> false, Harmony.Body -> true, first -> false, Harmony.End -> true,
      Harmony.Start -> true, "assistant" -> false, Harmony.Channel -> true, "commentary to=functions.exec_command " -> false,
      Harmony.Constrain -> true, "json" -> false, Harmony.Body -> true, second -> false, Harmony.Call -> true))
    val result = CompletionResult(wire, FinishReason.Stop, 1, 0, 1, 0, 0)
    val choice = ChatEvents.answered(request, result, make).toOption.get
    assertEquals(choice("finish_reason").str, "tool_calls")
    assertEquals(choice("message")("reasoning_content").str, first)
    assertEquals(choice("message")("tool_calls")(0)("function"), ujson.Obj("name" -> "exec_command", "arguments" -> second))
    for at <- 0 to wire.text.length do
      val stream = Capture(request, make)
      stream.output.feed(wire.slice(0, at))
      stream.output.feed(wire.slice(at, wire.text.length))
      assertEquals(stream.output.finish(result), "tool_calls", s"cut at $at")
      assertEquals(stream.calls.map(_("function")("name").str).toList, List("exec_command"))
  }

  private def checkMalformedArguments(template: ChatTemplate): Unit =
    for wire <- Seq("""[TOOL_CALLS]lookup[ARGS]not json""", """[TOOL_CALLS]lookup[ARGS]{"q":}""", """[TOOL_CALLS]lookup[ARGS]{"q":"cut""") do
      val args = wire.substring(wire.indexOf("[ARGS]") + "[ARGS]".length)
      for chunk <- Seq(1, 5, 1000) do
        val stream = Capture(chat, reader(template))
        wire.grouped(chunk).foreach(stream.feed)
        assertEquals(stream.output.finish(FinishReason.Stop), "stop", wire)
        stream.checkCall(0, "lookup", args)
      val choice = whole(chat, wire, FinishReason.Stop, reader(template))
      assertEquals(choice("finish_reason").str, "stop", wire)
      assertEquals(choice("message")("tool_calls")(0)("function")("arguments").str, args, wire)

  test("a Mistral call whose arguments are no JSON reaches the client as written, with stop") {
    import scallama.tokenizer.templates.Mistral
    checkMalformedArguments(Mistral(Mistral.Generation.V7))
  }

  test("a NemoChonk call whose arguments are no JSON reaches the client as written, with stop") {
    checkMalformedArguments(ChatTemplate.NemoChonk())
  }

  test("a demanded call that is made, an answer cut by a limit and a call left to the model are answers") {
    val syntax = ChatTemplate.Qwen3.toolSyntax.get
    val made   = """lookup", "arguments": {"q": "x"}}""" + "\n</tool_call>"
    val called = ChatEvents.answered(demanding(ToolChoice.Required), CompletionResult(made, FinishReason.Stop, 1, 0, 1, 0, 0), reader(ChatTemplate.Qwen3, syntax.opening(None)))
    assertEquals(called.toOption.get("finish_reason").str, "tool_calls")
    val events = streamed(demanding(ToolChoice.Required), made, FinishReason.Stop, syntax.opening(None))
    assertEquals(events.last, "[DONE]")
    assert(events.exists(e => e != "[DONE]" && ujson.read(e)("choices").arr.exists(_("finish_reason") == ujson.Str("tool_calls"))), events)
    for reason <- Seq(FinishReason.Length, FinishReason.Context) do
      val cut = ChatEvents.answered(demanding(ToolChoice.Required), CompletionResult("I would", reason, 1, 0, 1, 0, 0), reader(ChatTemplate.Qwen3))
      assertEquals(cut.toOption.get("finish_reason").str, "length")
      assertEquals(streamed(demanding(ToolChoice.Required), "I would", reason, "").last, "[DONE]")
    val free = ChatEvents.answered(chat, CompletionResult("Hello.", FinishReason.Stop, 1, 0, 1, 0, 0), reader(ChatTemplate.Qwen3))
    assertEquals(free.toOption.get("message")("content").str, "Hello.")
  }
