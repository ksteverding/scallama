package scallama.server

import scallama.{CompletionRequest, CompletionResult, FinishReason, Prompt}
import scallama.tokenizer.{ChatTemplate, Message, ResponseEvent, ResponseReader, Role, SampledText, ToolCall}
import scala.collection.mutable.ArrayBuffer

class ResponsesEventsSuite extends munit.FunSuite:
  private class Recorded extends AnswerStream.Events:
    val events = ArrayBuffer.empty[CodexStream.Event]
    def apply(data: String): Unit = events += CodexStream.Event("data", ujson.read(data))
    override def event(name: String, data: String): Unit = events += CodexStream.Event(name, ujson.read(data))
    override def endEvent(name: String, data: String): Unit = events += CodexStream.Event(name, ujson.read(data))

  private def result(text: String, finish: FinishReason = FinishReason.Stop, promptTokens: Int = 10,
      cached: Int = 4, completion: Int = 2): CompletionResult =
    CompletionResult(text, finish, promptTokens, cached, completion, 0, 0)

  private def writer(table: Map[String, ResponsesTools.Tool] = Map.empty): ResponsesEvents.Writer =
    ResponsesEvents.Writer(ResponsesEvents.Reply("test"), table)

  private def names(ev: Recorded): Seq[String] = ev.events.map(_.name).toSeq

  test("text streams exact events in order with sequence numbers and usage") {
    val ev = Recorded()
    val w = writer()
    w.start(ev)
    w.piece(ResponseEvent.Content("Hel"), ev)
    w.piece(ResponseEvent.Content("lo"), ev)
    w.finish(result("Hello", completion = 2), "stop", includeUsage = true, ev)
    assertEquals(names(ev), Seq("response.created", "response.in_progress",
      "response.output_item.added", "response.content_part.added",
      "response.output_text.delta", "response.output_text.delta",
      "response.output_text.done", "response.content_part.done", "response.output_item.done",
      "response.completed"))
    assertEquals(ev.events.zipWithIndex.map((e, i) => e.data("sequence_number").num.toInt == i).forall(identity), true)
    val start = ev.events.head.data("response")
    assertEquals(start("object").str, "response")
    assertEquals(start("status").str, "in_progress")
    assertEquals(start("model").str, "test")
    assertEquals(start("store").bool, false)
    val end = ev.events.last.data("response")
    assertEquals(end("status").str, "completed")
    val item = end("output")(0)
    assertEquals(item("type").str, "message")
    assertEquals(item("content")(0)("text").str, "Hello")
    val deltas = ev.events.filter(_.name == "response.output_text.delta").map(_.data("delta").str).toSeq
    assertEquals(deltas, Seq("Hel", "lo"))
    assertEquals(deltas.mkString, item("content")(0)("text").str)
    val usage = end("usage")
    assertEquals(usage("input_tokens").num.toInt, 10)
    assertEquals(usage("input_tokens_details")("cached_tokens").num.toInt, 4)
    assertEquals(usage("output_tokens").num.toInt, 2)
    assertEquals(usage("total_tokens").num.toInt, 12)
    assert(!usage.obj.contains("output_tokens_details"))
    CodexStream.check(ev.events.toSeq)
  }

  test("reasoning streams its own item and text follows as another item") {
    val ev = Recorded()
    val w = writer()
    w.start(ev)
    w.piece(ResponseEvent.Reasoning("why"), ev)
    w.piece(ResponseEvent.Content("answer"), ev)
    w.finish(result("whyanswer"), "stop", includeUsage = true, ev)
    assertEquals(names(ev), Seq("response.created", "response.in_progress",
      "response.output_item.added", "response.reasoning_text.delta", "response.reasoning_text.done", "response.output_item.done",
      "response.output_item.added", "response.content_part.added", "response.output_text.delta",
      "response.output_text.done", "response.content_part.done", "response.output_item.done", "response.completed"))
    val reasoning = ev.events.find(_.name == "response.output_item.done").get.data("item")
    assertEquals(reasoning("type").str, "reasoning")
    assertEquals(reasoning("summary"), ujson.Arr())
    assertEquals(reasoning("content")(0)("type").str, "reasoning_text")
    assertEquals(reasoning("content")(0)("text").str, "why")
    CodexStream.check(ev.events.toSeq)
  }

  test("commentary is a message with a phase and content opens the next item") {
    val ev = Recorded()
    val w = writer()
    w.start(ev)
    w.piece(ResponseEvent.Commentary("checking"), ev)
    w.piece(ResponseEvent.Content("done"), ev)
    w.finish(result("checkingdone"), "stop", includeUsage = true, ev)
    val doneItems = ev.events.filter(_.name == "response.output_item.done").map(_.data("item")).toSeq
    assertEquals(doneItems.map(_.obj.get("phase").flatMap(_.strOpt)), Seq(Some("commentary"), None))
    assertEquals(doneItems.map(_("content")(0)("text").str), Seq("checking", "done"))
    CodexStream.check(ev.events.toSeq)
  }

  test("one function call streams added, argument deltas, done and item done") {
    val ev = Recorded()
    val w = writer(Map("lookup" -> ResponsesTools.Tool.Function("lookup", None)))
    w.start(ev)
    w.piece(ResponseEvent.CallStart("lookup"), ev)
    w.piece(ResponseEvent.Arguments("""{"q":"""), ev)
    w.piece(ResponseEvent.Arguments("""1}"""), ev)
    w.piece(ResponseEvent.CallEnd(true), ev)
    w.finish(result(""), "tool_calls", includeUsage = true, ev)
    assertEquals(names(ev), Seq("response.created", "response.in_progress",
      "response.output_item.added", "response.function_call_arguments.delta", "response.function_call_arguments.delta",
      "response.function_call_arguments.done", "response.output_item.done", "response.completed"))
    val added = ev.events.find(_.name == "response.output_item.added").get.data("item")
    assertEquals(added("type").str, "function_call")
    assertEquals(added("name").str, "lookup")
    assert(added("call_id").str.startsWith("call_"))
    assertEquals(ev.events.filter(_.name == "response.function_call_arguments.delta").map(_.data("delta").str).toSeq, Seq("""{"q":""", "1}"))
    assertEquals(ev.events.find(_.name == "response.function_call_arguments.done").get.data("arguments").str, """{"q":1}""")
    assertEquals(ev.events.find(_.name == "response.output_item.done").get.data("item")("arguments").str, """{"q":1}""")
    CodexStream.check(ev.events.toSeq)
  }

  test("custom and namespace calls name their input or namespace apart") {
    val table = Map(
      "apply_patch" -> ResponsesTools.Tool.Custom("apply_patch", None),
      "mcp__goals__get_goal" -> ResponsesTools.Tool.Function("get_goal", Some("goals")),
    )
    val ev = Recorded()
    val w = writer(table)
    w.start(ev)
    w.piece(ResponseEvent.CallStart("apply_patch"), ev)
    w.piece(ResponseEvent.Arguments("""{"input":"*** Begin Patch"}"""), ev)
    w.piece(ResponseEvent.CallEnd(true), ev)
    w.piece(ResponseEvent.CallStart("mcp__goals__get_goal"), ev)
    w.piece(ResponseEvent.Arguments("{}"), ev)
    w.piece(ResponseEvent.CallEnd(true), ev)
    w.finish(result(""), "tool_calls", includeUsage = true, ev)
    assertEquals(names(ev), Seq("response.created", "response.in_progress",
      "response.output_item.added", "response.custom_tool_call_input.delta", "response.custom_tool_call_input.done", "response.output_item.done",
      "response.output_item.added", "response.function_call_arguments.delta", "response.function_call_arguments.done", "response.output_item.done",
      "response.completed"))
    val done = ev.events.filter(_.name == "response.output_item.done").map(_.data("item"))
    assertEquals(done(0)("type").str, "custom_tool_call")
    assertEquals(done(0)("name").str, "apply_patch")
    assertEquals(done(0)("input").str, "*** Begin Patch")
    assertEquals(done(1)("type").str, "function_call")
    assertEquals(done(1)("name").str, "get_goal")
    assertEquals(done(1)("namespace").str, "goals")
    assertEquals(ev.events.filter(_.name == "response.custom_tool_call_input.delta").map(_.data("delta").str).toSeq, Seq("*** Begin Patch"))
    CodexStream.check(ev.events.toSeq)
  }

  test("several calls are several items in the model's order") {
    val ev = Recorded()
    val w = writer()
    w.start(ev)
    w.piece(ResponseEvent.Calls(Seq(ToolCall("a", ujson.Obj("x" -> 1)), ToolCall("b", ujson.Obj("y" -> 2)))), ev)
    w.finish(result(""), "tool_calls", includeUsage = true, ev)
    assertEquals(names(ev), Seq("response.created", "response.in_progress",
      "response.output_item.added", "response.function_call_arguments.delta", "response.function_call_arguments.done", "response.output_item.done",
      "response.output_item.added", "response.function_call_arguments.delta", "response.function_call_arguments.done", "response.output_item.done",
      "response.completed"))
    assertEquals(ev.events.filter(_.name == "response.output_item.done").map(_.data("item")("name").str).toSeq, Seq("a", "b"))
    assertEquals(ev.events.filter(_.name == "response.output_item.done").map(_.data("output_index").num.toInt).toSeq, Seq(0, 1))
    CodexStream.check(ev.events.toSeq)
  }

  test("a cut answer closes open text as incomplete and an open call gets no done event") {
    val textEv = Recorded()
    val textWriter = writer()
    textWriter.start(textEv)
    textWriter.piece(ResponseEvent.Content("partial"), textEv)
    textWriter.finish(result("partial", FinishReason.Length), "length", includeUsage = true, textEv)
    assertEquals(names(textEv), Seq("response.created", "response.in_progress",
      "response.output_item.added", "response.content_part.added", "response.output_text.delta",
      "response.output_text.done", "response.content_part.done", "response.output_item.done", "response.incomplete"))
    val textItem = textEv.events.find(_.name == "response.output_item.done").get.data("item")
    assertEquals(textItem("status").str, "incomplete")
    val textEnd = textEv.events.last.data("response")
    assertEquals(textEnd("status").str, "incomplete")
    assertEquals(textEnd("incomplete_details")("reason").str, "max_output_tokens")
    CodexStream.check(textEv.events.toSeq)

    val callEv = Recorded()
    val callWriter = writer(Map("lookup" -> ResponsesTools.Tool.Function("lookup", None)))
    callWriter.start(callEv)
    callWriter.piece(ResponseEvent.CallStart("lookup"), callEv)
    callWriter.piece(ResponseEvent.Arguments("""{"q":"""), callEv)
    callWriter.piece(ResponseEvent.CallEnd(false), callEv)
    callWriter.finish(result("", FinishReason.Length), "length", includeUsage = true, callEv)
    assertEquals(names(callEv), Seq("response.created", "response.in_progress",
      "response.output_item.added", "response.function_call_arguments.delta", "response.incomplete"))
    val callEnd = callEv.events.last.data("response")
    assertEquals(callEnd("status").str, "incomplete")
    assertEquals(callEnd("output").arr.size, 0)
    CodexStream.check(callEv.events.toSeq)
  }

  test("a call that does not parse is a done item as written") {
    val text = """<tool_call>{"name": "lookup", "arguments": {"q": oops}}</tool_call>"""
    val offered = Seq[ujson.Value](ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "lookup")))
    val reader: Prompt.Chat => ResponseReader = chat => ResponseReader(ChatTemplate.Qwen3, chat.thinking, chat.tools)
    val ev = Recorded()
    val table = Map("lookup" -> ResponsesTools.Tool.Function("lookup", None))
    AnswerStream.streamEvents(Parsed(CompletionRequest(Prompt.Chat(Nil, tools = offered)), stream = true, includeUsage = true), reader, writer(table), ev) { feed =>
      feed(SampledText(text))
      Right(result(text))
    }
    CodexStream.check(ev.events.toSeq)
    val item = ev.events.find(_.name == "response.output_item.done").get.data("item")
    assertEquals((item("name").str, item("arguments").str, item("status").str), ("lookup", """{"q": oops}""", "completed"))
    assertEquals(ev.events.last.data("response")("output"), ujson.Arr(item))
  }

  test("a custom call whose arguments are no JSON has them as its input") {
    val ev = Recorded()
    val w = writer(Map("apply_patch" -> ResponsesTools.Tool.Custom("apply_patch", None)))
    w.start(ev)
    Seq(ResponseEvent.CallStart("apply_patch"), ResponseEvent.Arguments("*** Begin Patch"), ResponseEvent.CallEnd(false)).foreach(w.piece(_, ev))
    w.finish(result(""), "stop", includeUsage = true, ev)
    CodexStream.check(ev.events.toSeq)
    assertEquals(ev.events.last.data("response")("output")(0)("input").str, "*** Begin Patch")
  }

  test("a stream that is stopped before an event is written has no gap in its numbers") {
    for (stopped, before) <- Seq("response.created" -> 0, "response.output_item.added" -> 2, "response.output_text.delta" -> 4, "response.content_part.done" -> 6) do
      val ev = new Recorded:
        var stops = true
        override def event(name: String, data: String): Unit =
          if stops && name == stopped then
            stops = false
            throw scallama.WorkScope.Stopped(scallama.CancelReason.WorkTimeout)
          super.event(name, data)
      val w = writer()
      intercept[scallama.WorkScope.Stopped] {
        w.start(ev)
        w.piece(ResponseEvent.Content("Hello"), ev)
        w.finish(result("Hello"), "stop", includeUsage = true, ev)
      }
      assertEquals(ev.events.size, before)
      w.fail(HttpError.invalid("out of time"), ev)
      CodexStream.check(ev.events.toSeq)
  }

  test("a stream that fails before its first event still starts as every stream does") {
    val ev = Recorded()
    writer().fail(HttpError.invalid("out of time"), ev)
    assertEquals(names(ev), Seq("response.created", "response.in_progress", "response.failed"))
    CodexStream.check(ev.events.toSeq)
  }

  test("a long item costs in proportion to its length") {
    val bean = java.lang.management.ManagementFactory.getPlatformMXBean(classOf[com.sun.management.ThreadMXBean])
    val unsent = new AnswerStream.Events:
      def apply(data: String): Unit = ()
    val size = 20_000
    for (first, piece) <- Seq(ResponseEvent.Content("four") -> ResponseEvent.Content("four"), ResponseEvent.Reasoning("four") -> ResponseEvent.Reasoning("four"),
        ResponseEvent.CallStart("lookup") -> ResponseEvent.Arguments("four")) do
      val w = writer()
      w.piece(first, unsent)
      val before = bean.getCurrentThreadAllocatedBytes
      for _ <- 1 to size do w.piece(piece, unsent)
      val each = (bean.getCurrentThreadAllocatedBytes - before) / size
      assert(each < 10_000, s"$each bytes for each $piece")
  }

  test("a failure in the middle ends with response.failed and no completed event") {
    val ev = Recorded()
    val w = writer()
    w.start(ev)
    w.piece(ResponseEvent.Content("partial"), ev)
    w.fail(HttpError.invalid("boom"), ev)
    assertEquals(names(ev), Seq("response.created", "response.in_progress",
      "response.output_item.added", "response.content_part.added", "response.output_text.delta", "response.failed"))
    val response = ev.events.last.data("response")
    assertEquals(response("status").str, "failed")
    assertEquals(response("error")("code").str, "invalid_request")
    assertEquals(response("error")("message").str, "boom")
    CodexStream.check(ev.events.toSeq)
  }

  test("signs of life are response.in_progress events") {
    val ev = Recorded()
    val w = writer()
    w.start(ev)
    w.alive(ev)
    w.alive(ev)
    assertEquals(names(ev), Seq("response.created", "response.in_progress", "response.in_progress", "response.in_progress"))
    assert(ev.events.tail.forall(_.data("response")("status").str == "in_progress"))
    assertEquals(ev.events.zipWithIndex.map((e, i) => e.data("sequence_number").num.toInt == i).forall(identity), true)
  }

  test("the whole answer is the stream's final response") {
    val request = CompletionRequest(Prompt.Chat(Nil))
    val reader: Prompt.Chat => ResponseReader = chat => ResponseReader(ChatTemplate.Qwen3, chat.thinking, chat.tools)
    val res = result("<think>why</think>Hello", promptTokens = 12, cached = 5, completion = 7)
    val whole = AnswerStream.answer(ResponsesEvents.Writer(ResponsesEvents.Reply("test"), Map.empty), request, reader)(_ => Right(res))
      .fold(error => fail(error.message), identity)
    val ev = Recorded()
    val w = ResponsesEvents.Writer(ResponsesEvents.Reply("test"), Map.empty)
    w.start(ev)
    reader(Prompt.Chat(Nil)).replay(res).foreach(w.piece(_, ev))
    w.finish(res, "stop", includeUsage = true, ev)
    assertEquals(whole("status").str, "completed")
    val streamed = ev.events.last.data("response")
    assertEquals(whole("usage"), streamed("usage"))
    assertEquals(whole("output").arr.toSeq.map(item => (item("type").str, item("status").str, item("content"))),
      streamed("output").arr.toSeq.map(item => (item("type").str, item("status").str, item("content"))))
    CodexStream.check(ev.events.toSeq)
  }

  test("a retried repeated call after reasoning was streamed keeps one writer and one sequence") {
    val name = "get_weather"
    val offered = Seq[ujson.Value](ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name)))
    val history = Seq(
      Message(Role.User, "Weather in Paris?"),
      Message(Role.Assistant, "", Seq(ToolCall(name, ujson.Obj("city" -> "Paris")))),
      Message(Role.Tool, "sunny"),
      Message(Role.Assistant, "", Seq(ToolCall(name, ujson.Obj("city" -> "Paris")))),
      Message(Role.Tool, "sunny"),
    )
    val request = CompletionRequest(Prompt.Chat(history, tools = offered))
    val reader: Prompt.Chat => ResponseReader = chat => ResponseReader(ChatTemplate.Qwen3, chat.thinking, chat.tools)
    val ev = Recorded()
    val w = ResponsesEvents.Writer(ResponsesEvents.Reply("test"), Map(name -> ResponsesTools.Tool.Function(name, None)))
    val first = """<think>why</think><tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>"""
    val retried = "It is sunny"
    AnswerStream.streamEvents(Parsed(request, stream = true, includeUsage = true), reader, w, ev,
      Some { feed => feed(SampledText(retried)); Right(result(retried)) }) { feed =>
        feed(SampledText(first))
        Right(result(first))
      }
    CodexStream.check(ev.events.toSeq)
    assertEquals(names(ev).last, "response.completed")
    val output = ev.events.last.data("response")("output").arr.toSeq
    assertEquals(output.map(_("type").str), Seq("reasoning", "message"))
    assertEquals(output(1)("content")(0)("text").str, "It is sunny")
    assertEquals(ev.events.filter(_.name == "response.output_item.added").map(_.data("output_index").num.toInt).toSeq, Seq(0, 1))
  }

  test("a whole answer retries a repeated call without tools") {
    val name = "get_weather"
    val offered = Seq[ujson.Value](ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name)))
    val history = Seq(
      Message(Role.User, "Weather in Paris?"),
      Message(Role.Assistant, "", Seq(ToolCall(name, ujson.Obj("city" -> "Paris")))),
      Message(Role.Tool, "sunny"),
      Message(Role.Assistant, "", Seq(ToolCall(name, ujson.Obj("city" -> "Paris")))),
      Message(Role.Tool, "sunny"),
    )
    val request = CompletionRequest(Prompt.Chat(history, tools = offered))
    val reader: Prompt.Chat => ResponseReader = chat => ResponseReader(ChatTemplate.Llama3, chat.thinking, chat.tools)
    val call = """{"name": "get_weather", "parameters": {"city": "Paris"}}"""
    val answers = Iterator(result(call), result("It is sunny"))
    val whole = AnswerStream.answer(ResponsesEvents.Writer(ResponsesEvents.Reply("test"), Map(name -> ResponsesTools.Tool.Function(name, None))), request, reader)(_ => Right(answers.next()))
      .fold(error => fail(error.message), identity)
    assertEquals(whole("status").str, "completed")
    assertEquals(whole("output").arr.toSeq.map(_("type").str), Seq("message"))
    assertEquals(whole("output")(0)("content")(0)("text").str, "It is sunny")
  }
