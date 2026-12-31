package scallama.server

import java.nio.charset.StandardCharsets.UTF_8
import java.util.Base64
import java.util.concurrent.TimeUnit
import scallama.{CompletionRequest, CompletionResult, FinishReason, Prompt}
import scallama.tokenizer.{ChatTemplate, Message, ResponseEvent, ResponseReader, Role, ToolCall}
import scala.collection.mutable.ArrayBuffer

class MessagesEventsSuite extends munit.FunSuite:
  private final class Recorded extends AnswerStream.Events:
    val events = ArrayBuffer.empty[(String, ujson.Value)]
    def apply(data: String): Unit = events += ("data" -> ujson.read(data))
    override def event(name: String, data: String): Unit = events += (name -> ujson.read(data))
    override def endEvent(name: String, data: String): Unit = events += (name -> ujson.read(data))
    def names: Seq[String] = events.map(_._1).toSeq
    def json(name: String): Seq[ujson.Value] = events.collect { case (`name`, data) => data }.toSeq

  private val reply = MessagesEvents.Reply("test", None, 10)
  private def result(text: String, finish: FinishReason = FinishReason.Stop, stopSequence: Option[String] = None,
      promptTokens: Int = 10, cached: Int = 4, completion: Int = 2): CompletionResult =
    CompletionResult(text, finish, promptTokens, cached, completion, 0, 0, stopSequence = stopSequence)

  private def writer(display: Option[String] = None, clock: () => Long = () => 0L): MessagesEvents.Writer =
    MessagesEvents.Writer(MessagesEvents.Reply("test", display, 10), clock)

  test("text streams exact events in order and no [DONE]") {
    val ev = Recorded()
    val w = writer()
    w.start(ev)
    w.piece(ResponseEvent.Content("Hel"), ev)
    w.piece(ResponseEvent.Content("lo"), ev)
    w.finish(result("Hello"), "stop", includeUsage = true, ev)
    assertEquals(ev.names, Seq("message_start", "content_block_start", "content_block_delta", "content_block_delta",
      "content_block_stop", "message_delta", "message_stop"))
    val start = ev.json("message_start").head
    assertEquals(start("type").str, "message_start")
    assertEquals(start("message")("role").str, "assistant")
    assertEquals(start("message")("usage")("input_tokens").num.toInt, 10)
    val block = ev.json("content_block_start").head
    assertEquals(block("index").num.toInt, 0)
    assertEquals(block("content_block")("type").str, "text")
    assertEquals(ev.json("content_block_delta").map(_("delta")("text").str), Seq("Hel", "lo"))
    val end = ev.json("message_delta").head
    assertEquals(end("delta")("stop_reason").str, "end_turn")
    assertEquals(end("usage")("input_tokens").num.toInt, 6)
    assertEquals(end("usage")("cache_read_input_tokens").num.toInt, 4)
    assertEquals(end("usage")("cache_creation_input_tokens").num.toInt, 0)
    assertEquals(end("usage")("output_tokens").num.toInt, 2)
    assertEquals(ev.json("message_stop").head("type").str, "message_stop")
    assert(!ev.events.exists(_._2 == ujson.Str("[DONE]")))
  }

  test("reasoning streams a thinking block with its signature, hidden for updates") {
    for (display, shown, signature) <- Seq(
      (None, "why", "scallama"),
      (Some("updates"), "", Base64.getEncoder.encodeToString("why".getBytes(UTF_8))),
      (Some("omitted"), "", Base64.getEncoder.encodeToString("why".getBytes(UTF_8))),
    ) do
      val ev = Recorded()
      val w = writer(display)
      w.start(ev)
      w.piece(ResponseEvent.Reasoning("why"), ev)
      w.finish(result(""), "stop", includeUsage = true, ev)
      assertEquals(ev.names, Seq("message_start", "content_block_start", "content_block_delta", "content_block_delta",
        "content_block_stop", "message_delta", "message_stop"))
      assertEquals(ev.json("content_block_start").head("content_block"), ujson.Obj("type" -> "thinking", "thinking" -> "", "signature" -> ""))
      val deltas = ev.json("content_block_delta").map(_("delta"))
      assertEquals(deltas(0)("type").str, "thinking_delta")
      assertEquals(deltas(0)("thinking").str, shown)
      assertEquals(deltas(1)("type").str, "signature_delta")
      assertEquals(deltas(1)("signature").str, signature)
  }

  test("one call streams start with an empty input, argument fragments and a stop") {
    val ev = Recorded()
    val w = writer()
    w.start(ev)
    w.piece(ResponseEvent.CallStart("lookup"), ev)
    w.piece(ResponseEvent.Arguments("""{"q":"""), ev)
    w.piece(ResponseEvent.Arguments("""1}"""), ev)
    w.piece(ResponseEvent.CallEnd(true), ev)
    w.finish(result(""), "tool_calls", includeUsage = true, ev)
    assertEquals(ev.names, Seq("message_start", "content_block_start", "content_block_delta", "content_block_delta",
      "content_block_stop", "message_delta", "message_stop"))
    val block = ev.json("content_block_start").head("content_block")
    assertEquals(block("type").str, "tool_use")
    assert(block("id").str.startsWith("toolu_"))
    assertEquals(block("name").str, "lookup")
    assertEquals(block("input"), ujson.Obj())
    assertEquals(ev.json("content_block_delta").map(_("delta")("partial_json").str), Seq("""{"q":""", "1}"))
    assertEquals(ev.json("message_delta").head("delta")("stop_reason").str, "tool_use")
  }

  test("several calls are several tool_use blocks in the model's order") {
    val ev = Recorded()
    val w = writer()
    w.start(ev)
    w.piece(ResponseEvent.Calls(Seq(ToolCall("a", ujson.Obj("x" -> 1)), ToolCall("b", ujson.Obj("y" -> 2)))), ev)
    w.finish(result(""), "tool_calls", includeUsage = true, ev)
    assertEquals(ev.names, Seq("message_start",
      "content_block_start", "content_block_delta", "content_block_stop",
      "content_block_start", "content_block_delta", "content_block_stop",
      "message_delta", "message_stop"))
    assertEquals(ev.json("content_block_start").map(_("content_block")("name").str), Seq("a", "b"))
    assertEquals(ev.json("content_block_start").map(_("index").num.toInt), Seq(0, 1))
    assertEquals(ev.json("message_delta").head("delta")("stop_reason").str, "tool_use")
  }

  test("a cut answer stops its open block, then ends with max_tokens or the context reason") {
    for (finish, reason) <- Seq(FinishReason.Length -> "max_tokens", FinishReason.Context -> "model_context_window_exceeded") do
      val ev = Recorded()
      val w = writer()
      w.start(ev)
      w.piece(ResponseEvent.Content("partial"), ev)
      w.finish(result("partial", finish), "length", includeUsage = true, ev)
      assertEquals(ev.names, Seq("message_start", "content_block_start", "content_block_delta", "content_block_stop",
        "message_delta", "message_stop"))
      assertEquals(ev.json("message_delta").head("delta")("stop_reason").str, reason)
      assertEquals(ev.json("message_delta").head("delta")("stop_sequence"), ujson.Null)
  }

  test("a stop string inside a call is reported as stop_sequence with the string") {
    val ev = Recorded()
    val w = writer()
    w.start(ev)
    w.piece(ResponseEvent.CallStart("lookup"), ev)
    w.piece(ResponseEvent.Arguments("""{"q":"""), ev)
    w.piece(ResponseEvent.CallEnd(true), ev)
    w.finish(result("", stopSequence = Some("END")), "stop", includeUsage = true, ev)
    val delta = ev.json("message_delta").head("delta")
    assertEquals((delta("stop_reason").str, delta("stop_sequence").str), ("stop_sequence", "END"))
    val whole = w.answer.get.fold(error => fail(error.message), identity)
    assertEquals((whole("stop_reason").str, whole("stop_sequence").str), ("stop_sequence", "END"))
  }

  test("a call that does not parse is still a tool_use block and reason") {
    val ev = Recorded()
    val w = writer()
    w.start(ev)
    w.piece(ResponseEvent.CallStart("lookup"), ev)
    w.piece(ResponseEvent.Arguments("{bad"), ev)
    w.piece(ResponseEvent.CallEnd(false), ev)
    w.finish(result(""), "stop", includeUsage = true, ev)
    assertEquals(ev.names, Seq("message_start", "content_block_start", "content_block_delta", "content_block_stop",
      "message_delta", "message_stop"))
    assertEquals(ev.json("message_delta").head("delta")("stop_reason").str, "tool_use")
    val whole = w.answer.get.fold(error => fail(error.message), identity)
    assertEquals(whole("content")(0)("input"), ujson.Obj("unparsed" -> "{bad"))
  }

  test("a failure in the middle ends with an error event and no message_delta") {
    val ev = Recorded()
    val w = writer()
    w.start(ev)
    w.piece(ResponseEvent.Content("partial"), ev)
    w.fail(HttpError.invalid("boom"), ev)
    assertEquals(ev.names, Seq("message_start", "content_block_start", "content_block_delta", "error"))
    val error = ev.json("error").head
    assertEquals(error("type").str, "error")
    assertEquals(error("error")("type").str, "invalid_request_error")
    assertEquals(error("error")("message").str, "boom")
  }

  test("a stream that fails before its first event starts with message_start") {
    val ev = Recorded()
    writer().fail(HttpError.invalid("out of time"), ev)
    assertEquals(ev.names, Seq("message_start", "error"))
  }

  test("signs of life are ping for ten minutes and then empty thinking deltas") {
    val now = Array(0L)
    val ev = Recorded()
    val w = writer(clock = () => now(0))
    w.start(ev)
    w.alive(ev)
    assertEquals(ev.names.last, "ping")
    assertEquals(ev.json("ping").last("type").str, "ping")
    now(0) = TimeUnit.MINUTES.toNanos(10)
    w.alive(ev)
    assertEquals(ev.names.takeRight(2), Seq("content_block_start", "content_block_delta"))
    assertEquals(ev.json("content_block_start").last("content_block")("type").str, "thinking")
    assertEquals(ev.json("content_block_delta").last("delta")("type").str, "thinking_delta")
    assertEquals(ev.json("content_block_delta").last("delta")("thinking").str, "")
    val before = ev.events.length
    w.alive(ev)
    assertEquals(ev.names.drop(before), Seq("content_block_delta"))
    assertEquals(ev.json("content_block_delta").last("delta")("thinking").str, "")
    w.piece(ResponseEvent.Content("hi"), ev)
    assertEquals(ev.names.takeRight(4), Seq("content_block_delta", "content_block_stop", "content_block_start", "content_block_delta"))
  }

  test("the whole answer is the blocks the stream writer collected") {
    val request = CompletionRequest(Prompt.Chat(Nil))
    val reader: Prompt.Chat => ResponseReader = chat => ResponseReader(ChatTemplate.Qwen3, chat.thinking, chat.tools)
    val res = result("<think>why</think>Hello", promptTokens = 12, cached = 5, completion = 7)
    val whole = AnswerStream.answer(MessagesEvents.Writer(MessagesEvents.Reply("test", Some("updates"), 0)), request, reader)(_ => Right(res))
      .fold(error => fail(error.message), identity)
    val ev = Recorded()
    val w = MessagesEvents.Writer(MessagesEvents.Reply("test", Some("updates"), 12))
    w.start(ev)
    reader(request.prompt.asInstanceOf[Prompt.Chat]).replay(res).foreach(w.piece(_, ev))
    w.finish(res, "stop", includeUsage = true, ev)
    val streamed = w.answer.get.fold(error => fail(error.message), identity)
    assertEquals(whole("content"), streamed("content"))
    assertEquals(whole("stop_reason"), streamed("stop_reason"))
    assertEquals(whole("usage"), streamed("usage"))
  }

  private def repeating: (CompletionRequest, Prompt.Chat => ResponseReader) =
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
    (request, chat => ResponseReader(ChatTemplate.Qwen3, chat.thinking, chat.tools))

  private val call = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>"

  test("a stream whose repeated call is asked again goes on after the blocks it has sent") {
    val (request, reader) = repeating
    val ev = Recorded()
    val first = result("<think>why</think>" + call)
    val second = result("It is sunny")
    AnswerStream.streamEvents(Parsed(request, stream = true, includeUsage = false), reader, writer(), ev, Some { feed =>
      feed(second.sampled)
      Right(second)
    }) { feed =>
      feed(first.sampled)
      Right(first)
    }
    assertEquals(ev.names, Seq("message_start",
      "content_block_start", "content_block_delta", "content_block_delta", "content_block_stop",
      "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"))
    assertEquals(ev.json("content_block_start").map(e => (e("index").num.toInt, e("content_block")("type").str)), Seq(0 -> "thinking", 1 -> "text"))
    assertEquals(ev.json("content_block_stop").map(_("index").num.toInt), Seq(0, 1))
    assertEquals(ev.json("message_delta").head("delta")("stop_reason").str, "end_turn")
  }

  test("a whole answer retries a repeated call without tools") {
    val (request, reader) = repeating
    val whole = AnswerStream.answer(MessagesEvents.Writer(MessagesEvents.Reply("test", None, 0)), request, reader)(asked =>
      Right(result(if asked == request then call else "It is sunny"))).fold(error => fail(error.message), identity)
    assertEquals(whole("content").arr.toSeq.map(_("type").str), Seq("text"))
    assertEquals(whole("content")(0)("text").str, "It is sunny")
    assertEquals(whole("stop_reason").str, "end_turn")
  }

  test("StopFilter says which stop string matched") {
    val filter = scallama.StopFilter(Seq("END", "STOP"))
    assert(!filter.feed("aEN").stopped)
    assert(filter.feed("Dtail").stopped)
    assertEquals(filter.matchedStop, Some("END"))
    val both = scallama.StopFilter(Seq("END", "STOP"))
    assert(both.feed("xSTOPy").stopped)
    assertEquals(both.matchedStop, Some("STOP"))
  }
