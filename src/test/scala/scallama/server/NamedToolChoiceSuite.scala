package scallama.server

import scallama.{CompletionResult, FinishReason, Fixtures, MadeUpGguf, PromptEncoder, StrictToolFormat}
import scallama.tokenizer.{ChatTemplate, PromptText, ResponseEvent, SampledText, Tokenizer}

/** An ordinary named choice without a parallel setting pre-fills the first call only.
  * A second call has a name of the model's own choosing.
  */
class NamedToolChoiceSuite extends munit.FunSuite:
  import Fixtures.ok

  private val tokenizer =
    import MadeUpGguf.Meta
    val controls = Seq("</s>", "[TOOL_CALLS]", "[ARGS]", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>")
    val letters = (('!' to '~') ++ Seq('Ġ', 'Ċ')).map(_.toString)
    val metadata = Seq("tokenizer.ggml.model" -> Meta.Str("gpt2"), "tokenizer.ggml.eos_token_id" -> Meta.Num(0),
      "tokenizer.ggml.tokens" -> Meta.Strings(controls ++ letters), "tokenizer.ggml.token_type" -> Meta.Ints(controls.map(_ => 3) ++ letters.map(_ => 1)))
    MadeUpGguf.withFile(metadata, Nil)(Tokenizer.fromGguf)

  private case class Format(model: String, end: String):
    val template = ChatTemplate.select(model, tokenizer.specialToken(_).isDefined).get
    val encoder = PromptEncoder(model, tokenizer, Some(template), None, None, false, 0)
    val parser = RequestParser(model, encoder.supportsTools, false, false, toolFormat = StrictToolFormat.from(template),
      reasonsBeforeCall = encoder.reasonsBeforeCall, thinksUnasked = template.thinksUnasked, defaultEffort = template.defaultEffort)
    def opening(name: String): String = template.toolSyntax.get.opening(Some(name))
    def call(name: String): String = opening(name) + end

  private enum Api:
    case Chat, Messages, Responses

  private case class Turn(parsed: Parsed, writer: Option[AnswerStream.WholeWriter])
  private val caps = AgentHistory.Capabilities(images = false, template = None)
  private val tools = Seq("f", "g")
  private val schema = ujson.Obj("type" -> "object")
  private val messages = ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Look"))

  private def turn(format: Format, api: Api, stream: Boolean, name: String): Turn =
    def body(fields: ujson.Obj) =
      fields("stream") = stream
      ujson.writeToByteArray(fields)
    api match
      case Api.Chat =>
        val offered = tools.map(n => ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> n, "parameters" -> schema)))
        val choice = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name))
        val data = body(ujson.Obj("messages" -> messages, "think" -> false, "tools" -> offered, "tool_choice" -> choice))
        Turn(format.parser.parse(data, chat = true).ok, None)
      case Api.Messages =>
        val offered = tools.map(n => ujson.Obj("name" -> n, "input_schema" -> schema))
        val data = body(ujson.Obj("messages" -> messages, "thinking" -> ujson.Obj("type" -> "disabled"),
          "tools" -> offered, "tool_choice" -> ujson.Obj("type" -> "tool", "name" -> name)))
        val read = MessagesRequest.parse(data, format.parser, caps).ok
        Turn(read.parsed, Some(MessagesEvents.Writer(MessagesEvents.Reply(format.model, read.display, 1))))
      case Api.Responses =>
        val offered = tools.map(n => ujson.Obj("type" -> "function", "name" -> n, "parameters" -> schema))
        val data = body(ujson.Obj("input" -> "Look", "reasoning" -> ujson.Obj("effort" -> "none"),
          "tools" -> offered, "tool_choice" -> ujson.Obj("type" -> "function", "name" -> name)))
        val read = ResponsesRequest.parse(data, format.parser, caps).ok
        Turn(read.parsed, Some(ResponsesEvents.Writer(ResponsesEvents.Reply(format.model), read.table)))

  private case class Answer(names: Seq[String], missing: Boolean = false)

  private def whole(format: Format, api: Api, turn: Turn, result: CompletionResult): Answer =
    val request = turn.parsed.request
    val reply = turn.writer match
      case None => ChatEvents.answered(request, result, format.encoder.reader)
      case Some(writer) => AnswerStream.answer(writer, request, format.encoder.reader)(_ => Right(result))
    reply match
      case Left(error) =>
        assertEquals((error.status, error.code), (500, "tool_call_missing"))
        Answer(Nil, missing = true)
      case Right(body) =>
        val names = api match
          case Api.Chat => body("message").obj.get("tool_calls").toSeq.flatMap(_.arr).map(_("function")("name").str)
          case Api.Messages => body("content").arr.toSeq.flatMap(_.obj.get("name")).map(_.str)
          case Api.Responses => body("output").arr.toSeq.flatMap(_.obj.get("name")).map(_.str)
        Answer(names)

  private def streamed(format: Format, api: Api, turn: Turn, result: CompletionResult): Answer =
    val writer = turn.writer.getOrElse(ChatEvents.Writer(ChatEvents.Reply(format.model, chat = true)))
    val sent = Vector.newBuilder[ujson.Value]
    val events = new AnswerStream.Events:
      def apply(data: String): Unit = if data != "[DONE]" then sent += ujson.read(data)
    AnswerStream.streamEvents(turn.parsed, format.encoder.reader, writer, events) { feed =>
      result.text.indices.foreach(at => feed(result.sampled.slice(at, at + 1)))
      Right(result)
    }
    val lines = sent.result()
    val last = lines.last
    api match
      case Api.Chat =>
        val deltas = lines.flatMap(_.obj.get("choices")).flatMap(_.arr).map(_("delta"))
        val calls = deltas.flatMap(_.obj.get("tool_calls")).flatMap(_.arr)
        val error = last.obj.get("error")
        error.foreach(e => assertEquals(e("code").str, "tool_call_missing"))
        Answer(calls.flatMap(_("function").obj.get("name")).map(_.str), error.isDefined)
      case Api.Messages =>
        val blocks = lines.flatMap(_.obj.get("content_block"))
        val failed = last("type").str == "error"
        if failed then assertEquals(last("error")("type").str, "api_error")
        Answer(blocks.flatMap(_.obj.get("name")).map(_.str), failed)
      case Api.Responses =>
        val items = lines.filter(_("type").str == "response.output_item.added").map(_("item"))
        val failed = last("type").str == "response.failed"
        if failed then assertEquals(last("response")("error")("code").str, "tool_call_missing")
        Answer(items.flatMap(_.obj.get("name")).map(_.str), failed)

  test("of a call that is cut off, only one to the named function is sent"):
    def sent(name: String): Vector[ResponseEvent] =
      val events = Vector.newBuilder[ResponseEvent]
      AnswerStream.DemandedCalls(Some("f"), constrained = false).feed(ResponseEvent.CallStart(name), events += _).finish(FinishReason.Length, events += _)
      events.result()
    assertEquals(sent("f"), Vector(ResponseEvent.CallStart("f"), ResponseEvent.CallEnd(false)))
    assertEquals(sent("g"), Vector.empty)

  private val formats = Seq(Format("nemochonk", "}"), Format("qwen3", "}}</tool_call>"), Format("granite", "</function>\n</tool_call>"))
  for format <- formats; api <- Api.values; stream <- Seq(false, true) do
    val label = s"${format.model} $api ${if stream then "streamed" else "whole"}"
    def answer(text: String, name: String = "f", finish: FinishReason = FinishReason.Stop): Answer =
      val asked = turn(format, api, stream, name)
      val request = asked.parsed.request
      assert(!request.bareJson && !request.constrainedNativeTools)
      val inputs = format.encoder.encode(request.prompt).ok.inputs
      val prompt = tokenizer.decode(inputs.map(_.fold(identity)((_, _) => fail("unexpected media"))))
      assert(prompt.endsWith(format.opening(name)), prompt)
      val parts = PromptText.template(text)
      val result = CompletionResult(SampledText.opening(parts, tokenizer), finish, inputs.length, 0, tokenizer.encode(parts).length, 0, 0)
      if stream then streamed(format, api, asked, result) else whole(format, api, asked, result)

    val broken = "oops" + format.end
    test(s"$label accepts the named function, including a retry after a malformed call"):
      assertEquals(answer(format.end), Answer(Seq("f")))
      assertEquals(answer(format.end, name = "g"), Answer(Seq("g")))
      assertEquals(answer(broken + format.call("f")), Answer(Seq("f")))

    test(s"$label cannot satisfy a request for f with g after a malformed f"):
      val reply = answer(broken + format.call("g"))
      assert(!reply.names.contains("g"), reply)
      assert(reply.missing, reply)

    test(s"$label keeps f alone when g follows"):
      assertEquals(answer(format.end + format.call("g")), Answer(Seq("f")))

    test(s"$label never sends g at a length limit"):
      val cut = answer(broken + format.call("g"), finish = FinishReason.Length)
      assert(!cut.missing && !cut.names.contains("g"), cut)
      assertEquals(answer(format.end + format.call("g"), finish = FinishReason.Length), Answer(Seq("f")))

    if format.model == "granite" then
      test(s"$label keeps only f when both functions share a pair of call tags"):
        assertEquals(answer("</function>\n<function=g>\n" + format.end), Answer(Seq("f")))
