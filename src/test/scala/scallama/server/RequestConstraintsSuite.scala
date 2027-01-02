package scallama.server

import scallama.{CompletionRequest, Fixtures, Prompt, PromptEncoder, RequestConstraints, StrictToolFormat}
import scallama.sampling.{ConstrainedSampler, GrammarVocabulary, JsonGrammar, Sampler, SamplingParams}
import scallama.tokenizer.{ChatTemplate, ResponseEvent, PromptText, SampledText, Tokenizer}
import scallama.tokenizer.templates.{Qwen35, Qwen35Switchable, Qwen4, ReasonedChatMl}
import Fixtures.ok
import java.nio.charset.StandardCharsets.UTF_8

/** What a request asks for at once (reasoning, an output schema, tools), from its JSON to the
  * tokens its answer may hold and what a client reads of them.
  */
class RequestConstraintsSuite extends munit.FunSuite:
  private val schema = ujson.read("""{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}""")
  private val tool = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "find", "strict" -> true, "parameters" -> schema))
  private val tools = "tools" -> ujson.Arr(tool)
  private val format = "response_format" -> ujson.Obj("type" -> "json_schema", "json_schema" -> ujson.Obj("name" -> "place", "schema" -> schema))
  private val high = "reasoning_effort" -> ujson.Str("high")
  private val answer = """{"city":"Bern"}"""
  private val jsonCall = s"<tool_call>\n{\"name\": \"find\", \"arguments\": $answer}\n</tool_call>"
  private val xmlCall = "<tool_call>\n<function=find>\n<parameter=city>\nBern\n</parameter>\n</function>\n</tool_call>"

  private def request(template: ChatTemplate, fields: (String, ujson.Value)*): CompletionRequest =
    val body = ujson.Obj.from(Seq("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Where?"))) ++ fields)
    RequestParser("fixture", true, false, false, toolFormat = StrictToolFormat.from(template), thinksUnasked = template.thinksUnasked, reasonsBeforeJson = template.reasonsBeforeJson)
      .parse(body.render().getBytes(UTF_8), chat = true).ok.request
  private def chat(request: CompletionRequest): Prompt.Chat = request.prompt match
    case chat: Prompt.Chat => chat
    case raw               => fail(raw.toString)

  test("a schema beside tools that may not be called keeps the tools out of the prompt") {
    for template <- Seq(Qwen4(), Qwen35, ReasonedChatMl.Lfm3, ChatTemplate.Qwen3) do
      val asked = chat(request(template, tools, format, "tool_choice" -> ujson.Str("none")))
      assertEquals(asked.tools, Nil, clues(template))
      // The engine's own callers hand it both at once.
      val unasked = chat(request(template, tools, "tool_choice" -> ujson.Str("none")))
      assertEquals(unasked.tools.length, 1, clues(template))
      val both = CompletionRequest(unasked, grammar = Some(JsonGrammar.anyObject)).nativeEnvelope(StrictToolFormat.from(template), _.thinking, template.reasonsBeforeJson)
      assertEquals(chat(both).tools, Nil, clues(template))
  }

  /** One model's template over Qwen3's vocabulary, whose tokens hold the markers of all of these. */
  private class Model(template: ChatTemplate):
    private val tokenizer = Tokenizer.fromGguf(Fixtures.quantized.get)
    private val prompts = PromptEncoder("fixture", tokenizer, Some(template), None, None, false, 0)
    private val vocabulary = GrammarVocabulary(tokenizer, prompts.stopTokens)
    private val constraints = RequestConstraints(prompts, Some(template), StrictToolFormat.from(template), vocabulary)

    /** What a client reads of `text`, each token of which the request's grammar has to take. */
    def reads(request: CompletionRequest, text: String): Seq[ResponseEvent] =
      val sampler: ConstrainedSampler = constraints.sampler(request).ok.get
      val greedy = Sampler(SamplingParams.Greedy)
      val ids = tokenizer.encode(text)
      ids.zipWithIndex.foreach { (id, at) =>
        val logits = Array.fill(tokenizer.vocabSize)(-50f)
        logits(id) = 50f
        assertEquals(tokenizer.decode(Array(sampler.sample(logits, greedy))), tokenizer.decode(Array(id)), tokenizer.decode(ids.take(at)))
      }
      assert(sampler.closed, text)
      val reader = prompts.reader(chat(request)).automatic
      reader.feed(SampledText.opening(PromptText.template(text), tokenizer)) ++ reader.finish()

  private def reasoning(pieces: Seq[ResponseEvent]) = pieces.collect { case ResponseEvent.Reasoning(s) => s }.mkString.trim
  private def content(pieces: Seq[ResponseEvent]) = pieces.collect { case ResponseEvent.Content(s) => s }.mkString
  private def calls(pieces: Seq[ResponseEvent]) = pieces.collect { case ResponseEvent.CallStart(s) => s }

  for (name, template, open, call) <- Seq(("Qwen3", ChatTemplate.Qwen3, "<think>\n", jsonCall), ("Qwen3.5", Qwen35, "<think>\n", xmlCall),
      ("Qwen3.5 with an opened block", Qwen35Switchable, "", xmlCall), ("Granite 4", ChatTemplate.Granite4, "", xmlCall)) do
    test(s"$name: an effort reasons before a call or an answer by the schema of the same request") {
      assume(Fixtures.quantized.isDefined, "requires Qwen3 vocabulary")
      val model = Model(template)
      val asked = request(template, tools, format, high)
      assert(chat(asked).thinking)
      val thought = open + "Which city?\n</think>\n\n"
      val said = model.reads(asked, thought + answer)
      assertEquals((reasoning(said), content(said), calls(said)), ("Which city?", answer, Nil))
      val called = model.reads(asked, thought + call)
      assertEquals((reasoning(called), content(called), calls(called)), ("Which city?", "", Seq("find")))
    }

    test(s"$name: a thought that names the call marker goes on, with strict tools and with a schema beside them") {
      assume(Fixtures.quantized.isDefined, "requires Qwen3 vocabulary")
      val model = Model(template)
      for fields <- Seq(Seq(tools, high), Seq(tools, high, format)) do
        val pieces = model.reads(request(template, fields*), open + "I write <tool_call> and the name.\n</think>\n\n" + call)
        assertEquals((reasoning(pieces), content(pieces), calls(pieces)), ("I write <tool_call> and the name.", "", Seq("find")), fields.map(_._1))
    }

  // The grammar of such an answer starts at its first byte: an open block would hold the JSON.
  for (name, template) <- Seq("Qwen4" -> Qwen4(), "LFM3" -> ReasonedChatMl.Lfm3, "Qwen3" -> ChatTemplate.Qwen3, "Qwen3.5" -> Qwen35Switchable) do
    test(s"$name: JSON output without tools has a closed reasoning block before it") {
      def ends(request: CompletionRequest) =
        val prompt = chat(request)
        template.render(prompt.messages, prompt.thinking, prompt.tools).stripTrailing.endsWith("</think>")
      for fields <- Seq(Nil, Seq(high), Seq("think" -> ujson.True), Seq(tools, "tool_choice" -> ujson.Str("none"), high)) do
        assert(ends(request(template, (format +: fields)*)), fields)
        assert(!request(template, fields*).bareJson)
    }

  test("a schema's answer asked for again without the tools has a closed reasoning block before it too") {
    val asked = request(Qwen35Switchable, tools, format, high)
    val again = IdenticalCall.withoutTools(asked)
    assert(again.bareJson && !chat(again).thinking)
    val prompt = chat(again)
    assert(Qwen35Switchable.render(prompt.messages, prompt.thinking, prompt.tools).stripTrailing.endsWith("</think>"))
  }

  for stream <- Seq(false, true) do
    test(s"a third identical call gives the JSON retry as content (stream=$stream)") {
      import scallama.{CompletionResult, FinishReason}
      import scallama.tokenizer.{Message, ResponseReader, Role, ToolCall}
      val original = request(Qwen35Switchable, tools, format, "think" -> ujson.True)
      val turn = Seq(Message(Role.Assistant, "", Seq(ToolCall("find", ujson.read(answer)))), Message(Role.Tool, "found"))
      val asked = original.copy(prompt = chat(original).copy(messages = chat(original).messages ++ turn ++ turn))
      def reader(prompt: Prompt.Chat) = ResponseReader(Qwen35Switchable, prompt.thinking, prompt.tools)
      def done(text: String) = CompletionResult(text, FinishReason.Stop, 1, 0, 1, 0, 0)
      val first = done("</think>" + xmlCall)
      val retry = done(answer)
      if stream then
        val events = scala.collection.mutable.ArrayBuffer.empty[String]
        ChatEvents.streamEvents(Parsed(asked, true, false), ChatEvents.Reply("test", true), reader, event => events += event,
          Some { feed => answer.grouped(2).foreach(part => feed(SampledText(part))); Right(retry) }) { feed =>
          feed(first.sampled)
          Right(first)
        }
        val deltas = events.filterNot(_ == "[DONE]").map(line => ujson.read(line)("choices")(0)("delta"))
        assertEquals(deltas.flatMap(_.obj.get("content")).map(_.str).mkString, answer)
        assert(!deltas.exists(_.obj.contains("reasoning_content")))
      else
        val (again, result) = ChatEvents.recovered(asked, first, reader, _ => Right(retry)).ok
        val message = ChatEvents.answerChoice(again, result, reader)("message")
        assertEquals(message("content").str, answer)
        assert(!message.obj.contains("reasoning_content"))
    }

  test("JSON without tools keeps the direct JSON response of the Qwen thinking templates") {
    for template <- Seq(ChatTemplate.Qwen3Thinking, ChatTemplate.Qwen35Thinking) do
      assert(request(template, format).bareJson)
    // LFM2 MoE thinks before the JSON, so the thought has to be read off its answer.
    assert(!request(ChatTemplate.Lfm2Moe, format).bareJson)
  }

  test("a Qwen thinking template also returns direct JSON on a retry") {
    val asked = request(ChatTemplate.Qwen35Thinking, tools, format, "think" -> ujson.False)
    val retry = IdenticalCall.withoutTools(asked)
    assert(!chat(retry).thinking && retry.bareJson)
    assertEquals(retry.nativeEnvelope(StrictToolFormat.CoderXml, _.thinking, reasonsBeforeJson = ChatTemplate.Qwen35Thinking.reasonsBeforeJson), retry)
  }
