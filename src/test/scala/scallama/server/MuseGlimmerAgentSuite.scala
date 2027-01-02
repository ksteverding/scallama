package scallama.server

import java.nio.charset.StandardCharsets.UTF_8
import java.time.LocalDate
import scallama.*
import scallama.MadeUpGguf.Meta
import scallama.sampling.{GrammarVocabulary, Sampler, SamplingParams}
import scallama.tokenizer.{Message, PromptText, Role, SampledText, Tokenizer}
import scallama.tokenizer.templates.MuseGlimmer

/** Muse Glimmer 1.5 behind the routes of the coding agents: what a history becomes, and what an answer becomes. */
class MuseGlimmerAgentSuite extends munit.FunSuite:
  import Fixtures.ok

  private val template = MuseGlimmer.fromTemplate(None, () => LocalDate.of(2026, 12, 23))
  private val caps = AgentHistory.Capabilities(images = false, commentary = template.hasCommentary)
  private val parser = RequestParser("muse", true, false, false, toolFormat = StrictToolFormat.from(template), defaultEffort = template.defaultEffort)
  private val schema = ujson.Obj("type" -> "object", "properties" -> ujson.Obj("path" -> ujson.Obj("type" -> "string"), "lines" -> ujson.Obj("type" -> "integer")))
  private val names = Seq("read", "mcp__files__stat")

  private val tokenizer: Tokenizer =
    val words = (33 to 126).map(_.toChar.toString) ++ Seq("Ġ", "Ċ") ++ MuseGlimmer.frameTokens
    val meta = Seq(
      "tokenizer.ggml.model" -> Meta.Str("gpt2"),
      "tokenizer.ggml.tokens" -> Meta.Strings(words),
      "tokenizer.ggml.token_type" -> Meta.Ints(Seq.fill(words.size - MuseGlimmer.frameTokens.size)(1) ++ MuseGlimmer.frameTokens.map(_ => 3)),
      "tokenizer.ggml.pre" -> Meta.Str("inkling2"),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(words.indexOf(MuseGlimmer.Eot)),
    )
    MadeUpGguf.withFile(meta, Nil)(Tokenizer.fromGguf)
  private val encoder = PromptEncoder("muse", tokenizer, Some(template), None, None, false, 0)
  private def id(tag: String): Int = tokenizer.specialToken(tag).get

  private def prompt(request: CompletionRequest): String =
    tokenizer.decode(encoder.encode(request).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media"))))

  private def messages(fields: (String, ujson.Value)*): CompletionRequest =
    val tools = ujson.Arr.from(names.map(n => ujson.Obj("name" -> n, "input_schema" -> schema)))
    val body = ujson.Obj.from(Seq[(String, ujson.Value)]("tools" -> tools, "messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Look"))) ++ fields)
    MessagesRequest.parse(body.render().getBytes(UTF_8), parser, caps).fold(refusal => fail(refusal.message), _.parsed.request)

  private def responses(fields: (String, ujson.Value)*): ResponsesRequest.ParsedRequest =
    val files = ujson.Obj("type" -> "namespace", "name" -> "files", "tools" -> ujson.Arr(ujson.Obj("type" -> "function", "name" -> "stat", "parameters" -> schema)))
    val tools = ujson.Arr(ujson.Obj("type" -> "function", "name" -> "read", "parameters" -> schema), files)
    val body = ujson.Obj.from(Seq[(String, ujson.Value)]("tools" -> tools, "input" -> "Look") ++ fields)
    ResponsesRequest.parse(body.render().getBytes(UTF_8), parser, caps).fold(refusal => fail(refusal.message), identity)

  /** The model's answer to a request, ended by the turn's end token. */
  private def answered(text: String): CompletionResult =
    CompletionResult(SampledText.opening(PromptText.template(text), tokenizer), FinishReason.Stop, 1, 0, 3, 0, 0, stoppedBy = Some(id(MuseGlimmer.Eot)))
  private def blocks(request: CompletionRequest, text: String): Either[HttpError, ujson.Obj] =
    AnswerStream.answer(MessagesEvents.Writer(MessagesEvents.Reply("muse", None, 0)), request, encoder.reader)(_ => Right(answered(text)))
  private def items(reading: ResponsesRequest.ParsedRequest, text: String): Either[HttpError, ujson.Obj] =
    AnswerStream.answer(ResponsesEvents.Writer(ResponsesEvents.Reply("muse"), reading.table), reading.parsed.request, encoder.reader)(_ => Right(answered(text)))

  private def call(name: String, fields: String = "<atem:parameter name=\"path\">a.txt</atem:parameter>\n"): String =
    s"""<atem:function_calls>\n<atem:invoke name="$name">\n$fields</atem:invoke>\n</atem:function_calls>"""
  private def frame(to: String, text: String): String = s"<|start|>assistant to=$to<|message|>$text"
  private val turn = " to=self<|message|>Two files.<|eom|>" + frame("commentary", "I look at both.") + "<|eom|>" + frame("read", call("read")) +
    "<|eom|>" + frame("mcp__files__stat", call("mcp__files__stat"))

  test("a turn of Claude Code comes back as the frames the model wrote, with the results in the order of the calls") {
    def use(id: String, name: String) = ujson.Obj("type" -> "tool_use", "id" -> id, "name" -> name, "input" -> ujson.Obj("path" -> "a.txt"))
    def result(id: String, text: String) = ujson.Obj("type" -> "tool_result", "tool_use_id" -> id, "content" -> text)
    val history = ujson.Arr(
      ujson.Obj("role" -> "user", "content" -> "Look"),
      ujson.Obj("role" -> "assistant", "content" -> ujson.Arr(ujson.Obj("type" -> "thinking", "thinking" -> "Two files.", "signature" -> "x"),
        ujson.Obj("type" -> "text", "text" -> "I look at both."), use("a", "read"), use("b", "mcp__files__stat"))),
      ujson.Obj("role" -> "user", "content" -> ujson.Arr(result("b", "12 bytes"), result("a", "text"))),
      ujson.Obj("role" -> "system", "content" -> "Be brief."))
    val said = prompt(messages("messages" -> history))
    assert(said.endsWith("<|start|>user<|message|>Look<|eot|><|start|>assistant" + turn + "<|eot|>" +
      "<|start|>tool read<|message|><tool_output name=\"read\">\ntext\n</tool_output><|eot|>" +
      "<|start|>tool mcp__files__stat<|message|><tool_output name=\"mcp__files__stat\">\n12 bytes\n</tool_output><|eot|>" +
      "<|start|>system<|message|>Be brief.<|eot|><|start|>assistant"), said)
  }

  test("a turn that a conversation keeps has the call that only the end of the turn closed") {
    val asked = Prompt.Chat(Seq(Message(Role.User, "Look")), tools = names.map(name => ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name, "parameters" -> schema))))
    val said  = Chat.said(encoder.reader(asked), answered(turn))
    assertEquals(said.toolCalls.map(_.name), Seq("read", "mcp__files__stat"))
    assertEquals((said.reasoning, said.content), (Some("Two files."), ""))
  }

  test("commentary of Codex without a call behind it stays commentary") {
    def item(role: String, text: String, more: (String, ujson.Value)*) =
      ujson.Obj.from(Seq[(String, ujson.Value)]("type" -> "message", "role" -> role, "content" -> text) ++ more)
    val said = prompt(responses("input" -> ujson.Arr(item("user", "Look"), item("assistant", "Still at it.", "phase" -> "commentary"), item("user", "And?"))).parsed.request)
    assert(said.endsWith(frame("commentary", "Still at it.") + "<|eom|><|start|>user<|message|>And?<|eot|><|start|>assistant"), said)
  }

  test("reasoning, commentary and several calls are blocks for Claude Code and items for Codex") {
    val message = blocks(messages(), turn).ok
    assertEquals(message("stop_reason").str, "tool_use")
    assertEquals(message("content").arr.map(_("type").str).toSeq, Seq("thinking", "text", "tool_use", "tool_use"))
    assertEquals(message("content")(1)("text").str, "I look at both.")
    assertEquals(message("content").arr.drop(2).map(b => b("name").str -> b("input")).toSeq, names.map(_ -> ujson.Obj("path" -> "a.txt")))
    val output = items(responses(), turn).ok("output").arr
    assertEquals(output.map(_("type").str).toSeq, Seq("reasoning", "message", "function_call", "function_call"))
    assertEquals(output(1)("phase").str, "commentary")
    assertEquals(output.drop(2).map(i => (i.obj.get("namespace").map(_.str), i("name").str)).toSeq, Seq(None -> "read", Some("files") -> "stat"))
  }

  test("a call of a function that was not offered, or not in the format, reaches the client") {
    val other = blocks(messages(), " to=grep<|message|>" + call("grep", "<atem:parameter name=\"text\">x</atem:parameter>\n<atem:parameter name=\"max\">3</atem:parameter>\n")).ok
    assertEquals(other("stop_reason").str, "tool_use")
    assertEquals((other("content")(0)("name").str, other("content")(0)("input")), ("grep", ujson.Obj("text" -> "x", "max" -> 3)))
    val broken = "<atem:function_calls>\n<atem:invoke name=\"read\">\n<atem:parameter name=\"path\">a.txt\n</atem:invoke>\n</atem:function_calls>"
    val item = items(responses(), " to=read<|message|>" + broken).ok("output")(0)
    assertEquals((item("type").str, item("name").str, item("arguments").str), ("function_call", "read", broken))
  }

  test("an answer without a recipient is for the user") {
    assertEquals(blocks(messages(), "<|message|>Hello").ok("content")(0)("text").str, "Hello")
  }

  test("an answer held to a schema stands in the message for the user") {
    val format = ujson.Obj("type" -> "json_schema", "name" -> "title", "schema" -> ujson.Obj("type" -> "object", "properties" -> ujson.Obj("title" -> ujson.Obj("type" -> "string"))))
    for request <- Seq(messages("tools" -> ujson.Null, "output_config" -> ujson.Obj("format" -> format)), responses("tools" -> ujson.Null, "text" -> ujson.Obj("format" -> format)).parsed.request) do
      val said = prompt(request)
      assert(said.endsWith("<|start|>user<|message|>Look<|eot|><|start|>assistant to=user<|message|>"), said)
      assert(said.contains("must adhere to the following json schema: {\"type\": \"object\", \"properties\": {\"title\": {\"type\": \"string\"}}}\n\nReasoning strength:"), said)
  }

  test("a client's effort is one the model knows, and thinking turned off is the lowest") {
    def strength(request: CompletionRequest) = "Reasoning strength: (\\d+)\\.".r.findFirstMatchIn(prompt(request)).map(_.group(1).toInt)
    for (effort, value) <- Seq("minimal" -> 8, "low" -> 8, "medium" -> 32, "high" -> 256, "xhigh" -> 512, "max" -> 512) do
      assertEquals(strength(messages("thinking" -> ujson.Obj("type" -> "adaptive"), "output_config" -> ujson.Obj("effort" -> effort))), Some(value), effort)
      assertEquals(strength(responses("reasoning" -> ujson.Obj("effort" -> effort)).parsed.request), Some(value), effort)
    assertEquals(strength(messages("thinking" -> ujson.Obj("type" -> "disabled"))), Some(8))
    assertEquals(strength(responses("reasoning" -> ujson.Obj("effort" -> "none")).parsed.request), Some(8))
    assertEquals(Seq(strength(messages()), strength(responses().parsed.request)), Seq(Some(512), Some(512)))
  }

  test("parallel calls turned off leave the first call of a turn alone") {
    val serial = ujson.Obj("type" -> "auto", "disable_parallel_tool_use" -> true)
    val said = turn + "<|eom|>" + frame("user", "Done.")
    assertEquals(blocks(messages("tool_choice" -> serial), said).ok("content").arr.map(_("type").str).toSeq, Seq("thinking", "text", "tool_use"))
    val codex = items(responses("parallel_tool_calls" -> false), said).ok("output").arr
    assertEquals(codex.map(i => i("type").str -> i.obj.get("name").map(_.str)).toSeq, Seq("reasoning" -> None, "message" -> None, "function_call" -> Some("read")))
  }

  test("a demanded call follows the reasoning, under a name that was offered") {
    val named = ujson.Obj("type" -> "tool", "name" -> "mcp__files__stat")
    for (request, offered) <- Seq(
        messages("tool_choice" -> ujson.Obj("type" -> "any")) -> names, messages("tool_choice" -> named) -> names.drop(1),
        responses("tool_choice" -> "required").parsed.request -> names) do
      assert(prompt(request).endsWith("<|start|>assistant to=self<|message|>"), prompt(request))
      val sampler = encoder.afterReasoning(request, None, GrammarVocabulary(tokenizer, encoder.stopTokens)).get
      // The model would end its turn at once, then answer the user, then write calls of its own.
      def sample(want: Int*): Int =
        val scores = Array.fill(tokenizer.vocabSize)(0f)
        want.zipWithIndex.foreach((token, rank) => scores(token) = 10f - rank)
        sampler.sample(scores, Sampler(SamplingParams.Greedy))
      assertEquals(sample(id(MuseGlimmer.Eot), id(MuseGlimmer.Eom)), id(MuseGlimmer.Eom))
      val header = Iterator.continually(()).takeWhile(_ => sampler.active).map(_ => sample(tokenizer.encode("r").head)).toArray
      val name = offered.head
      assertEquals(tokenizer.decode(header), s"<|start|>assistant to=$name<|message|><atem:function_calls>\n<atem:invoke name=\"$name\">\n")
      assertEquals(sample(id(MuseGlimmer.Eot)), id(MuseGlimmer.Eot))
      val rest = "Two files.<|eom|>" + frame(name, call(name))
      assertEquals(blocks(request, rest).ok("content").arr.map(_("type").str).toSeq, Seq("thinking", "tool_use"))
      assertEquals(blocks(request, "Two files.<|eom|>" + frame("user", "No.")).left.map(_.code), Left("tool_call_missing"))
  }

  test("a model that wants to say something before a demanded call says it once, and is not led to another function") {
    val sampler = encoder.afterReasoning(messages("tool_choice" -> ujson.Obj("type" -> "any")), None, GrammarVocabulary(tokenizer, encoder.stopTokens)).get
    val written = scala.collection.mutable.ArrayBuffer.empty[Int]
    /** Lets the model write `text`; where it may not, it writes what it wants next. */
    def write(text: String, next: Int): Unit = tokenizer.encode(PromptText.template(text)).foreach { token =>
      val scores = Array.fill(tokenizer.vocabSize)(0f)
      scores(next) = 1f
      scores(token) = 2f
      written += sampler.sample(scores, Sampler(SamplingParams.Greedy))
    }
    val end = id(MuseGlimmer.Eom)
    write("Hm<|eot|>", end)
    write(frame("commentary", "I look.") + "<|eot|>", end)
    // The second time there is no commentary to choose: what comes nearest is a function.
    write("<|start|>assistant to=c", tokenizer.encode("m").head)
    assertEquals(tokenizer.decode(written.toArray), "Hm<|eom|>" + frame("commentary", "I look.") + "<|eom|><|start|>assistant to=m")
  }
