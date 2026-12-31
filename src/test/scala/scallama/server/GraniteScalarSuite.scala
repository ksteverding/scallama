package scallama.server

import scallama.{CompletionRequest, CompletionResult, FinishReason, Prompt, StrictToolFormat}
import scallama.sampling.{ConstrainedSampler, GrammarVocabulary, Sampler, SamplingParams}
import scallama.tokenizer.{ChatTemplate, ResponseEvent, ResponseReader, SampledText, ToolChoice}
import scallama.tokenizer.templates.Qwen3Coder
import java.nio.charset.StandardCharsets.UTF_8

class GraniteScalarSuite extends munit.FunSuite:
  private val granite = ChatTemplate.Granite4
  private val coder = Qwen3Coder("")
  private val ordinary = ujson.read("""{"name":"echo","parameters":{"type":"object","properties":{
    "n":{},"label":{"type":"string"},"ready":{"type":"boolean"},"missing":{"type":"null"},
    "fallback":{"type":"integer"},"nested":{"type":"object"}}}}""")
  private val strict = ujson.read("""{"name":"pick","strict":true,"parameters":{"type":"object","required":["label","code"],
    "properties":{"label":{"type":"string"},"code":{"enum":["42"]}}}}""")
  private val nullable = ujson.read("""{"name":"echo","parameters":{"type":"object","properties":{
    "typed":{"type":["string","null"]},"union":{"anyOf":[{"type":"string"},{"type":"null"}]},
    "textNull":{"type":["string","null"]},"nullableBool":{"type":["boolean","null"]}}}}""")
  private val question = ujson.Obj("role" -> "user", "content" -> "Echo")
  private val big = "9007199254740993"
  private val huge = "-" + "9" * 350
  private val named = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "echo"))

  private def request(family: ChatTemplate, functions: Seq[ujson.Value], choice: ujson.Value, parallel: Option[Boolean],
                      messages: Seq[ujson.Value] = Seq(question)): CompletionRequest =
    val tools = functions.map(f => ujson.Obj("type" -> "function", "function" -> f))
    val body = ujson.Obj("messages" -> messages, "tools" -> tools, "tool_choice" -> choice)
    parallel.foreach(p => body("parallel_tool_calls") = p)
    RequestParser("test", true, false, false, toolFormat = StrictToolFormat.from(family))
      .parse(body.render().getBytes(UTF_8), chat = true).fold(e => fail(e.message), _.request)

  private def envelope(name: String, fields: (String, String)*): String =
    val params = fields.map((k, v) => s"<parameter=$k>\n$v\n</parameter>\n").mkString
    s"<tool_call>\n<function=$name>\n${params}</function>\n</tool_call>"

  private def chat(req: CompletionRequest): Prompt.Chat = req.prompt match
    case c: Prompt.Chat => c
    case _ => fail("expected chat")

  private def response(family: ChatTemplate, req: CompletionRequest, wire: String): ujson.Value =
    val c = chat(req)
    val forced = c.choice match
      case ToolChoice.Function(name) => Some(name)
      case _ => None
    val opening = forced.fold("")(name => family.toolSyntax.get.opening(Some(name)))
    val body = wire.stripPrefix(opening)
    def reader(c: Prompt.Chat) = ResponseReader(family, false, c.tools, SampledText(opening))
    if req.coderTools.nonEmpty then
      // Require the production grammar to admit the exact completion before the reader sees it.
      val vocab = new GrammarVocabulary:
        def vocabSize = 2
        def stops = Set(1)
        def bytes(id: Int) = if id == 0 then body.getBytes(UTF_8) else Array.emptyByteArray
        def isSpecial(id: Int) = id == 1
        def specialToken(s: String) = None
      val sampler = ConstrainedSampler.coder(vocab, req.coderTools, forced, req.parallelToolCalls, granite = family == granite)
      val greedy = Sampler(SamplingParams.Greedy)
      assertEquals(sampler.sample(Array(1f, 0f), greedy), 0)
      assertEquals(sampler.sample(Array(0f, 1f), greedy), 1)

    val whole = ChatEvents.answerChoice(req, CompletionResult(body, FinishReason.Stop, 1, 0, 1, 0, 0), reader)
    assertEquals(whole("finish_reason").str, "tool_calls")
    val msg = whole("message")
    val args = StringBuilder()
    val stream = StreamDeltas.output(req, reader, (delta, _) =>
      delta.obj.get("tool_calls").foreach(_.arr.foreach(call => args ++= call("function")("arguments").str)))
    body.foreach(c => stream.feed(SampledText(c.toString)))
    assertEquals(stream.finish(FinishReason.Stop), "tool_calls")
    assertEquals(args.result(), msg("tool_calls")(0)("function")("arguments").str)
    msg

  test("ordinary Granite values and exact nested integers survive HTTP selection, streaming and SDK replay") {
    val wire = envelope("echo", "n" -> "42", "unknown" -> big, "fraction" -> "-1.25", "flag" -> "false", "absent" -> "null",
      "ready" -> "True", "missing" -> "None", "python" -> "True", "plain" -> "None", "label" -> "42",
      "quoted" -> "\"42\"", "fallback" -> "not an integer", "bad" -> "{'x': True}", "nested" -> s"""{"ids":[$huge,"$big"]}""")
    val expected = s"""{"n":42,"unknown":$big,"fraction":-1.25,"flag":false,"absent":null,"ready":true,"missing":null,"python":"True","plain":"None","label":"42","quoted":"42","fallback":"not an integer","bad":"{'x': True}","nested":{"ids":[$huge,"$big"]}}"""
    for (choice, parallel, functions) <- Seq((named, None, Seq(ordinary)), (named, Some(false), Seq(ordinary)),
        (named, None, Seq(ordinary, strict)), (ujson.Str("auto"), None, Seq(strict, ordinary)),
        (ujson.Str("auto"), Some(true), Seq(strict, ordinary))) do
      val req = request(granite, functions, choice, parallel)
      val msg = response(granite, req, wire)
      val call = msg("tool_calls")(0)
      assertEquals(call("function")("arguments").str, expected)
      val result = ujson.Obj("role" -> "tool", "tool_call_id" -> call("id"), "content" -> "OK")
      val next = chat(request(granite, functions, choice, parallel, Seq(question, msg, result)))
      val prompt = granite.render(next.messages, false, next.tools)
      val from = prompt.lastIndexOf(granite.toolSyntax.get.opening(Some("echo")))
      assert(from >= 0)
      val history = prompt.substring(from, prompt.indexOf("</tool_call>", from) + "</tool_call>".length)
      // With a known ordinary tool, quote an ambiguous string and use JSON bool/null spellings
      // only where Granite would otherwise infer another value from its native history text.
      for (key, spelling) <- Seq("label" -> "42", "quoted" -> "\"42\"", "ready" -> "True", "flag" -> "false", "absent" -> "null") do
        assert(history.contains(s"<parameter=$key>\n$spelling\n</parameter>"), history)
      assertEquals(response(granite, req, history)("tool_calls")(0)("function")("arguments").str, expected)
  }

  test("strict string and enum values stay strings, and Coder keeps unknown values as text") {
    for family <- Seq(granite, coder) do
      val req = request(family, Seq(ordinary, strict), ujson.Str("auto"), Some(true))
      val msg = response(family, req, envelope("pick", "label" -> "null", "code" -> "42"))
      assertEquals(msg("tool_calls")(0)("function")("arguments").str, """{"label":"null","code":"42"}""")
    val req = request(coder, Seq(ordinary, strict), named, Some(false))
    val msg = response(coder, req, envelope("echo", "n" -> "42", "unknown" -> "null", "ready" -> "True"))
    assertEquals(msg("tool_calls")(0)("function")("arguments").str, """{"n":"42","unknown":"null","ready":true}""")
  }

  test("ordinary Granite reads nullable string values as text") {
    val wire = envelope("echo", "typed" -> "123", "union" -> "true", "textNull" -> "null", "nullableBool" -> "true")
    val req = request(granite, Seq(nullable), named, None)
    val msg = response(granite, req, wire)
    assertEquals(msg("tool_calls")(0)("function")("arguments").str,
      """{"typed":"123","union":"true","textNull":"null","nullableBool":true}""")
  }

  test("a declared union decides what an ordinary Granite value is, however the union is written") {
    val unions = ujson.read("""{"name":"echo","parameters":{"type":"object","$defs":{"flag":{"type":"boolean"}},"properties":{
      "list":{"type":["boolean","null"]},"any":{"anyOf":[{"type":"boolean"},{"type":"null"}]},"ref":{"anyOf":[{"$ref":"#/$defs/flag"},{"type":"null"}]},
      "absent":{"type":["boolean","null"]},"count":{"type":["integer","null"]},"code":{"type":["string","integer"]},"word":{"type":["string","integer"]}}}}""")
    val wire = envelope("echo", "list" -> "True", "any" -> "False", "ref" -> "True", "absent" -> "None", "count" -> "None", "code" -> "7", "word" -> "true")
    val msg = response(granite, request(granite, Seq(unions), named, None), wire)
    assertEquals(msg("tool_calls")(0)("function")("arguments").str,
      """{"list":true,"any":false,"ref":true,"absent":null,"count":null,"code":7,"word":"true"}""")
  }

  test("an ordinary Granite call without its closing mark is not a call") {
    val wire = "<tool_call>\n<function=lookup>\n</function>\n"
    val offered = Seq(ujson.Obj("name" -> "lookup"))
    for reader <- Seq(ResponseReader(granite, false, offered), ResponseReader(granite, false, offered).streaming) do
      val out = reader.feed(wire) ++ reader.finish()
      assertEquals(out.collect { case ResponseEvent.Calls(found) => found }, Nil)
      assertEquals(out.collect { case ResponseEvent.Content(text) => text }.mkString, wire)
  }

  test("Granite rejects a historical parameter that its JSON reader finds too deep") {
    import scallama.tokenizer.{Message, Role, ToolCall}
    val raw = "[[[]]]"
    val turn = Message(Role.Assistant, "", Seq(ToolCall("lookup", ujson.Obj("q" -> raw))))
    def tool(kind: String) = ujson.Obj("name" -> "lookup", "parameters" -> ujson.Obj("properties" -> ujson.Obj("q" -> ujson.Obj("type" -> kind))))
    scallama.Preparation.during(scallama.ServingLimits.resolve().copy(jsonDepth = 3), 0) {
      assert(scallama.tokenizer.templates.Granite4.unfit(Seq(turn), Seq(tool("array"))).exists(_.contains("arguments.q")))
      assertEquals(scallama.tokenizer.templates.Granite4.unfit(Seq(turn), Seq(tool("string"))), None)
    }
  }
