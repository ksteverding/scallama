package scallama

import scallama.tokenizer.*
import scallama.tokenizer.templates.Qwen3CoderXml
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import java.security.MessageDigest
import java.util.HexFormat

class Qwen3CoderSuite extends munit.FunSuite:
  private val signature = "<function=fn> <parameter=arg>"
  private def selected(source: String) = ChatTemplate.select("qwen3moe", _ => true, Some(source)).get
  private val template = selected(signature)
  private val tool = ujson.read("""{"type":"function","function":{"name":"lookup","description":" Find a value. ","parameters":{"type":"object","properties":{"city":{"type":"string","description":" City ","enum":["Zürich","Paris"]},"extra":{"type":"object","properties":{"ready":{"type":"boolean"}}}},"required":["city"],"additionalProperties":false},"strict":false}}""")
  private val question = Message(Role.User, "Where?")
  private val history = Seq(Message(Role.System, "System."), question, Message(Role.Assistant, "  Checking.  ", Seq(
    ToolCall("lookup", ujson.Obj("city" -> "Zürich", "extra" -> ujson.Obj("ready" -> true))), ToolCall("lookup", ujson.Obj()),
  )), Message(Role.Tool, "one"), Message(Role.Tool, "two"), Message(Role.User, "Thanks"))

  test("select Coder by its GGUF template, keeping other Qwen3 MoE models on their own format") {
    assertEquals(template.toolSyntax, Some(Qwen3CoderXml))
    assert(!Qwen3CoderXml.jsonArguments)
    assertEquals(selected("ordinary <tool_call> JSON"), ChatTemplate.Qwen3)
    assertEquals(ChatTemplate.select("qwen3", _ => true, Some(signature)), Some(ChatTemplate.Qwen3))
    for thinking <- List(true, false) do
      assertEquals(template.render(Seq(question), thinking), "<|im_start|>user\nWhere?<|im_end|>\n<|im_start|>assistant\n")
  }

  test("publisher and GGUF render schema extensions, history values and grouped tool results in their own form") {
    val published = template.render(history, false, Seq(tool))
    val gguf = selected("macro render_item_list(" + signature).render(history, false, Seq(tool))
    assert(published.contains("""<enum>["Zürich", "Paris"]</enum>"""))
    assert(published.contains("<additionalProperties>False</additionalProperties>\n</parameters>\n<strict>False</strict>"))
    assert(published.contains("<parameter=extra>\n{\"ready\": true}\n</parameter>"))
    assert(gguf.contains("<enum>[`Zürich`, `Paris`]</enum>"))
    assert(gguf.contains("<required>[`city`]</required>\n</parameters>\n</function>"))
    assert(gguf.contains("<parameter=extra>\n{'ready': True}\n</parameter>"))
    for prompt <- Seq(gguf, published) do
      assert(prompt.contains("<|im_start|>assistant\nChecking.\n\n<tool_call>"))
      assert(prompt.contains("<|im_start|>user\n<tool_response>\none\n</tool_response>\n<tool_response>\ntwo\n</tool_response>\n<|im_end|>"))
  }

  private def pieces(chunks: Seq[String], streaming: Boolean, opening: String = "") =
    val reader = ResponseReader(template, false, Seq(tool), SampledText(opening), streamArguments = streaming)
    chunks.flatMap(reader.feed) ++ reader.finish()

  private val value = "001\n\"line\" & 🌍 </tool_call>\n"
  private val wire = "<tool_call>\n<function=lookup>\n<parameter=city>\n" + value + "\n</parameter>\n" +
    "<parameter=extra>\n{\"ready\":true}\n</parameter>\n</function>\n</tool_call>"
  private val expected = ToolCall("lookup", ujson.Obj("city" -> value, "extra" -> ujson.Obj("ready" -> true)))

  test("every split and single-character chunks return the same typed call and stream valid JSON fragments") {
    for chunks <- wire.indices.map(i => Seq(wire.take(i), wire.drop(i))) :+ wire.map(_.toString) do
      assertEquals(pieces(chunks, false), Seq(ResponseEvent.Calls(Seq(expected))))
      val out = pieces(chunks, true)
      assertEquals(out.head, ResponseEvent.CallStart("lookup"))
      assertEquals(out.last, ResponseEvent.CallEnd(true))
      assertEquals(ujson.read(out.collect { case ResponseEvent.Arguments(s) => s }.mkString), expected.arguments)
  }

  test("stream announces the function and emits escaped string bytes before the parameter closes") {
    val r = ResponseReader(template, false, Seq(tool)).streaming
    val out = r.feed("<tool_call>\n<function=lookup>\n<parameter=city>\nPar")
    assertEquals(out, Seq(ResponseEvent.CallStart("lookup"), ResponseEvent.Arguments("{"), ResponseEvent.Arguments("\"city\":\""), ResponseEvent.Arguments("Par")))
    assertEquals(r.finish(), Seq(ResponseEvent.CallEnd(false)))
  }

  test("named and required prefills, zero-argument calls and literal tags in ordinary text") {
    for name <- Seq(None, Some("lookup")) do
      val prefill = Qwen3CoderXml.opening(name)
      assertEquals(pieces(Seq(wire.stripPrefix(prefill)), false, prefill), Seq(ResponseEvent.Calls(Seq(expected))))
    val empty = "<tool_call><function=lookup></function></tool_call>"
    assertEquals(pieces(Seq("start" + empty + empty + "end"), false),
      Seq(ResponseEvent.Content("start"), ResponseEvent.Calls(Seq(ToolCall("lookup", ujson.Obj()))), ResponseEvent.Calls(Seq(ToolCall("lookup", ujson.Obj()))), ResponseEvent.Content("end")))
    val plain = ResponseReader(template, false, Nil)
    assertEquals(plain.feed("<think>x</think>" + empty), Seq(ResponseEvent.Content("<think>x</think>" + empty)))
  }

  test("malformed or truncated envelopes never complete a call") {
    for bad <- Seq(wire.stripSuffix("</tool_call>"), wire.replace("{\"ready\":true}", "invalid"), wire.replace("<parameter=extra>", "<parameter=city>")) do
      assertEquals(pieces(Seq(bad), false), Seq(ResponseEvent.Content(bad)))
      assertEquals(pieces(Seq(bad), true).last, ResponseEvent.CallEnd(false))
  }

  test("a bare tool opener at the end of the follow-up emits neither markup nor a call") {
    val answer = "The secret code for Paris is 4837.\n"
    for streaming <- Seq(false, true) do
      val seen = pieces(Seq(answer + "<tool_", "call>\n"), streaming)
      assertEquals(seen, Seq(ResponseEvent.Content(answer)))
  }

  test("CRLF framing preserves raw multiline values across every chunk boundary") {
    val open = "<tool_call><function=lookup><parameter=city>"
    val close = "</parameter></function></tool_call>"
    for (body, value) <- Seq("\r\n\n" -> "", "\r\n\n\n" -> "\n", "\r\n\r\r\n" -> "\r", "\r\n\n🌍\r\n\n" -> "\n🌍\r\n");
        chunks <- body.indices.map(i => Seq(open + body.take(i), body.drop(i) + close)) :+ (open + body + close).map(_.toString) do
      val args = ujson.Obj("city" -> value)
      assertEquals(pieces(chunks, false), Seq(ResponseEvent.Calls(Seq(ToolCall("lookup", args)))))
      val events = pieces(chunks, true)
      assertEquals(events.last, ResponseEvent.CallEnd(true))
      assertEquals(ujson.read(events.collect { case ResponseEvent.Arguments(s) => s }.mkString), args: ujson.Value)
  }

  private val strictLookup = ujson.read("""{"name":"lookup","strict":true,"parameters":{"type":"object","properties":{
    "extra":{"type":"object","properties":{"items":{"type":"array","items":{"type":"integer"}}},"required":["items"]}},"required":["extra"]}}""")

  test("constrained XML keeps direct prose and never presents a truncated function header as an answer") {
    val answer = "Paris is 4837.\n"
    def automatic(chunks: String*) =
      val reader = ResponseReader(template, false, Seq(strictLookup)).automatic
      chunks.flatMap(reader.feed) ++ reader.finish()
    assertEquals(automatic(answer + "<tool_", "call>\n"), Seq(ResponseEvent.Content(answer)))
    assertEquals(automatic(answer + "<tool_", "call>\n<function=loo"), Seq(ResponseEvent.Content(answer), ResponseEvent.CallEnd(false)))
    assertEquals(automatic(answer + "<tool_", "cal"), Seq(ResponseEvent.Content(answer), ResponseEvent.Content("<tool_cal")))
    val cut = "<tool_call>\n<function=loo"
    assertEquals(pieces(Seq(cut), false), Seq(ResponseEvent.Content(cut)))
  }

  test("SDK argument fragments retain integer digits inside nested JSON") {
    val digits = "-" + "9" * 350
    val data = s"""{"items":[9007199254740993,$digits]}"""
    val message = s"<tool_call><function=lookup><parameter=extra>$data</parameter></function></tool_call>"
    val reader = ResponseReader(template, false, Seq(strictLookup)).automatic
    val events = message.grouped(3).toVector.flatMap(reader.feed) ++ reader.finish()
    assertEquals(events.last, ResponseEvent.CallEnd(true))
    assertEquals(events.collect { case ResponseEvent.Arguments(s) => s }.mkString, s"""{"extra":$data}""")
  }

  test("mixed automatic choice and ordinary calls use the selected function's declared types") {
    val variants = (1 to 2000).foldLeft[ujson.Value](ujson.Obj("type" -> ujson.Arr("string", "null"))) {
      (spec, depth) => ujson.Obj((if depth % 2 == 0 then "anyOf" else "oneOf") -> ujson.Arr(spec))
    }
    val ordinary = ujson.Obj("name" -> "other", "parameters" -> ujson.Obj("type" -> "object", "properties" -> ujson.Obj("p" -> variants)))
    val strict = ujson.Obj("name" -> "onlyText", "strict" -> true, "parameters" -> ujson.Obj("type" -> "object",
      "properties" -> ujson.Obj("p" -> ujson.Obj("type" -> "string"))))
    for (name, expected) <- Seq("other" -> ujson.Null, "onlyText" -> ujson.Str("null")) do
      val reader = ResponseReader(template, false, Seq(strict, ordinary)).automatic
      val out = reader.feed(s"<tool_call><function=$name><parameter=p>null</parameter></function></tool_call>") ++ reader.finish()
      assertEquals(out.last, ResponseEvent.CallEnd(true))
      assertEquals(ujson.read(out.collect { case ResponseEvent.Arguments(s) => s }.mkString)("p"), expected)
  }

  test("convert Python collection history, nullable values and scalar fields using the offered schema") {
    val spec = ujson.read("""{"name":"f","parameters":{"type":"object","properties":{"n":{"type":"integer"},"b":{"type":"boolean"},"items":{"type":"array"},"maybe":{"type":["string","null"]}}}}""")
    val values = Seq("n" -> "12", "b" -> "False", "maybe" -> "None", "items" -> """[{'ready': True, 'word': 'True', 'quote': "a'b", 'code': '\x01'}]""")
    val body = "<function=f>" + values.map((k, v) => s"<parameter=$k>\n$v\n</parameter>").mkString + "</function>"
    val args = Qwen3CoderXml.parse(body, Seq(spec)).head.arguments
    assertEquals(args("n"), ujson.Num(12))
    assertEquals(args("b"), ujson.Bool(false))
    assertEquals(args("maybe"), ujson.Null)
    assertEquals(args("items")(0), ujson.Obj("ready" -> true, "word" -> "True", "quote" -> "a'b", "code" -> "\u0001"))
  }

  // Hashes of Transformers-style Jinja rendering of the two actual templates, with and
  // without an explicit system prompt. SCALLAMA_TEST_CODER_TEMPLATE is an extracted Jinja file.
  test("match complete reference prompts for the pinned publisher or Unsloth template") {
    // The template is the one a Coder file carries: SCALLAMA_TEST_CODER_TEMPLATE names it
    // extracted, else it is read from the file the validation library keeps.
    val cached = Path.of(sys.env.getOrElse("XDG_CACHE_HOME", s"${sys.props("user.home")}/.cache"), "scallama", "models", "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf")
    val carried = Option.when(Files.isRegularFile(cached))(scala.util.Using.resource(scallama.gguf.GgufFile.open(cached))(_.get[String]("tokenizer.chat_template"))).flatten
    val template = sys.env.get("SCALLAMA_TEST_CODER_TEMPLATE").map(path => Files.readString(Path.of(path))).orElse(carried)
    assume(template.isDefined, "set SCALLAMA_TEST_CODER_TEMPLATE to the Coder Jinja template, or keep the Coder file in the cache")
    val source = template.get
    val coder = selected(source)
    def sha(s: String) = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(s.getBytes(UTF_8)))
    val expected = if source.contains("macro render_item_list(") then
      Seq("650989e6057c24d6d1e998e6c40761f4915ce1fc03c03608c92d0efdef68133f", "499e13310eac6da2b67e05f6d6d4d4ab3a970ebac5244bcf8407affe903df4ae")
    else Seq("d0edcef0fba34b46d2994a8a8962989e19e329e949339071a0f18a852364dcee", "48ad68ab651c4827f7e67d1f3bad5702327ac78501277628d5b053a9589f58e4")
    assertEquals(Seq(history, Seq(question)).map(ms => sha(coder.render(ms, false, Seq(tool)))), expected)
  }
