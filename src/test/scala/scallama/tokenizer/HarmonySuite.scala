package scallama.tokenizer

import java.nio.charset.StandardCharsets.UTF_8
import java.time.LocalDate
import scallama.{Args, FinishReason, Fixtures, GptOssFixture, PromptEncoder}
import scallama.server.RequestParser
import templates.Harmony
import scala.util.Using

class HarmonySuite extends GptOssFixture:
  import HarmonySamples.{controls, ids, template as sampled, feed}
  import Fixtures.ok
  private val format = Harmony.fromTemplate(None, () => LocalDate.of(2026, 11, 29))
  private val tool = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "lookup", "description" -> "Look up a city.",
    "parameters" -> ujson.Obj("type" -> "object", "properties" -> ujson.Obj("city" -> ujson.Obj("type" -> "string", "description" -> "City name.")))))
  private val messages = Seq(Message(Role.System, "Use the result."), Message(Role.User, "First."),
    Message(Role.Assistant, "Done.", reasoning = Some("Old reasoning.")), Message(Role.User, "Find Bern."),
    Message(Role.Assistant, "", Seq(ToolCall("lookup", ujson.Obj("city" -> "Bern"))), Some("Check.")), Message(Role.Tool, "Found."))

  test("the pinned Ollama template's rendered tool history agrees byte for byte") {
    val expected = Using.resource(scala.io.Source.fromResource("harmony/tool-history.txt"))(_.mkString)
    val prompt = format.withEffort(Some(ReasoningEffort.Low)).render(messages, true, Seq(tool))
    assertEquals(prompt, expected)
    with20b { gguf =>
      val tok = Tokenizer.fromGguf(gguf)
      val ids = tok.encode(prompt)
      val controls = """<\|[^|]+\|>""".r.findAllIn(prompt).map(tok.specialToken(_).get).toList
      assertEquals(ids.filter(tok.isSpecial).toList, controls)
      assertEquals(tok.decode(ids), expected)
    }
  }

  test("effort travels from HTTP and CLI through prompt encoding, including the default and explicit think=false") {
    val parser = new RequestParser("oss", true, false, false)
    val body = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "hi")))
    def parsed(extra: (String, ujson.Value)*) = parser.parse(ujson.Obj.from(body.obj.toSeq ++ extra).render().getBytes(UTF_8), chat = true)
    with20b { gguf =>
      val tok = Tokenizer.fromGguf(gguf)
      val encoder = PromptEncoder("oss", tok, Some(format), None, None, false, 0)
      def render(extra: (String, ujson.Value)*) =
        tok.decode(encoder.encode(parsed(extra*).ok.request.prompt).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media row"))))
      assert(render().contains("Reasoning: medium"))
      assert(!render("think" -> ujson.False).contains("Reasoning:"))
      for effort <- ReasoningEffort.values do
        // The model knows three efforts: the fourth is refused, not written into its prompt.
        if effort == ReasoningEffort.XHigh then assert(encoder.encode(parsed("reasoning_effort" -> ujson.Str(effort.tag)).ok.request.prompt).isLeft)
        else
          val known = if effort == ReasoningEffort.Max then ReasoningEffort.High else effort
          assert(render("reasoning_effort" -> ujson.Str(effort.tag)).contains("Reasoning: " + known.tag))
        assertEquals(Args.parseFor("generate", List("--reasoning-effort", effort.tag)).reasoningEffort, Some(effort))
      for lowest <- Seq("minimal", "none") do assert(render("reasoning_effort" -> ujson.Str(lowest)).contains("Reasoning: low"))
      assert(parsed("reasoning_effort" -> ujson.Str("maximum")).isLeft)
    }
  }

  test("arbitrary chunks keep analysis, commentary and final text separate, including leading spaces") {
    val text = "<|channel|>analysis<|message|>check<|end|><|start|>assistant<|channel|>commentary<|message|>Looking.<|end|>" +
      "<|start|>assistant<|channel|>final<|message|>  Four.<|return|>"
    for width <- 1 to text.length do
      val reader = ResponseReader(format, true, Nil, controls = controls)
      val pieces = feed(reader, sampled(text), width) ++ reader.finish()
      assertEquals(pieces.collect { case ResponseEvent.Content(s) => s }.mkString, "  Four.")
      assertEquals(pieces.collect { case ResponseEvent.Commentary(s) => s }.mkString, "Looking.")
      assertEquals(pieces.collect { case ResponseEvent.Reasoning(s) => s }.mkString, "check")
    val truncated = ResponseReader(format, false, Nil)
    assertEquals(truncated.feed("<|channel|>fin") ++ truncated.finish(), Nil)
  }

  test("both recipient orders parse, with a delivered or consumed call stop, or a forced call prefix") {
    val expected = Seq(ResponseEvent.Calls(Seq(ToolCall("lookup", ujson.Obj("city" -> "Bern")))))
    for header <- Seq("<|channel|>commentary to=functions.lookup <|constrain|>json", " to=functions.lookup<|channel|>commentary json")
        ; end <- Seq("", "<|call|>"); streaming <- Seq(false, true) do
      val reader = ResponseReader(format, true, Seq(tool), streamArguments = streaming, controls = controls)
      val wire = header + "<|message|>{\"city\":\"Bern\"}" + end
      assertEquals(feed(reader, sampled(wire), 1) ++ reader.finish(FinishReason.Stop, Option.when(end.isEmpty)(ids(Harmony.Call))), expected)
    val forced = ResponseReader(format, false, Seq(tool), sampled(format.toolSyntax.get.opening(Some("lookup"))), controls = controls)
    assertEquals(forced.feed("{\"city\":\"Bern\"}") ++ forced.finish(FinishReason.Stop, Some(ids(Harmony.Call))), expected)
    val broken = ResponseReader(format, false, Seq(tool), sampled(format.toolSyntax.get.opening(Some("lookup"))), controls = controls)
    assertEquals(broken.feed("{") ++ broken.finish(), Seq(ResponseEvent.CallEnd(false)))
  }

  test("the embedded template selects recipient-first history and commentary results") {
    val embedded = ChatTemplate.select("gpt-oss", _ => true, Some("to=assistant<|channel|>commentary")).get
    val prompt = embedded.render(messages, true, Seq(tool))
    assert(prompt.contains("assistant to=functions.lookup<|channel|>commentary json<|message|>"))
    assert(prompt.contains("functions.lookup to=assistant<|channel|>commentary<|message|>\"Found.\""))
  }

  test("built-in recipients use the analysis channel and their own name in tool history") {
    val browser = ujson.Obj("function" -> ujson.Obj("name" -> "browser.search", "description" -> "Find pages."))
    val name = "browser.search"
    val call = ToolCall(name, ujson.Obj("query" -> "Bern"))
    val history = Seq(Message(Role.User, "Find Bern."), Message(Role.Assistant, "", Seq(call)), Message(Role.Tool, "Result."))
    val prompt = format.render(history, true, Seq(browser, tool))
    assert(prompt.indexOf("## browser") < prompt.indexOf("<|start|>developer"))
    assert(prompt.contains("namespace browser {\n\n// Find pages.\ntype search = () => any;"))
    assert(prompt.contains("<|start|>browser.search to=assistant<|message|>Result.<|end|>"))
    assert(format.unfit(Seq(Message(Role.Tool, "orphan")), Nil).isDefined)
    for channel <- Seq("analysis", "commentary") do
      val reader = ResponseReader(format, false, Seq(browser), controls = controls)
      val wire = s"<|channel|>$channel to=$name <|constrain|>json<|message|>" + call.argumentsJson + "<|call|>"
      assertEquals(feed(reader, sampled(wire), 1) ++ reader.finish(), Seq(ResponseEvent.Calls(Seq(call))))
  }

  test("Ollama declarations sort properties and retain union types") {
    val schema = ujson.Obj("properties" -> ujson.Obj("z" -> ujson.Obj("type" -> "array"),
      "a" -> ujson.Obj("anyOf" -> ujson.Arr(ujson.Obj("type" -> "object"), ujson.Obj("type" -> "null")))))
    val tools = Seq(ujson.Obj("function" -> ujson.Obj("name" -> "choose", "parameters" -> schema)))
    val prompt = format.render(Seq(Message(Role.User, "Choose.")), false, tools)
    assert(prompt.contains("  a: Record<string, any> | null,\n  z: any[],"))
  }


  test("the tool manuals read from the Ollama layer reproduce the system message for each offered subset") {
    with20b { gguf =>
      val source = scallama.model.ModelStore.chatTemplate("gpt-oss:20b", gguf)
      assume(source.exists(_.contains("$hasBrowserSearch")), "the Ollama template layer is unavailable")
      val local = Harmony.fromTemplate(source, () => LocalDate.of(2026, 11, 29)).withEffort(Some(ReasoningEffort.Low))
      val examples = Seq(Seq("browser.open") -> "e07d23063b23ba9315d0e991cffd59a71e756865b1d3817d58dc2ebcd7d14699",
        Seq("python") -> "55e187ca09f6402f8130441a32607d552d0737d47013d16e3b142e8d383c0430",
        Seq("browser.search", "browser.find", "python") -> "3c4b24325052bde64da5adc5e64945efad8ca65bc58aa406defed0a168ad809a")
      for (names, digest) <- examples do
        val tools = names.map(n => ujson.Obj("function" -> ujson.Obj("name" -> n)))
        val prompt = local.render(Seq(Message(Role.User, "Hi.")), true, tools)
        val bytes = java.security.MessageDigest.getInstance("SHA-256").digest(prompt.getBytes(UTF_8))
        assertEquals(java.util.HexFormat.of().formatHex(bytes), digest, names.toString)
    }
  }

  test("Python code goes to its offered recipient, including a forced built-in") {
    val tools = Seq(ujson.Obj("function" -> ujson.Obj("name" -> "python")))
    val opening = format.toolSyntax.get.opening(None, tools)
    assert(opening.startsWith("<|channel|>analysis to=python"))
    val reader = ResponseReader(format, false, tools, controls = controls)
    val wire = " to=python<|channel|>analysis code<|message|>print(2 + 2)<|call|>"
    assertEquals(reader.feed(sampled(wire)) ++ reader.finish(), Seq(ResponseEvent.Calls(Seq(ToolCall("python", ujson.Obj("code" -> "print(2 + 2)"))))))
  }

  test("a length or context limit releases the literal marker prefix in the last text field") {
    for channel <- Seq("analysis", "commentary", "final"); suffix <- Seq("<", "<|", "<|en", "<|retur")
        ; reason <- Seq(FinishReason.Length, FinishReason.Context) do
      val reader = ResponseReader(format, true, Nil, controls = controls).streaming
      val text = " kept " + suffix
      val pieces = feed(reader, sampled(Harmony.Channel + channel + Harmony.Body + text), 1) ++ reader.finish(reason)
      assertEquals(pieces.collect { case ResponseEvent.Reasoning(s) => s }.mkString, if channel == "analysis" then text else "")
      assertEquals(pieces.collect { case ResponseEvent.Commentary(s) => s }.mkString, if channel == "commentary" then text else "")
      assertEquals(pieces.collect { case ResponseEvent.Content(s) => s }.mkString, if channel == "final" then text else "")
  }

  test("a native code recipient and a function named python replay in their respective formats") {
    val python = ujson.Obj("name" -> "python")
    val call = ToolCall("python", ujson.Obj("code" -> "print(4)"))
    for (family, h: Harmony) <- PromptParityCases.formats.collect { case (id, h: Harmony) => id -> h } do
      val header = h.toolSyntax.get.opening(Some("python"))
      val args = if h.recipientFirst then call.argumentsJson else "print(4)"
      assertEquals(header, if h.recipientFirst then " to=functions.python<|channel|>commentary json<|message|>"
        else "<|channel|>analysis to=python code<|message|>")
      val turns = Seq(Message(Role.User, "Run."), Message(Role.Assistant, "", Seq(call)), Message(Role.Tool, "4"))
      assert(h.render(turns, false, Seq(python)).contains(header + args + Harmony.Call))
      val reader = ResponseReader(h, false, Seq(python), sampled(header), controls = controls)
      assertEquals(reader.feed(args) ++ reader.finish(FinishReason.Stop, Some(ids(Harmony.Call))), Seq(ResponseEvent.Calls(Seq(call))))
      val cut = ResponseReader(h, false, Seq(python), sampled(header), controls = controls)
      assertEquals(cut.feed(if h.recipientFirst then args else "print(") ++ cut.finish(FinishReason.Length), Seq(ResponseEvent.CallEnd(false)))
  }

  test("each offered recipient has a complete native header after analysis") {
    with20b { gguf =>
      val tok = Tokenizer.fromGguf(gguf)
      val markers = Harmony.frameTokens.flatMap(t => tok.specialToken(t).map(_ -> t)).toMap
      val ordinary = Seq("lookup", "lookup" + Harmony.Body)
      val builtins = Seq("python", "browser.search")
      for h <- PromptParityCases.formats.collect { case (_, h: Harmony) => h }
          ; names <- Seq(ordinary, builtins, ordinary ++ builtins) do
        val tools = names.map(name => ujson.Obj("name" -> name))
        val opening = SampledText.opening(PromptText.template(h.reasoningMarkers.open), tok)
        val called = names.flatMap { name =>
          val header = PromptText.template(Harmony.End + Harmony.Start + "assistant") ++ h.toolSyntax.get.openingParts(Some(name), tools)
          val reader = ResponseReader(h, true, tools, opening, controls = markers)
          val pieces = reader.feed(SampledText.opening(header, tok)) ++ reader.feed("{}") ++ reader.finish(FinishReason.Stop, tok.specialToken(Harmony.Call))
          pieces.collect { case ResponseEvent.Calls(calls) => calls }.flatten.map(_.name)
        }
        assertEquals(called, names)
    }
  }

  test("ordinary tokens spelling the call stop inside native Python are code") {
    val code = """print("<|call|>")"""
    val tools = Seq(ujson.Obj("name" -> "python"))
    val header = format.toolSyntax.get.opening(Some("python"))
    for stop <- Seq(None, Some(ids(Harmony.Call))) do
      val reader = ResponseReader(format, false, tools, sampled(header), controls = controls)
      assertEquals(code.grouped(1).flatMap(reader.feed).toList, Nil)
      val reason = if stop.isDefined then FinishReason.Stop else FinishReason.Length
      val expected = stop.fold[ResponseEvent](ResponseEvent.CallEnd(false))(_ => ResponseEvent.Calls(Seq(ToolCall("python", ujson.Obj("code" -> code)))))
      assertEquals(reader.finish(reason, stop), Seq(expected))
  }

  test("after a call only the next framed assistant header belongs to the response") {
    import Harmony.*
    val header = format.toolSyntax.get.opening(Some("lookup"))
    val first = header + "{}" + Call
    val finalAnswer = Start + "assistant" + Channel + "final" + Body + "Done."
    for between <- Seq("", Start + "user" + header + "{}" + Call, "stray to=nowhere "); width <- Seq(1, 1024) do
      val reader = ResponseReader(format, false, Seq(tool), controls = controls)
      val pieces = feed(reader, sampled(first + between + finalAnswer), width) ++ reader.finish()
      assertEquals(pieces.collect { case ResponseEvent.Calls(cs) => cs }.flatten, Seq(ToolCall("lookup", ujson.Obj())), between)
      assertEquals(pieces.collect { case ResponseEvent.Content(s) => s }.mkString, "Done.", between)
  }

  test("offered names with overlapping complete headers resolve in either catalog order") {
    import Harmony.*
    for recipientFirst <- Seq(false, true); json <- Seq("json", Constrain + "json") do
      val before = if recipientFirst then " to=functions." else Channel + "commentary to=functions."
      val after = (if recipientFirst then Channel + "commentary " else " ") + json + Body
      for short <- Seq("look", "look up") do
        val long = short + after + "again"
        for names <- Seq(Seq(short, long), Seq(long, short)); name <- names; width <- Seq(1, 1024) do
          val tools = names.map(n => ujson.Obj("name" -> n))
          val wire = HarmonySamples.header(before, name, after + "{}" + Call)
          val reader = ResponseReader(format, false, tools, controls = controls)
          assertEquals(feed(reader, wire, width) ++ reader.finish(),
            Seq(ResponseEvent.Calls(Seq(ToolCall(name, ujson.Obj())))), wire.text)
  }

  test("an offered name containing a marker can be demanded and read under that exact name") {
    for name <- Seq("look<|return|>", "look<|message|>"); header <- Seq(
        Harmony.Channel + "commentary to=functions." + name + " " + Harmony.Constrain + "json" + Harmony.Body,
        Harmony.Channel + "commentary to=functions." + name + " json" + Harmony.Body,
        " to=functions." + name + Harmony.Channel + "commentary json" + Harmony.Body,
        "to=functions." + name + Harmony.Channel + "commentary " + Harmony.Constrain + "json" + Harmony.Body)
        ; forced <- Seq(false, true) do
      val at = header.indexOf(name)
      val opening = HarmonySamples.header(header.take(at), name, header.drop(at + name.length))
      val reader = ResponseReader(format, false, Seq(ujson.Obj("name" -> name)), if forced then opening else SampledText(""), controls = controls)
      val pieces = if forced then Nil else feed(reader, opening, 1)
      assertEquals(pieces ++ reader.feed("{}") ++ reader.finish(FinishReason.Stop, Some(ids(Harmony.Call))),
        Seq(ResponseEvent.Calls(Seq(ToolCall(name, ujson.Obj())))), header)
  }

  test("the string-only tool syntax cannot authenticate a Harmony call") {
    val name = "look<|return|>"
    val tools = Seq("look", name).map(n => ujson.Obj("name" -> n))
    for (_, h: Harmony) <- PromptParityCases.formats.collect { case (key, h: Harmony) => key -> h } do
      val syntax = h.toolSyntax.get
      val payload = syntax.opening(Some(name)).stripPrefix(syntax.markers.get.open) + "{}"
      assertEquals(syntax.parse(payload, tools), Nil)
  }

  test("publisher declarations for object and scalar variants and nested enum arrays") {
    val h = Harmony.fromTemplate(Some("to=assistant<|channel|>commentary"))
    val obj = ujson.Obj("type" -> "object")
    val scalar = ujson.Obj("type" -> "string")
    val numbers = ujson.Obj("type" -> "integer")
    val item = ujson.Obj("type" -> "string", "enum" -> ujson.Arr("a" * 32, "b" * 32))
    val fields = ujson.Obj("mixed" -> ujson.Obj("oneOf" -> ujson.Arr(obj, scalar)),
      "scalars" -> ujson.Obj("oneOf" -> ujson.Arr(scalar, numbers)),
      "annotated" -> ujson.Obj("oneOf" -> ujson.Arr(
        ujson.Obj("type" -> "object", "properties" -> ujson.Obj("p" -> scalar)),
        ujson.Obj("type" -> "integer", "description" -> "Count", "default" -> HistoryJson("2")),
        ujson.Obj("type" -> "null"))),
      "complex" -> ujson.Obj("anyOf" -> ujson.Arr(obj, scalar)),
      "simple" -> ujson.Obj("anyOf" -> ujson.Arr(scalar, numbers)),
      "typed" -> ujson.Obj("type" -> "string", "anyOf" -> ujson.Arr(obj, scalar)),
      "nested" -> ujson.Obj("type" -> "array", "items" -> ujson.Obj("type" -> "array", "items" -> item)))
    val tool = ujson.Obj("name" -> "choose", "parameters" -> ujson.Obj("properties" -> fields))
    val text = h.render(Nil, false, Seq(tool))
    val expected = "mixed?: object | \nstring,\nscalars?: string | \nnumber,\n" +
      "annotated?: {\np?: \n                string} | \nnumber// Count                    // default: 2 | \nany,\ncomplex?: any,\n" +
      "simple?: any,\ntyped?: string,\nnested?: string[][],"
    assert(text.contains(expected), text)
  }

  test("publisher declarations preserve array item unions, enums, nullable items and explicit defaults") {
    val h = Harmony.fromTemplate(Some("to=assistant<|channel|>commentary"))
    val schema = HistoryJson("""{"properties":{
      "words":{"type":"array","items":{"type":"string"}},
      "types":{"type":"array","items":{"type":["string","null"]}},
      "enum":{"type":"array","items":{"type":"string","enum":["one","two"]}},
      "nullable":{"type":"array","items":{"type":"string","nullable":true}},
      "union":{"type":"array","items":{"oneOf":[{"type":"boolean"},{"type":"string"}]}},
      "empty":{"type":"object"},"count":{"type":"integer","default":3},
      "place":{"type":"string","nullable":true}}}""")
    val declaration = h.render(Seq(Message(Role.User, "Choose.")), false, Seq(ujson.Obj("name" -> "choose", "parameters" -> schema)))
    val fields = "words?: string[],\ntypes?: Array<string | null>,\nenum?: Array<\"one\" | \"two\">,\n" +
      "nullable?: Array<string | null>,\nunion?: Array<boolean | \nstring>,\nempty?: object,\n" +
      "count?: number, // default: 3,\nplace?: string | null,"
    assert(declaration.contains(fields), declaration)
  }

  test("a later final answer preserves the earlier call prefix when stable history is enabled") {
    val h = Harmony.fromTemplate(Some("to=assistant<|channel|>commentary"))
    val more = messages ++ Seq(Message(Role.Assistant, "Bern."), Message(Role.User, "Next."))
    val prefix = h.render(messages, true, Seq(tool), stableHistory = true)
    assert(h.render(more, true, Seq(tool), stableHistory = true).startsWith(prefix))
    assert(!h.render(more, true, Seq(tool)).contains("Check."))
  }
