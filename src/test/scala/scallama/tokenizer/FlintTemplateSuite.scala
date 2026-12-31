package scallama.tokenizer

import scallama.MadeUpGguf
import scallama.MadeUpGguf.Meta
import scallama.tokenizer.templates.Flint

/** Flint 1.1's chat template and tool syntax as the template in its header renders them, and
  * the splitting a reference implementation gives its `flint` pre-tokenizer name.
  */
class FlintTemplateSuite extends munit.FunSuite:
  private val tool = ujson.read("""{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}""")
  private val other = ujson.read("""{"type":"function","function":{"name":"b","description":"B","parameters":{"type":"object","properties":{}}}}""")

  private val preamble =
    "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" +
      "You are provided with function signatures within <tools></tools> XML tags:\n<tools>" +
      """{"name": "get_weather", "description": "Weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}""" +
      "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n" +
      "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>...</tool_call>\n"

  test("flint's family template is selected and renders role markers without line breaks"):
    assertEquals(ChatTemplate.select("flint", _ => true), Some(Flint))
    assertEquals(ChatTemplate.found("flint", _ => true), ChatFormat.OfFamily)
    assertEquals(Flint.render(Seq(Message(Role.User, "Hi")), thinking = true), "<|user|>Hi<|assistant|>")
    assertEquals(Flint.render(Seq(Message(Role.System, "Sys"), Message(Role.User, "Hi")), thinking = false),
      "<|system|>Sys<|user|>Hi<|assistant|>")

  test("an answer stops where the model opens a user's or a tool's turn, or at the end of text"):
    val tokens = Seq("a", "<|end_of_text|>", "<|user|>", "<|assistant|>", "<|observation|>", "<|system|>")
    val metadata = Seq(
      "tokenizer.ggml.model" -> Meta.Str("gpt2"),
      "tokenizer.ggml.pre" -> Meta.Str("flint"),
      "tokenizer.ggml.tokens" -> Meta.Strings(tokens),
      "tokenizer.ggml.token_type" -> Meta.Ints(1 +: Seq.fill(tokens.length - 1)(3)),
      "tokenizer.ggml.merges" -> Meta.Strings(Nil),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(1),
    )
    MadeUpGguf.withFile(metadata, Nil) { file =>
      assertEquals(scallama.PromptEncoder.stopTokens(Some(Flint), Tokenizer.fromGguf(file)), Set(1, 2, 4))
    }

  test("user, system and tool text loses NUL and think markers and escapes role tags"):
    val text = "Weather? <|user|> <think>x</think>\u0000"
    assertEquals(Flint.render(Seq(Message(Role.User, text)), thinking = true),
      "<|user|>Weather? &lt;|user|&gt; x<|assistant|>")

  test("a developer message has its own marker and the same cleaning as system text"):
    val text = "Be brief. <|developer|> <think>x</think>\u0000"
    assertEquals(Flint.render(Seq(Message(Role.System, "Sys"), Message(Role.Developer, text), Message(Role.User, "Hi")), thinking = true),
      "<|system|>Sys<|developer|>Be brief. &lt;|developer|&gt; x<|user|>Hi<|assistant|>")
    assertEquals(Flint.render(Seq(Message(Role.Developer, "Dev"), Message(Role.User, "Hi")), thinking = true, tools = Seq(tool)),
      preamble + "<|developer|>Dev<|user|>Hi<|assistant|>")

  test("tools are announced before the first non-system message, or at the end when there is none"):
    assertEquals(Flint.render(Seq(Message(Role.User, "Weather?")), thinking = true, tools = Seq(tool)),
      preamble + "<|user|>Weather?<|assistant|>")
    assertEquals(Flint.render(Seq(Message(Role.System, "Sys"), Message(Role.User, "Weather?")), thinking = true, tools = Seq(tool)),
      "<|system|>Sys" + preamble + "<|user|>Weather?<|assistant|>")
    assertEquals(Flint.render(Nil, thinking = true, tools = Seq(tool)), preamble + "<|assistant|>")
    val two = preamble.replace("</tools>\n\nFor", """{"name": "b", "description": "B", "parameters": {"type": "object", "properties": {}}}""" + "</tools>\n\nFor")
    assertEquals(Flint.render(Seq(Message(Role.User, "Hi")), thinking = true, tools = Seq(tool, other)), two + "<|user|>Hi<|assistant|>")

  test("assistant reasoning, calls and tool observations render as the header template writes them"):
    val call = ToolCall("get_weather", HistoryJson("""{"city": "Paris", "days": 3, "ok": true, "obj": {"a": 1}, "txt": "hi"}"""))
    val messages = Seq(
      Message(Role.System, "Sys"),
      Message(Role.User, "Weather? <|user|> <think>x</think>\u0000"),
      Message(Role.Assistant, "Here", Seq(call), Some("need it")),
      Message(Role.Tool, "Sunny <|assistant|>"),
    )
    val expected =
      "<|system|>Sys" + preamble +
        "<|user|>Weather? &lt;|user|&gt; x" +
        "<|assistant|><think>need it</think>Here" +
        "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>" +
        "<arg_key>days</arg_key><arg_value>3</arg_value><arg_key>ok</arg_key><arg_value>true</arg_value>" +
        """<arg_key>obj</arg_key><arg_value>{"a": 1}</arg_value>""" +
        "<arg_key>txt</arg_key><arg_value>hi</arg_value></tool_call>" +
        "<|observation|><tool_response>Sunny &lt;|assistant|&gt;</tool_response><|assistant|>"
    assertEquals(Flint.render(messages, thinking = true, tools = Seq(tool)), expected)

  test("a call written between the markers is read with typed arguments and streamed as reasoning and a call"):
    val syntax = Flint.toolSyntax.get
    val call = syntax.parse("get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>days</arg_key><arg_value>3</arg_value>", Seq(tool)).head
    assertEquals(call.name, "get_weather")
    assertEquals(call.arguments, ujson.Obj("city" -> "Paris", "days" -> 3))
    assertEquals(syntax.parse("get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>", Seq(tool)).head.arguments("city").str, "Paris")
    assertEquals(syntax.parse("", Seq(tool)), Seq.empty[ToolCall])
    val reader = ResponseReader(Flint, thinking = false, tools = Seq(tool))
    val pieces = reader.feed("<think>need</think>Hello<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>") ++ reader.finish()
    assertEquals(pieces.collect { case ResponseEvent.Reasoning(text) => text }.mkString, "need")
    assertEquals(pieces.collect { case ResponseEvent.Content(text) => text }.mkString, "Hello")
    assertEquals(pieces.collect { case ResponseEvent.Calls(calls) => calls }.flatten, Seq(ToolCall("get_weather", ujson.Obj("city" -> "Paris"))))

  test("an argument that may be a string stays one unless its text is of another declared type") {
    val tool = ujson.read("""{"type":"function","function":{"name":"save","parameters":{"type":"object","properties":{
      "code":{"type":["string","null"]},"any":{"anyOf":[{"type":"string"},{"type":"integer"}]},"n":{"type":["integer","null"]},
      "units":{"type":["string","null"],"enum":["celsius","fahrenheit"]}}}}}""")
    val text = "save" + Seq("code" -> "0042", "any" -> "true", "n" -> "7").map((k, v) => s"<arg_key>$k</arg_key><arg_value>$v</arg_value>").mkString
    assertEquals(Flint.toolSyntax.get.parse(text, Seq(tool)).head.arguments, ujson.Obj("code" -> "0042", "any" -> "true", "n" -> 7): ujson.Value)
    val none = "save<arg_key>code</arg_key><arg_value>null</arg_value><arg_key>any</arg_key><arg_value>12</arg_value>" +
      "<arg_key>units</arg_key><arg_value>null</arg_value>"
    assertEquals(Flint.toolSyntax.get.parse(none, Seq(tool)).head.arguments, ujson.Obj("code" -> ujson.Null, "any" -> 12, "units" -> ujson.Null): ujson.Value)
  }

  test("a flint call without its closing marker is not a call") {
    val wire = "<tool_call>lookup<arg_key>city</arg_key><arg_value>Paris</arg_value>"
    for reader <- Seq(ResponseReader(Flint, false, Seq(tool)), ResponseReader(Flint, false, Seq(tool)).streaming) do
      val out = reader.feed(wire) ++ reader.finish()
      assertEquals(out.collect { case ResponseEvent.Calls(found) => found }, Nil)
      assertEquals(out.collect { case ResponseEvent.Content(text) => text }.mkString, wire)
  }

  test("a flint call rejects prose before the name and junk between its values") {
    val syntax = Flint.toolSyntax.get
    val valid = "get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>"
    assertEquals(syntax.parse(valid, Seq(tool)).map(call => call.name -> call.arguments),
      Seq("get_weather" -> ujson.Obj("city" -> "Paris")))
    for spaced <- Seq(
      "get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n",
      "get_weather <arg_key>city</arg_key> <arg_value>Paris</arg_value>",
    ) do assertEquals(syntax.parse(spaced, Seq(tool)).map(call => call.name -> call.arguments),
      Seq("get_weather" -> ujson.Obj("city" -> "Paris")), spaced)
    val two = "get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>\n<arg_key>days</arg_key><arg_value>3</arg_value>"
    assertEquals(syntax.parse(two, Seq(tool)).map(_.arguments), Seq(ujson.Obj("city" -> "Paris", "days" -> 3)))
    for bad <- Seq(
      "Sure, I will call get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>",
      "get_weather trailing junk",
      "get_weather<arg_key>city</arg_key>junk<arg_value>Paris</arg_value>",
      "get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>junk",
      "get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value> junk<arg_key>days</arg_key><arg_value>3</arg_value>",
    ) do assertEquals(syntax.parse(bad, Seq(tool)), Seq.empty[ToolCall], bad)
  }

  test("a flint pre-tokenizer cuts digits in threes, then CJK runs, then cased words, contractions and whitespace"):
    // GPT-2's byte characters: printable Latin-1 bytes stand for themselves, the others follow U+0100.
    val byteChar =
      def printable(b: Int) = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)
      val others = (0 until 256).filterNot(printable)
      IArray.tabulate(256)(b => if printable(b) then b.toChar else (256 + others.indexOf(b)).toChar)
    def level(text: String) = String(text.getBytes(java.nio.charset.StandardCharsets.UTF_8).map(b => byteChar(b & 0xff)))
    // The cuts of a reference implementation's "flint" splitting; the merges build each piece whole,
    // so the token IDs show where the text was cut. GPT-2's pattern would give
    // "DON", "'", "T", " camelCase", " ", " 1234567", "中文abc".
    val pieces = Seq("DON'T", " camel", "Case", "  ", "123", "456", "7", "中文", "abc").map(level)
    val merges = pieces.flatMap(piece => (2 to piece.length).map(k => (piece.take(k - 1), piece(k - 1).toString))).distinct
    val tokens = (byteChar.map(_.toString).toSeq ++ merges.map(_ + _)).distinct :+ "<|end|>"
    val metadata = Seq(
      "tokenizer.ggml.model" -> Meta.Str("gpt2"),
      "tokenizer.ggml.pre" -> Meta.Str("flint"),
      "tokenizer.ggml.tokens" -> Meta.Strings(tokens),
      "tokenizer.ggml.token_type" -> Meta.Ints(tokens.map(t => if t == "<|end|>" then 3 else 1)),
      "tokenizer.ggml.merges" -> Meta.Strings(merges.map(_ + " " + _)),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(tokens.length - 1),
    )
    MadeUpGguf.withFile(metadata, Nil) { file =>
      val tokenizer = Tokenizer.fromGguf(file)
      assertEquals(tokenizer.encode("DON'T camelCase  1234567中文abc").toSeq, pieces.map(tokens.indexOf))
    }
