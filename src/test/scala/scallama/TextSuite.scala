package scallama

import scallama.gguf.GgufFile
import scallama.model.Input
import scallama.sampling.SamplingParams
import scallama.tokenizer.{templates, ChatTemplate, HistoryJson, Message, ResponseEvent, ResponseReader, Role, SampledText, Tokenizer, ToolCall, Utf8Assembler}
import java.nio.charset.StandardCharsets.UTF_8
import scallama.Fixtures.ok

class TextSuite extends munit.FunSuite:
  private lazy val tokenizer =
    assume(Fixtures.quantized.isDefined, "no local Qwen3 model")
    Tokenizer.fromGguf(Fixtures.quantized.get)

  private val samples = Seq(
    "Hello, world!",
    "  leading and   multiple   spaces\n\nand newlines\t tabs ",
    "It's naïve café — 日本語のテキスト 🙂👍🏽",
    "def f(x: Int): Int = x * 2 // 12345.678e-9",
    "",
  )

  test("decode inverts encode") {
    samples.foreach(s => assertEquals(tokenizer.decode(tokenizer.encode(s)), s))
  }

  test("known token ids for the Qwen vocabulary (regression)") {
    val text     = "<|im_start|>user\nHello, wörld! It's 2026 — naïve café 日本語 🙂  ok?<|im_end|>\n"
    val expected = Array(151644, 872, 198, 9707, 11, 289, 9416, 507, 0, 1084, 594, 220, 17, 15, 17, 21, 1959, 94880, 586, 51950, 75402, 21894,
      102819, 27484, 220, 5394, 30, 151645, 198)
    assertEquals(tokenizer.encode(text).toSeq, expected.toSeq)
  }

  test("special-token text is only recognized when asked for") {
    val id = tokenizer.specialToken("<|im_end|>").get
    assert(tokenizer.encode("a<|im_end|>b").contains(id))
    val plain = tokenizer.encode("a<|im_end|>b", parseSpecial = false)
    assert(!plain.contains(id))
    assertEquals(tokenizer.decode(plain), "a<|im_end|>b")
  }

  test("Utf8Assembler never emits part of a character") {
    val text      = "aé日🙂z"
    val assembler = Utf8Assembler()
    val pieces    = text.getBytes(UTF_8).map(b => assembler.feed(Array(b)))
    assertEquals(pieces.mkString + assembler.flush(), text)
    // A character that was cut off is dropped, not turned into a replacement character.
    val cut = Utf8Assembler()
    assertEquals(cut.feed("é🙂".getBytes(UTF_8).dropRight(2)) + cut.flush(), "é")
    pieces.foreach(p => assert(!p.contains('�'), s"replacement character in '$p'"))
  }

  test("Qwen3 chat template") {
    val messages = Seq(Message(Role.System, "Be brief."), Message(Role.User, "Hi"), Message(Role.Assistant, "<think>\nhm\n</think>\n\nHello"), Message(Role.User, "Bye"))
    val expected =
      "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello<|im_end|>\n" +
        "<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n"
    assertEquals(ChatTemplate.Qwen3.render(messages, thinking = true), expected)
    assertEquals(ChatTemplate.Qwen3.render(messages, thinking = false), expected + "<think>\n\n</think>\n\n")
    // The releases that always reason have the prompt open the block.
    val own = "{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n<think>\\n' }}\n{%- endif %}"
    assertEquals(ChatTemplate.select("qwen3moe", _ => true, Some(own)), Some(ChatTemplate.Qwen3Thinking))
    assertEquals(ChatTemplate.select("qwen3moe", _ => true, Some("{{- '<|im_start|>assistant\\n' }}")), Some(ChatTemplate.Qwen3))
    assertEquals(ChatTemplate.Qwen3Thinking.render(messages, thinking = true), expected + "<think>\n")
    val reader = ResponseReader(ChatTemplate.Qwen3Thinking, thinking = true, Nil)
    val pieces = reader.feed("Simple.\n</think>\n\nParis.") ++ reader.finish()
    assertEquals(pieces.collect { case ResponseEvent.Reasoning(t) => t }.mkString.trim, "Simple.")
    assertEquals(pieces.collect { case ResponseEvent.Content(t) => t }.mkString, "Paris.")
  }

  test("Gemma 4 vocabulary: escaped spaces, whole newline runs, byte fallback") {
    val gemma = scallama.model.ModelStore.resolve("gemma4:12b").toOption.map(GgufFile.open)
    assume(gemma.isDefined, "no local Gemma 4 model")
    val tokenizer = Tokenizer.fromGguf(gemma.get)
    // Token ids as produced by llama.cpp for the same file.
    assertEquals(tokenizer.encode("Hello world!").toSeq, Seq(9259, 1902, 236888))
    assertEquals(tokenizer.encode("<|turn>user\nHi<turn|>\n").toSeq, Seq(105, 2364, 107, 10979, 106, 107))
    for text <- Seq("  two  spaces and\n\n\nnewlines\n", "Größe 日本語 🙂", "tab\tand \u0001 control") do
      assertEquals(tokenizer.decode(tokenizer.encode(text)), text)
    assertEquals(tokenizer.bos, Some(2))
    // A long run of spaces, as deep indentation is: 31 and 24, which is also how many tokens
    // Ollama counts. (With every occurrence of a pair joined before the next rule is looked
    // at, the run came out as 16, 16 and 23.)
    assertEquals(tokenizer.encode(" " * 55 + "y").toSeq, Seq(167, 160, 236762))
    assertEquals(tokenizer.encode("a\n" + " " * 29 + "y").toSeq, Seq(236746, 107, 165, 236762))
  }

  // The merge rules are applied to a whole line of a Gemma 4 text and to a whole word of
  // the others, and neither has a bound: a line of many different words must not take
  // time by the square of its length (80,000 characters once took 48 seconds).
  test("a long line of many different words is tokenized in the time its length asks for") {
    def inTime(subject: Tokenizer, text: String): Unit =
      val began  = System.nanoTime()
      val tokens = subject.encode(text)
      val took   = (System.nanoTime() - began) / 1e9
      assertEquals(subject.decode(tokens), text)
      assert(took < 5.0, f"$took%.1f s for ${text.length} characters")
    val gemma = scallama.model.ModelStore.resolve("gemma4:12b").toOption.map(GgufFile.open).map(Tokenizer.fromGguf)
    val many  = differentWords(12000)
    (gemma ++ Fixtures.quantized.map(_ => tokenizer)).foreach(inTime(_, many.mkString(" ")))
    // And one word of that length, which the byte-level vocabularies take whole.
    Fixtures.quantized.foreach(_ => inTime(tokenizer, many.mkString))
    // A small vocabulary with a rule for every step of these words asks for as much work with fewer of them.
    val words = differentWords(8000)
    inTime(learned("gemma4", '\u2581', words), words.mkString(" "))
    inTime(learned("gpt2", 'Ġ', words), words.mkString)
  }

  private def differentWords(count: Int): Seq[String] =
    val random = scala.util.Random(11)
    Seq.fill(count)(String(Array.fill(2 + random.nextInt(9))(('a' + random.nextInt(26)).toChar)))

  /** A tokenizer that joins the letters of `words` one by one until each of them is one token. */
  private def learned(model: String, space: Char, words: Seq[String]): Tokenizer =
    import MadeUpGguf.Meta
    val starts  = words.flatMap(w => (2 to w.length).map(w.take)).distinct
    val entries = Seq("<eos>") ++ (('a' to 'z') :+ space).map(_.toString) ++ starts
    val metadata = Seq("tokenizer.ggml.model" -> Meta.Str(model), "tokenizer.ggml.eos_token_id" -> Meta.Num(0), "tokenizer.ggml.bos_token_id" -> Meta.Num(0),
      "tokenizer.ggml.tokens" -> Meta.Strings(entries), "tokenizer.ggml.token_type" -> Meta.Ints(3 +: Seq.fill(entries.size - 1)(1)),
      "tokenizer.ggml.merges" -> Meta.Strings(starts.map(s => s"${s.init} ${s.last}")))
    MadeUpGguf.withFile(metadata, Nil)(Tokenizer.fromGguf)

  private val weatherTool = ujson.read(
    """{"type":"function","function":{"name":"get_weather","description":"Weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}"""
  )
  private val toolTurns = Seq(
    Message(Role.User, "Weather in Paris?"),
    Message(Role.Assistant, "", Seq(ToolCall("get_weather", HistoryJson("""{"city": "Paris", "days": 2}""")))),
    Message(Role.Tool, """{"temp_c": 21}"""),
  )

  test("Llama 3 says what it cannot say with tools before it is asked to render") {
    val llama = ChatTemplate.Llama3
    val user  = Message(Role.User, "Weather in Paris?")
    val call  = ToolCall("get_weather", ujson.Obj("city" -> "Paris"))
    assertEquals(llama.unfit(Seq(Message(Role.System, "Be brief."), user), Seq(weatherTool)), None)
    assertEquals(llama.unfit(Seq(user, Message(Role.Assistant, "", toolCalls = Seq(call))), Seq(weatherTool)), None)
    // Without tools anything goes; with them the functions need a user message to stand in.
    assertEquals(llama.unfit(Seq(Message(Role.System, "Be brief.")), Nil), None)
    assert(llama.unfit(Seq(Message(Role.System, "Be brief.")), Seq(weatherTool)).exists(_.contains("user message")))
    assert(llama.unfit(Seq(Message(Role.Assistant, "Hello"), user), Seq(weatherTool)).exists(_.contains("user message")))
    assertEquals(llama.unfit(Seq(user, Message(Role.Assistant, "", toolCalls = Seq(call, call))), Seq(weatherTool)), None)
    // What it refuses is what rendering would fail on, and nothing else.
    intercept[IllegalArgumentException](llama.render(Seq(Message(Role.System, "Be brief.")), thinking = false, Seq(weatherTool)))
    assertEquals(ChatTemplate.Qwen3.unfit(Seq(Message(Role.System, "Be brief.")), Seq(weatherTool)), None)
  }

  test("Llama 3 writes several calls of one answer as the model does and one result turn for each") {
    val llama = ChatTemplate.Llama3
    def header(role: String) = s"<|start_header_id|>$role<|end_header_id|>\n\n"
    val calls = Seq(ToolCall("get_weather", ujson.Obj("city" -> "Paris")), ToolCall("get_weather", ujson.Obj("city" -> "Rome")))
    val history = Seq(
      Message(Role.User, "Weather in Paris and Rome?"),
      Message(Role.Assistant, "", calls),
      Message(Role.Tool, "21"),
      Message(Role.Tool, "25"),
    )
    assertEquals(llama.unfit(history, Seq(weatherTool)), None)
    val text = llama.render(history, thinking = false, Seq(weatherTool))
    val call = (city: String) => s"""{"name": "get_weather", "parameters": {"city": "$city"}}"""
    assert(text.contains(header("assistant") + call("Paris") + "; " + call("Rome") + "<|eot_id|>" + header("ipython") + "\"21\"<|eot_id|>" + header("ipython") + "\"25\"<|eot_id|>" + header("assistant")))
    assertEquals(llama.toolSyntax.get.parse(call("Paris") + "; " + call("Rome"), Seq(weatherTool)).map(_.name), Seq("get_weather", "get_weather"))
  }

  test("Llama 3 splits tool calls only outside JSON strings") {
    val llama = ChatTemplate.Llama3
    val syntax = llama.toolSyntax.get
    val inside = """{"name": "f", "parameters": {"q": "a; {b}"}}"""
    val calls = syntax.parse(inside, Nil)
    assertEquals(calls.length, 1)
    assertEquals(calls.head.name, "f")
    assertEquals(calls.head.arguments.obj("q").str, "a; {b}")
    val two = syntax.parse("""{"name":"a","parameters":{}}; {"name":"b","parameters":{}}""", Nil)
    assertEquals(two.map(_.name), Seq("a", "b"))
    val escaped = """{"name": "f", "parameters": {"q": "a\"; {b}"}}"""
    val escapedCalls = syntax.parse(escaped, Nil)
    assertEquals(escapedCalls.length, 1)
    assertEquals(escapedCalls.head.arguments.obj("q").str, "a\"; {b}")
  }

  test("Llama 3 keeps the ipython environment and results when the final turn offers no tools") {
    val llama = ChatTemplate.Llama3
    def header(role: String) = s"<|start_header_id|>$role<|end_header_id|>\n\n"
    def turn(role: String, content: String) = header(role) + content + "<|eot_id|>"
    val history = toolTurns ++ Seq(
      Message(Role.Assistant, "", Seq(ToolCall("forecast", ujson.Obj()))),
      Message(Role.Tool, "Dégagé\n18 °C"),
    )
    val expectedHistory = turn("user", "Weather in Paris?") +
      turn("assistant", """{"name": "get_weather", "parameters": {"city": "Paris", "days": 2}}""") +
      turn("ipython", ujson.Str("""{"temp_c": 21}""").render()) +
      turn("assistant", """{"name": "forecast", "parameters": {}}""") +
      turn("ipython", "\"Dégagé\\n18 °C\"") + header("assistant")

    for system <- Seq(None, Some("Réponds en français.\nUse short sentences.")) do
      val messages = system.map(Message(Role.System, _)).toList ++ history
      val rendered = llama.render(messages, thinking = false, tools = Nil)
      val normalized = rendered.replaceFirst("""Today Date: \d{2} [A-Z][a-z]{2} \d{4}""", "Today Date: <date>")
      val heading = "Environment: ipython\nCutting Knowledge Date: December 2023\nToday Date: <date>\n\n"
      assertEquals(normalized, turn("system", heading + system.getOrElse("")) + expectedHistory)

    val ordinary = llama.render(history :+ Message(Role.User, "Thanks!"), thinking = false)
    assert(ordinary.startsWith(turn("user", "Weather in Paris?")))
  }

  test("Llama 3 writes a tool result as a JSON string") {
    val rendered = ChatTemplate.Llama3.render(Seq(Message(Role.User, "q"), Message(Role.Tool, "say \"hi\"\nbye")), thinking = false)
    val ipython  = "<|start_header_id|>ipython<|end_header_id|>\n\n\"say \\\"hi\\\"\\nbye\"<|eot_id|>"
    assert(rendered.contains(ipython), rendered)
  }

  test("text from outside cannot stand for an image: the mark in it gives way") {
    assertEquals(Message.plain("a\uFFFCb"), "a\uFFFDb")
    assertEquals(Message.plain("plain"), "plain")
    assert(!Message.plain(Message.MediaMark * 3).contains(Message.MediaMark))
  }

  test("a model is looked for in the store under the name Ollama gives it") {
    import scallama.model.ModelStore.manifest
    assertEquals(manifest("qwen3:0.6b"), "manifests/registry.ollama.ai/library/qwen3/0.6b")
    assertEquals(manifest("qwen3"), "manifests/registry.ollama.ai/library/qwen3/latest")
    assertEquals(manifest("someone/model:q4"), "manifests/registry.ollama.ai/someone/model/q4")
    // A model from another registry is kept under that registry's host, which may have a port.
    assertEquals(manifest("hf.co/someone/model:Q4_K_M"), "manifests/hf.co/someone/model/Q4_K_M")
    assertEquals(manifest("localhost:5000/library/model:q4"), "manifests/localhost:5000/library/model/q4")
    assertEquals(manifest("localhost:5000/library/model"), "manifests/localhost:5000/library/model/latest")
  }

  test("a label of the metrics is escaped as the text format wants it") {
    assertEquals(scallama.server.MetricsReport.label("qwen3:0.6b"), "qwen3:0.6b")
    assertEquals(scallama.server.MetricsReport.label("/data/od\"d\\x\n.gguf"), "/data/od\\\"d\\\\x\\n.gguf")
  }

  test("tool definitions, calls and results in the Qwen3, Granite 4 and Llama 3 formats") {
    val qwen = ChatTemplate.Qwen3.render(toolTurns, thinking = false, Seq(weatherTool))
    assert(qwen.startsWith("<|im_start|>system\n# Tools\n\nYou may call one or more functions"), qwen)
    // Tool definitions are written as Python's json.dumps writes them.
    assert(qwen.contains("""<tools>
{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
</tools>""".replace("\\n", "\n")), qwen)
    assert(
      qwen.endsWith(
        "<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 2}}\n</tool_call><|im_end|>\n" +
          "<|im_start|>user\n<tool_response>\n{\"temp_c\": 21}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
      ),
      qwen,
    )

    val granite = ChatTemplate.Granite4.render(toolTurns, thinking = false, Seq(weatherTool))
    assert(granite.contains("<tools>\n{\"name\": \"get_weather\", \"description\": \"Weather for a city.\", \"parameters\": {"), granite)
    assert(
      granite.endsWith(
        "<|im_start|>assistant\n<think></think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>\n<|im_end|>\n" +
          "<|im_start|>user\n<tool_response>\n{\"temp_c\": 21}\n</tool_response>\n<|im_end|>\n<|im_start|>assistant\n<think></think>"
      ),
      granite,
    )

    val llama = ChatTemplate.Llama3.render(toolTurns, thinking = false, Seq(weatherTool))
    assert(llama.contains("Environment: ipython\n") && llama.contains("{\n    \"type\": \"function\",\n    \"function\": {\n        \"name\": \"get_weather\","), llama)
    assert(
      llama.endsWith(
        "Weather in Paris?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\", \"days\": 2}}<|eot_id|>" +
          "<|start_header_id|>ipython<|end_header_id|>\n\n\"{\\\"temp_c\\\": 21}\"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
      ),
      llama,
    )

    // Gemma: declarations with sorted properties, the call and its result in one open model turn.
    val gemma = ChatTemplate.Gemma4.render(toolTurns, thinking = false, Seq(weatherTool))
    val q     = "<|\"|>"
    assertEquals(
      gemma,
      s"<|turn>system\n<|tool>declaration:get_weather{description:${q}Weather for a city.$q,parameters:{properties:{city:{type:${q}STRING$q},days:{type:${q}INTEGER$q}}," +
        s"required:[${q}city$q],type:${q}OBJECT$q}}<tool|><turn|>\n<|turn>user\nWeather in Paris?<turn|>\n" +
        s"<|turn>model\n<|tool_call>call:get_weather{city:${q}Paris$q,days:2}<tool_call|><|tool_response>response:get_weather{value:$q{\"temp_c\": 21}$q}<tool_response|>",
    )
  }

  test("Gemma 4 declares a list of types as its template prints one") {
    val tool = ujson.read("""{"type":"function","function":{"name":"pick","description":"","parameters":{"type":"object",
      "properties":{"city":{"type":["string","null"]}}}}}""")
    // Jinja's `upper` filter on the list ["string", "null"], checked with Jinja 3.1.6.
    val rendered = ChatTemplate.Gemma4.render(Seq(Message(Role.User, "Hi")), thinking = false, Seq(tool))
    assert(rendered.contains("properties:{city:{type:<|\"|>['STRING', 'NULL']<|\"|>}}"), rendered)
  }

  test("Gemma 4 closes a declaration whose parameters omit their type") {
    val tool = ujson.Obj("type" -> "function", "function" -> ujson.Obj(
      "name" -> "pick", "description" -> "Pick one.",
      "parameters" -> ujson.Obj("properties" -> ujson.Obj("city" -> ujson.Obj("type" -> "string"))),
    ))
    val q        = "<|\"|>"
    val rendered = ChatTemplate.Gemma4.render(Seq(Message(Role.User, "Hi")), thinking = false, Seq(tool))
    assertEquals(
      rendered,
      s"<|turn>system\n<|tool>declaration:pick{description:${q}Pick one.$q,parameters:{properties:{city:{type:${q}STRING$q}}}}<tool|><turn|>\n" +
        "<|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
    )
  }

  test("generated text is split into reasoning, answer and tool calls while streaming") {
    def read(template: ChatTemplate, thinking: Boolean, tools: Seq[ujson.Value], text: String, chunk: Int): (String, String, Seq[ToolCall]) =
      val reader = ResponseReader(template, thinking, tools)
      val pieces = text.grouped(chunk).flatMap(reader.feed).toSeq ++ reader.finish()
      (pieces.collect { case ResponseEvent.Reasoning(t) => t }.mkString, pieces.collect { case ResponseEvent.Content(t) => t }.mkString, pieces.collect { case ResponseEvent.Calls(c) => c }.flatten)
    val paris = ToolCall("get_weather", ujson.Obj("city" -> "Paris", "days" -> 2))
    // Whatever the chunking, markers that arrive in pieces are recognized.
    for chunk <- Seq(1, 3, 7, 1000) do
      val qwen = "<think>\nLet me look.\n</think>\n\nChecking.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 2}}\n</tool_call>"
      assertEquals(read(ChatTemplate.Qwen3, true, Seq(weatherTool), qwen, chunk), ("Let me look.\n", "Checking.\n", Seq(paris)))
      // Without tools the call markers are ordinary text, and "<" alone is not held back for ever.
      assertEquals(read(ChatTemplate.Qwen3, false, Nil, "a < b <tool_call>x</tool_call>", chunk), ("", "a < b <tool_call>x</tool_call>", Nil))
      // Granite's prompt has already opened the reasoning block; arguments follow the schema's types.
      val granite = "thinking\n</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>"
      assertEquals(read(ChatTemplate.Granite4, true, Seq(weatherTool), granite, chunk), ("thinking\n", "", Seq(paris)))
      val gemma = "<|channel>thought\nhm<channel|>Hello"
      assertEquals(read(ChatTemplate.Gemma4, true, Nil, gemma, chunk), ("hm", "Hello", Nil))
      val gemmaCall = "<|tool_call>call:search{query:<|\"|>a, b}<|\"|>,limit:3,exact:true,tags:[<|\"|>x<|\"|>],where:{lat:1.5}}<tool_call|>"
      assertEquals(
        read(ChatTemplate.Gemma4, false, Seq(weatherTool), gemmaCall, chunk)._3,
        Seq(ToolCall("search", ujson.Obj("query" -> "a, b}", "limit" -> 3, "exact" -> true, "tags" -> ujson.Arr("x"), "where" -> ujson.Obj("lat" -> 1.5)))),
      )
      // Llama writes a call as its whole message, in more than one spelling.
      val llama = "<|python_tag|>{\"type\": \"function\", \"function\": \"get_weather\", \"parameters\": {\"city\": \"Paris\", \"days\": 2}}; {\"name\": \"get_weather\", \"parameters\": {\"city\": \"Rome\"}}"
      assertEquals(read(ChatTemplate.Llama3, false, Seq(weatherTool), llama, chunk)._3, Seq(paris, ToolCall("get_weather", ujson.Obj("city" -> "Rome"))))
      assertEquals(read(ChatTemplate.Llama3, false, Seq(weatherTool), "Just {an} answer.", chunk), ("", "Just {an} answer.", Nil))
    // A closing marker without an opening one is removed.
    assertEquals(read(ChatTemplate.Granite4, false, Nil, "So I should answer.</think>Hello", 5), ("", "So I should answer.Hello", Nil))
    // Qwen4 writes its calls as Coder does, but reasons: the marker is removed there too, with tools and without.
    for tools <- Seq(Nil, Seq(weatherTool)) do
      assertEquals(read(scallama.tokenizer.templates.Qwen4(), false, tools, "So I should answer.</think>Hello", 5), ("", "So I should answer.Hello", Nil))
    // A call that is not valid stays visible as text.
    assertEquals(read(ChatTemplate.Qwen3, false, Seq(weatherTool), "<tool_call>oops</tool_call>", 4)._2, "<tool_call>oops</tool_call>")
  }

  test("a forced tool call is read from its opening in the prompt and the model's completion") {
    val rome = Seq(ToolCall("get_weather", ujson.Obj("city" -> "Rome")))
    // For each family: what the model writes after the opening for any function, and after the
    // opening for the named one.
    val completions = Seq(
      (ChatTemplate.Qwen3, "get_weather\", \"arguments\": {\"city\": \"Rome\"}}\n</tool_call>", "\"city\": \"Rome\"}}\n</tool_call>"),
      (ChatTemplate.Granite4, "get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>", "<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>"),
      (ChatTemplate.Llama3, "get_weather\", \"parameters\": {\"city\": \"Rome\"}}", "\"city\": \"Rome\"}}"),
      (ChatTemplate.Gemma4, "get_weather{city:<|\"|>Rome<|\"|>}<tool_call|>", "city:<|\"|>Rome<|\"|>}<tool_call|>"),
    )
    for (template, afterAny, afterNamed) <- completions; (function, completion) <- Seq(None -> afterAny, Some("get_weather") -> afterNamed); chunk <- Seq(2, 1000) do
      val reader = ResponseReader(template, thinking = false, Seq(weatherTool), SampledText(template.toolSyntax.get.opening(function)))
      val pieces = completion.grouped(chunk).flatMap(reader.feed).toSeq ++ reader.finish()
      assertEquals(pieces, Seq(ResponseEvent.Calls(rome)), s"$template, $function")
  }

  test("stable history keeps earlier answers as they were generated") {
    val turns = Seq(Message(Role.User, "Hi"), Message(Role.Assistant, "Hello"), Message(Role.User, "Bye"))
    // What the session holds after the first turn: the prompt, then the generated answer.
    for template <- Seq(ChatTemplate.Qwen3, ChatTemplate.Gemma4) do
      val generated = template.render(turns.take(1), thinking = false) + "Hello"
      assert(template.render(turns, thinking = false, stableHistory = true).startsWith(generated), template)
      assert(!template.render(turns, thinking = false).startsWith(generated), template)
    // With reasoning in the history, or thinking on, nothing is pre-filled.
    val reasoned = turns.updated(1, Message(Role.Assistant, "Hello", reasoning = Some("hm")))
    assert(!ChatTemplate.Qwen3.render(reasoned, thinking = false, stableHistory = true).contains("<think>\n\n</think>\n\nHello"))
  }

  test("Granite 4, Llama 3 and Gemma 4 chat templates") {
    val messages = Seq(Message(Role.User, "Hi"), Message(Role.Assistant, "<think>\nhm\n</think>\nHello"), Message(Role.User, "Bye"))
    val granite =
      "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>\nHello<|im_end|>\n" +
        "<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n"
    assertEquals(ChatTemplate.Granite4.render(messages, thinking = false), granite + "<think></think>")
    assertEquals(ChatTemplate.Granite4.render(messages, thinking = true), granite + "<think>\n")
    assertEquals(
      ChatTemplate.Llama3.render(Seq(Message(Role.System, "Be brief."), Message(Role.User, "Hi")), thinking = false),
      "<|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>" +
        "<|start_header_id|>assistant<|end_header_id|>\n\n",
    )
    val gemma = "<|turn>user\nHi<turn|>\n<|turn>model\nHello<turn|>\n<|turn>user\nBye<turn|>\n<|turn>model\n"
    val turns = Seq(Message(Role.User, " Hi"), Message(Role.Assistant, "<|channel>thought\nhm<channel|>Hello"), Message(Role.User, "Bye"))
    assertEquals(ChatTemplate.Gemma4.render(turns, thinking = false), gemma + "<|channel>thought\n<channel|>")
    assertEquals(ChatTemplate.Gemma4.render(turns, thinking = true), "<|turn>system\n<|think|>\n<turn|>\n" + gemma)
    // A model on Gemma 4 whose own template pre-fills nothing gets nothing pre-filled.
    assertEquals(ChatTemplate.select("gemma4", _ => true, Some("{{- '<|turn>model\\n' -}}{{- '<|channel>thought\\n<channel|>' -}}")), Some(ChatTemplate.Gemma4))
    val bare = ChatTemplate.select("gemma4", _ => true, Some("{{- '<|turn>model\\n' -}}")).get
    assertEquals(bare, ChatTemplate.Gemma4Bare)
    assertEquals(bare.render(turns, thinking = false), gemma)
    assertEquals(
      ChatTemplate.Gemma4.render(Seq(Message(Role.System, "Be brief."), Message(Role.User, "Hi")), thinking = false),
      "<|turn>system\nBe brief.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
    )
    assertEquals(ChatTemplate.select("granite", _ == "<|im_start|>"), Some(ChatTemplate.Granite4))
  }

  test("models without a template of their own are recognized by the marks of their format") {
    val turns = Seq(Message(Role.System, "Be brief."), Message(Role.User, "Hi"), Message(Role.Assistant, "Hello"), Message(Role.User, "Bye"))
    // ChatML, with the system message the model's own template supplies when there is none
    val own    = "{{ '<|im_start|>system\\nYou are Qwen.<|im_end|>\\n' }}"
    val chatMl = ChatTemplate.select("qwen2", _ == "<|im_start|>", Some(own)).get
    assertEquals(chatMl.render(turns.tail.take(1), thinking = false), "<|im_start|>system\nYou are Qwen.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n")
    assertEquals(
      chatMl.render(turns, thinking = false),
      "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n",
    )
    assertEquals(ChatTemplate.Turns.defaultSystemOf("{{ '<|im_start|>system\nYou are SmolLM<|im_end|>\n' }}"), Some("You are SmolLM"))
    assertEquals(ChatTemplate.Turns.defaultSystemOf("{{ '<|im_start|>system\\n' + message['content'] + '<|im_end|>' }}"), None)
    // DeepSeek keeps the vocabulary of the model it was distilled into, and reasons always
    val deepSeek = ChatTemplate.select("qwen2", Set("<|im_start|>", "<｜User｜>"), None).get
    assertEquals(deepSeek.render(turns, thinking = false), "Be brief.<｜User｜>Hi<｜Assistant｜>Hello<｜end▁of▁sentence｜><｜User｜>Bye<｜Assistant｜>")
    assert(deepSeek.alwaysThinks)
    // The Qwen3 of R1 0528 has all marks of Qwen3's own format too: its template tells, and writes the first token
    val later = ChatTemplate.select("qwen3", _ => true, Some("{{ bos_token }}{{'<｜User｜>' + content + '<｜Assistant｜>'}}")).get
    assertEquals(later.render(turns, thinking = false), "<｜begin▁of▁sentence｜>" + deepSeek.render(turns, thinking = false))
    assert(later.alwaysThinks)
    // Mistral's first generation has no system turn and its tags are text: the system text
    // opens the first instruction, and the spaces are those of Mistral's own tokenizer library
    val mistral = ChatTemplate.select("llama", _ => false, Some("{{ '[INST] ' + message['content'] + '[/INST]' }}")).get
    assertEquals(mistral, templates.Mistral(templates.Mistral.Generation.V1))
    assertEquals(mistral.render(turns, thinking = false), "[INST] Be brief.\n\nHi [/INST] Hello</s>[INST] Bye [/INST]")
    // with the tags as control tokens the system text opens the last instruction, and with a
    // system block of its own it stands where it is
    val third = ChatTemplate.select("llama", Set("[INST]", "[/INST]"), None).get
    assertEquals(third.render(turns, thinking = false), "[INST]Hi[/INST]Hello</s>[INST]Be brief.\n\nBye[/INST]")
    val seventh = ChatTemplate.select("llama", Set("[INST]", "[/INST]", "[SYSTEM_PROMPT]"), None).get
    assertEquals(seventh.render(turns, thinking = false), "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Hi[/INST]Hello</s>[INST]Bye[/INST]")
    // Llama 2's block around a system text is not Mistral's format
    assertEquals(ChatTemplate.select("llama", _ => false, Some("[INST] <<SYS>>")), Some(ChatTemplate.Turns.Llama2))
    assertEquals(ChatTemplate.select("llama", _ => false, Some("{{ messages }}")), None)
    // A model on Qwen3.5 with turns of its own: no line breaks between them, and a reasoning
    // block in every answer, empty when the model is not to think.
    val miMo = ChatTemplate.select("qwen35", _ => true, Some("{%- if enable_thinking is false -%}{{- '<think></think>' -}}{%- endif -%}")).get
    assertEquals(miMo, ChatTemplate.MiMo)
    assertEquals(
      miMo.render(Seq(Message(Role.System, "Be brief."), Message(Role.User, "Hi"), Message(Role.Assistant, "<think>greeting</think>Hello"), Message(Role.User, "Bye")), thinking = false),
      "<|im_start|>system\nBe brief.<|im_end|><|im_start|>user\nHi<|im_end|><|im_start|>assistant\n<think>greeting</think>Hello<|im_end|><|im_start|>user\nBye<|im_end|><|im_start|>assistant\n<think></think>",
    )
    assert(miMo.render(Seq(Message(Role.User, "Hi")), thinking = true).endsWith("<|im_start|>assistant\n"))
    assertEquals(ChatTemplate.select("qwen35", _ => true, Some("{{- '<|im_start|>assistant\\n' }}")), Some(ChatTemplate.Qwen3))
    // LFM3: a start-of-text token, and a reasoning block in every answer, which only the
    // answers after the last user message keep filled.
    val lfm = ChatTemplate.select("lfm3", _ => true, None).get
    val talk = Seq(Message(Role.System, "Be brief."), Message(Role.User, "Hi"), Message(Role.Assistant, "<think>greeting</think> Hello"), Message(Role.User, "Bye"))
    assertEquals(
      lfm.render(talk, thinking = false),
      "<|startoftext|><|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>Hello<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n<think></think>",
    )
    val calling = talk.dropRight(1) ++ Seq(Message(Role.Tool, "42"), Message(Role.Assistant, "It is 42.", reasoning = Some("the tool said so")))
    assert(lfm.render(calling, thinking = true).endsWith(
      "<|im_start|>tool\n<tool_response>\n42\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>the tool said so</think>It is 42.<|im_end|>\n<|im_start|>assistant\n<think>"))
    assert(lfm.startsInReasoning(true) && !lfm.startsInReasoning(false))
    assertEquals(ChatTemplate.select("granite", _ => false), None)
  }

  test("LFM3 text reasons when a request does not say, as its own template does; the audio checkpoint does not") {
    // The end of lfm3:1.7b's own template, where `enable_thinking` defaults to true.
    val textEnd = "{%- set enable_thinking = enable_thinking | default(true) -%}{%- if add_generation_prompt -%}" +
      "{{- \"<|im_start|>assistant\\n\" -}}{%- if enable_thinking -%}{{- \"<think>\" -}}{%- else -%}{{- \"<think></think>\" -}}{%- endif -%}{%- endif -%}"
    val audioEnd = "{{- '<think>' + thinking + '</think>' -}}{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}"
    def asked(template: ChatTemplate, think: Option[Boolean], spoken: Boolean = false): Prompt.Chat =
      val body = ujson.Obj("messages" -> Seq(ujson.Obj("role" -> "user", "content" -> "What is the capital of Spain?")))
      think.foreach(t => body("think") = t)
      if spoken then body("modalities") = Seq("text", "audio")
      server.RequestParser("lfm3:1.7b", false, false, false, thinksUnasked = template.thinksUnasked)
        .parse(ujson.write(body).getBytes(UTF_8), chat = true).ok.request.prompt match
        case chat: Prompt.Chat => chat
        case other             => fail(s"not a chat: $other")
    val text = ChatTemplate.select("lfm3", _ => true, Some(textEnd)).get
    assertEquals(text, ChatTemplate.Lfm3)
    val unasked = asked(text, None)
    assert(unasked.thinking)
    assert(text.render(unasked.messages, unasked.thinking).endsWith("<|im_start|>assistant\n<think>"))
    // The model's own words for "Madrid", greedy: what it writes before the close is reasoning.
    val reader = ResponseReader(text, unasked.thinking, Nil)
    val pieces = reader.feed("Madrid</think>Madrid") ++ reader.finish()
    assertEquals(pieces.collect { case ResponseEvent.Reasoning(t) => t }.mkString, "Madrid")
    assertEquals(pieces.collect { case ResponseEvent.Content(t) => t }.mkString, "Madrid")
    // A request that says wins. A spoken answer (LFM3-Omni) begins without a reasoning block.
    assert(!asked(text, Some(false)).thinking && asked(text, Some(true)).thinking)
    assert(!asked(text, None, spoken = true).thinking)
    assert(text.render(unasked.messages, thinking = false).endsWith("<think></think>"))
    // The audio checkpoint's template leaves the new turn bare: it answers directly unless asked.
    val audio = ChatTemplate.select("lfm3", _ => true, Some(audioEnd)).get
    assertEquals(audio, ChatTemplate.Lfm3Audio)
    assert(!asked(audio, None).thinking && asked(audio, Some(true)).thinking)
  }

  test("LFM3-Audio keeps an inline reasoning block in the last assistant turn") {
    val turns = Seq(Message(Role.User, "Hi"), Message(Role.Assistant, "<think>why</think>Paris"))
    val head = "<|startoftext|><|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>why</think>Paris<|im_end|>\n<|im_start|>assistant\n"
    assertEquals(ChatTemplate.Lfm3Audio.render(turns, thinking = false), head + "<think></think>")
    assertEquals(ChatTemplate.Lfm3Audio.render(turns, thinking = true), head)
  }

  test("leading system messages keep their role, or join the one system slot") {
    val messages = Seq(Message(Role.System, "Be brief."), Message(Role.System, "Answer in French."), Message(Role.User, "Hi"))
    assertEquals(
      ChatTemplate.Turns.chatMl(None).render(messages, thinking = false),
      "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>system\nAnswer in French.<|im_end|>\n" +
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
    )
    // A template with no system turn puts both system texts in front of the first user turn.
    val asked = messages ++ Seq(Message(Role.Assistant, "Salut."), Message(Role.User, "Bye"))
    assertEquals(ChatTemplate.Turns.Llama2.render(asked, thinking = false),
      "<s>[INST] <<SYS>>\nBe brief.\n\nAnswer in French.\n<</SYS>>\n\nHi [/INST] Salut. </s><s>[INST] Bye [/INST]")
    assertEquals(ChatTemplate.Turns.DeepSeek.render(messages, thinking = true), "Be brief.\n\nAnswer in French.<｜User｜>Hi<｜Assistant｜>")
    assertEquals(
      ChatTemplate.Gemma3.render(messages, thinking = false),
      "<start_of_turn>user\nBe brief.\n\nAnswer in French.\n\nHi<end_of_turn>\n<start_of_turn>model\n",
    )
  }

  test("a stop string inside the thought before a demanded call does not end the answer") {
    model.SlidingWindowFixture.modelFile(51, everywhere = true, assistant = true) { file =>
      val tokenizer = Tokenizer.fromGguf(file)
      val said = StringBuilder()
      val request = CompletionRequest(Prompt.Raw("a"), SamplingParams.Greedy, maxTokens = 8, stop = Seq("b"))
      val job = Job(request, Encoded(Input.tokens(tokenizer.encode("a")), Nil), piece => { said ++= piece.text; () }, Metrics(), tokenizer)
      val token = tokenizer.encode("b").last
      assert(!job.accept(token, inThought = true))
      job.deliver()
      assertEquals(said.result(), "b")
      assert(job.accept(token))
    }
  }

  test("StopFilter cuts at a stop string that spans pieces") {
    val filter = StopFilter(Seq("END", "\n\n"))
    val out    = new StringBuilder
    var hit    = false
    Seq("abc E", "N", "x EN", "D tail").foreach { piece =>
      if !hit then
        val StopFilter.Passed(text, stopped) = filter.feed(piece)
        out ++= text
        hit = stopped
    }
    assert(hit)
    assertEquals(out.result(), "abc ENx ")
  }

  test("StopFilter releases held text when the stream ends") {
    val filter = StopFilter(Seq("END"))
    assertEquals(filter.feed("so it EN").text + filter.flush(), "so it EN")
    assertEquals(StopFilter(Nil).feed("anything"), StopFilter.Passed("anything", stopped = false))
  }

  test("an aborted answer gives out a held prefix of a stop string but not a matched one") {
    def shownAfterAbort(text: String): String =
      val shown   = new StringBuilder
      val ids     = tokenizer.encode(text)
      assertEquals(tokenizer.decode(ids), text)
      val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, 8, stop = Seq("STOP"))
      val job     = Job(request, Encoded(Input.tokens(ids), Nil), piece => { shown ++= piece.text; () }, Metrics(), tokenizer)
      ids.foreach(id => job.accept(id): Unit)
      assertEquals(shown.result(), "")
      job.reject(Rejection.Closed)
      shown.result()
    assertEquals(shownAfterAbort("STO"), "STO")
    assertEquals(shownAfterAbort("STOP"), "")
  }

  test("a marker for a picture that the model samples in an answer is not part of its text") {
    val prompts = PromptEncoder("test", tokenizer, Some(ChatTemplate.Qwen3), None, None, false, 0)
    val marker  = tokenizer.specialToken("<|vision_end|>").get
    val turnEnd = tokenizer.specialToken("<|im_end|>").get
    assert(prompts.mediaTokens(marker) && !prompts.mediaTokens(turnEnd))
    def answer(silent: Set[Int]): String =
      val shown = new StringBuilder
      val job   = Job(CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, 8), Encoded(Array.empty, Nil), piece => { shown ++= piece.text; () }, Metrics(), tokenizer, silent = silent)
      (tokenizer.encode("a cycle of") ++ Array(marker) ++ tokenizer.encode(" evaporation") ++ Array(turnEnd)).foreach(id => job.accept(id): Unit)
      job.flush()
      job.deliver()
      shown.result()
    assertEquals(answer(prompts.mediaTokens), "a cycle of evaporation<|im_end|>")
    assertEquals(answer(Set.empty), "a cycle of<|vision_end|> evaporation<|im_end|>")
  }
