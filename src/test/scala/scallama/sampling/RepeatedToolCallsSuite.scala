package scallama.sampling

import scallama.tokenizer.{ChatTemplate, HistoryJson, Message, ResponseEvent, ResponseReader, Role, SampledText, ToolCall}
import scallama.tokenizer.templates.Qwen3Coder
import java.nio.charset.StandardCharsets.UTF_8

class RepeatedToolCallsSuite extends munit.FunSuite:
  private def bytes(s: String) = s.getBytes(UTF_8)
  private def schema(key: String, kind: String) =
    ujson.Obj("type" -> "object", "properties" -> ujson.Obj(key -> ujson.Obj("type" -> kind)), "required" -> ujson.Arr(key))
  private val schemas = Map("find" -> schema("city", "string"), "find_id" -> schema("id", "integer"))
  private val json = schemas.map((k, s) => k -> JsonGrammar.compile(s).fold(fail(_), identity))
  private val xml = schemas.map((k, s) => k -> CoderToolGrammar.compile(s).fold(fail(_), identity))
  private val gemma = schemas.map((k, s) => k -> GemmaToolGrammar.compile(s).fold(fail(_), identity))
  private val city = "雪 </tool_call> <tool_call|>"
  private val coder = Qwen3Coder("")
  private def xmlCall(name: String, key: String, body: String) =
    s"<tool_call>\n<function=$name>\n<parameter=$key>\n$body\n</parameter>\n</function>\n</tool_call>"
  private val cityXml = xmlCall("find", "city", city)
  private val idXml = xmlCall("find_id", "id", "-17")

  private case class Format(template: ChatTemplate, first: String, second: String, start: (Boolean, Boolean) => OutputState)
  private val formats = Seq(
    Format(ChatTemplate.Qwen3, "<tool_call>\n" + s"""{"name": "find","arguments":{"city":"$city"}}</tool_call>""",
      """<tool_call>{"name":"find_id","arguments":{"id":-17}}</tool_call>""",
      (many, required) => AutoToolGrammar(ChatTemplate.Qwen3, json, false, many, required).get),
    Format(coder, cityXml, idXml, (many, required) => CoderToolGrammar.start(xml, None, many, required = required)),
    Format(ChatTemplate.Granite4, cityXml, idXml, (many, required) => CoderToolGrammar.start(xml, None, many, granite = true, required = required)),
    Format(ChatTemplate.Gemma4, s"""<|tool_call>call:find{city:<|"|>$city<|"|>}<tool_call|>""", "<|tool_call>call:find_id{id:-17}<tool_call|>",
      (many, required) =>
        val initial = if required then GemmaToolGrammar.required(gemma) else GemmaToolGrammar.start(gemma, None)
        if many then RepeatedCalls(initial, "<|tool_call>", GemmaToolGrammar.afterOpening(gemma)) else initial),
  )

  private def everySplit(initial: OutputState, wire: String)(check: OutputState => Boolean): Unit =
    val input = bytes(wire)
    for i <- 0 to input.length do
      assert(initial.step(input.take(i)).flatMap(_.step(input.drop(i))).exists(check), clues(wire, i))
    assert(input.foldLeft(Option(initial))((state, b) => state.flatMap(_.step(Array(b)))).exists(check), wire)

  test("automatic and required selections repeat complete schema-bound calls across every byte split") {
    for fmt <- formats; required <- Seq(false, true) do
      val state = fmt.start(true, required)
      val first = if required then fmt.first.stripPrefix(fmt.template.toolSyntax.get.opening(None)) else fmt.first
      val prefix = if required then "" else "I will check.\n"
      val wire = prefix + first + " \r\n" + fmt.second + fmt.first
      everySplit(state, wire)(s => s.atCallEnd && s.canStop && !s.closed)
      if required then assertEquals(state.step(bytes("ordinary answer")), None)
      else assert(state.step(bytes("ordinary answer")).exists(s => s.canStop && !s.atCallEnd))
  }

  test("only complete envelopes can end a series after the first call has started") {
    for fmt <- formats do
      val single = fmt.start(false, false)
      assert(single.step(bytes(fmt.first)).exists(_.closed))
      assertEquals(single.step(bytes(fmt.first + fmt.second)), None)
      val initial = fmt.start(true, false)
      val after = initial.step(bytes(fmt.first + " \n")).get
      assert(after.canStop && after.atCallEnd && !after.closed)
      val second = bytes(fmt.second)
      for n <- 1 until second.length do
        val partial = after.step(second.take(n)).getOrElse(fail(s"rejected prefix of ${fmt.second} at $n"))
        assert(!partial.canStop && !partial.closed && !partial.atCallEnd, clues(fmt.second, n))
      assert(after.step(second).exists(s => s.canStop && s.atCallEnd && !s.closed))
      for bad <- Seq("prose", "<think>foo</think>", fmt.second.replace("find_id", "find"), fmt.second.replace("find_id", "unknown"),
          fmt.second.replace("-17", "false"), fmt.second + " trailing") do
        assertEquals(after.step(bytes(bad)), None, bad)
  }

  test("the public samplers allow a stop at completed calls and mask it inside a second opener") {
    for fmt <- formats do
      val stop = if fmt.template == ChatTemplate.Gemma4 then "<|tool_response>" else "<|im_end|>"
      val crossing = fmt.first + "\n" + fmt.second.take(3)
      val rest = fmt.second.drop(3)
      val pieces = Vector(fmt.first, crossing, rest, "trailing prose", stop)
      val vocab = new GrammarVocabulary:
        def vocabSize = pieces.size
        val stops = Set(pieces.indexOf(stop))
        def isSpecial(id: Int) = stops(id)
        def specialToken(s: String) = Option.when(s == stop)(pieces.indexOf(stop))
        def bytes(id: Int) = pieces(id).getBytes(UTF_8)
      def sampler() = fmt.template match
        case ChatTemplate.Qwen3 => ConstrainedSampler.automatic(vocab, fmt.template, json, false, multiple = true).get
        case ChatTemplate.Gemma4 => ConstrainedSampler.gemma(vocab, gemma, None, multiple = true, required = false)
        case family => ConstrainedSampler.coder(vocab, xml, None, multiple = true, granite = family == ChatTemplate.Granite4)
      def pick(s: ConstrainedSampler, expected: String, masked: String*): Unit =
        val logits = Array.fill(pieces.size)(-20f)
        masked.foreach(token => logits(pieces.indexOf(token)) = 20f)
        logits(pieces.indexOf(expected)) = 1f
        assertEquals(s.sample(logits, Sampler(SamplingParams.Greedy)), pieces.indexOf(expected))
      val one = sampler()
      pick(one, fmt.first)
      assert(!one.closed)
      pick(one, stop, "trailing prose")
      val two = sampler()
      pick(two, crossing)
      pick(two, rest, stop, "trailing prose")
      assert(!two.closed)
      pick(two, stop, "trailing prose")
  }

  test("Granite ignores call markers in reasoning; Coder reads think tags as ordinary text") {
    val fake = "<tool_call>not a function</tool_call>"
    val closeThought = "</think>"
    val granite = CoderToolGrammar.start(xml, None, multiple = true, granite = true)
    val thinking = CoderToolGrammar.start(xml, None, multiple = true, granite = true, thinking = true)
    val tools = schemas.toSeq.map((name, schema) => ujson.Obj("name" -> name, "parameters" -> schema))
    for (state, open) <- Seq(granite -> "<think>", thinking -> "") do
      val wire = open + fake + closeThought + cityXml + idXml
      everySplit(state, wire)(s => s.canStop && s.atCallEnd)
      val reader = ResponseReader(ChatTemplate.Granite4, thinking = open.isEmpty, tools = tools).parallel
      val events = wire.grouped(1).toVector.flatMap(reader.feed) ++ reader.finish()
      assertEquals(events.collect { case ResponseEvent.Reasoning(s) => s }.mkString, fake)
      assertEquals(events.collect { case ResponseEvent.CallStart(name) => name }, Seq("find", "find_id"))
      assertEquals(events.collect { case ResponseEvent.CallEnd(valid) => valid }, Seq(true, true))
      assert(state.step(bytes(open + "private" + closeThought + "<tool_call>")).exists(!_.canStop))
      assert(state.step(bytes(open + "private" + closeThought + "answer<tool_call>")).exists(_.canStop))
    val plain = CoderToolGrammar.start(xml, None, multiple = true, thinking = true)
    assertEquals(plain.step(bytes("<think>" + fake)), None)
    everySplit(plain, "<think>" + cityXml + idXml)(_.atCallEnd)
  }

  test("the ordinary Granite named reader decodes its template's boolean and null spellings by declared type") {
    val fields = ujson.Obj.from(Seq("city" -> "string", "days" -> "array", "ready" -> "boolean", "later" -> "boolean", "missing" -> "null", "label" -> "string")
      .map((name, kind) => name -> ujson.Obj("type" -> kind)))
    val fn = ujson.Obj("name" -> "lookup", "parameters" -> ujson.Obj("type" -> "object", "properties" -> fields))
    val reader = ResponseReader(ChatTemplate.Granite4, false, Seq(fn), SampledText(ChatTemplate.Granite4.toolSyntax.get.opening(Some("lookup"))))
    val raw = Seq("city" -> "Paris", "days" -> "[1,2]", "ready" -> "True", "later" -> "False", "missing" -> "None", "label" -> "True", "unknown" -> "None")
    val body = raw.map((k, v) => s"<parameter=$k>\n$v\n</parameter>\n").mkString + "</function>\n</tool_call>"
    val args = ujson.Obj("city" -> "Paris", "days" -> ujson.Arr(1, 2), "ready" -> true, "later" -> false, "missing" -> ujson.Null,
      "label" -> "True", "unknown" -> "None")
    assertEquals(body.grouped(3).toVector.flatMap(reader.feed) ++ reader.finish(), Seq(ResponseEvent.Calls(Seq(ToolCall("lookup", args)))))
  }

  test("Granite replays exact scalar and nested integer arguments with native parameter formatting") {
    val digits = "9007199254740993"
    val args = HistoryJson(s"""{"id":$digits,"nested":[{"id":-$digits}],"label":"$digits","ready":true}""")
    val messages = Seq(Message(Role.User, "Check"), Message(Role.Assistant, "", Seq(ToolCall("find", args))))
    val rendered = ChatTemplate.Granite4.render(messages, false)
    for (key, value) <- Seq("id" -> digits, "nested" -> s"""[{"id": -$digits}]""", "label" -> digits, "ready" -> "True") do
      assert(rendered.contains(s"<parameter=$key>\n$value\n</parameter>"), rendered)
  }

  test("white space between and inside native calls is bounded, and indented calls still pass") {
    // Between two calls: two line breaks and eight columns a line.
    for fmt <- formats do
      val after = fmt.start(true, false).step(bytes(fmt.first)).get
      assert(after.step(bytes("  \r\n\t\n" + " " * 8 + fmt.second)).exists(_.atCallEnd), fmt.template)
      for blanks <- Seq("\n\n\n", "\r\n\r\n\r\n", " " * 9, "\t" * 9) do
        assertEquals(after.step(bytes(blanks)), None, clues(fmt.template, blanks))
    val qwen = formats.head.start(true, false)
    val indented = "<tool_call>\n{\n  \"name\": \"find\",\n  \"arguments\": {\n    \"city\": \"x\"\n  }\n}\n</tool_call>"
    assert(qwen.step(bytes(indented)).exists(_.atCallEnd))
    for over <- Seq("<tool_call>\n\n\n", "<tool_call>{" + " " * 17, "<tool_call>{\"name\"\n\n\n") do
      assertEquals(qwen.step(bytes(over)), None, over)
    val llama = AutoToolGrammar(ChatTemplate.Llama3, json, false).get
    assert(llama.step(bytes("{\n    \"name\": \"find\",\n    \"parameters\": {\"city\": \"x\"}\n}")).exists(_.closed))
    assertEquals(llama.step(bytes("{\"name\": \"find\"" + " " * 17)), None)
    for fmt <- formats.slice(1, 3) do
      val coderCall = fmt.start(false, false)
      assert(coderCall.step(bytes(cityXml.replace("\n<parameter", "\n  <parameter"))).exists(_.closed), fmt.template)
      assertEquals(coderCall.step(bytes("<tool_call>\n<function=find>\n\n\n")), None, fmt.template)
      assertEquals(coderCall.step(bytes(cityXml.stripSuffix("</tool_call>") + " " * 17)), None, fmt.template)
    val gemmaCall = formats.last.start(false, false)
    assert(gemmaCall.step(bytes("<|tool_call>call:find{ city : <|\"|>x<|\"|> }<tool_call|>")).exists(_.closed))
    assert(gemmaCall.step(bytes("<|tool_call>call:find{\n" + " " * 32 + "city:")).isDefined)
    for over <- Seq("{" + " " * 33, "{\n\n\n", "{city:<|\"|>x<|\"|>" + " " * 33, "{city" + " " * 33) do
      assertEquals(gemmaCall.step(bytes("<|tool_call>call:find" + over)), None, over)
  }
