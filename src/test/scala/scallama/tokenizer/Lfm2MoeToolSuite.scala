package scallama.tokenizer

import scallama.{MadeUpGguf, Prompt, PromptEncoder}

class Lfm2MoeToolSuite extends munit.FunSuite:
  private val controls = Seq("<|startoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|tool_call_start|>", "<|tool_call_end|>")
  private val tokenizer =
    val letters = (('!' to '~') ++ Seq('Ġ', 'Ċ')).map(_.toString)
    val metadata = Seq(
      "general.architecture" -> MadeUpGguf.Meta.Str("lfm2moe"),
      "tokenizer.ggml.model" -> MadeUpGguf.Meta.Str("gpt2"),
      "tokenizer.ggml.pre" -> MadeUpGguf.Meta.Str("lfm2"),
      "tokenizer.ggml.tokens" -> MadeUpGguf.Meta.Strings(controls ++ letters),
      "tokenizer.ggml.token_type" -> MadeUpGguf.Meta.Ints(controls.map(_ => 3) ++ letters.map(_ => 1)),
      "tokenizer.ggml.bos_token_id" -> MadeUpGguf.Meta.Num(0),
      "tokenizer.ggml.eos_token_id" -> MadeUpGguf.Meta.Num(2),
    )
    MadeUpGguf.withFile(metadata, Nil)(Tokenizer.fromGguf)

  private val tools = Seq("weather", "clock").map(name => ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name)))
  private val question: Prompt.Chat = Prompt.Chat(Seq(Message(Role.User, "Where?")), thinking = true, tools = tools)

  private def encoder(format: ChatTemplate): PromptEncoder =
    PromptEncoder("lfm2.5", tokenizer, Some(format), None, None, stableHistory = false, 0)

  private def template(size: String): ChatTemplate =
    if size == "24b" then ChatTemplate.Lfm2Moe else ChatTemplate.Lfm2MoeBare

  private def read(format: ChatTemplate, text: String, streaming: Boolean, split: Option[Int] = None): Seq[ResponseEvent] =
    val reader = encoder(format).reader(question)
    val selected = if streaming then reader.streaming else reader
    val sampled = SampledText.opening(PromptText.template(text), tokenizer)
    val pieces = split match
      case None      => selected.feed(sampled)
      case Some(at)  => selected.feed(sampled.slice(0, at)) ++ selected.feed(sampled.slice(at, sampled.text.length))
    pieces ++ selected.finish()

  private def callsOf(pieces: Seq[ResponseEvent]): Seq[ToolCall] =
    val out = scala.collection.mutable.ArrayBuffer.empty[(String, StringBuilder)]
    pieces.foreach {
      case ResponseEvent.Calls(found) => found.foreach(call => out += call.name -> new StringBuilder(call.argumentsJson))
      case ResponseEvent.CallStart(name) => out += name -> new StringBuilder
      case ResponseEvent.Arguments(text) => if out.nonEmpty then out.last._2 ++= text
      case _ => ()
    }
    out.toSeq.map { (name, json) =>
      val args = BoundedJson.read(json.result(), BoundedJson.depth).fold(problem => fail(s"bad streamed JSON $json: $problem"), identity)
      ToolCall(name, args)
    }

  test("a block reads several calls with quoted values, both scalar spellings, nested values and whitespace"):
    val syntax = ChatTemplate.Lfm2Moe.toolSyntax.get
    val payload =
      """[
        |  weather(city='L\'Aquila', days=2, at={"lat": 46.9, "é": [1, "ü"]}, fresh=True, note=None),
        |  clock( when = "now" , flag=false, other=null, list=[1, 2, [3]], obj={'a': [True, False, None]} )
        |]""".stripMargin
    val calls = syntax.parse(payload, tools)
    assertEquals(calls.map(_.name), Seq("weather", "clock"))
    assertEquals(calls(0).arguments("city"), ujson.Str("L'Aquila"))
    assertEquals(calls(0).arguments("days"), ujson.Num(2))
    assertEquals(calls(0).arguments("at"), ujson.read("""{"lat": 46.9, "é": [1, "ü"]}"""))
    assertEquals(calls(0).arguments("fresh"), ujson.True)
    assertEquals(calls(0).arguments("note"), ujson.Null)
    assertEquals(calls(1).arguments("when"), ujson.Str("now"))
    assertEquals(calls(1).arguments("flag"), ujson.False)
    assertEquals(calls(1).arguments("other"), ujson.Null)
    assertEquals(calls(1).arguments("list"), ujson.read("""[1, 2, [3]]"""))
    assertEquals(calls(1).arguments("obj"), ujson.read("""{"a": [true, false, null]}"""))

  test("numbers keep their spelling and punctuation inside strings is data"):
    val syntax = ChatTemplate.Lfm2Moe.toolSyntax.get
    val call = syntax.parse("""[f(a=1, b=-0, c=1.50, d=1e3, e=9007199254740993, s=') , ] } <|tool_call_end|> ( [ {')]""", tools).head
    assertEquals(call.arguments("a"), ujson.Num(1))
    assertEquals(PyJson.scalar(call.arguments("e")), "9007199254740993")
    assertEquals(call.arguments("s"), ujson.Str(") , ] } <|tool_call_end|> ( [ {"))
    for format <- Seq("24b", "8b") do
      val prefix = if format == "24b" then "why</think>" else "<think>why</think>"
      val answer = prefix + "<|tool_call_start|>[f(a=1, b='x, y')]<|tool_call_end|>"
      val pieces = read(template(format), answer, streaming = true)
      assertEquals(callsOf(pieces).map(_.name), Seq("f"), format)
      assertEquals(callsOf(pieces).head.arguments("b"), ujson.Str("x, y"), format)

  test("a block that does not parse is returned as text"):
    val payload = "<|tool_call_start|>[weather(city='Bern')<|tool_call_end|>"
    val prefix = "why</think>"
    val pieces = read(ChatTemplate.Lfm2Moe, prefix + payload, streaming = false)
    assertEquals(pieces.collect { case ResponseEvent.Calls(_) => true }.size, 0)
    assertEquals(pieces.collect { case ResponseEvent.Content(text) => text }.mkString, payload)
    for bad <- Seq("[f(]", "[f(a=)]", "[f(a=1,)]", "[f(a=1) junk]", "[f('x)]", "[f(a=1, a=2)]") do
      assertEquals(ChatTemplate.Lfm2Moe.toolSyntax.get.parse(bad, tools), Nil, bad)

  test("the piece-by-piece stream gives the same calls at every split position"):
    val payload = """[weather(city='L\'Aquila', days=2, at={"lat": 46.9, "é": [1, "ü"]}, fresh=True, note=None), clock()]"""
    for format <- Seq("24b", "8b") do
      val prefix = if format == "24b" then "why</think>" else "<think>why</think>"
      val text = prefix + "<|tool_call_start|>" + payload + "<|tool_call_end|>"
      val whole = callsOf(read(template(format), text, streaming = false))
      assertEquals(whole.map(_.name), Seq("weather", "clock"), format)
      val sampled = SampledText.opening(PromptText.template(text), tokenizer)
      for split <- 0 to sampled.text.length do
        assertEquals(callsOf(read(template(format), text, streaming = true, Some(split))), whole, s"$format split $split")
      val reader = encoder(template(format)).reader(question).streaming
      val chars = (0 until sampled.text.length).flatMap(i => reader.feed(sampled.slice(i, i + 1)))
      assertEquals(callsOf(chars ++ reader.finish()), whole, format)
