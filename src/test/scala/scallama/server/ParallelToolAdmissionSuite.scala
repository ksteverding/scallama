package scallama.server

import scallama.{Prompt, StrictToolFormat}
import scallama.tokenizer.{ChatTemplate, ToolChoice}
import java.nio.charset.StandardCharsets.UTF_8

class ParallelToolAdmissionSuite extends munit.FunSuite:
  import StrictToolFormat.*

  private val repeatable = Seq(QwenJson, Mistral, CoderXml, GraniteXml, Gemma)
  private def mistral = ChatTemplate.select("mistral3", _ => true, Some(scallama.tokenizer.MistralToolSuite.source)).get
  private val ask = ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Look up both cities."))
  private def tool(name: String, strict: Boolean = true) =
    ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name, "strict" -> strict,
      "parameters" -> ujson.Obj("type" -> "object", "properties" -> ujson.Obj("city" -> ujson.Obj("type" -> "string")))))
  private def parse(format: StrictToolFormat, tools: ujson.Arr, choice: ujson.Value = ujson.Str("auto"), parallel: Option[Boolean] = None,
                    extra: Option[(String, ujson.Value)] = None) =
    val body = ujson.Obj("messages" -> ask, "stream" -> true, "tools" -> tools, "tool_choice" -> choice)
    parallel.foreach(b => body("parallel_tool_calls") = b)
    extra.foreach((key, value) => body(key) = value)
    RequestParser("model", true, false, false, toolFormat = format).parse(body.render().getBytes(UTF_8), chat = true)
  private def named(name: String) = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name))
  private def choiceOf(prompt: Prompt) = prompt match
    case Prompt.Chat(_, _, _, choice, _) => choice
    case other => fail(s"expected a chat prompt, got $other")

  test("a thinking call whose header fixes the function accepts log probabilities") {
    for format <- repeatable; choice <- Seq(named("weather"), ujson.Str("required")) do
      val body = ujson.Obj("messages" -> ask, "tools" -> ujson.Arr(tool("weather", strict = false)),
        "tool_choice" -> choice, "think" -> true, "logprobs" -> true)
      val parsed = RequestParser("model", true, false, false, toolFormat = format).parse(ujson.writeToByteArray(body), chat = true)
      val request = parsed.fold(error => fail(error.message), _.request)
      assertEquals(request.logProbs, Some(0))
      assertEquals(choiceOf(request.prompt), ToolChoice.Function("weather"))
      assert(request.grammar.isEmpty && !request.constrainedNativeTools)
  }

  test("the selected native notation distinguishes parallel-capable families and the Llama singleton") {
    assertEquals(StrictToolFormat.from(ChatTemplate.Qwen3), QwenJson)
    assertEquals(StrictToolFormat.from(ChatTemplate.Qwen3Thinking), QwenJson)
    assertEquals(StrictToolFormat.from(mistral), MistralCall)
    assertEquals(StrictToolFormat.from(ChatTemplate.NemoChonk()), Mistral)
    assertEquals(StrictToolFormat.from(ChatTemplate.select("mistral3", _ => true).get), Unsupported)
    assertEquals(StrictToolFormat.from(ChatTemplate.select("qwen3moe", _ => true, Some("<function=f> <parameter=p>")).get), CoderXml)
    assertEquals(StrictToolFormat.from(ChatTemplate.Granite4), GraniteXml)
    assertEquals(StrictToolFormat.from(ChatTemplate.Gemma4), Gemma)
    assertEquals(StrictToolFormat.from(ChatTemplate.Gemma4Bare), Gemma)
    assertEquals(StrictToolFormat.from(ChatTemplate.Llama3), LlamaJson)
    assertEquals(StrictToolFormat.from(ChatTemplate.Gemma3), Unsupported)
  }

  test("automatic and required opt-in bind every strict or ordinary candidate to its native grammar") {
    val offers = ujson.Arr(tool("weather"), tool("time", strict = false))
    for format <- repeatable; choice <- Seq("auto", "required") do
      val r = parse(format, offers, ujson.Str(choice), Some(true)).toOption.get.request
      assert(r.parallelToolCalls && r.constrainedNativeTools && r.grammar.isEmpty && r.strictTool.isEmpty)
      assertEquals(choiceOf(r.prompt), if choice == "auto" then ToolChoice.Auto else ToolChoice.Required)
      val keys = format match
        case Gemma    => r.gemmaTools.keySet
        case QwenJson | Mistral => r.autoTools.keySet
        case _        => r.coderTools.keySet
      assertEquals(keys, Set("weather", "time"))
    for format <- repeatable ++ Seq(LlamaJson) do
      assertEquals(parse(format, offers, ujson.Str("required")).left.toOption.map(_.status), Some(400))
      for parallel <- Seq(None, Some(false)) do
        val r = parse(format, offers, ujson.Str("auto"), parallel).toOption.get.request
        assert(r.constrainedNativeTools && !r.parallelToolCalls)
    for choice <- Seq("auto", "required") do
      assertEquals(parse(LlamaJson, offers, ujson.Str(choice), Some(true)).left.toOption.map(_.status), Some(400))
  }

  test("explicit false limits named and required choices to one call with strict or ordinary candidates") {
    for format <- repeatable ++ Seq(LlamaJson); strict <- Seq(false, true) do
      val offers = ujson.Arr(tool("weather", strict), tool("time", strict))
      for (choice, candidates) <- Seq(named("weather") -> offers, ujson.Str("required") -> ujson.Arr(offers(0))) do
        val r = parse(format, candidates, choice, Some(false)).toOption.get.request
        assertEquals(choiceOf(r.prompt), ToolChoice.Function("weather"))
        assert(!r.parallelToolCalls)
        if format == QwenJson || format == Mistral || format == LlamaJson then assert(r.strictTool.contains("weather") && r.grammar.isDefined)
        else assertEquals(r.gemmaTools.keySet ++ r.coderTools.keySet, Set("weather"))
      val selected = parse(format, offers, ujson.Str("required"), Some(false))
      if format == LlamaJson then assertEquals(selected.left.toOption.map(_.status), Some(400))
      else
        val r = selected.toOption.get.request
        assertEquals(choiceOf(r.prompt), ToolChoice.Required)
        assertEquals(r.autoTools.keySet ++ r.gemmaTools.keySet ++ r.coderTools.keySet, Set("weather", "time"))
        assert(r.constrainedNativeTools && !r.parallelToolCalls)
      if !strict then
        val legacy = parse(format, offers, ujson.Str("required")).toOption.get.request
        // Without strict, `required` among several holds the names where the grammar can pick one.
        assertEquals(legacy.constrainedNativeTools, format != LlamaJson, format)
        assert(legacy.grammar.isEmpty)
        assert(parse(format, ujson.Arr(offers(0), offers(0)), named("weather"), Some(false)).isLeft)
  }

  test("false constrains ordinary automatic tools; absent, none and explicit named requests retain their meanings") {
    val ordinary = ujson.Arr(tool("weather", strict = false), tool("time", strict = false))
    for format <- repeatable ++ Seq(LlamaJson) do
      val limit = parse(format, ordinary, parallel = Some(false)).toOption.get.request
      assert(limit.constrainedNativeTools && !limit.parallelToolCalls)
      assert(!parse(format, ordinary).toOption.get.request.constrainedNativeTools)
      val strict = ujson.Arr(tool("weather"))
      for choice <- Seq(named("weather"), ujson.Str("required")) do
        val r = parse(format, strict, choice).toOption.get.request
        assertEquals(choiceOf(r.prompt), ToolChoice.Function("weather"))
        assert(!r.parallelToolCalls)
      val r = parse(format, strict, named("weather"), Some(true)).toOption.get.request
      assert(!r.parallelToolCalls)
      if format == QwenJson || format == Mistral || format == LlamaJson then assert(r.grammar.isDefined && r.strictTool.contains("weather"))
      else assert(r.constrainedNativeTools && r.grammar.isEmpty && r.strictTool.isEmpty)
      for parallel <- Seq(Some(true), Some(false)) do
        val none = parse(format, strict, ujson.Str("none"), parallel).toOption.get.request
        assert(!none.parallelToolCalls && !none.constrainedNativeTools)
        assert(!parse(format, ujson.Arr(), parallel = parallel).toOption.get.request.constrainedNativeTools)
    val refusal = parse(Unsupported, ordinary, parallel = Some(false)).left.toOption.get
    assertEquals(refusal.status, 400)
    assert(refusal.message.contains("parallel_tool_calls=false"))
  }

  test("a template without strict calls says so in words after which a client sends its tools without strict") {
    // omp looks for these two and then repeats the request, once in a session.
    val refusal = parse(Unsupported, ujson.Arr(tool("weather"))).left.toOption.get
    assertEquals(refusal.status, 400)
    assert(refusal.message.contains("structured outputs") && refusal.message.contains("not supported"), refusal.message)
    assert(parse(Unsupported, ujson.Arr(tool("weather", strict = false))).isRight)
  }

  test("a named ordinary function binds only its own grammar when a flag or strict sibling is present") {
    val selected = tool("weather", strict = false)
    val strict = tool("time")
    strict("function")("parameters")("properties")("city")("pattern") = "[A-Z]+"
    for format <- repeatable ++ Seq(LlamaJson) do
      for (sibling, flag) <- Seq(strict -> None, strict -> Some(true), strict -> Some(false), tool("time", strict = false) -> Some(true));
          offers <- Seq(ujson.Arr(selected, sibling), ujson.Arr(sibling, selected)) do
        val r = parse(format, offers, named("weather"), flag).toOption.get.request
        assertEquals(choiceOf(r.prompt), ToolChoice.Function("weather"))
        assert(!r.parallelToolCalls)
        if format == QwenJson || format == Mistral || format == LlamaJson then
          assertEquals(r.strictTool, Some("weather"))
          assert(r.grammar.exists(_.start.step("""{"unlisted":7}""".getBytes(UTF_8)).exists(_.complete)))
        else assertEquals(r.gemmaTools.keySet ++ r.coderTools.keySet, Set("weather"))
      val ambiguous = ujson.Arr(selected, selected, strict)
      assert(parse(format, ambiguous, named("weather")).isLeft)
      assert(parse(format, ujson.Arr(selected, selected), named("weather"), Some(true)).isLeft)
      val legacy = parse(format, ujson.Arr(selected, tool("time", strict = false)), named("weather")).toOption.get.request
      assert(!legacy.constrainedNativeTools && legacy.grammar.isEmpty)
  }

  test("invalid constraints and unsupported schemas fail before a streaming request is admitted") {
    for (format, delimiter) <- Seq(GraniteXml -> "</parameter>", Gemma -> "<|\"|>") do
      val offers = ujson.Arr(tool("weather"))
      offers(0)("function")("parameters")("properties")("city")("enum") = ujson.Arr(delimiter)
      val refusal = parse(format, offers, named("weather")).left.toOption.get
      assertEquals(refusal.status, 400)
      assert(refusal.message.contains("weather") && refusal.message.contains(delimiter))
    for format <- repeatable do
      val offers = ujson.Arr(tool("weather"), tool("time"))
      offers(1)("function")("parameters")("properties")("city")("pattern") = ".+"
      for choice <- Seq(ujson.Str("auto"), ujson.Str("required"), named("time")) do
        assertEquals(parse(format, offers, choice, Some(true)).left.toOption.map(_.status), Some(400))
      assert(parse(format, offers, named("weather"), Some(true)).isRight)
      assert(parse(format, ujson.Arr(tool("weather")), ujson.Str("auto"), None, Some("parallel_tool_calls" -> ujson.Str("yes"))).isLeft)
      for tools <- Seq(ujson.Arr(tool("weather")), ujson.Arr(tool("weather", strict = false))) do
        assert(parse(format, tools, ujson.Str("auto"), Some(false), Some("stop" -> ujson.Str("end"))).isLeft)
  }

  test("one ordinary function that is required is that function named; of several the model chooses") {
    for format <- repeatable ++ Seq(LlamaJson, Unsupported) do
      val one = parse(format, ujson.Arr(tool("weather", strict = false)), ujson.Str("required")).toOption.get.request
      assertEquals(choiceOf(one.prompt), ToolChoice.Function("weather"), format)
      assert(!one.constrainedNativeTools && one.grammar.isEmpty && one.strictTool.isEmpty)
      val two = parse(format, ujson.Arr(tool("weather", strict = false), tool("time", strict = false)), ujson.Str("required")).toOption.get.request
      assertEquals(choiceOf(two.prompt), ToolChoice.Required, format)
      val keys = format match
        case Gemma    => two.gemmaTools.keySet
        case QwenJson | Mistral => two.autoTools.keySet
        case _        => two.coderTools.keySet
      if repeatable.contains(format) then
        assert(two.constrainedNativeTools, format)
        assertEquals(keys, Set("weather", "time"), format)
      else assert(!two.constrainedNativeTools && keys.isEmpty, format)
      val auto = parse(format, ujson.Arr(tool("weather", strict = false))).toOption.get.request
      assertEquals(choiceOf(auto.prompt), ToolChoice.Auto, format)
  }

  test("stop strings, speech, unspellable and duplicate names keep an ordinary required choice unconstrained") {
    val offers = ujson.Arr(tool("weather", strict = false), tool("time", strict = false))
    val exits = Seq("stop" -> ujson.Str("end"), "modalities" -> ujson.Arr("audio"))
    for format <- repeatable; extra <- exits do
      val r = parse(format, offers, ujson.Str("required"), extra = Some(extra)).toOption.get.request
      assert(!r.constrainedNativeTools && r.grammar.isEmpty, s"$format $extra")
    for format <- repeatable do
      assert(parse(format, offers, ujson.Str("required"), extra = Some("video_parts" -> ujson.True)).left.exists(_.status == 400))
    for (format, name) <- Seq(QwenJson -> "bad name", Mistral -> "bad name", CoderXml -> "bad<name", GraniteXml -> "bad<name", Gemma -> "bad name") do
      val r = parse(format, ujson.Arr(tool(name, strict = false), tool("time", strict = false)), ujson.Str("required")).toOption.get.request
      assert(!r.constrainedNativeTools && r.grammar.isEmpty, s"$format holds $name")
    for format <- repeatable do
      parse(format, ujson.Arr(tool("weather", strict = false), tool("weather", strict = false)), ujson.Str("required")) match
        case Right(parsed) => assert(!parsed.request.constrainedNativeTools, format)
        case Left(_)       => ()
  }

  test("a named ordinary function is unconstrained and opens with its name in every template that writes calls") {
    for format <- repeatable ++ Seq(LlamaJson, Unsupported) do
      val request = parse(format, ujson.Arr(tool("weather", strict = false)), named("weather")).toOption.get.request
      assertEquals(choiceOf(request.prompt), ToolChoice.Function("weather"), format)
      assert(!request.constrainedNativeTools && request.grammar.isEmpty && request.strictTool.isEmpty, format)
    val templates = Seq(ChatTemplate.Qwen3, ChatTemplate.Qwen35, ChatTemplate.Granite4, ChatTemplate.Gemma4, ChatTemplate.Llama3, ChatTemplate.NemoChonk(),
      mistral, ChatTemplate.select("qwen3moe", _ => true, Some("<function=f> <parameter=p>")).get)
    for template <- templates do
      val opening = template.toolSyntax.fold(fail(s"$template has no tool syntax"))(_.opening(Some("weather")))
      assert(opening.contains("weather"), template.toString)
  }

  test("Qwen 3.5 selects the Coder XML notation") {
    assertEquals(StrictToolFormat.from(ChatTemplate.Qwen35), CoderXml)
    assertEquals(StrictToolFormat.from(ChatTemplate.Qwen35Thinking), CoderXml)
  }
