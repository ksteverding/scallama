package scallama.server

import java.nio.charset.StandardCharsets.UTF_8
import scallama.{MadeUpGguf, Prompt, PromptEncoder, StrictToolFormat}
import scallama.Fixtures.ok
import scallama.MadeUpGguf.Meta
import scallama.tokenizer.{ChatTemplate, Message, Role, Tokenizer, ToolCall, ToolChoice}

class Lfm2MoeToolsSuite extends munit.FunSuite:
  private val tokenizer =
    val controls = Seq("<|startoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|tool_call_start|>", "<|tool_call_end|>", "<tool_call>", "</tool_call>")
    val letters = ('!' to '~').map(_.toString) ++ Seq("Ġ", "Ċ")
    MadeUpGguf.withFile(Seq(
      "tokenizer.ggml.model" -> Meta.Str("gpt2"),
      "tokenizer.ggml.pre" -> Meta.Str("lfm2"),
      "tokenizer.ggml.tokens" -> Meta.Strings(controls ++ letters),
      "tokenizer.ggml.token_type" -> Meta.Ints(controls.map(_ => 3) ++ letters.map(_ => 1)),
      "tokenizer.ggml.bos_token_id" -> Meta.Num(0),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(2),
    ), Nil)(Tokenizer.fromGguf)
  private val lookup = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "lookup"))
  private val question: Prompt.Chat = Prompt.Chat(Seq(Message(Role.User, "Where?")))

  test("a Scala schema request with disabled tools still samples JSON") {
    import scallama.{CompletionRequest, RequestConstraints}
    import scallama.sampling.{GrammarVocabulary, JsonGrammar, Sampler, SamplingParams}
    val template = ChatTemplate.Qwen3
    val encoder = PromptEncoder("fixture", tokenizer, Some(template), None, None, false, 0)
    val vocabulary = GrammarVocabulary(tokenizer, encoder.stopTokens)
    val format = StrictToolFormat.from(template)
    val constraints = RequestConstraints(encoder, Some(template), format, vocabulary)
    val chat = question.copy(tools = Seq(lookup), choice = ToolChoice.Never, thinking = true)
    val request = CompletionRequest(chat, grammar = Some(JsonGrammar.anyObject)).nativeEnvelope(format, _.thinking, reasonsBeforeJson = false)
    val sampler = encoder.afterReasoning(request, constraints.sampler(request).ok, vocabulary).get
    val invalid = tokenizer.encode("x").head
    val logits = Array.tabulate(tokenizer.vocabSize)(i => if i == invalid then 50f else -50f)
    assertNotEquals(sampler.sample(logits, Sampler(SamplingParams.Greedy)), invalid)
  }

  for (size, opening) <- Seq("24B" -> "<think>", "8B" -> "") do
    val own = s"{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n$opening' }}{% endif %}"
    val template = ChatTemplate.select("lfm2moe", tokenizer.specialToken(_).isDefined, Some(own)).getOrElse(fail("missing LFM2.5 template"))
    val encoder = PromptEncoder("lfm2.5", tokenizer, Some(template), None, None, stableHistory = false, videoRoom = 0)

    def decoded(prompt: Prompt.Chat): String =
      tokenizer.decode(encoder.encode(prompt).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media"))))

    for choice <- Seq(ToolChoice.Auto, ToolChoice.Required, ToolChoice.Function("lookup")) do
      test(s"LFM2.5 $size renders and accepts tool choice $choice") {
        val result = encoder.encode(question.copy(tools = Seq(lookup), choice = choice))
        assert(result.isRight, (choice, result))
        assert(decoded(question.copy(tools = Seq(lookup), choice = choice)).contains("List of tools: ["))
      }
      if choice.demandsCall then
        test(s"LFM2.5 $size refuses tool choice $choice without a declaration") {
          val result = encoder.encode(question.copy(choice = choice))
          assert(result.left.exists(_.message.contains("tool")), result)
        }

    test(s"LFM2.5 $size renders disabled tools and previous calls and results") {
      val disabled = question.copy(tools = Seq(lookup), choice = ToolChoice.Never)
      assert(encoder.encode(disabled).isRight)
      assert(decoded(disabled).contains("List of tools: ["))
      val call = Message(Role.Assistant, "", toolCalls = Seq(ToolCall("lookup", ujson.Obj("city" -> "Bern"))))
      val result = Message(Role.Tool, "Bern")
      for (history, expected) <- Seq(Seq(call) -> "lookup", Seq(result) -> "Bern", Seq(call, result) -> "lookup") do
        val messages = question.messages ++ history
        val prompt = decoded(question.copy(messages = messages))
        assert(prompt.contains(expected), prompt)
        assert(decoded(disabled.copy(messages = messages)).contains(expected))
    }

    test(s"LFM2.5 $size accepts tools and tool history over HTTP, whole and streamed") {
      val parser = RequestParser("lfm2.5", encoder.supportsTools, false, false, toolFormat = StrictToolFormat.from(template))
      val user = ujson.Obj("role" -> "user", "content" -> "Where?")
      val call = ujson.read("""{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"lookup","arguments":"{}"}}]}""")
      val result = ujson.Obj("role" -> "tool", "tool_call_id" -> "a", "content" -> "Bern")
      for stream <- Seq(false, true) do
        def parse(messages: ujson.Arr, tools: ujson.Arr, choice: ujson.Value) =
          val body = ujson.Obj("messages" -> messages, "tools" -> tools, "tool_choice" -> choice, "stream" -> stream)
          parser.parse(body.render().getBytes(UTF_8), chat = true)
        for choice <- Seq(ujson.Str("auto"), ujson.Str("required"), lookup) do
          assert(parse(ujson.Arr(user), ujson.Arr(lookup), choice).isRight, (stream, choice))
        for history <- Seq(ujson.Arr(user, call), ujson.Arr(user, result), ujson.Arr(user, call, result)) do
          assert(parse(history, ujson.Arr(), ujson.Str("auto")).isRight, history)
          assert(parse(history, ujson.Arr(lookup), ujson.Str("none")).isRight, history)
        assert(parse(ujson.Arr(user), ujson.Arr(lookup), ujson.Str("none")).isRight)
        for choice <- Seq(ujson.Str("required"), lookup) do
          val missing = parse(ujson.Arr(user), ujson.Arr(), choice)
          assert(missing.left.exists(r => r.status == 400 && r.code == "invalid_request"), missing)
    }

    test(s"LFM2.5 $size reasons before a JSON answer, whole and streamed") {
      import scallama.{CompletionResult, FinishReason, RequestConstraints}
      import scallama.sampling.{GrammarVocabulary, Sampler, SamplingParams}
      import scallama.tokenizer.SampledText
      val parser = RequestParser("lfm2.5", false, false, false, reasonsBeforeJson = template.reasonsBeforeJson)
      val vocabulary = GrammarVocabulary(tokenizer, encoder.stopTokens)
      val constraints = RequestConstraints(encoder, Some(template), StrictToolFormat.from(template), vocabulary)
      val answer = """{"city":"Bern"}"""
      val thought = (if opening.isEmpty then "<think>" else "") + "where?</think>\n"
      val schema = ujson.read("""{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}""")
      val format = ujson.Obj("type" -> "json_schema", "json_schema" -> ujson.Obj("name" -> "place", "schema" -> schema))
      for response <- Seq(ujson.Obj("type" -> "json_object"), format); think <- Seq(true, false) do
        val body = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Where?")), "think" -> think, "response_format" -> response)
        val request = parser.parse(body, chat = true).ok.request
        assert(!request.bareJson)
        def grammar = constraints.sampler(request).ok.get
        val state = grammar
        val greedy = Sampler(SamplingParams.Greedy)
        def prefer(id: Int) = Array.tabulate(tokenizer.vocabSize)(i => if i == id then 50f else -50f)
        if opening.isEmpty then
          val brace = tokenizer.encode("{").head
          assertNotEquals(grammar.sample(prefer(brace), greedy), brace)
        def masked(prefix: String, bad: Int): Unit =
          val constrained = grammar
          for id <- tokenizer.encode(prefix) do assertEquals(constrained.sample(prefer(id), greedy), id)
          assertNotEquals(constrained.sample(prefer(bad), greedy), bad)
        if opening.isEmpty then masked("<", tokenizer.specialToken("<think>").get)
        masked(thought + "{", tokenizer.eos)
        if response == format then
          masked(thought + "{\"", tokenizer.encode("x").head)
          masked(thought + "{\"city\":", tokenizer.encode("7").head)
        val text = thought + answer
        for id <- tokenizer.encode(text) do assertEquals(state.sample(prefer(id), greedy), id)
        assert(state.closed)
        val result = CompletionResult(text, FinishReason.Stop, 1, 0, 1, 0, 0)
        val message = ChatEvents.answerChoice(request, result, encoder.reader)("message")
        assertEquals((message("content").str, message("reasoning_content").str), (answer, "where?"))
        val deltas = scala.collection.mutable.ArrayBuffer.empty[ujson.Obj]
        val stream = StreamDeltas.output(request, encoder.reader, (delta, _) => deltas += delta)
        text.grouped(2).foreach(chunk => stream.feed(SampledText(chunk)))
        stream.finish(result)
        assertEquals(deltas.flatMap(_.obj.get("content")).map(_.str).mkString, answer)
        assertEquals(deltas.flatMap(_.obj.get("reasoning_content")).map(_.str).mkString, "where?")
    }
