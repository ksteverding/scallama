package scallama

import scallama.sampling.{ConstrainedSampler, GrammarVocabulary, JsonGrammar, Sampler, SamplingParams}
import scallama.server.{Parsed, HttpError, RequestParser}
import scallama.tokenizer.{ChatTemplate, Tokenizer, ToolChoice}
import scallama.tokenizer.templates.{Qwen3Coder, Qwen3CoderXml}
import Fixtures.ok
import java.nio.charset.StandardCharsets.UTF_8

class StructuredOutputSuite extends CardSuite:
  // The first test on the card compiles its kernels in a fresh checkout, which took 70 s on an RTX A4000.
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")
  private val parser = new RequestParser("fixture", true, false, false, toolFormat = StrictToolFormat.LlamaJson)
  private val question = ujson.Obj("role" -> "user", "content" -> "Where?")
  private val choice = ujson.Obj("type" -> "string", "enum" -> ujson.Arr("Paris"))
  private val schema = ujson.Obj("type" -> "object", "properties" -> ujson.Obj("city" -> choice),
    "required" -> ujson.Arr("city"), "additionalProperties" -> false)
  private val fn = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "locate", "strict" -> true, "parameters" -> schema))
  private def parse(fields: (String, ujson.Value)*) =
    parser.parse(ujson.Obj.from(Seq("messages" -> ujson.Arr(question)) ++ fields).render().getBytes(UTF_8), chat = true)

  test("a Qwen forced call opens reasoning only when thinking is requested") {
    import scallama.tokenizer.{ChatTemplate, Message, Role}
    assume(Fixtures.quantized.isDefined, "requires Qwen3 vocabulary")
    val tok = Tokenizer.fromGguf(Fixtures.quantized.get)
    val template = ChatTemplate.Qwen3
    val encoder = PromptEncoder("qwen", tok, Some(template), None, None, false, 0)
    val messages = Seq(Message(Role.User, "Where?"))
    for choice <- Seq(ToolChoice.Required, ToolChoice.Function("locate")); think <- Seq(false, true) do
      val chat: Prompt.Chat = Prompt.Chat(messages, think, Seq(fn), choice)
      val opening = template.toolSyntax.get.openingParts(Option.when(choice != ToolChoice.Required)("locate"), chat.tools)
      val expected = if think then template.render(messages, true, chat.tools) + "<think>\n"
        else template.renderDemandedParts(messages, false, chat.tools, false, opening).text
      val ids = encoder.encode(chat).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media")))
      val rendered = tok.decode(ids.drop(tok.bos.size))
      assertEquals(rendered, expected)
  }

  test("strict named and single required tools prefill the same native call") {
    for selection <- Seq(ujson.Str("required"), ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "locate"))) do
      val request = parse("tools" -> ujson.Arr(fn), "tool_choice" -> selection).ok.request
      assertEquals(request.strictTool, Some("locate"))
      assertEquals(request.prompt, Prompt.Chat(Seq(scallama.tokenizer.Message(scallama.tokenizer.Role.User, "Where?")), tools = Seq(fn), choice = ToolChoice.Function("locate")))
      assert(request.grammar.get.start.step("""{"city":"Paris"}""".getBytes(UTF_8)).exists(_.complete))
    assertEquals(parse("tools" -> ujson.Arr(fn)).ok.request.autoTools.keySet, Set("locate"))
    // After a thought the reader needs the whole call, with its name.
    val demanded = CompletionRequest(Prompt.Chat(Nil, thinking = true, tools = Seq(fn), choice = ToolChoice.Function("locate")),
      grammar = Some(JsonGrammar.compile(schema).ok), strictTool = Some("locate"))
    val routed = demanded.nativeEnvelope(StrictToolFormat.Mistral, _ => true, reasonsBeforeJson = false)
    assertEquals(routed.autoTools.keySet, Set("locate"))
    assert(routed.strictTool.isEmpty)
  }

  test("unsupported schema or output mode fails parsing before a stream starts") {
    def format(s: ujson.Value) = ujson.Obj("type" -> "json_schema", "json_schema" -> ujson.Obj("name" -> "location", "strict" -> true, "schema" -> s))
    assert(parse("response_format" -> format(schema), "stream" -> ujson.True).ok.request.grammar.isDefined)
    assert(parse("response_format" -> format(ujson.Obj("type" -> "string", "pattern" -> "[A-Z]"))).isLeft)
    assert(parse("response_format" -> format(schema), "stop" -> ujson.Str("Paris")).isLeft)
    assert(parse("response_format" -> format(schema), "modalities" -> ujson.Arr("text", "audio")).isLeft)
  }

  test("an output schema stands beside the tools of an automatic choice where a token opens a call") {
    val format = "response_format" -> ujson.Obj("type" -> "json_schema", "json_schema" -> ujson.Obj("name" -> "location", "schema" -> schema))
    val plain = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "list", "parameters" -> ujson.Obj("type" -> "object", "properties" -> ujson.Obj())))
    def ask(native: StrictToolFormat, fields: (String, ujson.Value)*) =
      RequestParser("fixture", true, false, false, toolFormat = native).parse(ujson.Obj.from(Seq("messages" -> ujson.Arr(question),
        "tools" -> ujson.Arr(fn, plain), format) ++ fields).render().getBytes(UTF_8), chat = true)
    import StrictToolFormat.*
    for native <- Seq(QwenJson, Mistral, MistralCall, CoderXml, GraniteXml, Muse, Gemma, Lfm2Moe); parallel <- Seq(None, Some(false), Some(true)) do
      val request = ask(native, parallel.map(p => "parallel_tool_calls" -> ujson.Bool(p)).toSeq*).ok.request
      val expected = native match
        case QwenJson | Mistral | MistralCall => (Set("locate", "list"), Set.empty[String], Set.empty[String], Set.empty[String])
        case CoderXml | GraniteXml | Muse => (Set.empty[String], Set("locate", "list"), Set.empty[String], Set.empty[String])
        case Gemma                        => (Set.empty[String], Set.empty[String], Set("locate", "list"), Set.empty[String])
        case Lfm2Moe                      => (Set.empty[String], Set.empty[String], Set.empty[String], Set("locate", "list"))
        case LlamaJson | Unsupported | Inkling => fail(s"unexpected native format $native")
      assertEquals((request.autoTools.keySet, request.coderTools.keySet, request.gemmaTools.keySet, request.lfmTools.keySet), expected)
      assert(request.grammar.get.start.step("""{"city":"Paris"}""".getBytes(UTF_8)).exists(_.complete))
      assert(!request.bareJson && request.strictTool.isEmpty)
      assertEquals(request.parallelToolCalls, parallel.contains(true))
    def refusal(native: StrictToolFormat, fields: (String, ujson.Value)*) = ask(native, fields*).left.toOption.get
    assert(refusal(LlamaJson).message.contains("Llama 3"))
    assert(refusal(Unsupported).message.contains("Granite 4"))
    assert(refusal(Unsupported).message.contains("Mistral 3"))
    assert(refusal(Inkling).message.contains("Granite 4"))
    for choice <- Seq(ujson.Str("required"), ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "locate"))) do
      assertEquals(refusal(QwenJson, "tool_choice" -> choice).status, 400)
      assert(refusal(QwenJson, "tool_choice" -> choice).message.contains("tool_choice"))
    val without = ask(LlamaJson, "tool_choice" -> "none").ok.request
    assert(without.bareJson && without.grammar.isDefined)
  }

  test("strict tool parameters may be a root reference for JSON and tagged tool formats") {
    val schema = ujson.read("""{"$ref":"#/$defs/Args","$defs":{"Args":{"type":"object","properties":{
      "city":{"type":"string"},"days":{"type":"integer"}},"required":["city"],"additionalProperties":false}}}""")
    val strict = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "locate", "strict" -> true, "parameters" -> schema))
    def ask(native: StrictToolFormat, choice: ujson.Value): Either[HttpError, Parsed] =
      RequestParser("fixture", true, false, false, toolFormat = native).parse(ujson.Obj(
        "messages" -> ujson.Arr(question), "tools" -> ujson.Arr(strict), "tool_choice" -> choice).render().getBytes(UTF_8), chat = true)
    val named = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "locate"))
    for native <- Seq(StrictToolFormat.QwenJson, StrictToolFormat.LlamaJson); choice <- Seq(ujson.Str("auto"), named) do
      val request = ask(native, choice).fold(e => fail(e.message), _.request)
      val grammar = if choice == ujson.Str("auto") then request.autoTools("locate") else request.grammar.get
      assert(grammar.start.step("""{"city":"Paris","days":2}""".getBytes(UTF_8)).exists(_.complete))
      assert(grammar.start.step("""{"city":"Paris","days":"two"}""".getBytes(UTF_8)).isEmpty)
      request.prompt match
        case chat: Prompt.Chat =>
          val template = if native == StrictToolFormat.QwenJson then ChatTemplate.Qwen3 else ChatTemplate.Llama3
          assert(template.render(chat.messages, false, chat.tools).contains("locate"))
        case _ => fail("expected a chat prompt")
    for native <- Seq(StrictToolFormat.CoderXml, StrictToolFormat.Gemma) do
      val request = ask(native, ujson.Str("auto")).fold(e => fail(e.message), _.request)
      val names = if native == StrictToolFormat.CoderXml then request.coderTools.keySet else request.gemmaTools.keySet
      assertEquals(names, Set("locate"))
      request.prompt match
        case chat: Prompt.Chat =>
          val rendered = (if native == StrictToolFormat.CoderXml then Qwen3Coder("") else ChatTemplate.Gemma4)
            .render(chat.messages, false, chat.tools)
          assert(rendered.contains("<name>city</name>") || rendered.contains("properties:{city:"), rendered)
          assert(!rendered.contains("$defs"), rendered)
        case _ => fail("expected a chat prompt")
    val wire = "<function=locate>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>"
    assertEquals(Qwen3CoderXml.parse(wire, Seq(strict)).head.arguments, ujson.Obj("city" -> "Paris", "days" -> 2))
  }

  test("a malformed nested required field is refused while the request is read") {
    val malformed = ujson.Obj("type" -> "function", "function" -> ujson.Obj(
      "name" -> "pick",
      "parameters" -> ujson.Obj(
        "type" -> "object",
        "properties" -> ujson.Obj("xs" -> ujson.Obj(
          "type" -> "array",
          "items" -> ujson.Obj(
            "type" -> "object",
            "properties" -> ujson.Obj("a" -> ujson.Obj("type" -> "string")),
            "required" -> ujson.Str("a"),
          ),
        )),
      ),
    ))
    val refusal = parse("tools" -> ujson.Arr(malformed)).left.toOption.get
    assertEquals(refusal.status, 400)
    assert(refusal.message.contains("required"), refusal.message)
  }

  test("a legal token outside the largest logits survives top-k and EOS waits for completion") {
    assume(Fixtures.quantized.isDefined, "requires Qwen3 vocabulary")
    val tokenizer = Tokenizer.fromGguf(Fixtures.quantized.get)
    val vocab = GrammarVocabulary(tokenizer, Set(tokenizer.eos))
    val logits = Array.fill(tokenizer.vocabSize)(-20f)
    val expected = tokenizer.encode("true", parseSpecial = false)
    assertEquals(expected.length, 1)
    logits(expected.head) = -10f
    logits(tokenizer.eos) = 100f
    val illegal = logits.indices.filter(id => tokenizer.bytes(id).headOption.contains('x'.toByte)).take(64)
    assertEquals(illegal.length, 64)
    illegal.foreach(id => logits(id) = 20f)
    val sampler = ConstrainedSampler(vocab, JsonGrammar.compile(ujson.Obj("type" -> "boolean")).ok, false)
    assertEquals(sampler.sample(logits, Sampler(SamplingParams.Greedy)), expected.head)
    assert(sampler.closed)
  }

  for sharing <- Seq(None, Some(false)) do
    test(s"concurrent slots keep their own grammar, including after a length-limited response (prefix sharing ${sharing.fold("auto")(_ => "off")})") {
      assume(Fixtures.quantized.isDefined && Fixtures.hasCuda, "requires local Qwen3 and CUDA")
      import scala.concurrent.{Await, Future}
      import scala.concurrent.ExecutionContext.Implicits.global
      import scala.concurrent.duration.*
      import scala.util.Using
      val keys = Seq("city", "place")
      Using.resource(Engine.load("qwen3:0.6b", EngineOptions(prefixSharing = sharing, contextSize = 256, parallel = 2))) { engine =>
        def request(key: String, n: Int): CompletionRequest =
          val only = ujson.Obj("type" -> "object", "properties" -> ujson.Obj(key -> choice), "required" -> ujson.Arr(key))
          val messages = Seq(scallama.tokenizer.Message(scallama.tokenizer.Role.User, s"Give the city Paris in JSON, using the key $key."))
          CompletionRequest(Prompt.Chat(messages), SamplingParams.Greedy, maxTokens = n, grammar = Some(JsonGrammar.compile(only).ok))
        assertEquals(engine.complete(request(keys.head, 1))().ok.finish, FinishReason.Length)
        val together = keys.map(key => Future(engine.complete(request(key, 96))().ok))
        val results = Await.result(Future.sequence(together), 60.seconds)
        results.zip(keys).foreach { (result, key) =>
          assertEquals(result.finish, FinishReason.Stop, clues(key, result.text))
          assertEquals(ujson.read(result.text), ujson.Obj(key -> "Paris"))
        }
      }
    }

  test("a named tool_choice with a string function and parallel_tool_calls:false is a refusal, not a throw") {
    val badTool = ujson.Obj("type" -> "function", "function" -> ujson.Str("locate"))
    val selection = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "locate"))
    val result = parse("tools" -> ujson.Arr(badTool), "tool_choice" -> selection, "parallel_tool_calls" -> ujson.False)
    val refusal = result.left.getOrElse(fail(s"expected a refusal, got $result"))
    assertEquals(refusal.status, 400)
  }
