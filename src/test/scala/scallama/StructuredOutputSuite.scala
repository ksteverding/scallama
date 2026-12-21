package scallama

import scallama.sampling.{ConstrainedSampler, GrammarVocabulary, JsonGrammar, Sampler, SamplingParams}
import scallama.server.RequestParser
import scallama.tokenizer.{Tokenizer, ToolChoice}
import Fixtures.ok
import java.nio.charset.StandardCharsets.UTF_8

class StructuredOutputSuite extends munit.FunSuite:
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
  }

  test("unsupported schema or output mode fails parsing before a stream starts") {
    def format(s: ujson.Value) = ujson.Obj("type" -> "json_schema", "json_schema" -> ujson.Obj("name" -> "location", "strict" -> true, "schema" -> s))
    assert(parse("response_format" -> format(schema), "stream" -> ujson.True).ok.request.grammar.isDefined)
    assert(parse("response_format" -> format(ujson.Obj("type" -> "string", "pattern" -> "[A-Z]"))).isLeft)
    assert(parse("response_format" -> format(schema), "stop" -> ujson.Str("Paris")).isLeft)
    assert(parse("response_format" -> format(schema), "modalities" -> ujson.Arr("text", "audio")).isLeft)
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
