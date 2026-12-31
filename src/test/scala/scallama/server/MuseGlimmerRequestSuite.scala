package scallama.server

import java.nio.charset.StandardCharsets.UTF_8
import scallama.{MadeUpGguf, Prompt, PromptEncoder, StrictToolFormat}
import scallama.MadeUpGguf.Meta
import scallama.tokenizer.{Tokenizer, ToolChoice}
import scallama.tokenizer.templates.MuseGlimmer

class MuseGlimmerRequestSuite extends munit.FunSuite:
  private val template = MuseGlimmer.fromTemplate(None)
  private val parser = new RequestParser("muse-glimmer", supportsTools = true, supportsImages = false, supportsAudio = false,
    toolFormat = StrictToolFormat.Muse, defaultEffort = template.defaultEffort)
  private val tool = ujson.read("""{"type":"function","function":{"name":"get_weather","description":"Weather.","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}""")
  private val strict = ujson.read("""{"type":"function","function":{"name":"get_weather","description":"Weather.","strict":true,"parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}""")

  private val clock = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "get_time"))

  private def parse(tools: Seq[ujson.Value], extra: (String, ujson.Value)*): Either[HttpError, Parsed] =
    val fields = Seq("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Weather?"))) ++
      (if tools.nonEmpty then Seq("tools" -> ujson.Arr.from(tools)) else Nil) ++ extra
    parser.parse(ujson.write(ujson.Obj.from(fields)).getBytes(UTF_8), chat = true)

  private def render(extra: (String, ujson.Value)*): String =
    parse(Nil, extra*) match
      case Right(parsed) =>
        parsed.request.prompt match
          case chat: Prompt.Chat => template.withEffort(chat.reasoningEffort).render(chat.messages, chat.thinking, chat.tools)
          case other             => fail(s"unexpected prompt $other")
      case Left(refusal) => fail(refusal.message)

  test("a request without an effort renders the template's default xhigh strength") {
    assert(render().contains("Reasoning strength: 512."))
    assert(!render().contains("Reasoning strength: 32."))
  }

  test("think false and reasoning_effort none select the lowest strength, and explicit efforts map as stated") {
    assert(render("think" -> ujson.False).contains("Reasoning strength: 8."))
    assert(render("reasoning_effort" -> ujson.Str("none")).contains("Reasoning strength: 8."))
    for (level, strength) <- Seq("low" -> 8, "medium" -> 32, "high" -> 256, "xhigh" -> 512, "minimal" -> 8, "max" -> 512) do
      assert(render("reasoning_effort" -> ujson.Str(level)).contains(s"Reasoning strength: $strength."), level)
  }

  test("tool_choice auto is accepted and the chat prompt is a Muse Glimmer conversation") {
    val parsed = parse(Seq(tool)).fold(refusal => fail(refusal.message), identity)
    parsed.request.prompt match
      case chat: Prompt.Chat =>
        assertEquals(chat.tools, Seq(tool))
        assertEquals(chat.choice, ToolChoice.Auto)
      case other => fail(s"unexpected prompt $other")
  }

  private def request(result: Either[HttpError, Parsed]) = result.fold(refusal => fail(refusal.message), _.request)

  test("a strict tool holds the calls of a turn to one, or to several where the request allows them") {
    for (extra, several) <- Seq(Nil -> false, Seq("parallel_tool_calls" -> ujson.True) -> true, Seq("parallel_tool_calls" -> ujson.False) -> false) do
      val asked = request(parse(Seq(strict, clock), extra*))
      assertEquals(asked.coderTools.keySet, Set("get_weather", "get_time"))
      assertEquals(asked.parallelToolCalls, several)
      assert(!asked.oneCall)
    assert(request(parse(Seq(tool))).coderTools.isEmpty)
  }

  test("a strict tool that a call cannot spell is refused by name") {
    def named(name: String) = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name, "strict" -> true, "parameters" -> ujson.Obj("type" -> "object")))
    for name <- Seq("user", "two words") do
      val refusal = parse(Seq(named(name))).swap.getOrElse(fail(s"$name was accepted"))
      assertEquals(refusal.status, 400)
      assert(refusal.message.contains(name), refusal.message)
  }

  test("an answer schema stands beside the tools, and binds the names of the calls") {
    val schema = ujson.read("""{"type":"object","properties":{"rain":{"type":"boolean"}},"required":["rain"]}""")
    val format = "response_format" -> ujson.Obj("type" -> "json_schema", "json_schema" -> ujson.Obj("name" -> "answer", "schema" -> schema))
    val asked = request(parse(Seq(tool, clock), format))
    assertEquals(asked.coderTools.keySet, Set("get_weather", "get_time"))
    assertEquals(asked.jsonAnswer.flatMap(_.schema), Some(schema))
    assert(!asked.bareJson)
    assert(parse(Seq(tool), format, "tool_choice" -> ujson.Str("required")).isLeft)
  }

  test("a namespace among the tools of a chat request is refused, not offered as one function") {
    val namespace = ujson.Obj("type" -> "namespace", "name" -> "ns", "tools" -> ujson.Arr(tool))
    assertEquals(parse(Seq(tool, namespace)).left.map(_.message),
      Left("tools[1] is a namespace, which only the Responses API takes: offer its functions one by one"))
  }

  test("a demanded call names its function where only one is possible, and parallel_tool_calls false keeps one call") {
    def asked(result: Either[HttpError, Parsed]) = result.fold(refusal => fail(refusal.message), _.request)
    def choice(result: Either[HttpError, Parsed]) = asked(result).prompt match
      case chat: Prompt.Chat => chat.choice
      case other             => fail(s"unexpected prompt $other")
    val other = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "get_time"))
    val named = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "get_time"))
    assertEquals(choice(parse(Seq(tool), "tool_choice" -> ujson.Str("required"))), ToolChoice.Function("get_weather"))
    assertEquals(choice(parse(Seq(tool, other), "tool_choice" -> ujson.Str("required"))), ToolChoice.Required)
    assertEquals(choice(parse(Seq(tool, other), "tool_choice" -> named)), ToolChoice.Function("get_time"))
    for (parallel, one) <- Seq(ujson.False -> true, ujson.True -> false) do
      assertEquals(asked(parse(Seq(tool), "parallel_tool_calls" -> parallel)).oneCall, one)
    assertEquals(asked(parse(Seq(tool, other), "tool_choice" -> named)).oneCall, true)
  }

  test("the strict format of the 1.5 template is named and the 1.0 template has none") {
    val v15 = MuseGlimmer.fromTemplate(None)
    val v10 = MuseGlimmer.fromTemplate(Some("{% for m in messages %}{{ m.content }}{% endfor %}"))
    assertEquals(StrictToolFormat.from(v15), StrictToolFormat.Muse)
    assertEquals(StrictToolFormat.from(v10), StrictToolFormat.Unsupported)
  }

  test("the Muse Glimmer template stops on its turn token and the vocabulary's end token") {
    val tokens = Seq("<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>", "a")
    val metadata = Seq(
      "tokenizer.ggml.model" -> Meta.Str("gpt2"),
      "tokenizer.ggml.tokens" -> Meta.Strings(tokens),
      "tokenizer.ggml.token_type" -> Meta.Ints(Seq(3, 3, 3, 3, 3, 1)),
      "tokenizer.ggml.merges" -> Meta.Strings(Nil),
      "tokenizer.ggml.pre" -> Meta.Str("inkling2"),
      "tokenizer.ggml.bos_token_id" -> Meta.Num(0),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(4),
      "tokenizer.ggml.add_bos_token" -> Meta.Bool(true),
    )
    MadeUpGguf.withFile(metadata, Nil) { file =>
      val tok = Tokenizer.fromGguf(file)
      assertEquals(PromptEncoder.stopTokens(Some(MuseGlimmer.fromTemplate(None)), tok), Set(3, 4))
    }
  }
