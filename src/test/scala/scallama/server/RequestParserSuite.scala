package scallama.server

import scallama.{Prompt, StrictToolFormat}
import scallama.tokenizer.{ChatTemplate, Role}
import java.nio.charset.StandardCharsets.UTF_8

/** The request fields the OpenAI parser reads beside sampling: the token limits, which are a
  * positive whole number or a refusal naming the field, and the model name, which one loaded
  * model ignores and a secondary encoder makes a choice.
  */
class RequestParserSuite extends munit.FunSuite:
  private val parser = RequestParser("fixture", true, false, false)

  private def request(chat: Boolean, values: Seq[(String, ujson.Value)]): Array[Byte] =
    val body = ujson.Obj()
    if chat then body("messages") = ujson.Arr(ujson.Obj("role" -> "user", "content" -> "hi"))
    else body("prompt") = "hi"
    for (name, value) <- values do body(name) = value
    body.render().getBytes(UTF_8)

  private def ask(chat: Boolean, values: (String, ujson.Value)*): Either[Refusal, Parsed] =
    parser.parse(request(chat, values), chat)

  test("a token limit is a positive whole number, and the refusal names the field"):
    for
      field <- Seq("max_tokens", "max_completion_tokens")
      value <- Seq(ujson.Num(0), ujson.Num(-1), ujson.Num(1.5), ujson.Num(1e20))
      chat  <- Seq(true, false)
    do
      ask(chat, field -> value) match
        case Left(Refusal(400, "invalid_request", message)) =>
          assert(message.contains(s"'$field'"), message)
          assert(message.contains("1 to 2147483647"), message)
        case other => fail(s"$field=$value chat=$chat: expected a 400 invalid_request, got $other")

  test("a whole positive token limit is taken, and max_completion_tokens has precedence"):
    assertEquals(ask(true, "max_tokens" -> ujson.Num(7)).map(_.request.maxTokens), Right(7))
    assertEquals(ask(true, "max_tokens" -> ujson.Num(7.0)).map(_.request.maxTokens), Right(7))
    assertEquals(ask(true, "max_completion_tokens" -> ujson.Num(3)).map(_.request.maxTokens), Right(3))
    assertEquals(ask(true, "max_tokens" -> ujson.Num(7), "max_completion_tokens" -> ujson.Num(3)).map(_.request.maxTokens), Right(3))
    assertEquals(ask(true, "max_tokens" -> ujson.Num(2147483647)).map(_.request.maxTokens), Right(Int.MaxValue))
    assertEquals(ask(true).map(_.request.maxTokens), Right(Int.MaxValue))
    assert(ask(true, "max_tokens" -> ujson.Num(-1), "max_completion_tokens" -> ujson.Num(3)).isLeft, "an invalid max_tokens was passed over")

  test("a developer message is an instruction message the parser keeps as developer"):
    val body = """{"messages":[{"role":"developer","content":"Be brief"},{"role":"user","content":"Hi"}]}"""
    parser.parse(body.getBytes(UTF_8), chat = true).map(_.request.prompt) match
      case Right(Prompt.Chat(messages, _, _, _, _)) =>
        assertEquals(messages.map(_.role), Seq(Role.Developer, Role.User))
        assertEquals(messages.head.content, "Be brief")
      case other => fail(s"expected a chat prompt, got $other")

  test("with one model loaded, both completion routes ignore the model name"):
    for
      name <- Seq("absent", "another:latest", "fixture", "fixture:latest")
      chat <- Seq(true, false)
    do assert(ask(chat, "model" -> ujson.Str(name)).isRight, s"model=$name chat=$chat was refused")

  test("a secondary encoder makes the supplied model name a choice"):
    val dual = RequestParser("fixture", false, false, false, checkModel = true)
    for chat <- Seq(true, false) do
      assertEquals(dual.parse(request(chat, Seq("model" -> ujson.Str("absent"))), chat).left.toOption.map(_.status), Some(404))
      assert(dual.parse(request(chat, Seq("model" -> ujson.Str("fixture:latest"))), chat).isRight)

  /** Whether `generated` repeats a call the history made twice back to back with `historical`
    * arguments, which is when a guard stands: `None` where the history gives no guard.
    */
  private def repeats(parameters: String, historical: String, generated: String): Either[Refusal, Option[Boolean]] =
    val body = s"""{
      "messages":[
        {"role":"user","content":"Look it up"},
        {"role":"assistant","tool_calls":[{"id":"a","function":{"name":"lookup","arguments":$historical}}]},
        {"role":"tool","tool_call_id":"a","content":"Found"},
        {"role":"assistant","tool_calls":[{"id":"b","function":{"name":"lookup","arguments":$historical}}]},
        {"role":"tool","tool_call_id":"b","content":"Found"}
      ],
      "tools":[{"type":"function","function":{"name":"lookup","parameters":$parameters}}]
    }"""
    parser.parse(body.getBytes(UTF_8), chat = true).map { parsed =>
      IdenticalCall.guarded(parsed.request).map(guard => IdenticalCall.isRepeat(guard, "lookup", generated))
    }

  test("non-object tool properties do not crash repeat checking"):
    val parameters = """{"type":"object","properties":"city"}"""
    val arguments = """{"city":"Rome"}"""
    // Such a schema is refused before any repeat is looked for; a proper one gives the guard.
    assertEquals(repeats(parameters, arguments, arguments).left.map(r => r.status -> r.message),
      Left(400 -> "tool 'lookup': parameters.properties must be an object"))
    assertEquals(repeats("""{"type":"object","properties":{"city":{"type":"string"}}}""", arguments, arguments).toOption, Some(Some(true)))

  test("a historical assistant call requires JSON object arguments"):
    for args <- Seq("""["Paris"]""", "123", "\"Paris\"", "null", "true") do
      val encoded = s"""{"messages":[{"role":"user","content":"hi"},
        {"role":"assistant","tool_calls":[{"id":"a","function":{"name":"lookup","arguments":${ujson.Str(args).render()}}}]}]}"""
      parser.parse(encoded.getBytes(UTF_8), chat = true) match
        case Left(Refusal(400, "invalid_request", message)) =>
          assert(message.contains("messages[1].tool_calls[0].function.arguments") && message.contains("object"), message)
        case other => fail(s"expected a 400 for encoded arguments=$args, got $other")
    val absent = """{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"lookup","arguments":null}}]}]}"""
    assert(parser.parse(absent.getBytes(UTF_8), chat = true).isRight, "a null stands for no arguments, as a missing key does")
    for args <- Seq("""["Paris"]""", "123", "true") do
      val direct = s"""{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"lookup","arguments":$args}}]}]}"""
      parser.parse(direct.getBytes(UTF_8), chat = true) match
        case Left(Refusal(400, "invalid_request", message)) =>
          assert(message.contains("messages[0].tool_calls[0].function.arguments") && message.contains("object"), message)
        case other => fail(s"expected a 400 for direct arguments=$args, got $other")
    val valid = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "assistant", "tool_calls" -> ujson.Arr(
      ujson.Obj("function" -> ujson.Obj("name" -> "lookup", "arguments" -> """{"city":"Paris"}""")))))).render()
    val parsed = parser.parse(valid.getBytes(UTF_8), chat = true)
    assert(parsed.isRight, parsed)

  test("an outer name does not rescue a malformed function wrapper"):
    val gemma = RequestParser("fixture", true, false, false, toolFormat = StrictToolFormat.Gemma)
    val tool = ujson.Obj("type" -> "function", "function" -> "locate", "name" -> "locate")
    val body = request(true, Seq("tools" -> ujson.Arr(tool)))
    assertEquals(gemma.parse(body, chat = true).left.toOption.map(_.status), Some(400))

  test("a tool schema may declare a property named required"):
    val tool = ujson.read("""{"type":"function","function":{"name":"create_task","parameters":{
      "type":"object","properties":{"required":{"type":"boolean"}},"required":["required"]
    }}}""")
    val parsed = ask(true, "tools" -> ujson.Arr(tool))
    assert(parsed.isRight, parsed)

  for required <- Seq("\"x\"", "[1]") do
    test(s"Gemma 4 refuses or renders nested array items with required=$required"):
      val tool = ujson.read(s"""{"type":"function","function":{"name":"f","parameters":{
        "type":"object","properties":{"p":{"type":"object","extra":{"type":"array","items":{"required":$required}}}}
      }}}""")
      val gemma = RequestParser("fixture", true, false, false, toolFormat = StrictToolFormat.Gemma)
      val body = request(true, Seq("tools" -> ujson.Arr(tool)))
      gemma.parse(body, chat = true).map(_.request.prompt) match
        case Left(refusal) => assertEquals(refusal.status, 400)
        case Right(chat: Prompt.Chat) =>
          assert(ChatTemplate.Gemma4.render(chat.messages, chat.thinking, chat.tools).nonEmpty)
        case Right(_) => fail("expected a chat prompt")

  test("overflowing history arguments cannot suppress a finite call"):
    val parameters = """{"type":"object","properties":{"x":{"type":"number"}}}"""
    // Two calls with a number beyond a double are no loop, so no guard stands; finite ones are.
    assertEquals(repeats(parameters, """{"x":1e999}""", """{"x":1}""").toOption, Some(None))
    assertEquals(repeats(parameters, """{"x":1}""", """{"x":1}""").toOption, Some(Some(true)))

  private def askRaw(fields: String): Either[Refusal, Parsed] =
    parser.parse(s"""{"messages":[{"role":"user","content":"hi"}],$fields}""".getBytes(UTF_8), chat = true)

  private def refusedRaw(fields: String, said: String): Unit = askRaw(fields) match
    case Left(Refusal(400, "invalid_request", message)) => assert(message.contains(said), message)
    case other                                          => fail(s"expected a 400 invalid_request, got $other")

  test("cache_salt is read, and a request without it has the empty salt") {
    val salted = ask(chat = false, "cache_salt" -> ujson.Str("team-a")).toOption.get
    assertEquals(salted.request.cacheSalt, "team-a")
    val plain = ask(chat = false).toOption.get
    assertEquals(plain.request.cacheSalt, "")
  }

  test("a cache_salt that is not a string is refused with 400") {
    for value <- Seq(ujson.Num(7), ujson.Arr(1), ujson.Obj("a" -> 1), ujson.True) do
      ask(chat = false, "cache_salt" -> value) match
        case Left(Refusal(400, "invalid_request", message)) if message.contains("cache_salt") => ()
        case other => fail(s"expected a 400 naming cache_salt for $value, got $other")
  }

  test("a temperature or top-p that is not finite and in range is refused, as is a negative top-k"):
    refusedRaw(""""temperature":-1""", "'temperature' must be a finite number at or above 0 that a 32-bit float holds (about 1.4e-45 to 3.4e38)")
    refusedRaw(""""temperature":1e400""", "'temperature' must be a finite number at or above 0 that a 32-bit float holds (about 1.4e-45 to 3.4e38)")
    refusedRaw(""""temperature":1e39""", "'temperature' must be a finite number at or above 0 that a 32-bit float holds (about 1.4e-45 to 3.4e38)")
    refusedRaw(""""top_p":-1""", "'top_p' must be a finite number from 0 to 1 that a 32-bit float holds")
    refusedRaw(""""top_p":1.5""", "'top_p' must be a finite number from 0 to 1 that a 32-bit float holds")
    refusedRaw(""""top_k":-1""", "'top_k' must be a whole number from 0 to 2147483647")

  test("the values are checked before they are narrowed to the sampler's float and integer"):
    refusedRaw(""""top_k":-0.5""", "'top_k' must be a whole number from 0 to 2147483647")
    refusedRaw(""""top_k":1.5""", "'top_k' must be a whole number from 0 to 2147483647")
    refusedRaw(""""top_k":1e20""", "'top_k' must be a whole number from 0 to 2147483647")
    refusedRaw(""""top_p":1.0000001""", "'top_p' must be a finite number from 0 to 1 that a 32-bit float holds")
    refusedRaw(""""top_p":1e-50""", "'top_p' must be a finite number from 0 to 1 that a 32-bit float holds")
    refusedRaw(""""temperature":1e-50""", "'temperature' must be a finite number at or above 0 that a 32-bit float holds (about 1.4e-45 to 3.4e38)")

  test("a seed with a fraction or beyond a 64-bit integer is refused, not changed to another seed"):
    refusedRaw(""""seed":1.5""", "'seed' must be a whole number that a 64-bit integer holds")
    refusedRaw(""""seed":1e20""", "'seed' must be a whole number that a 64-bit integer holds")
    assertEquals(askRaw(""""seed":-7.0""").map(_.request.sampling.seed), Right(Some(-7L)))

  test("the server takes a temperature up to 2, as OpenAI's API does, and refuses one above"):
    assertEquals(askRaw(""""temperature":2""").map(_.request.sampling.temperature), Right(2f))
    refusedRaw(""""temperature":2.01""", "'temperature' must be from 0 to 2")
    refusedRaw(""""temperature":99""", "'temperature' must be from 0 to 2")

  test("zero temperature, zero top-k and zero top-p keep their meanings"):
    assertEquals(askRaw(""""temperature":0,"top_k":0""").map(_.request.sampling.temperature), Right(0f))
    assertEquals(askRaw(""""temperature":0,"top_k":0""").map(_.request.sampling.topK), Right(0))
    assertEquals(askRaw(""""top_p":0""").map(_.request.sampling.topP), Right(0f))
    assertEquals(askRaw(""""top_k":3.0""").map(_.request.sampling.topK), Right(3))
    assertEquals(askRaw(""""top_p":1""").map(_.request.sampling.topP), Right(1f))
    assertEquals(askRaw(""""stream":false""").map(_.request.sampling.temperature), Right(scallama.sampling.SamplingParams().temperature))

  test("a top-p of zero with a positive temperature keeps the likeliest token"):
    val distribution = scallama.sampling.Sampler(
      scallama.sampling.SamplingParams(temperature = 1f, topK = 0, topP = 0f),
    ).distribution(Array(1f, 5f, 3f))
    assertEquals(distribution.tokens.toSeq, Seq(1))
    assertEquals(distribution.probs.toSeq, Seq(1.0))
