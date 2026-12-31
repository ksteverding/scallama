package scallama.server

import java.nio.charset.StandardCharsets.UTF_8

class NullModelSuite extends munit.FunSuite:
  private val parser = RequestParser("decoder", false, false, false, checkModel = true)
  private val caps = AgentHistory.Capabilities(images = false, commentary = false)
  private def messages = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "hi")))

  private def check(body: ujson.Obj)(read: Array[Byte] => Either[HttpError, Parsed]): Unit =
    def parse() = read(body.render().getBytes(UTF_8))
    val omitted = parse()
    assert(omitted.isRight, omitted)
    body("model") = "null"
    assertEquals(parse().left.toOption.map(r => r.status -> r.code), Some(404 -> "model_not_found"))
    body("model") = ujson.Null
    assertEquals(parse(), omitted)

  test("with an encoder, a null model in a plain completion counts as absent"):
    check(ujson.Obj("prompt" -> "hi"))(parser.parse(_, chat = false))

  test("with an encoder, a null model in a chat completion counts as absent"):
    check(messages)(parser.parse(_, chat = true))

  test("with an encoder, a null model in Messages counts as absent"):
    check(messages)(body => MessagesRequest.parse(body, parser, caps).map(_.parsed))

  test("with an encoder, a null model in Responses counts as absent"):
    check(ujson.Obj("input" -> "hi"))(body => ResponsesRequest.parse(body, parser, caps).map(_.parsed))
