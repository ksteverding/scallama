package scallama.server

import java.nio.charset.StandardCharsets.UTF_8

/** A request that nests deeper than the grammar's schema bound is an invalid request: the
  * request thread's stack is not the parser's to exhaust.
  */
class RequestParserDepthSuite extends munit.FunSuite:
  private val parser = RequestParser("test", true, false, false)
  private val depth  = 8_000

  /** A JSON value nested `depth` objects deep, each under an empty key so the path stays short. */
  private def nestedObjects: String = """{"":""" * depth + "null" + "}" * depth

  private def refused(body: String): Unit =
    parser.parse(body.getBytes(UTF_8), chat = true) match
      case Left(HttpError(400, "invalid_request", message)) => assert(message.contains("depth"), message)
      case other                                          => fail(s"expected a 400 invalid_request, got $other")

  test("a tool schema nested thousands deep is refused with a 400, not a broken stack"):
    val body = s"""{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":$nestedObjects}}]}"""
    refused(body)

  test("tool content nested thousands deep is refused with a 400, not a broken stack"):
    val body = s"""{"messages":[{"role":"tool","content":$nestedObjects}]}"""
    refused(body)

  test("a tool choice nested thousands deep is refused with a 400, not a broken stack"):
    val body = s"""{"messages":[{"role":"user","content":"hi"}],"tool_choice":$nestedObjects}"""
    refused(body)

  test("each template document reports its field path at the configured depth") {
    val limits = scallama.ServingLimits.resolve().copy(jsonDepth = 8)
    val nested = "[" * 9 + "0" + "]" * 9
    val messages = """[{"role":"user","content":"hi"}]"""
    def history(args: String) =
      s"""{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":$args}}]}]}"""
    val completion = Vector(
      s"""{"messages":$messages,"tools":[{"name":"f","parameters":$nested}]}""" -> "parameters",
      s"""{"messages":[{"role":"tool","content":$nested}]}""" -> "content",
      history(nested) -> "arguments", history(ujson.Str(nested).render()) -> "arguments",
      s"""{"messages":$messages,"response_format":{"schema":$nested}}""" -> "schema")
    scallama.Preparation.during(limits, 0) {
      completion.foreach { (body, field) =>
        val error = parser.parse(body.getBytes(UTF_8), chat = true).left.toOption.get
        assertEquals(error.status, 400)
        assert(error.message.contains(field) && error.message.contains("depth of 8"), error)
      }
      for field <- Seq("state", "instructions", "criteria") do
        val value = if field == "state" then s"""{"state":$nested}"""
          else s"""{"questions":{"q":{"$field":$nested}}}"""
        val error = RequestParser.document(value).left.toOption.get
        assertEquals(error.status, 400)
        assert(error.message.contains(field) && error.message.contains("depth of 8"), error)
      assert(RequestParser.document("[" * 8 + "0" + "]" * 8).isRight)
    }
  }

  test("unknown parts give the part path before an earlier attachment is decoded") {
    val media = RequestParser("media", true, true, true)
    for role <- Seq("user", "tool") do
      val parts = """[{"type":"image_url","image_url":"data:image/png;base64,?"},{"type":"mystery"}]"""
      val body = s"""{"messages":[{"role":"$role","content":$parts}]}"""
      val refusal = media.parse(body.getBytes(UTF_8), chat = true).left.toOption.get
      assertEquals(refusal.status, 400)
      assert(refusal.message.contains("messages[0].content[1]") && refusal.message.contains("mystery"), refusal)
    for result <- Seq("""[1,{"x":2}]""", """[{"type":"invoice","id":7}]""", """[{"type":"text","value":7}]""") do
      val body = s"""{"messages":[{"role":"tool","content":$result}]}"""
      assert(media.parse(body.getBytes(UTF_8), true).isRight, result)
  }

  test("video parts refuses every ignored control and requires one question and video") {
    val media = RequestParser("media", true, true, true)
    val turn = ujson.Obj("role" -> "user", "content" -> ujson.Arr(
      ujson.Obj("type" -> "input_video", "input_video" -> ujson.Obj("data" -> "AA==")), ujson.Obj("type" -> "text", "text" -> "?")))
    def body = ujson.Obj("messages" -> ujson.Arr(turn), "video_parts" -> true)
    def parse(obj: ujson.Value) = media.parse(obj.render().getBytes(UTF_8), true)
    assert(parse(body).exists(_.parts))
    val defaults = body
    defaults("n") = 1
    defaults("logprobs") = false
    assert(parse(defaults).exists(_.parts))
    val controls = ujson.read("""{"stream":true,"tools":[{"name":"call"}],"tool_choice":"required","modalities":["audio"],"temperature":0,"top_p":1,"seed":1,"stop":["end"],"max_tokens":7,"cache_salt":"client","response_format":{"type":"text"},"think":true,"logprobs":true,"n":2}""")
    for (key, value) <- controls.obj do
      val request = body
      request(key) = value
      assert(parse(request).left.exists(e => e.status == 400 && e.message.contains(key)), key)
    turn("content").arr.remove(1)
    assert(parse(body).left.exists(_.message.contains("question")))
  }
