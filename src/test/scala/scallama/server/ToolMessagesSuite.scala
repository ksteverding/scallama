package scallama.server

import scallama.{Prompt, StrictToolFormat}
import scallama.tokenizer.Role
import java.nio.charset.StandardCharsets.UTF_8

/** What a client is told about tools it described wrongly, and what it may send as the result of one. */
class ToolMessagesSuite extends munit.FunSuite:
  private val ask = ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Look up both cities."))
  private def tool(name: String) =
    ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name, "strict" -> true,
      "parameters" -> ujson.Obj("type" -> "object", "properties" -> ujson.Obj("city" -> ujson.Obj("type" -> "string")))))
  private def messagesOf(prompt: Prompt) = prompt match
    case Prompt.Chat(messages, _, _, _, _) => messages
    case other => fail(s"expected a chat prompt, got $other")

  private def parse(format: StrictToolFormat, tools: ujson.Arr, choice: String, parallel: Option[Boolean] = None) =
    val body = ujson.Obj("messages" -> ask, "tools" -> tools, "tool_choice" -> choice)
    parallel.foreach(b => body("parallel_tool_calls") = b)
    RequestParser("model", true, false, false, toolFormat = format).parse(body.render().getBytes(UTF_8), chat = true)

  test("required with several strict functions says that parallel_tool_calls is what is missing") {
    val said = parse(StrictToolFormat.QwenJson, ujson.Arr(tool("weather"), tool("time")), "required").left.toOption.get
    assertEquals(said.status, 400)
    assert(said.message.contains("needs parallel_tool_calls") && said.message.contains("tool_choice"), said.message)
    assert(!said.message.contains("template"), said.message)
  }

  test("a name that a template cannot constrain is named, with the rule") {
    val said = parse(StrictToolFormat.QwenJson, ujson.Arr(tool("get weather!")), "auto").left.toOption.get
    assertEquals(said.status, 400)
    assert(said.message.contains("'get weather!'") && said.message.contains("letters, digits"), said.message)
  }

  private def history(result: ujson.Value) =
    val call = ujson.Obj("id" -> "a", "type" -> "function", "function" -> ujson.Obj("name" -> "weather", "arguments" -> "{}"))
    val messages = ujson.Arr(
      ujson.Obj("role" -> "user", "content" -> "Weather?"),
      ujson.Obj("role" -> "assistant", "tool_calls" -> ujson.Arr(call)),
      ujson.Obj("role" -> "tool", "tool_call_id" -> "a", "content" -> result),
    )
    RequestParser("test", true, false, false).parse(ujson.Obj("messages" -> messages).render().getBytes(UTF_8), chat = true)
      .map(parsed => messagesOf(parsed.request.prompt).filter(_.role == Role.Tool).map(_.content))

  test("the result of a tool may be a JSON object or array, which the model reads as its text") {
    assertEquals(history(ujson.Obj("temp" -> 3, "unit" -> "C")), Right(Seq("""{"temp":3,"unit":"C"}""")))
    assertEquals(history(ujson.Arr(1, 2, 3)), Right(Seq("[1,2,3]")))
    assertEquals(history(ujson.Arr(ujson.Obj("temp" -> 3))), Right(Seq("""[{"temp":3}]""")))
  }

  test("JSON tool results preserve large integer digits") {
    val parser = RequestParser("test", true, false, false)
    for result <- Seq("""{"id":9007199254740993}""", """[{"id":9007199254740993}]""") do
      val body = s"""{"messages":[
        {"role":"user","content":"Find the record"},
        {"role":"assistant","tool_calls":[{"id":"a","function":{"name":"lookup","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"a","content":$result}
      ]}"""
      val content = parser.parse(body.getBytes(UTF_8), chat = true)
        .map(parsed => messagesOf(parsed.request.prompt).last.content)
      assertEquals(content, Right(result))
  }

  test("a result that is a string or a list of text parts is read as before") {
    assertEquals(history(ujson.Str("sunny")), Right(Seq("sunny")))
    assertEquals(history(ujson.Arr(ujson.Obj("type" -> "text", "text" -> "sunny"))), Right(Seq("sunny")))
    assert(history(ujson.Num(3)).isLeft)
  }
