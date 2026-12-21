package scallama.server

import scallama.Prompt
import scallama.tokenizer.{ChatTemplate, Role}
import java.nio.charset.StandardCharsets.UTF_8

class ParallelToolHistorySuite extends munit.FunSuite:
  private def call(name: String, id: String*) =
    val c = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name, "arguments" -> "{}"))
    id.headOption.foreach(value => c("id") = value)
    c

  private def result(text: String, id: String*) =
    val r = ujson.Obj("role" -> "tool", "content" -> text)
    id.headOption.foreach(value => r("tool_call_id") = value)
    r

  private def assistant(calls: ujson.Value*) =
    ujson.Obj("role" -> "assistant", "tool_calls" -> ujson.Arr.from(calls))
  private val user = ujson.Obj("role" -> "user", "content" -> "Find both")

  private def parse(history: ujson.Value*) =
    val body = ujson.Obj("messages" -> ujson.Arr.from(user +: history))
    RequestParser("test", true, false, false).parse(body.render().getBytes(UTF_8), chat = true)
      .map(_.request.prompt.asInstanceOf[Prompt.Chat].messages)

  test("out-of-order results bind by call ID within each assistant turn") {
    val first = assistant(call("origin", "x"), call("destination", "y"))
    val again = assistant(call("temperature", "x"), call("temperature", "y"))
    val messages = parse(first, result("Rome", "y"), result("Dublin", "x"),
      user, again, result("warm", "y"), result("cool", "x")).toOption.get
    assertEquals(messages.map(_.role), Seq(Role.User, Role.Assistant, Role.Tool, Role.Tool,
      Role.User, Role.Assistant, Role.Tool, Role.Tool))
    assertEquals(messages.filter(_.role == Role.Tool).map(_.content), Seq("Dublin", "Rome", "cool", "warm"))
    val prompt = ChatTemplate.Gemma4.render(messages, false)
    assert(prompt.contains("response:origin{value:<|\"|>Dublin<|\"|>}"))
    assert(prompt.contains("response:destination{value:<|\"|>Rome<|\"|>}"))
  }

  test("ambiguous or incomplete parallel results are refused before streaming") {
    val batch = assistant(call("lookup", "a"), call("lookup", "b"))
    val validA = result("A", "a")
    val validB = result("B", "b")
    val invalid = Seq(Seq(batch), Seq(batch, validA), Seq(batch, validA, validA), Seq(batch, validA, result("C", "c")),
      Seq(batch, validB, validA, validB), Seq(batch, validA, result("B")),
      Seq(assistant(call("first", "a"), call("second", "a")), validA, validB),
      Seq(assistant(call("first", "a"), call("second")), validA, validB),
      Seq(assistant(call("first", ""), call("second", "b")), validA, validB))
    for history <- invalid do
      assertEquals(parse(history*).left.toOption.map(_.status), Some(400), history.toString)
  }

  test("a second assistant turn before the first call's result is refused, and a pending call is no answered one") {
    val first = assistant(call("origin", "a"))
    val second = assistant(call("destination", "b"))
    assertEquals(parse(first, second, result("Dublin", "a")).left.toOption.map(_.status), Some(400))
    // In order, the first call is answered and the second is not: calling it is no repeat.
    val messages = parse(first, result("Dublin", "a"), user, second, result("Rome", "b"), first).toOption.get
    val chat: Prompt.Chat = Prompt.Chat(messages)
    val looping = IdenticalCall.looping(chat)
    assertEquals(looping.map(_.name), Seq.empty[String])
    assert(!IdenticalCall.isRepeat(IdenticalCall.Guard(looping, chat.tools), "origin", "{}"), looping)
  }

  test("older histories without IDs still render in their original order") {
    val batch = assistant(call("lookup"), call("lookup"))
    val messages = parse(batch, result("one"), result("two")).toOption.get
    assertEquals(messages.filter(_.role == Role.Tool).map(_.content), Seq("one", "two"))
  }
