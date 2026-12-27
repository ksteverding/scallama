package scallama.tokenizer

import scallama.tokenizer.templates.Mistral
import Mistral.Generation.*

class MistralHistorySuite extends munit.FunSuite:
  private val user = Message(Role.User, "Hi")
  private val tools = Seq(ujson.Obj("name" -> "f"))
  private val template = Mistral(V7)

  test("a system message alone cannot carry tool declarations"):
    val messages = Seq(Message(Role.System, "Look up the answer"))
    assert(template.unfit(messages, tools).exists(_.contains("user")))
    assertEquals(template.unfit(messages, Nil), None)
    assertEquals(template.unfit(messages :+ user, tools), None)

  test("pictures of results that come in another order than their calls keep to their own results"):
    val calls = Seq("a", "b").map(id => ToolCall("f", ujson.Obj(), Some(id)))
    def result(id: String, picture: Byte) = Message(Role.Tool, s"$id:${Message.MediaMark}", media = Seq(Media.Image(Array(picture))), toolCallId = Some(id))
    val history = Seq(user, Message(Role.Assistant, "", calls), result("b", 2), result("a", 1))
    val shown = template.render(history, false)
    assert(shown.indexOf("a:") < shown.indexOf("b:"), shown)
    assertEquals(template.mediaInOrder(history).collect { case Media.Image(file) => file.head.toInt }, Seq(1, 2))

  test("assistant text after a call stays after it in a grouped turn"):
    val first = Message(Role.Assistant, "Before", Seq(ToolCall("f", ujson.Obj())))
    val next = Message(Role.Assistant, "After", Seq(ToolCall("g", ujson.Obj())))
    val history = Seq(user, first, next, Message(Role.Tool, "ok"))
    assertEquals(template.render(history, false),
      "[INST]Hi[/INST]Before[TOOL_CALLS]f[ARGS]{}After[TOOL_CALLS]g[ARGS]{}</s>[TOOL_RESULTS]ok[/TOOL_RESULTS]")

  for generation <- Seq(V1, V3) do
    test(s"$generation preserves blank lines around empty user messages"):
      val turns = Seq(user, Message(Role.User, ""), user)
      assertEquals(Mistral(generation).render(turns, false), Mistral(generation).render(Seq(Message(Role.User, "Hi\n\n\n\nHi")), false))

  test("the GGUF template can declare tools after a system message with no user"):
    val own = MistralToolSuite.source + "{{- tools_definition }}"
    val gguf = ChatTemplate.select("mistral3", MistralToolSuite.controls.contains, Some(own)).get
    val system = Seq(Message(Role.System, "Look"))
    assertEquals(gguf.unfit(system, tools), None)
    assert(gguf.render(system, false, tools).startsWith("[SYSTEM_PROMPT]Look[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"))
    val history = Seq(user, Message(Role.Assistant, "", Seq(ToolCall("f", ujson.Obj()))), Message(Role.Assistant, "After"), user)
    assert(gguf.render(history, false).contains("[TOOL_CALLS]f[ARGS]{}</s>After</s>"))

  test("the effort limit of NemoChonk does not apply to another Mistral template"):
    val parser = scallama.server.RequestParser("test", true, false, false, toolFormat = scallama.StrictToolFormat.from(template))
    val request = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Hi")), "reasoning_effort" -> "medium")
    assert(parser.parse(request, chat = true).isRight)
