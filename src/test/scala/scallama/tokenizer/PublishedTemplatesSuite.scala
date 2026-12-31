package scallama.tokenizer

import scala.io.Source
import scala.util.Using
import scallama.Fixtures.ok

/** Requests, the chat templates of some publishers and the prompts those templates write
  * (`tools/measure/template_reference.py`).
  */
private[tokenizer] object PublishedTemplates:
  private val recorded =
    Using.resource(Source.fromResource("published-templates.json", getClass.getClassLoader))(s => HistoryJson(s.mkString))

  final case class Request(messages: Seq[Message], tools: Seq[ujson.Value], thinking: Boolean, effort: Option[ReasoningEffort])

  final case class File(architecture: String, template: String, prompts: Seq[(String, String)]):
    val format: ChatTemplate = ChatTemplate.select(architecture, template.contains(_), Some(template)).get

    def render(request: Request): String =
      format.withEffort(request.effort).render(request.messages, request.thinking, request.tools)

  private def message(turn: ujson.Value): Message =
    val calls = turn.obj.get("tool_calls").toSeq.flatMap(_.arr).map(_("function")).map(f => ToolCall(f("name").str, f("arguments")))
    Message(Role.parse(turn("role").str).get, turn("content").str, calls, turn.obj.get("reasoning_content").map(_.str))

  val requests: Map[String, Request] = recorded("cases").obj.toMap.map { (name, r) =>
    name -> Request(r("messages").arr.toSeq.map(message), r.obj.get("tools").toSeq.flatMap(_.arr), r("thinking").bool,
      r.obj.get("effort").map(level => ReasoningEffort.parse(level.str).ok))
  }

  val files: Seq[(String, File)] = recorded("files").obj.toSeq.map { (name, f) =>
    name -> File(f("architecture").str, f("template").str, f("prompts").obj.toSeq.map((request, prompt) => request -> prompt.str))
  }

  /** Qwen3.8 Flash Next has the template of Qwen3.8 27B. */
  val flashNext: String = files.toMap.apply("Qwen3.8 27B").template

class PublishedTemplatesSuite extends munit.FunSuite:
  import PublishedTemplates.*

  private val inline = "past answer with a tag for thoughts"

  for (name, file) <- files do
    test(s"$name: the prompts are those of its own template") {
      for (request, prompt) <- file.prompts if !(name.startsWith("Qwen3.8") && request == inline) do
        assertEquals(file.render(requests(request)), prompt, request)
    }

  // Its template leaves them in the answer, behind an empty block. A client that sends no separate
  // field would show the model a form it has never written.
  test("Qwen3.8: thoughts that a client left in the text of an answer go into the block") {
    val file = files.toMap.apply("Qwen3.8 27B")
    val asked = requests(inline)
    val apart = asked.messages.map(m => if m.role == Role.Assistant then m.copy(content = "Hello.", reasoning = Some("A tag.")) else m)
    assertEquals(file.render(asked), file.render(asked.copy(messages = apart)))
    assert(file.render(asked).contains("<think>\nA tag.\n</think>\n\nHello.<|im_end|>"))
  }

  test("Qwen3.8 knows three efforts, and reasons at the highest unless told otherwise") {
    val file = files.toMap.apply("Qwen3.8 27B")
    val asked = requests("question")
    def stated(effort: Option[ReasoningEffort]) = file.render(asked.copy(effort = effort)).takeWhile(_ != '.')
    import ReasoningEffort.*
    for effort <- Seq(None, Some(High), Some(XHigh), Some(Max)) do
      assertEquals(stated(effort), "<|im_start|>system\nReasoning effort is set to xhigh")
    assertEquals(stated(Some(Low)), "<|im_start|>system\nReasoning effort is set to low")
    assert(!file.render(asked.copy(effort = Some(Medium))).contains("effort"))
    assert(!file.render(asked.copy(thinking = false)).contains("effort"))
    assertEquals(file.format.defaultEffort, Some(XHigh))
  }

  // Then the whole text up to the new results is still in the cache.
  test("after a call, the prompt goes on from the last prompt and what the model wrote") {
    val calls = Seq(ToolCall("clock", ujson.Obj()))
    val question = Message(Role.User, "What time is it?")
    val written = Seq("I look.\n</think>\n\n" -> Message(Role.Assistant, "", calls, Some("I look.")),
      "\n</think>\n\n" -> Message(Role.Assistant, "", calls), "Hm.\n</think>\n\nA moment.\n\n" -> Message(Role.Assistant, "A moment.", calls, Some("Hm.")))
    val call = "<tool_call>\n<function=clock>\n</function>\n</tool_call><|im_end|>\n"
    for (name, file) <- files if Seq("Qwen3.5", "Qwen3.6", "Qwen3.8", "Ornith").exists(name.startsWith); (text, answer) <- written do
      val before = file.format.render(Seq(question), thinking = true, requests("steps with tools").tools)
      val after = file.format.render(Seq(question, answer, Message(Role.Tool, "12:30")), thinking = true, requests("steps with tools").tools)
      assert(after.startsWith(before + text + call), s"$name: $after")
  }

  // The same holds from one question to the next for the models that keep the thoughts of all answers.
  test("Qwen3.8 and Ornith go on from the last answer when the next question comes") {
    val asked = Seq(Message(Role.User, "Hi"))
    val answer = Message(Role.Assistant, "Hello.", reasoning = Some("Greet."))
    for (name, file) <- files if Seq("Qwen3.8", "Ornith").exists(name.startsWith) do
      val before = file.format.render(asked, thinking = true)
      val after = file.format.render(asked :+ answer :+ Message(Role.User, "Again"), thinking = true)
      assert(after.startsWith(before + "Greet.\n</think>\n\nHello.<|im_end|>\n"), s"$name: $after")
  }
