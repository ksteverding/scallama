package scallama.tokenizer

import scala.util.Using
import templates.Inkling2

/** Inkling 2's chat format against the model's own template: the text of a conversation is
  * what the template that the model file carries gives for it
  * (`src/test/resources/inkling2/chat-reference.json`, written by
  * `tools/measure/inkling2_reference.py`).
  */
class Inkling2TemplateSuite extends munit.FunSuite:
  private lazy val cases: Seq[(String, ujson.Value)] =
    val text = Using.resource(getClass.getResourceAsStream("/inkling2/chat-reference.json"))(in => String(in.readAllBytes(), "UTF-8"))
    BoundedJson.read(text, 32).fold(problem => fail(s"the reference is not read: $problem"), identity)("cases").obj.toSeq

  private def message(m: ujson.Value): Message =
    val calls = m.obj.get("tool_calls").toSeq.flatMap(_.arr).map(call => ToolCall(call("function")("name").str, call("function")("arguments")))
    Message(Role.parse(m("role").str).getOrElse(fail(s"a role the engine does not know: ${m("role")}")), m("content").str, calls, m.obj.get("reasoning_content").map(_.str))

  /** Whether the engine reasons, and with which template, where the model's own template is given
    * `effort`; none where the engine has no such effort (`minimal`, which is `low` to it).
    */
  private def asked(effort: Option[String]): Option[(Boolean, ChatTemplate)] = effort match
    case None            => Some(true -> Inkling2())
    case Some("none")    => Some(false -> Inkling2())
    case Some("minimal") => None
    case Some(tag)       => ReasoningEffort.parse(tag).toOption.map(level => true -> Inkling2().withEffort(Some(level)))

  private def rendered(entry: ujson.Value, thinking: Boolean, template: ChatTemplate): PromptText =
    template.renderParts(entry("messages").arr.toSeq.map(message), thinking, entry.obj.get("tools").toSeq.flatMap(_.arr))

  test("a conversation is written as the model's own template writes it") {
    val compared = for (name, entry) <- cases; (thinking, template) <- asked(entry.obj.get("effort").map(_.str)) yield
      val (found, wanted) = (rendered(entry, thinking, template).text, entry("text").str)
      val at = found.zip(wanted).indexWhere(_ != _) match
        case -1 => Math.min(found.length, wanted.length)
        case i  => i
      Option.when(found != wanted)(s"$name differs at character $at: ${found.slice(at - 30, at + 50)} | wanted ${wanted.slice(at - 30, at + 50)}")
    assert(compared.length >= 36, s"only ${compared.length} conversations compared")
    assert(compared.flatten.isEmpty, compared.flatten.mkString(s"\n${compared.flatten.length} of ${compared.length} conversations differ:\n", "\n", "\n"))
  }

  test("what a caller wrote stays text where it spells a token of the format") {
    val entry = cases.toMap.apply("marks-as-text")
    val parts = rendered(entry, thinking = true, Inkling2()).parts
    val said  = entry("messages")(0)("content").str
    assert(said.contains(Inkling2.EndMessage) && parts.contains(PromptPart.Caller(said)))
    assert(!parts.exists { case PromptPart.Template(text) => text.contains("mean in a prompt"); case _ => false })
    // And in a call of the history, and in a tool's description.
    val call = rendered(cases.toMap.apply("call-values"), thinking = true, Inkling2()).parts
    assert(call.collect { case PromptPart.Caller(text) => text }.exists(_.contains(Inkling2.EndMessage)))
    assert(!call.collect { case PromptPart.Template(text) => text }.exists(_.contains("drei")))
  }

  test("the effort a request names is a number of the model's own, and none where the model is not to reason") {
    def stated(thinking: Boolean, effort: Option[String]) =
      val template = Inkling2().withEffort(effort.map(ReasoningEffort.parse(_).fold(why => fail(why), identity)))
      "level: ([0-9.]+)".r.findFirstMatchIn(template.render(Seq(Message(Role.User, "Hi")), thinking)).map(_.group(1))
    assertEquals(Seq("minimal", "low", "medium", "high", "xhigh", "max").map(e => stated(true, Some(e))), Seq("0.2", "0.2", "0.7", "0.9", "0.99", "0.99").map(Some(_)))
    assertEquals((stated(true, None), stated(false, Some("high")), Inkling2().defaultEffort), (Some("0.9"), Some("0"), Some(ReasoningEffort.High)))
  }

  test("each picture and each stretch of words around it is a message of its own") {
    val mark    = Message.MediaMark
    val picture = Media.Image(Array.emptyByteArray)
    def asked(messages: Message*) =
      val parts = Inkling2().renderParts(messages, thinking = true, Nil).parts
      // The engine puts the tokens of `imageMarkers` around a picture's rows.
      val Markers(open, close) = Inkling2().imageMarkers.getOrElse(fail("no marks for a picture"))
      parts.map { case PromptPart.MediaSlot => s"${open}ROWS$close"; case part => part.content }.mkString.stripPrefix("<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>")
    def words(text: String, by: String = Inkling2.User) = s"$by<|content_text|>$text<|end_message|>"
    def rows(by: String = Inkling2.User) = s"$by<|content_image|>ROWS<|end_message|>"
    assertEquals(asked(Message(Role.User, s"What is this?$mark", media = Seq(picture))), words("What is this?") + rows())
    assertEquals(asked(Message(Role.User, s"${mark}and$mark?", media = Seq(picture, picture))), rows() + words("and") + rows() + words("?"))
    assertEquals(asked(Message(Role.User, mark, media = Seq(picture))), rows())
    assertEquals(asked(Message(Role.User, s"a $mark in a text")), words(s"a $mark in a text"))
    val call   = Message(Role.Assistant, "", Seq(ToolCall("camera", ujson.Obj())))
    val result = Message(Role.Tool, s"Seen:$mark", media = Seq(picture))
    val from   = "<|message_tool|>camera"
    assert(asked(Message(Role.User, "Look."), call, result).endsWith(words("Seen:", from) + rows(from)))
    for role <- Seq(Role.System, Role.Assistant) do
      assert(Inkling2().unfit(Seq(Message(role, mark, media = Seq(picture)), Message(Role.User, "Hi")), Nil).exists(_.contains("of the user and of tools only")), role.toString)
  }

  test("the family has this format, with tools, and a call needs an object of arguments") {
    val chosen = ChatTemplate.select("inkling2_loop", _ => false, None)
    assertEquals(chosen, Some(Inkling2()))
    assert(chosen.exists(t => t.toolSyntax.isDefined && t.thinksUnasked && t.stops == Seq(Inkling2.EndTurn)))
    val wrong = Seq(Message(Role.User, "Go."), Message(Role.Assistant, "", Seq(ToolCall("clock", ujson.Str("now")))))
    assertEquals(Inkling2().unfit(wrong, Nil), Some("an Inkling 2 tool call needs an arguments object"))
  }
