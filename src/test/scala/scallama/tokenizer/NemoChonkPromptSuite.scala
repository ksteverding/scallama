package scallama.tokenizer

import scala.io.Source
import scala.util.Using
import scallama.{MadeUpGguf, Prompt, PromptEncoder}
import scallama.Fixtures.ok
import scallama.sampling.JsonGrammar

/** Reference text from the publisher's Jinja template, with tojson writing json.dumps
  * in insertion order and ensure_ascii=False. The IDs use the pattern and byte ranks of
  * tekken.json v15. Only the GGUF entries and merges needed here travel with the suite.
  */
object NemoChonkPromptSuite:
  private val reference = Using.resource(Source.fromResource("nemochonk/prompts.json"))(s => HistoryJson(s.mkString))

  // A decoder from another family has to identify the format from its own template.
  private[scallama] val source =
    "[SYSTEM_PROMPT]{{ system }}[/SYSTEM_PROMPT][AVAILABLE_TOOLS]{{ tools }}[/AVAILABLE_TOOLS]" +
      "[MODEL_SETTINGS]{{ reasoning_effort }}[/MODEL_SETTINGS][INST]{{ user }}[/INST]" +
      "[THINK]{{ reasoning_content }}[/THINK][TOOL_CALLS]{{ call.function.name }}[ARGS]{{ args }}" +
      "[TOOL_RESULTS]{{ result }}[/TOOL_RESULTS]"

  // The small vocabulary has consecutive indices. Recover the original IDs for comparison.
  private val entries = reference("tokens").obj.toVector
  private val ids = entries.map(_._1.toInt)
  private[tokenizer] lazy val tokenizer =
    import MadeUpGguf.Meta.*
    MadeUpGguf.withFile(Seq(
      "tokenizer.ggml.model" -> Str("gpt2"), "tokenizer.ggml.pre" -> Str("tekken-num3"),
      "tokenizer.ggml.tokens" -> Strings(entries.map(_._2.str)),
      "tokenizer.ggml.token_type" -> Ints(ids.map(id => if id < 1000 then 3 else 1)),
      "tokenizer.ggml.merges" -> Strings(reference("merges").arr.toSeq.map(_.str)),
      "tokenizer.ggml.bos_token_id" -> Num(ids.indexOf(1)), "tokenizer.ggml.eos_token_id" -> Num(ids.indexOf(2)),
      "tokenizer.ggml.add_bos_token" -> Bool(true),
    ), Nil)(Tokenizer.fromGguf)

  private lazy val template = ChatTemplate.select("nemochonk", tokenizer.specialToken(_).isDefined).get
  private[tokenizer] lazy val encoder = PromptEncoder("nemochonk", tokenizer, Some(template), None, None, false, 0)

  private[scallama] val examples = reference("cases").obj.toVector

  private def message(m: ujson.Value): Message =
    val calls = m.obj.get("tool_calls").toSeq.flatMap(_.arr).map { call =>
      val function = call("function")
      ToolCall(function("name").str, function("arguments"), id = call.obj.get("id").map(_.str))
    }
    Message(Role.parse(m("role").str).get, m("content").str, calls, m.obj.get("reasoning_content").map(_.str),
      toolCallId = m.obj.get("tool_call_id").map(_.str))

  private[scallama] def prompts(encoder: PromptEncoder, template: ChatTemplate, name: String, entry: ujson.Value): Seq[(Boolean, Vector[Int])] =
    val messages = entry("messages").arr.toSeq.map(message)
    val tools = entry.obj.get("tools").toSeq.flatMap(_.arr)
    val effort = entry.obj.get("reasoning_effort").map(e => ReasoningEffort.parse(e.str).ok)
    val schema = entry.obj.get("json_schema").map(s => JsonGrammar.compile(s).ok)
    // This template has no switch for thinking. In particular, neither setting opens a thought.
    for thinking <- Seq(false, true) yield
      val chat = Prompt.Chat(messages, thinking, tools, reasoningEffort = effort)
      // The publisher renders this history without the tools. Admission checks it separately.
      val prompt = if name == "no user" then encoder.encodeText(template.renderParts(messages, thinking, tools))
        else encoder.encode(chat, autoTools = false, schema).ok
      thinking -> prompt.inputs.toVector.map(_.fold(identity)((_, _) => sys.error("unexpected media")))

class NemoChonkPromptSuite extends munit.FunSuite:
  import NemoChonkPromptSuite.*

  test("NemoChonk puts its default effort before the first instruction"):
    assertEquals(template.render(Seq(Message(Role.User, "Hi")), thinking = true),
      """[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST]""")

  for (name, entry) <- examples do test(s"$name matches the publisher's template and Tekken IDs") {
    for (thinking, encoded) <- prompts(encoder, template, name, entry) do
      assertEquals(tokenizer.decode(encoded), entry("text").str, thinking)
      assertEquals(encoded.map(ids), entry("ids").arr.toVector.map(_.num.toInt), thinking)
  }

  test("an answer without thoughts does not end in spaces, and one with thoughts is left as it is"):
    def answered(answers: Message*) = template.render(Message(Role.User, "Hi ") +: answers :+ Message(Role.User, "Bye"), thinking = true)
      .split("\\[INST\\]Hi \\[/INST\\]").last.split("</s>").head
    assertEquals(answered(Message(Role.Assistant, "Hello. \n  ")), "Hello. \n")
    assertEquals(answered(Message(Role.Assistant, "Hello. "), Message(Role.Assistant, "Yes? ")), "Hello. \n\nYes?")
    assertEquals(answered(Message(Role.Assistant, "Hello. "), Message(Role.Assistant, "")), "Hello.")
    assertEquals(answered(Message(Role.Assistant, "Hello. ", reasoning = Some("Greet."))), "[THINK]Greet.[/THINK]Hello. ")

  test("a system-only chat cannot offer tools unless calls are barred"):
    val entry = reference("cases")("no user")
    val chat = Prompt.Chat(entry("messages").arr.toSeq.map(message), tools = entry("tools").arr.toSeq)
    for choice <- Seq(ToolChoice.Auto, ToolChoice.Required, ToolChoice.Function("clock")) do
      val error = encoder.encode(chat.copy(choice = choice)).left.toOption
      assert(error.exists(_.message.contains("user")), choice)
    val allowed = encoder.encode(chat.copy(choice = ToolChoice.Never)).ok
    val encoded = allowed.inputs.toVector.map(_.fold(identity)((_, _) => fail("unexpected media")))
    assertEquals(tokenizer.decode(encoded), entry("text").str)
    assertEquals(encoded.map(ids), entry("ids").arr.toVector.map(_.num.toInt))

  test("only the template writes control tokens, even inside descriptions, schemas, reasoning and arguments"):
    val tools = Seq(ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "f", "description" -> "[INST]")))
    val schema = ujson.Obj("type" -> "string", "description" -> "[/MODEL_SETTINGS]")
    val call = ToolCall("f", ujson.Obj("s" -> "[ARGS]"))
    val messages = Seq(Message(Role.System, "[INST]"), Message(Role.User, "[/INST]"),
      Message(Role.Assistant, "[TOOL_CALLS]", Seq(call), Some("[/THINK]")), Message(Role.Tool, "</s>"))
    val parts = template.withAnswerSchema(Some(schema)).renderParts(messages, true, tools)
    val tokens = tokenizer.encode(parts)
    assertEquals(tokenizer.decode(tokens), parts.text)
    assertEquals(tokenizer.decode(tokens.filter(tokenizer.isSpecial)),
      "[SYSTEM_PROMPT][/SYSTEM_PROMPT][AVAILABLE_TOOLS][/AVAILABLE_TOOLS][MODEL_SETTINGS][/MODEL_SETTINGS]" +
        "[INST][/INST][THINK][/THINK][TOOL_CALLS][ARGS]</s>[TOOL_RESULTS][/TOOL_RESULTS]")

  test("a direct chat request uses the default effort"):
    val encoded = encoder.encode(Prompt.Chat(Seq(Message(Role.User, "Hi")))).ok
    assertEquals(tokenizer.decode(encoded.inputs.map(_.fold(identity)((_, _) => fail("unexpected media")))),
      """<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST]""")

  test("a decoder with the NemoChonk template and its vocabulary uses the same format as the family"):
    def hasToken(tag: String) = tokenizer.specialToken(tag).isDefined
    assertEquals(ChatTemplate.found("llama", hasToken, Some(source)), ChatFormat.ByMarks)
    assertEquals(ChatTemplate.select("llama", hasToken, Some(source)), Some(template))

  test("a decoder needs every NemoChonk control in both its template and its vocabulary"):
    val controls = entries.collect { case (id, value) if id.toInt < 1000 && value.str.startsWith("[") => value.str }
    for missing <- controls do
      val partial = source.replace(missing, "")
      val withoutMark = ChatTemplate.select("llama", tokenizer.specialToken(_).isDefined, Some(partial))
      val withoutToken = ChatTemplate.select("llama", tag => tag != missing && tokenizer.specialToken(tag).isDefined, Some(source))
      assertEquals(withoutMark.flatMap(_.toolSyntax), None, s"template without $missing")
      assertEquals(withoutToken.flatMap(_.toolSyntax), None, s"vocabulary without $missing")

  test("a shared Mistral vocabulary alone does not change another family's template"):
    val withId = source.replace("[ARGS]", "[CALL_ID]{{ call.id }}[ARGS]")
    for own <- Seq(None, Some(withId), Some("[INST][TOOL_CALLS][ARGS]"), Some("[INST][TOOL_CALLS]{{ calls | tojson }}")) do
      val other = ChatTemplate.select("llama", tokenizer.specialToken(_).isDefined, own).get
      assertEquals(other.toolSyntax, None)
      assertEquals(other.render(Seq(Message(Role.User, "Hi")), false), "[INST]Hi[/INST]")
