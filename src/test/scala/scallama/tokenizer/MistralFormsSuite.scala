package scallama.tokenizer

/** The expressions that identify the call and result in each published format. */
object MistralForms:
  private val system = "[SYSTEM_PROMPT]{{ system }}[/SYSTEM_PROMPT]"
  private val user = "[AVAILABLE_TOOLS]{{ tools }}[/AVAILABLE_TOOLS][INST]{{ user }}[/INST]"
  val id = system + user +
    """{{ "[TOOL_CALLS]" + tool['function']['name'] + "[CALL_ID]" + tool_call_id + "[ARGS]" + arguments }}""" +
    """{{ "[TOOL_RESULTS]" + tool_call_id + "[TOOL_CONTENT]" + content|string + "[/TOOL_RESULTS]" }}"""
  val list = system + user +
    """{{ '[TOOL_CALLS][' }}{{ '{"name": "' ~ name ~ '", "arguments": ' ~ arguments ~ ', "id": "' ~ id ~ '"}' }}{{ ']' }}""" +
    """{{ '[TOOL_RESULTS]' ~ tool_id ~ '[TOOL_CONTENT]' ~ message['content']|string ~ '[/TOOL_RESULTS]' }}"""
  val nemo = user +
    """{{ "[TOOL_CALLS][" }}{{ tool_call.function|tojson }}{{ ', "id": "' + tool_call.id + '"}' }}{{ "]" }}""" +
    """{{ '[TOOL_RESULTS]{"content": ' + content|string + ', "call_id": "' + message.tool_call_id + '"}[/TOOL_RESULTS]' }}"""
  val v03 = nemo.replace("[TOOL_CALLS][", "[TOOL_CALLS] [").replace("[TOOL_RESULTS]{", "[TOOL_RESULTS] {")

class MistralFormsSuite extends munit.FunSuite:
  import MistralForms.*
  private val vocabulary = MistralToolSuite.controls ++ Set("[CALL_ID]", "[TOOL_CONTENT]")
  private def choose(source: String, controls: Set[String] = vocabulary) =
    ChatTemplate.select("llama", controls.contains, Some(source)).get
  private val first = Message(Role.User, "Hi")
  private val second = Message(Role.User, "Look")
  private val tool = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "f"))
  private val call = ToolCall("f", ujson.Obj("city" -> "Bern"), Some("abc123XYZ"))
  private val made = Message(Role.Assistant, "", Seq(call))
  private val result = Message(Role.Tool, "Sun", toolCallId = call.id)
  private val messages = Seq(first, Message(Role.Assistant, "Hello"), second, made, result)

  for (label, source) <- Seq("Small 3.2" -> id, "Small 2501" -> list, "NeMo" -> nemo, "v0.3" -> v03); arch <- Seq("llama", "mistral3") do
    test(s"$arch selects the published $label call format"):
      val controls = if source == nemo || source == v03 then vocabulary.filterNot(_.contains("SYSTEM")) else vocabulary
      val template = ChatTemplate.select(arch, controls.contains, Some(source)).get
      assert(template.toolSyntax.isDefined)
      val prompt = template.render(messages, false, Seq(tool))
      assert(prompt.indexOf("[AVAILABLE_TOOLS]") > prompt.indexOf("Hello"), prompt)
      assert(prompt.contains("[/AVAILABLE_TOOLS][INST]Look[/INST]"), prompt)
      val body = """{"city": "Bern"}"""
      val calls = if source == id then "[TOOL_CALLS]f[CALL_ID]abc123XYZ[ARGS]" + body
        else s"""[TOOL_CALLS][{"name": "f", "arguments": $body, "id": "abc123XYZ"}]"""
      val results = if source == nemo || source == v03 then """[TOOL_RESULTS]{"content": Sun, "call_id": "abc123XYZ"}[/TOOL_RESULTS]"""
        else "[TOOL_RESULTS]abc123XYZ[TOOL_CONTENT]Sun[/TOOL_RESULTS]"
      assert(prompt.endsWith(calls + "</s>" + results), prompt)

  test("the templates beside the files of the Ollama store show the form of a call"):
    val turns = "{{- if eq .Role \"system\" }}[SYSTEM_PROMPT]{{ .Content }}[/SYSTEM_PROMPT]{{- end }}" +
      "[AVAILABLE_TOOLS]{{ $.Tools }}[/AVAILABLE_TOOLS][INST]{{ .Content }}[/INST][TOOL_RESULTS]{{ .Content }}[/TOOL_RESULTS]"
    val ministral = turns + "{{- if .ToolCalls }}[TOOL_CALLS]{{- range .ToolCalls }}{{ .Function.Name }}[ARGS]{{ .Function.Arguments }}{{- end }}</s>{{- end }}"
    val small = turns + "{{- range $i, $_ := .ToolCalls }}[TOOL_CALLS]{{ .Function.Name }}[CALL_ID]{{ $i }}[ARGS]{{ .Function.Arguments }}{{- end }}</s>"
    for (own, published) <- Seq(ministral -> MistralToolSuite.source, small -> id) do
      val template = choose(own)
      assert(template.toolSyntax.isDefined, own)
      assertEquals(template.render(messages, false, Seq(tool)), choose(published).render(messages, false, Seq(tool)))
    assertEquals(choose(small, vocabulary - "[CALL_ID]").toolSyntax, None)
    assertEquals(choose(turns + "[TOOL_CALLS][{{ .Function.Name }}]").toolSyntax, None)
    assertEquals(choose(ministral + "[MODEL_SETTINGS]").toolSyntax, None)

  test("a mixed format, an unknown expression or a missing control does not enable tools"):
    for unknown <- Seq(id.replace("[CALL_ID]", "[ID]"), id.replace("[TOOL_CONTENT]", ""), list.replace("arguments", "parameters"),
        MistralToolSuite.source + id, id + "[MODEL_SETTINGS]") do
      assertEquals(choose(unknown).toolSyntax, None, unknown)
    for missing <- Seq("[INST]", "[/INST]", "[TOOL_CONTENT]", "[CALL_ID]", "[ARGS]", "[TOOL_CALLS]") do
      assertEquals(choose(id, vocabulary - missing).toolSyntax, None, missing)

  test("a result keeps its own call ID even when the client ID needs mapping and a native ID is reserved"):
    val client = call.copy(id = Some("call_1"))
    val reserved = call.copy(id = Some("000000000"))
    val history = Seq(first, made.copy(toolCalls = Seq(client, reserved)),
      result.copy(content = "Second", toolCallId = reserved.id), result.copy(toolCallId = client.id))
    val template = choose(id)
    val text = template.render(history, false)
    assert(text.contains("[CALL_ID]000000001[ARGS]"), text)
    assert(text.endsWith("[TOOL_RESULTS]000000001[TOOL_CONTENT]Sun[/TOOL_RESULTS][TOOL_RESULTS]000000000[TOOL_CONTENT]Second[/TOOL_RESULTS]"))
    assert(template.unfit(history.dropRight(1), Nil).isDefined)
    assert(template.unfit(Seq(first.copy(toolCalls = Seq(client))), Nil).isDefined)

  test("a V3 system instruction survives a turn that ends with a result"):
    val template = choose(nemo, vocabulary.filterNot(_.contains("SYSTEM")))
    val history = Message(Role.System, "Reply briefly.") +: messages
    assert(template.render(history, false, Seq(tool)).contains("[INST]Reply briefly.\n\nLook[/INST]"))
