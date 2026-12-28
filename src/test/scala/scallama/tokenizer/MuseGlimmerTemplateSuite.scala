package scallama.tokenizer

import java.time.LocalDate
import templates.MuseGlimmer

class MuseGlimmerTemplateSuite extends munit.FunSuite:
  private val day = LocalDate.of(2026, 12, 22)
  private val template = MuseGlimmer.fromTemplate(None, () => day)
  private val tool = ujson.read("""{"type":"function","function":{"name":"get_weather","description":"Weather for a city.","parameters":{"properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"],"type":"object"}}}""")

  test("a simple system and user turn renders as the publisher's 1.5 template writes them") {
    val messages = Seq(Message(Role.System, "Be brief."), Message(Role.User, "Hi"))
    val expected = """<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.

Current date: 2026-12-22.

Be brief.

Reasoning strength: 512.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "user".<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant"""
    assertEquals(template.render(messages, thinking = true), expected)
  }

  test("a picture has its place in a user's message and in a tool's result, and 1.0 has none") {
    val photo = Media.Image(Array.emptyByteArray)
    val call = ToolCall("get_weather", ujson.Obj("city" -> "Ulm"))
    val messages = Seq(Message(Role.User, s"a${Message.MediaMark}<|eot|>", media = Seq(photo)), Message(Role.Assistant, "", toolCalls = Seq(call)),
      Message(Role.Tool, s"${Message.MediaMark}b", media = Seq(photo)))
    val pieces = template.renderParts(messages, thinking = true, Nil, stableHistory = false).aroundMedia.map(_.text)
    assertEquals(pieces.length, 3)
    assert(pieces.head.endsWith("<|start|>user<|message|>a"), pieces.head)
    // The caller's own marks stay text.
    assert(pieces(1).startsWith("< |eot|><|eot|>") && pieces(1).endsWith("<tool_output name=\"get_weather\">\n"), pieces(1))
    assert(pieces(2).startsWith("b\n</tool_output><|eot|>"), pieces(2))
    assertEquals(template.imageMarkers, Some(Markers("<|image_start|>", "<|image_end|>")))
    assertEquals(MuseGlimmer.fromTemplate(Some("Reasoning strength:")).imageMarkers, None)
  }

  test("system instructions rewrite reasoning effort and suppress the default strength line") {
    val messages = Seq(Message(Role.System, "Reasoning effort: high. Be <|safe>."), Message(Role.User, "Hi"))
    val expected = """<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.

Current date: 2026-12-22.

Reasoning strength: high. Be < |safe>.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "user".<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant"""
    assertEquals(template.withEffort(Some(ReasoningEffort.Low)).render(messages, thinking = true), expected)
  }

  test("tool definitions and valid recipients render as the 1.5 template writes them") {
    val expected = """<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.

Current date: 2026-12-22.

""" + MuseGlimmerTemplateSuite.toolInstructions + """

Reasoning strength: 512.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "tool" or "[tool name]": the name of the tool to call.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "[func_name] (e.g., get_weather)", "user".<|eot|><|start|>user<|message|>Weather?<|eot|><|start|>assistant"""
    assertEquals(template.render(Seq(Message(Role.User, "Weather?")), thinking = true, Seq(tool)), expected)
  }

  test("each family states its own default effort") {
    assertEquals(template.defaultEffort, Some(ReasoningEffort.XHigh))
    assertEquals(templates.Qwen4().defaultEffort, Some(ReasoningEffort.High))
    assertEquals(templates.Harmony.fromTemplate(None, () => day).defaultEffort, Some(ReasoningEffort.Medium))
  }

  test("the schema of an answer stands before the strength, as the 1.5 template writes it") {
    val schema = ujson.read("""{"type":"object","properties":{"name":{"type":"string","description":"no <|eot|>"}}}""")
    val prompt = template.withAnswerSchema(Some(schema)).render(Seq(Message(Role.User, "Hi")), thinking = true)
    assert(prompt.contains("Current date: 2026-12-22.\n\nIn your final response to the user's latest message the output must adhere to the following json schema: " +
      """{"type": "object", "properties": {"name": {"type": "string", "description": "no < |eot|>"}}}""" + "\n\nReasoning strength: 512."), prompt)
  }

  test("1.5 is selected with tools and 1.0 is recognized and refuses them") {
    assert(ChatTemplate.select("muse-glimmer", _ => true).exists(_.toolSyntax.isDefined))
    assertEquals(ChatTemplate.found("muse-glimmer", _ => true), ChatFormat.OfFamily)
    val v15 = MuseGlimmer.fromTemplate(Some("'Reasoning strength: ' ~ reasoning_effort_map[reasoning_effort] {{- '<|start|>assistant to=commentary<|message|>' + body }}"), () => day)
    assert(v15.toolSyntax.isDefined)
    val v10 = MuseGlimmer.fromTemplate(Some(firstRelease), () => day)
    assertEquals(v10.toolSyntax, None)
    assert(v10.unfit(Seq(Message(Role.User, "Hi")), Seq(tool)).isDefined)
    assertEquals(v10.unfit(Seq(Message(Role.User, "Hi")), Nil), None)
  }

  test("a 1.0 file gets the system turn of its own template and high effort by default") {
    val v10 = MuseGlimmer.fromTemplate(Some(firstRelease), () => day)
    assertEquals(v10.defaultEffort, Some(ReasoningEffort.High))
    assertEquals(v10.render(Seq(Message(Role.User, "Hi")), thinking = true),
      """<|start|>system<|message|>You are a helpful AI assistant.
Knowledge cutoff: 2026-01-04.
Current date: 2026-12-22.

Reasoning strength: high.

# Valid recipients: "self", "user".<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant""")
    val asked = Seq(Message(Role.System, "Be brief."), Message(Role.User, "Hi"), Message(Role.Assistant, "Yes?"), Message(Role.User, "Bye"))
    assertEquals(v10.withEffort(Some(ReasoningEffort.Low)).render(asked, thinking = true),
      """<|start|>system<|message|>Be brief.

Reasoning strength: low.

# Valid recipients: "self", "user".<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant to=user<|message|>Yes?<|eot|><|start|>user<|message|>Bye<|eot|><|start|>assistant""")
  }

  /** The lines of the 1.0 template that a reader of marks could take for 1.5's. */
  private def firstRelease = "{{- 'Reasoning strength: ' + rs + '.' -}} {{- '<|start|>assistant to=self<|message|>' + message['reasoning_content'] + '<|eom|>' -}}"

object MuseGlimmerTemplateSuite:
  private[tokenizer] val toolInstructions = """In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "", "description": ""}
// Function schemas
{"name": "get_weather", "description": "Weather for a city.", "parameters": {"properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"], "type": "object", "additionalProperties": false}}

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."""
