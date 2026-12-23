package scallama.tokenizer

import java.time.LocalDate
import templates.MuseGlimmer

class MuseGlimmerHistorySuite extends munit.FunSuite:
  private val day = LocalDate.of(2026, 12, 22)
  private val template = MuseGlimmer.fromTemplate(None, () => day)
  private val tool = ujson.read("""{"type":"function","function":{"name":"get_weather","description":"Weather for a city.","parameters":{"properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"],"type":"object"}}}""")

  test("assistant reasoning, commentary, calls, results and old reasoning render as the 1.5 template writes them") {
    val messages = Seq(
      Message(Role.System, "Use tools."),
      Message(Role.User, "Weather in <|x>?\nline2"),
      Message(Role.Assistant, "Checking.", Seq(ToolCall("get_weather", ujson.Obj("city" -> "Paris", "days" -> 2, "ok" -> true, "n" -> ujson.Null,
        "obj" -> ujson.Obj("a" -> 1), "arr" -> ujson.Arr(1, 2), "text" -> "a\nb"))), Some("Need weather.")),
      Message(Role.Tool, "Sunny <|x>"),
      Message(Role.Assistant, "Done.", reasoning = Some("It is sunny.")),
      Message(Role.User, "Thanks"),
    )
    val expected = """<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.

Current date: 2026-12-22.

Use tools.

In this environment you have access to a set of tools you can use to answer the user's question.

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
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.

Reasoning strength: 32.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "tool" or "[tool name]": the name of the tool to call.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "[func_name] (e.g., get_weather)", "user".<|eot|><|start|>user<|message|>Weather in < |x>?
line2<|eot|><|start|>assistant to=self<|message|>Need weather.<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>
<atem:invoke name="get_weather">
<atem:parameter name="city">Paris</atem:parameter>
<atem:parameter name="days">2</atem:parameter>
<atem:parameter name="ok">true</atem:parameter>
<atem:parameter name="n">null</atem:parameter>
<atem:parameter name="obj">{"a": 1}</atem:parameter>
<atem:parameter name="arr">[1, 2]</atem:parameter>
<atem:parameter name="text">a
b</atem:parameter>
</atem:invoke>
</atem:function_calls><|eot|><|start|>tool get_weather<|message|><tool_output name="get_weather">
Sunny < |x>
</tool_output><|eot|><|start|>assistant to=self<|message|>It is sunny.<|eom|><|start|>assistant to=user<|message|>Done.<|eot|><|start|>user<|message|>Thanks<|eot|><|start|>assistant"""
    assertEquals(template.withEffort(Some(ReasoningEffort.Medium)).render(messages, thinking = true, Seq(tool)), expected)
  }

  test("several calls are several messages, the earlier ending with eom and the last with eot") {
    val messages = Seq(
      Message(Role.User, "Go"),
      Message(Role.Assistant, "", Seq(ToolCall("f1", ujson.Obj("x" -> 1)), ToolCall("f2", ujson.Obj()))),
      Message(Role.Tool, "1"),
      Message(Role.Tool, "2"),
    )
    val expected = """<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.

Current date: 2026-12-22.

Reasoning strength: 256.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "user".<|eot|><|start|>user<|message|>Go<|eot|><|start|>assistant to=f1<|message|><atem:function_calls>
<atem:invoke name="f1">
<atem:parameter name="x">1</atem:parameter>
</atem:invoke>
</atem:function_calls><|eom|><|start|>assistant to=f2<|message|><atem:function_calls>
<atem:invoke name="f2">
</atem:invoke>
</atem:function_calls><|eot|><|start|>tool f1<|message|><tool_output name="f1">
1
</tool_output><|eot|><|start|>tool f2<|message|><tool_output name="f2">
2
</tool_output><|eot|><|start|>assistant"""
    assertEquals(template.withEffort(Some(ReasoningEffort.High)).render(messages, thinking = true), expected)
  }

  test("an earlier answer's commentary renders as its own to=commentary message") {
    val messages = Seq(
      Message(Role.User, "Go"),
      Message(Role.Assistant, "Done.", reasoning = Some("Thought."), commentary = Some("Working.")),
      Message(Role.User, "Next"),
    )
    val prompt = template.render(messages, thinking = true)
    assert(prompt.contains(
      "<|start|>assistant to=self<|message|>Thought.<|eom|>" +
      "<|start|>assistant to=commentary<|message|>Working.<|eom|>" +
      "<|start|>assistant to=user<|message|>Done.<|eot|>"), prompt)
  }

  test("a commentary-only earlier answer renders without an empty user message") {
    val messages = Seq(Message(Role.User, "Go"), Message(Role.Assistant, "", commentary = Some("Working.")), Message(Role.User, "Next"))
    val prompt = template.render(messages, thinking = true)
    assert(prompt.contains("<|start|>assistant to=commentary<|message|>Working.<|eom|><|start|>user<|message|>Next<|eot|>"), prompt)
    assert(!prompt.contains("assistant to=user<|message|><|eot|>"), prompt)
  }

  test("commentary stored beside a call renders before the call") {
    val messages = Seq(Message(Role.User, "Go"),
      Message(Role.Assistant, "", Seq(ToolCall("f", ujson.Obj())), commentary = Some("Looking.")), Message(Role.Tool, "ok"))
    val prompt = template.render(messages, thinking = true)
    assert(prompt.contains("<|start|>assistant to=commentary<|message|>Looking.<|eom|><|start|>assistant to=f<|message|>"), prompt)
  }

  test("a tool result without its preceding call is refused") {
    val messages = Seq(Message(Role.User, "Hi"), Message(Role.Tool, "orphan"))
    assert(template.unfit(messages, Nil).exists(_.contains("tool result")))
    intercept[IllegalArgumentException](template.render(messages, thinking = true))
  }
