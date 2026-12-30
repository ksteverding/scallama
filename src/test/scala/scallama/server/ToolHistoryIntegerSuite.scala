package scallama.server

import scallama.{Prompt, StrictToolFormat}
import scallama.tokenizer.ChatTemplate
import scallama.tokenizer.templates.Qwen3Coder
import java.nio.charset.StandardCharsets.UTF_8

class ToolHistoryIntegerSuite extends munit.FunSuite:
  private val publisher = Qwen3Coder("")
  private val gguf = Qwen3Coder("macro render_item_list(")
  private val families = Seq(ChatTemplate.Qwen3, ChatTemplate.Llama3, publisher, gguf)

  private def replay(template: ChatTemplate, arguments: String, encoded: Boolean, offerTool: Boolean): String =
    val wire = if encoded then ujson.Str(arguments).render() else arguments
    val tools = if offerTool then ""","tools":[{"type":"function","function":{"name":"next_step","strict":true,"parameters":{"type":"object","properties":{}}}}]""" else ""
    val body = s"""{"messages":[{"role":"user","content":"Look it up."},{"role":"assistant","tool_calls":[{"type":"function","function":{"name":"lookup","arguments":$wire}}]},{"role":"tool","content":"Found."},{"role":"user","content":"Continue."}]$tools}"""
    val json = template.toolSyntax.exists(_.jsonArguments)
    val parser = RequestParser("test", true, false, false, toolFormat = if json then StrictToolFormat.LlamaJson else StrictToolFormat.CoderXml)
    val request = parser.parse(body.getBytes(UTF_8), chat = true).fold(e => fail(e.message), _.request)
    assertEquals(request.constrainedNativeTools, offerTool)
    request.prompt match
      case chat: Prompt.Chat if offerTool => template.renderAutomaticParts(chat.messages, chat.thinking, chat.tools, false).text
      case chat: Prompt.Chat => template.render(chat.messages, chat.thinking)
      case other             => fail(s"expected a chat, got $other")

  /** The call as a format writes it: its arguments as JSON, or one tag for each of them. */
  private def call(template: ChatTemplate, fields: (String, String)*): String =
    if template.toolSyntax.exists(_.jsonArguments) then fields.map((name, value) => s"\"$name\": $value").mkString("{", ", ", "}")
    else fields.map((name, value) => s"<parameter=$name>\n$value\n</parameter>\n").mkString("<function=lookup>\n", "", "</function>")

  test("SDK and literal tool histories replay integer tokens exactly in JSON and both Coder formats") {
    val id = "9007199254740993"
    val neighbour = "9007199254740992" // Same Double as id.
    val negative = "-9223372036854775809"
    val huge = "8" * 350
    val literal = s"ticket $id"
    val arguments = s"""{"id":$id,"adjacent":$neighbour,"nested":[{"id":$negative,"text":"$literal"},[$huge]],"asDecimal":${id}.0,"asExponent":${id}e0}"""
    for template <- families; encoded <- Seq(true, false); auto <- Seq(true, false) do
      val nested = if template == gguf then s"[{'id': $negative, 'text': '$literal'}, [$huge]]" else s"""[{"id": $negative, "text": "$literal"}, [$huge]]"""
      val prompt = replay(template, arguments, encoded, auto)
      assert(prompt.contains(call(template, "id" -> id, "adjacent" -> neighbour, "nested" -> nested,
        "asDecimal" -> s"$neighbour.0", "asExponent" -> s"$neighbour.0")), prompt)
  }

  test("a JSON tool result keeps its integer identifier in the prompt") {
    val id = "9007199254740993"
    val body = s"""{"messages":[{"role":"user","content":"Look it up."},
      {"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":{}}}]},
      {"role":"tool","tool_call_id":"call_1","content":{"id":$id}}]}"""
    val parser = RequestParser("test", true, false, false, toolFormat = StrictToolFormat.LlamaJson)
    val request = parser.parse(body.getBytes(UTF_8), chat = true).fold(e => fail(e.message), _.request)
    request.prompt match
      case chat: Prompt.Chat =>
        val prompt = ChatTemplate.Qwen3.render(chat.messages, chat.thinking)
        val numericId = (""""id"\s*:\s*""" + id + """\s*\}""").r
        assert(numericId.findFirstIn(prompt).nonEmpty, prompt)
      case other => fail(s"expected a chat, got $other")
  }

  test("other numbers and values are written as Python writes them, however the client sends the arguments") {
    val arguments = """{"zero":-0,"integer":42,"fraction":1.25,"decimal":3.00,"exponent":1e3,"nested":[true,null,{"n":-12,"s":"雪"}],"bound":9007199254740992}"""
    for template <- families; encoded <- Seq(true, false) do
      val nested = if template == gguf then "[True, None, {'n': -12, 's': '雪'}]" else """[true, null, {"n": -12, "s": "雪"}]"""
      val prompt = replay(template, arguments, encoded, offerTool = false)
      assert(prompt.contains(call(template, "zero" -> "0", "integer" -> "42", "fraction" -> "1.25", "decimal" -> "3.0",
        "exponent" -> "1000.0", "nested" -> nested, "bound" -> "9007199254740992")), prompt)
  }
