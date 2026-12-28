package scallama.server

import scallama.{Prompt, StrictToolFormat}
import scallama.tokenizer.ChatTemplate
import scallama.tokenizer.templates.Qwen3Coder
import java.nio.charset.StandardCharsets.UTF_8
import java.security.MessageDigest
import java.util.HexFormat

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

  test("SDK and literal tool histories replay integer tokens exactly in JSON and both Coder formats") {
    val id = "9007199254740993"
    val neighbour = "9007199254740992" // Same Double as id.
    val negative = "-9223372036854775809"
    val huge = "8" * 350
    val literal = s"ticket $id"
    val arguments = s"""{"id":$id,"adjacent":$neighbour,"nested":[{"id":$negative,"text":"$literal"},[$huge]],"asDecimal":${id}.0,"asExponent":${id}e0}"""
    val json = s"""{"id": $id, "adjacent": $neighbour, "nested": [{"id": $negative, "text": "$literal"}, [$huge]], "asDecimal": $neighbour, "asExponent": $neighbour}"""
    for template <- families; encoded <- Seq(true, false); auto <- Seq(true, false) do
      val prompt = replay(template, arguments, encoded, auto)
      if template.toolSyntax.exists(_.jsonArguments) then assert(prompt.contains(json), prompt)
      else
        val nested = if template == publisher then s"""[{"id": $negative, "text": "$literal"}, [$huge]]""" else s"[{'id': $negative, 'text': '$literal'}, [$huge]]"
        val fields = Seq("id" -> id, "adjacent" -> neighbour, "nested" -> nested, "asDecimal" -> neighbour, "asExponent" -> neighbour)
        val body = fields.map((name, value) => s"<parameter=$name>\n$value\n</parameter>\n").mkString
        assert(prompt.contains(s"<function=lookup>\n${body}</function>"), prompt)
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

  test("ordinary numbers and strings retain the original full prompt bytes for each template") {
    val arguments = """{"zero":-0,"integer":42,"fraction":1.25,"decimal":3.00,"exponent":1e3,"nested":[true,null,{"n":-12,"s":"雪"}],"bound":9007199254740992}"""
    // Whole prompt hashes from RequestParser and each renderer before lossless history.
    // The Llama 3 hash was taken anew on 24 November 2026 when its tool results became JSON strings, as Meta's template writes them.
    val hashes = Seq(
      "d3aa395ead631724628d168f3db9966b1938d21e31f7c53f18de9141491dd472",
      "40ee787356276319bb469c525d3d6766857920430152835547e53838931a78eb",
      "a13246cabf9a496fa050f7bab78b8fda222bfd619e96df784c9b5544bdc07a6d",
      "3aaa92e1bd0ecd76358d13daa925db0bf5465c4cfbeba375ed38e5c08f55d0bd",
    )
    for (template, expected) <- families.zip(hashes); encoded <- Seq(true, false) do
      val prompt = replay(template, arguments, encoded, offerTool = false)
      assertEquals(HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(prompt.getBytes(UTF_8))), expected)
  }
