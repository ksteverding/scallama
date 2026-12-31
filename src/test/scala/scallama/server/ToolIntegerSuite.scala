package scallama.server

import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
import java.nio.charset.StandardCharsets.UTF_8
import scallama.{CompletionResult, FinishReason, Prompt, ServingLimits}
import scallama.tokenizer.{ResponseEvent, Role}

class ToolIntegerSuite extends munit.FunSuite:
  private val parser = RequestParser("test", true, false, false)
  private val caps = AgentHistory.Capabilities(images = false, commentary = false)
  private val id = "9007199254740993"
  private val nested = s"""{"id":$id,"items":[-9223372036854775809,"$id",1.25]}"""

  private def chat(parsed: Either[HttpError, Parsed]): Prompt.Chat =
    parsed.fold(error => fail(error.message), _.request.prompt) match
      case prompt: Prompt.Chat => prompt
      case other => fail(s"expected a chat, got $other")

  private def messages(turns: String): Prompt.Chat =
    val body = s"""{"messages":[$turns]}"""
    chat(MessagesRequest.parse(body.getBytes(UTF_8), parser, caps).map(_.parsed))

  private def responses(items: String): Prompt.Chat =
    val body = s"""{"input":[$items]}"""
    chat(ResponsesRequest.parse(body.getBytes(UTF_8), parser, caps).map(_.parsed))

  test("Messages keeps the same integer digits in argument deltas, the HTTP reply and the next request"):
    val deltas = StringBuilder()
    val events = new AnswerStream.Events:
      def apply(data: String): Unit =
        ujson.read(data).obj.get("delta").flatMap(_.obj.get("partial_json")).foreach(value => deltas ++= value.str)
    val writer = MessagesEvents.Writer(MessagesEvents.Reply("test", None, 1))
    writer.start(events)
    writer.piece(ResponseEvent.CallStart("lookup"), events)
    nested.grouped(8).foreach(part => writer.piece(ResponseEvent.Arguments(part), events))
    writer.piece(ResponseEvent.CallEnd(true), events)
    writer.finish(CompletionResult("", FinishReason.Stop, 1, 0, 1, 0, 0), "tool_calls", true, events)
    assertEquals(deltas.result(), nested)
    val out = ByteArrayOutputStream()
    val ex = HttpIngressSuite.Exchange("/v1/messages", ByteArrayInputStream(Array.emptyByteArray), out)
    HttpIngress(ServingLimits.resolve()).respond(ex, 200, writer.answer.get.fold(error => fail(error.message), identity))
    val reply = out.toString(UTF_8)
    assert(reply.contains(s""""input":$nested"""), reply)
    assertEquals(messages(reply).messages.head.toolCalls.head.argumentsJson, nested)

  test("Messages preserves integer digits in non-object tool inputs kept under unparsed"):
    for raw <- Seq(id, s"[$nested]") do
      val turn = s"""{"role":"assistant","content":[{"type":"tool_use","id":"a","name":"lookup","input":$raw}]}"""
      assertEquals(messages(turn).messages.head.toolCalls.head.arguments("unparsed").str, raw)

  test("Messages keeps integer digits in a structured tool result after the error prefix"):
    val call = """{"role":"assistant","content":[{"type":"tool_use","id":"a","name":"lookup","input":{}}]}"""
    val result = s"""{"role":"user","content":[{"type":"tool_result","tool_use_id":"a","is_error":true,"content":$nested}]}"""
    val tool = messages(s"$call,$result").messages.last
    assertEquals(tool.role, Role.Tool)
    assertEquals(tool.content, s"Error: $nested")

  test("Responses keeps integer digits in non-object function arguments and shell actions"):
    val raw = s"[$nested]"
    for item <- Seq(s"""{"type":"function_call","name":"lookup","arguments":$raw}""",
                     s"""{"type":"local_shell_call","action":$raw}""") do
      assertEquals(responses(item).messages.head.toolCalls.head.arguments("unparsed").str, raw)

  test("Responses keeps integer digits when a structured result loses its call"):
    val result = s"""{"type":"function_call_output","call_id":"a","output":$nested}"""
    val call = """{"type":"function_call","name":"lookup","call_id":"a","arguments":{}}"""
    assertEquals(responses(s"$call,$result").messages.last.content, nested)
    val orphan = responses(result).messages.head
    assertEquals(orphan.role, Role.User)
    assert(orphan.content.endsWith(nested), orphan.content)
