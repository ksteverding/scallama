package scallama.server

import scallama.{CompletionRequest, CompletionResult, FinishReason, Prompt, TokenLogProb}
import scallama.tokenizer.{ChatTemplate, HarmonySamples, Message, ResponseReader, Role, SampledText, ToolCall}
import scallama.tokenizer.templates.Harmony
import scala.collection.mutable.ArrayBuffer

class RepeatedToolTextSuite extends munit.FunSuite:
  private val tool = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "lookup"))
  private val turn = Seq(Message(Role.Assistant, "", Seq(ToolCall("lookup", ujson.Obj("city" -> "Bern")))), Message(Role.Tool, "sunny"))
  private val history = Seq(Message(Role.User, "Weather in Bern?")) ++ turn ++ turn
  private val request = CompletionRequest(Prompt.Chat(history, tools = Seq(tool)))
  private def reader(chat: Prompt.Chat) = ResponseReader(ChatTemplate.Qwen3, chat.thinking, chat.tools)
  private def result(text: String | SampledText) = CompletionResult(text, FinishReason.Stop, 9, 0, 4, 1, 2)
  private def call(city: String) = s"""<tool_call>{"name":"lookup","arguments":{"city":"$city"}}</tool_call>"""
  private val prefix = "Let me check."
  private val repeated = prefix + call("Bern")
  private val answer = "It is sunny."
  private def messages = MessagesEvents.Writer(MessagesEvents.Reply("test", None, 9))

  test("chat deltas keep the reasoning and only the retry's answer text") {
    val events = ArrayBuffer.empty[String]
    val first = "<think>why</think>" + repeated
    ChatEvents.streamEvents(Parsed(request, stream = true, includeUsage = false), ChatEvents.Reply("test", chat = true),
      reader, events += _, Some { feed =>
        feed(SampledText(answer))
        Right(result(answer))
      }) { feed =>
        first.grouped(3).foreach(part => feed(SampledText(part)))
        Right(result(first))
      }
    assertEquals(events.last, "[DONE]")
    val choices = events.init.map(line => ujson.read(line)("choices")(0))
    val deltas = choices.map(_("delta").obj)
    assertEquals(deltas.flatMap(_.get("reasoning_content")).map(_.str).mkString, "why")
    assertEquals(deltas.flatMap(_.get("content")).map(_.str).mkString, answer)
    assert(!deltas.exists(_.contains("tool_calls")))
    assertEquals(choices.last("finish_reason").str, "stop")
  }

  test("Responses returns only the retry's message when prose precedes a repeated call") {
    val writer = ResponsesEvents.Writer(ResponsesEvents.Reply("test"), Map("lookup" -> ResponsesTools.Tool.Function("lookup", None)))
    val whole = AnswerStream.answer(writer, request, reader)(asked => Right(result(if asked == request then repeated else answer)))
      .fold(error => fail(error.message), identity)
    assertEquals(whole("output").arr.toSeq.map(_("type").str), Seq("message"))
    assertEquals(whole("output")(0)("content")(0)("text").str, answer)
  }

  for repeats <- Seq(false, true) do
    test(s"held chat text keeps its token log probabilities on each delta (repeated call: $repeats)") {
      val events = ArrayBuffer.empty[String]
      val pending = ArrayBuffer.empty[TokenLogProb]
      def log(token: String) = TokenLogProb(1, token, token.getBytes(java.nio.charset.StandardCharsets.UTF_8), -0.1, Nil)
      def drain() = { val batch = pending.toVector; pending.clear(); batch }
      val parsed = Parsed(request.copy(logProbs = Some(0)), stream = true, includeUsage = false)
      val words = Seq("Let", " me check.")
      ChatEvents.streamEvents(parsed, ChatEvents.Reply("test", chat = true), reader, events += _, Some { feed =>
        pending += log("retry")
        feed(SampledText(call("Bern")))
        Right(result(call("Bern")))
      }, () => drain()) { feed =>
        words.foreach { word =>
          pending += log(word)
          feed(SampledText(word))
        }
        if repeats then feed(SampledText(call("Bern")))
        pending += log("stop")
        Right(result(if repeats then repeated else prefix))
      }
      val choices = events.init.map(line => ujson.read(line)("choices")(0))
      def tokens(choice: ujson.Value) = choice.obj.get("logprobs").toSeq.flatMap(_("content").arr).map(_("token").str)
      val text = choices.filter(_("delta").obj.get("content").exists(_.str.nonEmpty))
      assertEquals(text.map(c => c("delta")("content").str -> tokens(c)).toSeq, words.map(w => w -> Seq(w)))
      assertEquals(choices.flatMap(tokens).toSeq, words :+ "stop")
    }

  test("Messages drops the commentary of a repeated call when it retries") {
    val format = Harmony.fromTemplate(None)
    def harmony(chat: Prompt.Chat) = ResponseReader(format, chat.thinking, chat.tools, controls = HarmonySamples.controls)
    val first = HarmonySamples.template("<|channel|>commentary<|message|>Checking.<|end|>" +
      """<|start|>assistant to=functions.lookup<|channel|>commentary json<|message|>{"city":"Bern"}<|call|>""")
    val retry = HarmonySamples.template(s"<|channel|>final<|message|>$answer<|return|>")
    val whole = AnswerStream.answer(messages, request, harmony)(asked => Right(result(if asked == request then first else retry)))
      .fold(error => fail(error.message), identity)
    assertEquals(whole("content"), ujson.Arr(ujson.Obj("type" -> "text", "text" -> answer)))
    assertEquals(whole("stop_reason").str, "end_turn")
  }

  for city <- Seq("Bern", "Paris") do
    test(s"Messages keeps the original prose once before a call it returns for $city") {
      val whole = AnswerStream.answer(messages, request, reader) { asked =>
        if asked == request then Right(result(prefix + call(city)))
        else if city == "Bern" then Right(result("Trying again." + call(city)))
        else fail("retried a new call")
      }.fold(error => fail(error.message), identity)
      assertEquals(whole("content").arr.toSeq.map(_("type").str), Seq("text", "tool_use"))
      assertEquals(whole("content")(0)("text").str, prefix)
      assertEquals(whole("content")(1)("input"), ujson.Obj("city" -> city))
      assertEquals(whole("stop_reason").str, "tool_use")
    }
