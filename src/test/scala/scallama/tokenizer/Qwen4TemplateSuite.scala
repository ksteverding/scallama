package scallama.tokenizer

import scallama.Fixtures.ok
import scallama.Prompt
import scallama.server.RequestParser
import java.nio.charset.StandardCharsets.UTF_8
import scala.io.Source
import scala.util.Using

/** Qwen4's template against the prompts llama.cpp (b12969, `/apply-template`) renders from the
  * template in the file of qwen4:35b-a3b: `qwen4/template-reference.json` holds each request
  * and its prompt.
  */
class Qwen4TemplateSuite extends munit.FunSuite:
  private val reference = Using.resource(Source.fromResource("qwen4/template-reference.json"))(s => HistoryJson(s.mkString)).obj
  private val template  = ChatTemplate.select("qwen4exp", _ => true).get

  private def message(m: ujson.Value): Message =
    val calls = m.obj.get("tool_calls").toSeq.flatMap(_.arr).map(c => ToolCall(c("function")("name").str, c("function")("arguments")))
    Message(Role.parse(m("role").str).get, m("content").str, calls, m.obj.get("reasoning_content").map(_.str))

  for (name, entry) <- reference do test(s"the conversation '$name' is rendered as the model's own template renders it") {
    val request  = entry("request").obj
    val settings = request.get("chat_template_kwargs").map(_.obj)
    val thinking = !settings.flatMap(_.get("enable_thinking")).exists(!_.bool)
    val effort   = settings.flatMap(_.get("reasoning_effort")).map(_.str)
    val asked    = template.withEffort(effort.map(ReasoningEffort.parse(_).toOption.get))
    val tools    = request.get("tools").toSeq.flatMap(_.arr)
    assertEquals(asked.render(request("messages").arr.toSeq.map(message), thinking, tools), entry("prompt").str)
  }

  test("the engine's medium effort is the model's default, and the prompt opens the reasoning block") {
    val prompt = template.withEffort(Some(ReasoningEffort.Medium)).render(Seq(Message(Role.User, "Hi")), thinking = true)
    assert(prompt.startsWith("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"), prompt)
    val low = template.withEffort(Some(ReasoningEffort.Low)).render(Seq(Message(Role.User, "Hi")), thinking = true)
    assert(low.startsWith("<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n") && low.endsWith("<think>"), low)
    for effort <- Seq(ReasoningEffort.XHigh, ReasoningEffort.Max) do
      val highest = template.withEffort(Some(effort)).render(Seq(Message(Role.User, "Hi")), thinking = true)
      assert(highest.startsWith("<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n"), highest)
    assertEquals(template.refusesEffort(ReasoningEffort.XHigh), None)
    assert(template.startsInReasoning(thinking = true) && !template.startsInReasoning(thinking = false))
    assert(template.render(Seq(Message(Role.User, "Hi")), thinking = false).endsWith("<think></think>"))
  }

  test("a request that leaves think out reasons, as the model's own template does; one that says wins") {
    def asked(think: Option[Boolean]): Boolean =
      val body = ujson.Obj("messages" -> Seq(ujson.Obj("role" -> "user", "content" -> "What is 17 times 23?")))
      think.foreach(t => body("think") = t)
      RequestParser("qwen4:35b-a3b", true, true, false, thinksUnasked = template.thinksUnasked)
        .parse(ujson.write(body).getBytes(UTF_8), chat = true).ok.request.prompt match
        case chat: Prompt.Chat => chat.thinking
        case other             => fail(s"not a chat: $other")
    assert(template.thinksUnasked)
    assert(asked(None) && asked(Some(true)) && !asked(Some(false)))
  }

  test("a forced call reasons first when the request thinks, and starts at the call when it does not") {
    import scallama.{Fixtures, PromptEncoder}
    assume(java.nio.file.Files.exists(Fixtures.qwen4Header), "requires the Qwen4 vocabulary")
    val tok      = Using.resource(scallama.gguf.GgufFile.open(Fixtures.qwen4Header))(Tokenizer.fromGguf)
    val encoder  = PromptEncoder("qwen4", tok, Some(template), None, None, false, 0)
    val messages = Seq(Message(Role.User, "Weather in Paris?"))
    for choice <- Seq(ToolChoice.Required, ToolChoice.Function("get_weather")); think <- Seq(false, true) do
      val chat: Prompt.Chat = Prompt.Chat(messages, think, Seq(tool), choice)
      val opening  = template.toolSyntax.get.openingParts(Option.when(choice != ToolChoice.Required)("get_weather"), chat.tools)
      val asked    = template.withEffort(chat.reasoningEffort)
      val expected = if think then asked.render(messages, true, chat.tools)
        else asked.renderDemandedParts(messages, false, chat.tools, false, opening).text
      val rendered = tok.decode(encoder.encode(chat).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media"))).drop(tok.bos.size))
      assertEquals(rendered, expected, clue((choice, think)))
      assertEquals(encoder.reasonsBeforeCall(chat), think)
      if think then assert(rendered.endsWith("<|im_start|>assistant\n<think>") && rendered.contains("Reasoning effort is set to high."), rendered)
      else assert(rendered.contains("Reasoning effort is set to off.") && rendered.contains("<think></think>"), rendered)
  }

  private val tool = ujson.read("""{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}""")
  private val wire = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"

  private def read(chunks: Seq[String], thinking: Boolean): Seq[ResponseEvent] =
    val reader = ResponseReader(template, thinking, Seq(tool))
    chunks.flatMap(reader.feed) ++ reader.finish()

  test("an answer that reasons and then calls a tool is read as reasoning and a call with typed arguments") {
    for chunks <- Seq(Seq("need the tool</think>\n\n" + wire), ("need the tool</think>\n\n" + wire).map(_.toString)) do
      val pieces = read(chunks, thinking = true)
      assertEquals(pieces.collect { case ResponseEvent.Calls(cs) => cs }.flatten, Seq(ToolCall("get_weather", ujson.Obj("city" -> "Paris", "days" -> 3))))
      assertEquals(pieces.collect { case ResponseEvent.Reasoning(s) => s }.mkString, "need the tool")
      assertEquals(pieces.collect { case ResponseEvent.Content(s) => s }.mkString.trim, "")
  }

  test("with reasoning off the prompt closes the block, and the answer is content or a call from its first token") {
    assertEquals(read(Seq(wire), thinking = false).collect { case ResponseEvent.Calls(cs) => cs }.flatten.map(_.name), Seq("get_weather"))
    val plain = read(Seq("Paris is the capital."), thinking = false)
    assertEquals(plain, Seq(ResponseEvent.Content("Paris is the capital.")))
  }

