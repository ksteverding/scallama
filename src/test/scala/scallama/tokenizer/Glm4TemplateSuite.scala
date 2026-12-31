package scallama.tokenizer

import java.nio.charset.StandardCharsets.UTF_8
import scala.io.Source
import scala.util.Using
import scallama.Fixtures.ok
import scallama.{MadeUpGguf, Prompt, PromptEncoder}
import scallama.MadeUpGguf.Meta
import scallama.server.RequestParser
import scallama.tokenizer.templates.Glm4

/** GLM-4.7-Flash's chat template and tool syntax against the publisher's Jinja template
  * (zai-org/GLM-4.7-Flash rev 7dd2089) rendered with Transformers' Jinja2 settings.
  */
class Glm4TemplateSuite extends munit.FunSuite:
  private lazy val reference =
    Using.resource(Source.fromResource("latent/glm4-template-reference.json"))(s => ujson.StringParser.transform(s.mkString, HistoryJson)).obj

  private lazy val tokenizerFixture =
    Using.resource(Source.fromResource("latent/glm4-tokenizer-reference.json"))(s => ujson.read(s.mkString)).obj

  private def withGlmTokenizer[A](run: Tokenizer => A): A =
    val meta = Seq(
      "tokenizer.ggml.model" -> Meta.Str("gpt2"),
      "tokenizer.ggml.pre" -> Meta.Str("glm4"),
      "tokenizer.ggml.tokens" -> Meta.Strings(tokenizerFixture("tokens").arr.map(_.str).toSeq),
      "tokenizer.ggml.token_type" -> Meta.Ints(tokenizerFixture("token_type").arr.map(_.num.toInt).toSeq),
      "tokenizer.ggml.merges" -> Meta.Strings(tokenizerFixture("merges").arr.map(_.str).toSeq),
      "tokenizer.ggml.bos_token_id" -> Meta.Num(tokenizerFixture("bos_token_id").num.toInt),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(tokenizerFixture("eos_token_id").num.toInt),
    )
    MadeUpGguf.withFile(meta, Nil)(f => run(Tokenizer.fromGguf(f)))

  private def message(m: ujson.Value): Message =
    val calls = m.obj.get("tool_calls").toSeq.flatMap(_.arr).map(c => ToolCall(c("function")("name").str, c("function")("arguments")))
    Message(Role.parse(m("role").str).get, m("content").str, calls, m.obj.get("reasoning_content").map(_.str))

  for (name, entry) <- reference do test(s"the conversation '$name' matches the publisher's Jinja template") {
    val req = entry("request").obj
    val thinking = req("enable_thinking").bool
    val stable = !req("clear_thinking").bool
    val tools = req.get("tools").toSeq.flatMap(_.arr)
    val messages = req("messages").arr.toSeq.map(message)
    assertEquals(Glm4.render(messages, thinking = thinking, tools = tools, stableHistory = stable), entry("prompt").str)
  }

  test("thoughts of blanks only keep an empty pair of marks, and no thoughts at all have only the closing one") {
    def answer(reasoning: Option[String], content: String): String =
      Glm4.render(Seq(Message(Role.User, "Hi"), Message(Role.Assistant, content, reasoning = reasoning)), thinking = true)
    // What the publisher's template writes for the same four answers, rendered with Jinja.
    assert(answer(Some(" \n"), "OK").contains("<|assistant|><think></think>OK"))
    assert(answer(None, "<think> </think>OK").contains("<|assistant|><think></think>OK"))
    assert(answer(Some(""), "OK").contains("<|assistant|></think>OK"))
    assert(answer(None, "<think>\n</think>OK").contains("<|assistant|></think>OK"))
  }

  test("deepseek2 selects Glm4 only when GLM-4.7-Flash tokens and template markers are present") {
    val glmTokens = Set("[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>", "<think>", "</think>")
    val glmTemplate = Some("[gMASK]<sop>...<|assistant|></think>")
    assertEquals(ChatTemplate.select("deepseek2", glmTokens, glmTemplate), Some(Glm4))
    assertEquals(ChatTemplate.found("deepseek2", glmTokens, glmTemplate), ChatFormat.OfFamily)
    // A DeepSeek-V3/R1 file shares general.architecture=deepseek2 but uses DeepSeek's own turn marks.
    val deepseekTokens = Set("<｜User｜>", "<｜Assistant｜>", "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>")
    assertEquals(ChatTemplate.select("deepseek2", deepseekTokens, None), Some(ChatTemplate.Turns.DeepSeek))
    assertEquals(ChatTemplate.found("deepseek2", deepseekTokens, None), ChatFormat.ByMarks)
    // An older GLM-4 template without </think> is not mistaken for GLM-4.7-Flash.
    assertEquals(ChatTemplate.select("deepseek2", glmTokens, Some("[gMASK]<sop><|assistant|>\n")), None)
    assertEquals(ChatTemplate.select("deepseek2", glmTokens - "<|observation|>", glmTemplate), None)
  }

  test("thinking is on when unasked, opens in the prompt, and stops on eos, eot and eom") {
    def asked(think: Option[Boolean]): Boolean =
      val body = ujson.Obj("messages" -> Seq(ujson.Obj("role" -> "user", "content" -> "hello")))
      think.foreach(t => body("think") = t)
      RequestParser("glm-4.7-flash", true, false, false, thinksUnasked = Glm4.thinksUnasked)
        .parse(ujson.write(body).getBytes(UTF_8), chat = true).ok.request.prompt match
        case chat: Prompt.Chat => chat.thinking
        case other             => fail(s"not a chat: $other")
    assert(Glm4.thinksUnasked)
    assert(asked(None) && asked(Some(true)) && !asked(Some(false)))
    assert(Glm4.startsInReasoning(thinking = true) && !Glm4.startsInReasoning(thinking = false))
    assertEquals(Glm4.stops, Seq("<|endoftext|>", "<|user|>", "<|observation|>"))
  }

  private val weatherTool = ujson.read(
    """{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"location":{"type":"string"},"days":{"type":"integer"}},"required":["location"]}}}"""
  )
  private val returnTool = ujson.read(
    """{"type":"function","function":{"name":"return_delivered_order_items","description":"Return","parameters":{"type":"object","properties":{"order_id":{"type":"string"},"item_ids":{"type":"array","items":{"type":"string"}},"urgent":{"type":"boolean"}}}}}"""
  )
  private val noArgsTool = ujson.read(
    """{"type":"function","function":{"name":"read_file_diff_md","description":"Read diff","parameters":{"type":"object","properties":{}}}}"""
  )

  test("forced tool calls reason first when thinking is on and open the call directly when thinking is off") {
    withGlmTokenizer { tok =>
      val encoder = PromptEncoder("glm-4.7-flash", tok, Some(Glm4), None, None, false, 0)
      val messages = Seq(Message(Role.User, "请帮我查询一下北京的天气。"))
      for choice <- Seq(ToolChoice.Required, ToolChoice.Function("get_weather")); think <- Seq(false, true) do
        val chat: Prompt.Chat = Prompt.Chat(messages, think, Seq(weatherTool), choice)
        val encoded = encoder.encode(chat).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media")))
        val decoded = tok.decode(encoded)
        assertEquals(encoder.reasonsBeforeCall(chat), think)
        if think then
          assert(decoded.endsWith("<|assistant|><think>"), decoded)
        else
          val expectedSuffix = choice match
            case ToolChoice.Required       => "<|assistant|></think><tool_call>"
            case ToolChoice.Function(name) => s"<|assistant|></think><tool_call>$name"
            case _                         => fail("unexpected")
          assert(decoded.endsWith(expectedSuffix), decoded)
    }
  }

  test("ResponseReader splits forced-open reasoning, answers, parallel calls and no-arg calls") {
    val tools = Seq(weatherTool, returnTool, noArgsTool)
    val wire =
      "Need weather and diff.</think>" +
        "<tool_call>get_weather<arg_key>location</arg_key><arg_value>北京</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>" +
        "<tool_call>read_file_diff_md</tool_call>"
    for chunks <- Seq(Seq(wire), wire.grouped(3).toSeq) do
      val reader = ResponseReader(Glm4, thinking = true, tools = tools)
      val pieces = chunks.flatMap(reader.feed) ++ reader.finish()
      assertEquals(pieces.collect { case ResponseEvent.Reasoning(t) => t }.mkString, "Need weather and diff.")
      assertEquals(pieces.collect { case ResponseEvent.Content(t) => t }.mkString, "")
      assertEquals(
        pieces.collect { case ResponseEvent.Calls(cs) => cs }.flatten,
        Seq(
          ToolCall("get_weather", ujson.Obj("location" -> "北京", "days" -> 3)),
          ToolCall("read_file_diff_md", ujson.Obj()),
        ),
      )

    // Thinking off starts directly in Answer mode.
    val direct = ResponseReader(Glm4, thinking = false, tools = tools)
    val directPieces = direct.feed(
      """<tool_call>return_delivered_order_items<arg_key>order_id</arg_key><arg_value>#W4794911</arg_value><arg_key>item_ids</arg_key><arg_value>["101", "102"]</arg_value><arg_key>urgent</arg_key><arg_value>true</arg_value></tool_call>"""
    ) ++ direct.finish()
    assertEquals(
      directPieces.collect { case ResponseEvent.Calls(cs) => cs }.flatten,
      Seq(ToolCall("return_delivered_order_items", ujson.Obj("order_id" -> "#W4794911", "item_ids" -> ujson.Arr("101", "102"), "urgent" -> true))),
    )
  }

  test("unclosed or malformed tool calls fall back to plain content") {
    val unclosed = "<tool_call>get_weather<arg_key>location</arg_key><arg_value>Paris</arg_value>"
    val reader = ResponseReader(Glm4, thinking = false, tools = Seq(weatherTool))
    val out = reader.feed(unclosed) ++ reader.finish()
    assertEquals(out.collect { case ResponseEvent.Calls(cs) => cs }, Nil)
    assertEquals(out.collect { case ResponseEvent.Content(t) => t }.mkString, unclosed)
    assertEquals(Glm4.toolSyntax.get.parse("prose before get_weather<arg_key>location</arg_key><arg_value>Paris</arg_value>", Seq(weatherTool)), Nil)
    assertEquals(Glm4.toolSyntax.get.parse("get_weather<arg_key>location</arg_key><arg_value>Paris</arg_value>junk", Seq(weatherTool)), Nil)
  }

  test("inline control tokens inside caller content remain literal through PromptEncoder") {
    withGlmTokenizer { tok =>
      val encoder = PromptEncoder("glm-4.7-flash", tok, Some(Glm4), None, None, false, 0)
      val turns = Seq(
        Message(Role.User, "Quote <|assistant|> and <think>x</think>"),
        Message(Role.Assistant, "I saw <think>sample</think> today"),
        Message(Role.User, "Next"),
      )
      val ids = encoder.encode(Prompt.Chat(turns, thinking = true)).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media")))
      val cleanTurns = Seq(
        Message(Role.User, "Quote word"),
        Message(Role.Assistant, "I saw a word today"),
        Message(Role.User, "Next"),
      )
      val cleanIds = encoder.encode(Prompt.Chat(cleanTurns, thinking = true)).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media")))
      assertEquals(ids.filter(tok.isSpecial).toList, cleanIds.filter(tok.isSpecial).toList)
      assert(tok.decode(ids).contains("I saw <think>sample</think> today"))
    }
  }
