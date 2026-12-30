package scallama.tokenizer

import scala.io.Source
import scala.util.Using
import scallama.{Fixtures, MadeUpGguf, Prompt, PromptEncoder}

/** The Instruct releases of Qwen3 and Qwen3-VL. The publisher's own templates wrote the prompts these
  * tests compare with (`tools/measure/qwen_instruct_reference.py`).
  */
class Qwen3InstructSuite extends munit.FunSuite:
  import Fixtures.ok

  private val reference =
    Using.resource(Source.fromResource("qwen3-instruct/reference.json", getClass.getClassLoader))(s => HistoryJson(s.mkString))

  private def message(turn: ujson.Value): Message =
    val calls = turn.obj.get("tool_calls").toSeq.flatMap(_.arr).map(_("function")).map(f => ToolCall(f("name").str, f("arguments")))
    Message(Role.parse(turn("role").str).get, turn("content").str, calls, turn.obj.get("reasoning_content").map(_.str))

  private def format(architecture: String, template: String): ChatTemplate = ChatTemplate.select(architecture, _ => true, Some(template)).get

  for (architecture, family) <- Seq("qwen3" -> "text", "qwen3moe" -> "text", "qwen3vl" -> "vision") do
    test(s"$architecture: an Instruct file is written as its own template writes it, whatever is asked about thoughts") {
      val published = reference("families")(family)
      val template = format(architecture, published("template").str)
      for (name, prompt) <- published("prompts").obj; thinking <- Seq(false, true); stable <- Seq(false, true) do
        val conversation = reference("cases")(name)
        val tools = conversation.obj.get("tools").toSeq.flatMap(_.arr)
        assertEquals(template.render(conversation("messages").arr.toSeq.map(message), thinking, tools, stable), prompt.str,
          s"$name, thinking $thinking, stable $stable")
    }

  // Some files of the 235B carry a template of their packager, which can repeat the thoughts of past turns.
  test("the beginning of the new answer decides, not what a template does with past turns") {
    val past = """{{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}"""
    val header = """{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}"""
    val switch = """{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- endif %}"""
    assertEquals(format("qwen3moe", past + header), ChatTemplate.Qwen3Instruct)
    assertEquals(format("qwen3moe", past + header + switch), ChatTemplate.Qwen3)
  }

  test("a demanded call follows the header of the answer, even where the caller wants thoughts") {
    import MadeUpGguf.Meta
    val controls = Seq("<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<think>", "</think>")
    val letters = (('!' to '~') ++ Seq('Ġ', 'Ċ')).map(_.toString)
    val vocabulary = Seq("tokenizer.ggml.model" -> Meta.Str("gpt2"), "tokenizer.ggml.eos_token_id" -> Meta.Num(1),
      "tokenizer.ggml.tokens" -> Meta.Strings(controls ++ letters), "tokenizer.ggml.token_type" -> Meta.Ints(controls.map(_ => 3) ++ letters.map(_ => 1)))
    val tokenizer = MadeUpGguf.withFile(vocabulary, Nil)(Tokenizer.fromGguf)
    val clock = reference("cases")("tools alone")("tools")(0)
    val chat = Prompt.Chat(Seq(Message(Role.User, "Hi")), thinking = true, tools = Seq(clock), choice = ToolChoice.Function("clock"))
    def end(template: ChatTemplate): String =
      val encoder = PromptEncoder("fixture", tokenizer, Some(template), None, None, false, 0)
      val ids = encoder.encode(chat).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media row")))
      tokenizer.decode(ids).split("<\\|im_start\\|>").last
    assertEquals(end(ChatTemplate.Qwen3Instruct), "assistant\n<tool_call>\n{\"name\": \"clock\", \"arguments\": {")
    assertEquals(end(ChatTemplate.Qwen3), "assistant\n<think>\n")
  }
