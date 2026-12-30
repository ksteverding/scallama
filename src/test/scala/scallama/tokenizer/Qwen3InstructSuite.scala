package scallama.tokenizer

import scallama.{Fixtures, MadeUpGguf, Prompt, PromptEncoder}

/** The Instruct releases of Qwen3 and Qwen3-VL, which have no block for thoughts. */
class Qwen3InstructSuite extends munit.FunSuite:
  import Fixtures.ok

  private def format(architecture: String, template: String): ChatTemplate = ChatTemplate.select(architecture, _ => true, Some(template)).get

  for name <- Seq("Qwen3 30B Instruct", "Qwen3-VL 4B Instruct") do
    test(s"$name: the prompt is the same whatever is asked about thoughts") {
      val file = PublishedTemplates.files.toMap.apply(name)
      assertEquals(file.format, ChatTemplate.Qwen3Instruct)
      for (label, prompt) <- file.prompts; thinking <- Seq(false, true); stable <- Seq(false, true) do
        val request = PublishedTemplates.requests(label)
        assertEquals(file.format.render(request.messages, thinking, request.tools, stable), prompt, s"$label, thinking $thinking, stable $stable")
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
    val clock = PublishedTemplates.requests("steps with tools").tools.head
    val chat = Prompt.Chat(Seq(Message(Role.User, "Hi")), thinking = true, tools = Seq(clock), choice = ToolChoice.Function("clock"))
    def end(template: ChatTemplate): String =
      val encoder = PromptEncoder("fixture", tokenizer, Some(template), None, None, false, 0)
      val ids = encoder.encode(chat).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media row")))
      tokenizer.decode(ids).split("<\\|im_start\\|>").last
    assertEquals(end(ChatTemplate.Qwen3Instruct), "assistant\n<tool_call>\n{\"name\": \"clock\", \"arguments\": {")
    assertEquals(end(ChatTemplate.Qwen3), "assistant\n<think>\n")
  }
