package scallama.tokenizer

import scala.util.Using
import scallama.{Prompt, PromptEncoder}
import scallama.Fixtures.ok
import scallama.gguf.GgufFile
import scallama.model.ModelStore

/** Qwen3.5 asks for and writes its tool calls as `<function=…>` and `<parameter=…>` elements,
  * as Qwen3-Coder does, not as the JSON object of Qwen3. The prompts here were rendered from
  * the template of qwen3.5 (9B) with Jinja, and the calls are what that template's own history
  * format shows.
  */
class Qwen35ToolSuite extends munit.FunSuite:
  /** The template a model of the local store carries, if the model is there. */
  private def own(ref: String): Option[String] =
    ModelStore.resolve(ref).toOption.map(GgufFile.open).flatMap(_.get[String]("tokenizer.chat_template"))

  private val signature = "assistant\\n<think>\\n <function=fn> <parameter=arg>"
  private def selected(source: String) = ChatTemplate.select("qwen35", _ => true, Some(source)).get

  private val thinking = selected(signature)

  private val tool = ujson.read("""{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"tags":{"type":"array","items":{"type":"string"}}},"required":["city"]}}}""")
  private val wire = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"
  private val expected = ToolCall("get_weather", ujson.Obj("city" -> "Paris", "days" -> 3))

  private def read(template: ChatTemplate, chunks: Seq[String], thinking: Boolean = false): Seq[ResponseEvent] =
    val reader = ResponseReader(template, thinking, Seq(tool))
    chunks.flatMap(reader.feed) ++ reader.finish()

  private def calls(pieces: Seq[ResponseEvent]): Seq[ToolCall] = pieces.collect { case ResponseEvent.Calls(cs) => cs }.flatten

  test("a model whose template writes XML calls reads them, whole or in single characters") {
    val template = selected(signature)
    for chunks <- Seq(Seq(wire), wire.map(_.toString)) do
      assertEquals(calls(read(template, chunks)), Seq(expected))
  }

  test("a call after reasoning and after prose is read, and the prose and the reasoning stay") {
    val pieces = read(thinking, Seq("need the tool</think>\n\nLet me look.\n\n" + wire), thinking = true)
    assertEquals(calls(pieces), Seq(expected))
    assertEquals(pieces.collect { case ResponseEvent.Reasoning(s) => s }.mkString, "need the tool")
    assertEquals(pieces.collect { case ResponseEvent.Content(s) => s }.mkString.trim, "Let me look.")
  }

  test("a model that opens its own reasoning block reasons, then calls") {
    val pieces = read(selected("<function=fn> <parameter=arg>"), Seq("<think>\nneed the tool\n</think>\n\n" + wire), thinking = true)
    assertEquals(calls(pieces), Seq(expected))
    assertEquals(pieces.collect { case ResponseEvent.Reasoning(s) => s }.mkString.trim, "need the tool")
  }

  test("a JSON call is not one of this family") {
    val json = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>"
    assertEquals(calls(read(selected(signature), Seq(json))), Nil)
  }

  test("the family is chosen by what the file's template says, and tools of the other Qwen3 stay JSON") {
    assertEquals(selected(signature), ChatTemplate.Qwen35Thinking)
    assertEquals(selected("<function=fn> <parameter=arg>"), ChatTemplate.Qwen35)
    assertEquals(selected("assistant\\n<think>\\n <tool_call>"), ChatTemplate.Qwen3Thinking)
    val templates = Seq(signature, "<function=fn> <parameter=arg>", "assistant\\n<think>\\n <tool_call>", "enable_thinking <function= <parameter= {{- '<think>\\n' }}")
    assertEquals(templates.flatMap(t => ChatTemplate.select("qwen35moe", _ => true, Some(t))), templates.map(selected))
    assertEquals(ChatTemplate.select("qwen3", _ => true, Some("<function=fn> <parameter=arg>")), Some(ChatTemplate.Qwen3))
    assertEquals(ChatTemplate.Qwen3.toolSyntax.map(_.jsonArguments), Some(true))
  }

  test("the models of the local store read the call in the form their own template shows") {
    val sources = Seq("qwen3.5:0.8b", "qwen3.5:latest", "qwen3.6:35b").flatMap(ref => own(ref).map(ref -> _))
    assume(sources.nonEmpty, "no local Qwen3.5 model")
    for (ref, source) <- sources do
      assertEquals(calls(read(selected(source), Seq(wire))), Seq(expected), ref)
  }

  for ref <- Seq("qwen3.5:0.8b", "qwen3.5:latest", "qwen3.6:35b") do
    test(s"$ref encodes both thinking settings as its GGUF template does and reads the matching channel") {
      val path = ModelStore.resolve(ref).toOption
      assume(path.nonEmpty, s"$ref is unavailable")
      val encoder = Using.resource(GgufFile.open(path.get)) { file =>
        val tok = Tokenizer.fromGguf(file)
        val format = ChatTemplate.select(file[String]("general.architecture"), tok.specialToken(_).isDefined, ModelStore.chatTemplate(ref, file))
        PromptEncoder(ref, tok, format, None, None, false, 0)
      }
      // Jinja renders of each GGUF with add_generation_prompt and enable_thinking set
      // explicitly, encoded with Hugging Face Tokenizers and that file's BPE vocabulary.
      val turn = List(248045, 846, 198, 3710, 369, 220, 16, 22, 2942, 220, 17, 18, 30, 248046, 198, 248045, 74455, 198)
      val messages = Seq(Message(Role.User, "What is 17 times 23?"))
      for (think, suffix) <- Seq(false -> List(248068, 271, 248069, 271), true -> List(248068, 198)) do
        val prompt: Prompt.Chat = Prompt.Chat(messages, thinking = think)
        val ids = encoder.encode(prompt).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media row")))
        assertEquals(ids.toList, turn ++ suffix, s"think=$think")
        val reader = encoder.reader(prompt)
        val pieces = reader.feed(if think then "17 times 20 is 340.</think>391" else "391") ++ reader.finish()
        assertEquals(pieces.collect { case ResponseEvent.Reasoning(text) => text }.mkString, if think then "17 times 20 is 340." else "")
        assertEquals(pieces.collect { case ResponseEvent.Content(text) => text }.mkString, "391")
    }

  private val jinjaTool = """{"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}}}, "required": ["city"]}}}"""

  private val reminder =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n" +
      "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n" +
      "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n" +
      "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n" +
      "- Required parameters MUST be specified\n" +
      "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n" +
      "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>"

  test("the prompt is what the template of qwen3.5 renders: signatures, the reminder, calls and results of the history") {
    val history = Seq(
      Message(Role.System, "Be brief."),
      Message(Role.User, "Weather in Paris?"),
      Message(Role.Assistant, "Let me look.", Seq(
        ToolCall("get_weather", HistoryJson("""{"city": "Paris", "days": 3, "tags": ["a", "b"], "metric": true}""")),
        ToolCall("get_weather", ujson.Obj("city" -> "Rome")))),
      Message(Role.Tool, "sunny"),
      Message(Role.Tool, "rain"),
      Message(Role.User, "Thanks"),
    )
    val head = "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n" + jinjaTool + "\n</tools>" + reminder +
      "\n\nBe brief.<|im_end|>\n<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\nLet me look.\n\n" +
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n<parameter=metric>\nTrue\n</parameter>\n</function>\n</tool_call>\n" +
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call><|im_end|>\n" +
      "<|im_start|>user\n<tool_response>\nsunny\n</tool_response>\n<tool_response>\nrain\n</tool_response><|im_end|>\n<|im_start|>user\nThanks<|im_end|>\n<|im_start|>assistant\n"
    assertEquals(thinking.render(history, true, Seq(tool)), head + "<think>\n")
    assertEquals(thinking.render(history, false, Seq(tool)), head + "<think>\n\n</think>\n\n")
    assertEquals(thinking.render(history.slice(1, 2), true), "<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n<think>\n")
  }
