package scallama.tokenizer

import java.nio.charset.StandardCharsets.UTF_8
import java.security.MessageDigest
import java.util.HexFormat

/** Prompts worked out from Qwen/Qwen3.8-Flash-Next at 812d96e1, chat_template.jinja,
  * with add_generation_prompt. That file is byte for byte the template of Qwen3.8 27B. The
  * digests cover the full wording of the effort instructions.
  */
class FlashNextTemplateSuite extends munit.FunSuite:
  private val template = ChatTemplate.select("qwen4exp", _ => true, Some(PublishedTemplates.flashNext)).get
  private val hi = Seq(Message(Role.User, "Hi"))
  private val opening = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"

  private def digest(prompt: String): String =
    HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(prompt.getBytes(UTF_8)))

  test("Flash Next defaults to xhigh and opens a thought on its own line") {
    val prompt = template.render(hi, thinking = true)
    assertEquals(template.defaultEffort, Some(ReasoningEffort.XHigh))
    assert(template.thinksUnasked && template.startsInReasoning(thinking = true))
    for effort <- Seq(ReasoningEffort.High, ReasoningEffort.XHigh, ReasoningEffort.Max) do
      assertEquals(prompt, template.withEffort(Some(effort)).render(hi, thinking = true))
    assert(prompt.endsWith(opening + "<think>\n"), prompt)
    assertEquals(digest(prompt), "596929565581b70ced55a351d5ea684eae3f83f0cb37e98d59e44ba77b5b365f", prompt)
  }

  test("medium opens a thought without adding a system turn") {
    val medium = template.withEffort(Some(ReasoningEffort.Medium))
    assertEquals(medium.render(hi, thinking = true), opening + "<think>\n")
  }

  test("low uses the short reasoning instructions") {
    val prompt = template.withEffort(Some(ReasoningEffort.Low)).render(hi, thinking = true)
    assertEquals(digest(prompt), "a977b3c6cefccfe971024812bf588ea4485c9279a5f600268198433ac2f24693", prompt)
  }

  test("turning thinking off leaves an empty thought and only the caller's system message") {
    val direct = opening + "<think>\n\n</think>\n\n"
    assert(!template.startsInReasoning(thinking = false))
    assertEquals(template.render(hi, thinking = false), direct)
    val history = Message(Role.System, "Be brief.") +: hi
    assertEquals(template.render(history, thinking = false), "<|im_start|>system\nBe brief.<|im_end|>\n" + direct)
  }

  test("earlier assistant turns keep their reasoning, including an empty block") {
    val history = Seq(
      Message(Role.User, "One?"),
      Message(Role.Assistant, "1", reasoning = Some(" Count. ")),
      Message(Role.User, "Two?"),
      Message(Role.Assistant, "2"),
      Message(Role.User, "Three?"))
    val expected = "<|im_start|>user\nOne?<|im_end|>\n<|im_start|>assistant\n<think>\nCount.\n</think>\n\n1<|im_end|>\n" +
      "<|im_start|>user\nTwo?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n2<|im_end|>\n" +
      "<|im_start|>user\nThree?<|im_end|>\n<|im_start|>assistant\n<think>\n"
    assertEquals(template.withEffort(Some(ReasoningEffort.Medium)).render(history, thinking = true), expected)
  }

  test("parallel XML calls have one user turn for their results") {
    val history = Seq(
      Message(Role.User, "Weather?"),
      Message(Role.Assistant, "Checking.", Seq(
        ToolCall("weather", ujson.Obj("city" -> "Paris")),
        ToolCall("weather", ujson.Obj("city" -> "Rome")))),
      Message(Role.Tool, "Rain"),
      Message(Role.Tool, "Sun"))
    val expected = "<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nChecking.\n\n" +
      "<tool_call>\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n" +
      "<tool_call>\n<function=weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call><|im_end|>\n" +
      "<|im_start|>user\n<tool_response>\nRain\n</tool_response>\n<tool_response>\nSun\n</tool_response><|im_end|>\n" +
      "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assertEquals(template.render(history, thinking = false), expected)
  }

  test("the instruction, tools and system text share a turn and XML parameters use JSON booleans") {
    val messages = Seq(Message(Role.System, " Brief. "), Message(Role.User, " Hi "),
      Message(Role.Assistant, "", Seq(ToolCall("weather", ujson.Obj("now" -> true)))), Message(Role.Tool, " Sun "))
    val tools = Seq(ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "weather")))
    val text = template.render(messages, thinking = true, tools)
    assert(text.startsWith("<|im_start|>system\nReasoning effort is set to xhigh."), text)
    assert(text.contains("final answer.\n\n# Tools\n\nYou have access to the following functions:"), text)
    assert(text.contains("</IMPORTANT>\n\nBrief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>"), text)
    assert(text.contains("<parameter=now>\ntrue\n</parameter>"), text)
    assert(text.contains("<tool_response>\nSun\n</tool_response>"), text)
  }

  test("leading system and developer instructions go into one turn with or without tools") {
    val messages = Seq(Message(Role.System, " A "), Message(Role.System, " "), Message(Role.Developer, " B ")) ++ hi
    val single = Message(Role.System, "A\nB") +: hi
    val tool = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "weather"))
    for tools <- Seq(Nil, Seq(tool)) do
      assertEquals(template.render(messages, thinking = true, tools), template.render(single, thinking = true, tools))
  }
