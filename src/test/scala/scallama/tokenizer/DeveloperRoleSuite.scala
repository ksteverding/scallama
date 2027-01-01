package scallama.tokenizer

import java.time.LocalDate
import scallama.tokenizer.templates.*

/** A developer message is its own turn for Flint and the system turn of every other family. */
class DeveloperRoleSuite extends munit.FunSuite:
  private val day = LocalDate.of(2026, 12, 15)
  private val tool = ujson.read("""{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}""")

  private val families: Seq[(String, ChatTemplate)] = Seq(
    "gemma2" -> Gemma2,
    "gemma3" -> Gemma3,
    "gemma4" -> Gemma4,
    "gemma4-bare" -> Gemma4Bare,
    "glm4" -> Glm4,
    "granite3" -> new Granite3Format(() => day),
    "granite4" -> Granite4,
    "harmony-ollama" -> Harmony.fromTemplate(None, () => day),
    "harmony-publisher" -> Harmony.fromTemplate(Some("to=assistant<|channel|>commentary"), () => day),
    "llama3" -> new Llama3Format(() => day),
    "mistral-v1" -> Mistral(Mistral.Generation.V1),
    "mistral-v3" -> Mistral(Mistral.Generation.V3),
    "mistral-v7" -> Mistral(Mistral.Generation.V7),
    "qwen3" -> Qwen3,
    "qwen3-thinking" -> Qwen3Thinking,
    "qwen3.5" -> Qwen35,
    "qwen3.5-thinking" -> Qwen35Thinking,
    "qwen3.5-switchable" -> Qwen35Switchable,
    "qwen3-coder" -> Qwen3Coder(""),
    "qwen3-coder-gguf" -> Qwen3Coder("macro render_item_list("),
    "qwen4" -> Qwen4(),
    "lfm2moe" -> ReasonedChatMl.Lfm2Moe,
    "lfm2moe-bare" -> ReasonedChatMl.Lfm2MoeBare,
    "lfm3" -> ReasonedChatMl.Lfm3,
    "lfm3-audio" -> ReasonedChatMl.Lfm3Audio,
    "mimo" -> ReasonedChatMl.MiMo,
    "smolvlm" -> SmolVLM,
    "chatml" -> Turns.chatMl(Some("Default system.")),
    "chatml-plain" -> Turns.chatMl(None),
    "deepseek" -> Turns.DeepSeek,
    "phi" -> Turns.Phi,
    "phi-medium" -> Turns.PhiMedium,
    "phi4" -> Turns.Phi4,
    "llama2" -> Turns.Llama2,
  )

  test("the role parser recognizes developer"):
    assertEquals(Role.parse("developer"), Some(Role.Developer))
    assertEquals(Role.Developer.tag, "developer")
    assertEquals(Message(Role.Developer, "Be brief.").asSystem.role, Role.System)

  test("every family other than Flint renders a developer message as its system turn"):
    for
      (name, template) <- families
      thinking <- Seq(false, true)
      tools <- Seq(Nil, Seq(tool))
    do
      val system = Seq(Message(Role.System, "Be brief."), Message(Role.User, "Hi"))
      val developer = Seq(Message(Role.Developer, "Be brief."), Message(Role.User, "Hi"))
      assertEquals(template.render(developer, thinking, tools), template.render(system, thinking, tools), s"$name thinking=$thinking tools=${tools.nonEmpty}")
      assertEquals(template.unfit(developer, tools), template.unfit(system, tools), s"$name tools=${tools.nonEmpty}")

  test("a late system or developer message changes no token before it in each format that keeps the prefix"):
    val prefix = Seq(Message(Role.System, "Lead."), Message(Role.User, "First."), Message(Role.Assistant, "Done. PREFIX-END"))
    val suffix = Message(Role.User, "Second.")
    val marker = "PREFIX-END"
    val moved = Set("mistral-v1", "mistral-v3")
    val keeping = families.filterNot((name, _) => moved(name)) :+ ("flint" -> Flint)
    for
      (name, template) <- keeping
      late <- Seq(Message(Role.System, "Late instruction."), Message(Role.Developer, "Late instruction."))
      thinking <- Seq(false, true)
      tools <- Seq(Nil, Seq(tool))
    do
      val base = template.render(prefix :+ suffix, thinking, tools)
      val withLate = template.render(prefix :+ late :+ suffix, thinking, tools)
      val at = withLate.indexOf(marker)
      assert(at >= 0, s"$name has no marker")
      val shared = base.zip(withLate).takeWhile((a, b) => a == b).length
      assert(shared >= at + marker.length,
        s"$name ${late.role.tag} thinking=$thinking tools=${tools.nonEmpty} changed text before the late message: shared $shared, marker ends ${at + marker.length}")
      val lateAt = withLate.indexOf("Late instruction.")
      assert(lateAt > at, s"$name ${late.role.tag} moved the late message before the prefix")

  test("GPT-OSS renders a later system or developer message in place as a developer turn"):
    val h = Harmony.fromTemplate(None, () => day)
    for role <- Seq(Role.System, Role.Developer) do
      val messages = Seq(Message(Role.System, "Lead."), Message(Role.User, "Hi."), Message(role, "Later."), Message(Role.User, "Bye."))
      val prompt = h.render(messages, thinking = false, Seq(tool))
      val late = s"${Harmony.Start}developer${Harmony.Body}Later.${Harmony.End}"
      assert(prompt.contains(s"${Harmony.Start}user${Harmony.Body}Hi.${Harmony.End}$late${Harmony.Start}user${Harmony.Body}Bye.${Harmony.End}"), prompt)
      val front = prompt.substring(0, prompt.indexOf(s"${Harmony.Start}user"))
      assert(front.contains("# Tools"), prompt)
      assert(!front.contains("Later."), prompt)
