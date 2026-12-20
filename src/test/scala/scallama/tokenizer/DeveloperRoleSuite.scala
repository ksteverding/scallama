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
    "turns-mistral" -> Turns.Mistral,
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
