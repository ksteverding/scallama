package scallama.tokenizer

import java.nio.file.{Files, Path}
import java.time.LocalDate
import scallama.{Fixtures, Prompt, PromptEncoder}
import scallama.backend.Backend
import scallama.gguf.GgufFile
import scallama.model.{ModelStore, Reading}
import scallama.vision.{Image, ImageEncoder, ImageInput, PreparedImage, Size}
import templates.{Harmony, Qwen3Coder, SmolVLM, Turns}
import scala.util.Using

private[scallama] object PromptParityCases:
  import ChatTemplate.*
  import Fixtures.ok

  val day = LocalDate.of(2026, 11, 30)
  /** Gemma 2 came after the baseline of the other rows: its format on every vocabulary and
    * its vocabulary under every format were recorded on the last revision that had the family
    * and still encoded a prompt as one string, into fixture files of their own.
    */
  val Later = "gemma2"
  def later(model: String, family: String): Boolean = model == "gemma2:2b" || family == Later

  /** Formats that write another text than when the rows were recorded. `PublishedTemplatesSuite`
    * compares them with the publishers' templates.
    */
  val Renewed = Set("qwen35", "qwen35-thinking", "deepseek")

  /** Plain turns took the white space off every text when the rows were recorded. Most now keep it,
    * so these formats get texts without any.
    */
  val Trimmed = Set("chatml", "mistral", "phi")

  val formats: Seq[(String, ChatTemplate)] = Seq(
    "harmony-ollama" -> Harmony.fromTemplate(None, () => day),
    "harmony-publisher" -> Harmony.fromTemplate(Some("to=assistant<|channel|>commentary"), () => day),
    "gemma3" -> Gemma3, "gemma4" -> Gemma4, "gemma4-bare" -> Gemma4Bare,
    "qwen3" -> Qwen3, "qwen3-thinking" -> Qwen3Thinking, "qwen35" -> Qwen35, "qwen35-thinking" -> Qwen35Thinking,
    "coder" -> Qwen3Coder(""), "coder-gguf" -> Qwen3Coder("macro render_item_list("),
    "granite" -> Granite4, "llama3" -> Llama3, "lfm3" -> Lfm3, "mimo" -> MiMo, "smolvlm" -> SmolVLM,
    "chatml" -> Turns.chatMl(Some("Default system.")),
    // Turns with tags that are text and without a system turn. No model's format is this one today.
    "mistral" -> Turns(role => if role == Role.Assistant then "" else "[INST] ", role => if role == Role.Assistant then "</s>" else "[/INST]",
      Seq("</s>"), systemTurn = false, answerOpening = Some("")),
    "deepseek" -> Turns.DeepSeek, "phi" -> Turns(Turns.Phi.open, Turns.Phi.close, Turns.Phi.stops),
    // By its family, not by name: this file also has to compile on the pinned revision, which has no Gemma 2.
    Later -> ChatTemplate.select(Later, Set("<start_of_turn>")).getOrElse(Gemma3))

  // All three loadable GGUF tokenizer models, every installed pre-tokenizer, scored vocabularies
  // with and without a space prefix, and the native vocabularies involved in tool and media history.
  val models = Seq("gpt-oss:20b", "gemma3:4b", "mistral:7b", "gemma4:e2b", "qwen3:0.6b", "qwen3.5:0.8b",
    "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf", "llama3.2:1b", "lfm3-vl:2b", "granite4.2:3b", "granite3.3:2b",
    "Mistral-Nemo-Instruct-2407-Q4_0.gguf", "SmolVLM-256M-Instruct-Q8_0.gguf", "phi4-mini:latest", "deepseek-r1:1.5b",
    "kev:0.8b-q8_0", "tev1:0.8b", "d3:2b", "d1:3b", "d1-omni:600m", "clef-flash:9b", "nimble:9b",
    "embeddinggemma-2:740m", "lfm3-omni:2b", "gemma2:2b")

  def path(model: String): Option[Path] =
    val cache = Path.of(sys.env.getOrElse("XDG_CACHE_HOME", s"${sys.props("user.home")}/.cache"), "scallama", "models")
    ModelStore.resolve(model).toOption.orElse(Some(cache.resolve(model)).filter(Files.isRegularFile(_)))

  def tokenizer(path: Path): Tokenizer = Using.resource(GgufFile.open(path))(Tokenizer.fromGguf)

  val lookup = ujson.read("""{"type":"function","function":{"name":"lookup","description":"Find a city.","parameters":{"type":"object","properties":{"city":{"type":"string","description":"City name."}},"required":["city"]}}}""")
  private val python = ujson.read("""{"type":"function","function":{"name":"python","description":"Evaluate."}}""")
  private def schema(properties: String) = HistoryJson(s"""{"name":"schema","description":"Test.","parameters":{"type":"object","properties":{$properties}}}""")
  private val arrays = schema(""""cities":{"type":"array","items":{"type":"string"}},"meta":{"type":"object"}""")
  private val unions = schema(""""choice":{"oneOf":[{"type":"string"},{"type":"integer"}]},"place":{"type":"string","nullable":true},"count":{"type":"integer","default":3}""")
  private val user = Message(Role.User, "  Find Zürich 42. 東京\n")
  private val system = Message(Role.System, " Check twice. ")
  private val assistant = Message(Role.Assistant, "Hello")
  private val before = Seq(system, user)
  private val query = Seq(Message(Role.Assistant, "", Seq(ToolCall("lookup", ujson.Obj("city" -> "Bern"))), Some("Check.")), Message(Role.Tool, "Bern."))
  private val past = before ++ query ++ Seq(assistant, user)
  case class History(name: String, messages: Seq[Message], tools: Seq[ujson.Value] = Nil, thinking: Boolean = false,
      stable: Boolean = false, choice: ToolChoice = ToolChoice.Auto, automatic: Boolean = false):
    def trimmed: History = copy(messages = messages.map(m => m.copy(content = m.content.trim)))

  val histories = Seq(
    History("plain", Seq(user)), History("leading-systems", Seq(system, system, assistant, user)),
    History("assistant", before ++ Seq(assistant, user)), History("thinking", before :+ Message(Role.Assistant, "Answer", reasoning = Some(" Why? ")), thinking = true),
    History("catalog", before, Seq(lookup)), History("auto-catalog", before, Seq(lookup), automatic = true),
    History("call-result", before ++ query, Seq(lookup)), History("later-final", past, Seq(lookup)),
    History("stable-final", past, Seq(lookup), thinking = true, stable = true), History("prefill", before :+ assistant),
    History("named-prefill", before :+ assistant, Seq(lookup), choice = ToolChoice.Function("lookup")),
    History("required-prefill", before :+ assistant, Seq(lookup), choice = ToolChoice.Required),
    History("required", before, Seq(lookup), choice = ToolChoice.Required), History("named", before, Seq(lookup), choice = ToolChoice.Function("lookup")),
    History("python-named", before, Seq(python), choice = ToolChoice.Function("python")), History("python-required", before, Seq(python), choice = ToolChoice.Required),
    History("python-history", before ++ Seq(Message(Role.Assistant, "", Seq(ToolCall("python", ujson.Obj("code" -> "print(4)")))), Message(Role.Tool, "4")), Seq(python)),
    History("array-catalog", before, Seq(arrays)), History("union-catalog", before, Seq(unions)),
    History("schema-extensions", before, Seq(schema(""""distance":{"type":"string","tool_call":true,"x-unit":{"labels":["km","m"]}}"""))),
    History("image", Seq(Message(Role.User, " Describe it."))))

  // A deterministic single pixel exercises the real encoder's splitting, surrounding tokens and
  // source numbering even on a host without a projector or a device.
  private val pixel = new ImageInput:
    val cell = 1
    def targetSize(width: Int, height: Int) = Size(1, 1)
    def reading = Reading.Together
    def encoder(backend: Backend): ImageEncoder = throw UnsupportedOperationException("token fixture")
    override def prepare(encoded: Array[Byte]) = Right(PreparedImage(Image(1, 1, Array.fill(3)(0.toByte)), 1, 1, "pixel"))

  def ids(format: ChatTemplate, history: History, tok: Tokenizer, includeImage: Boolean = true): Array[Int] =
    val encoder = PromptEncoder("parity", tok, Some(format), Some(pixel), None, history.stable, 0)
    val messages = if history.name == "image" && includeImage && encoder.supportsImages then
      Seq(Message(Role.User, Message.MediaMark + " Describe it.", media = Seq(Media.Image(Array(0.toByte)))))
    else history.messages
    encoder.encode(Prompt.Chat(messages, history.thinking, history.tools, history.choice), history.automatic, json = None).ok.inputs
      .map(_.fold(identity)((source, row) => -(1 + source.hashCode * 4096 + row)))
