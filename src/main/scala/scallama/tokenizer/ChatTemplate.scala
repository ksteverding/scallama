package scallama.tokenizer

import scala.annotation.unroll

/** The text or tokens that open and close a part of a model's text, such as a reasoning block,
  * a tool call or the rows of an image.
  */
final case class Markers[A](open: A, close: A)

/** Where the rows of a recording go among the tokens of a prompt. */
enum SoundPosition:
  case Between(markers: Markers[String])

  /** With nothing around them. */
  case Bare

enum ReasoningEffort(val tag: String):
  case Low extends ReasoningEffort("low")
  case Medium extends ReasoningEffort("medium")
  case High extends ReasoningEffort("high")

  /** Beyond high, for a model that knows a fourth effort (Qwen4). */
  case XHigh extends ReasoningEffort("xhigh")

  /** The highest effort the model knows, whatever it is called there. */
  case Max extends ReasoningEffort("max")

object ReasoningEffort:
  /** `minimal` is the lowest effort: no model here knows an effort below low. */
  def parse(text: String): Either[String, ReasoningEffort] =
    Option.when(text == "minimal")(Low).orElse(values.find(_.tag == text))
      .toRight(s"reasoning effort must be minimal, low, medium, high, xhigh or max (got '$text')")

/** Builds, from a conversation, the prompt text that a model family was trained on. It also
  * describes how to read the model's reply.
  */
trait ChatTemplate:
  /** The prompt up to and including the opening of the next assistant turn.
    *
    * @param tools         functions the model may call, as OpenAI tool objects
    *                      (`{"type": "function", "function": {"name": …, "parameters": …}}`)
    * @param stableHistory render earlier assistant turns the way they were generated, not the
    *                      way the family's own template rewrites them. Some families pre-fill
    *                      an empty reasoning block when thinking is off, and leave it out of
    *                      the history. Then every later turn differs from the cached sequence
    *                      right after the previous prompt. Keeping the block lets the whole
    *                      conversation be reused from the cache, at the price of a history
    *                      format the model was not trained on.
    */
  def renderParts(messages: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value] = Nil, stableHistory: Boolean = false): PromptText

  /** The whole prompt as one string, for display. Tokenization uses the typed parts. */
  final def render(messages: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value] = Nil, stableHistory: Boolean = false): String =
    renderParts(messages, thinking, tools, stableHistory).text

  /** The same format as a model with this tokenizer needs it. */
  private[scallama] def writtenFor(tokenizer: Tokenizer): ChatTemplate = this

  /** Set the effort for this request in formats that encode it in the prompt. */
  def withEffort(effort: Option[ReasoningEffort]): ChatTemplate = this

  /** State the schema of a JSON answer in formats that support it. */
  def withAnswerSchema(schema: Option[ujson.Value]): ChatTemplate = this

  /** The effort this family's prompt states when a request names none. */
  def defaultEffort: Option[ReasoningEffort] = Some(ReasoningEffort.Medium)

  /** Why the model cannot be asked for `effort`, where its template states efforts but has none equal to it. */
  def refusesEffort(effort: ReasoningEffort): Option[String] = None

  /** A channel already opened by an assistant prefix at the end of the supplied history. */
  def responseOpening(messages: Seq[Message]): PromptText = PromptText.empty

  /** What comes before an answer whose first token is already JSON, in a format where the
    * model writes a header itself.
    */
  def jsonOpening: PromptText = PromptText.empty

  /** The prompt for a strict automatic choice, which leaves the model free to answer directly. */
  def renderAutomaticParts(messages: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    renderParts(messages, thinking, tools, stableHistory)

  /** The prompt when the caller demands a call. It ends with the opening that the model
    * completes. A format that would otherwise continue an open assistant message closes it
    * first.
    */
  def renderDemandedParts(messages: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean, opening: PromptText): PromptText =
    renderParts(messages, thinking, tools, stableHistory) ++ opening

  private[scallama] def renderHistory(history: RenderHistory, thinking: Boolean, tools: Seq[ujson.Value], stable: Boolean,
      opening: PromptText, automatic: Boolean): PromptText =
    if opening.nonEmpty then renderDemandedParts(history.messages, thinking, tools, stable, opening)
    else if automatic then renderAutomaticParts(history.messages, thinking, tools, stable)
    else renderParts(history.messages, thinking, tools, stable)

  private[scallama] def responseOpening(messages: Seq[Message], thinking: Boolean): PromptText = responseOpening(messages)

  /** Why this format cannot write the conversation, where it cannot. The caller has to change
    * something. It is asked before `render`, which then does not need to handle that case.
    */
  def unfit(messages: Seq[Message], tools: Seq[ujson.Value]): Option[String] = None

  /** Special-token texts that end an assistant turn. */
  def stops: Seq[String]

  /** The text that opens and closes a reasoning block in the model's output. */
  def reasoningMarkers: Markers[String] = Markers("<think>", "</think>")

  /** Special tokens that open, separate and close the messages of a response, when the reader
    * recognizes them by their sampled token ID. The sequence is empty for formats whose
    * markers are ordinary text.
    */
  def frameTokens: Seq[String] = Nil

  /** What opens an assistant message in a format that has frame tokens. A demanded call comes
    * after it, once the model has reasoned.
    */
  def frameOpening: String = ""

  /** The header of an answer and the token that ends its message, in a format that has a frame
    * for answers. A model that must not call any of its tools is led into it after it has
    * reasoned. Its turn then ends with that message.
    */
  def answerFrame: Option[Markers[String]] = None

  /** Whether an assistant can speak to the user before it continues working, apart from its answer. */
  def hasCommentary: Boolean = false

  /** The markers of a reasoning block, where the block is taken out of the answer. Elsewhere they are ordinary text. */
  def thoughtMarkers: Option[Markers[String]] = Some(reasoningMarkers)

  /** Whether the prompt already opened a reasoning block, so the output starts inside one. */
  def startsInReasoning(thinking: Boolean): Boolean = false

  /** Whether the prompt states how much the model is to reason. In that case the prompt says
    * what the client asked for, even where the engine opens a thought before a demanded call.
    */
  def statesEffort: Boolean = false

  /** Whether the family reasons before every answer and has no trained way of not doing so. */
  def alwaysThinks: Boolean = false

  /** Whether a JSON answer without tools must follow a generated thought. */
  def reasonsBeforeJson: Boolean = false

  /** Whether the model's own template reasons when a request does not say. Its
    * `enable_thinking` defaults to true. A request's `think` still decides.
    */
  def thinksUnasked: Boolean = false

  /** How this family writes tool calls, or `None` if tools are not supported for it. */
  def toolSyntax: Option[ToolSyntax] = None

  /** The special tokens before and after the rows of an image, for families that take images. */
  def imageMarkers: Option[Markers[String]] = None

  /** Whether a picture is written as the rows of a Pixtral encoder, between its cell tokens. */
  def pixtralImages: Boolean = false

  /** Text that goes before and after an image with its markers. */
  def imageSurround: Markers[String] = Markers("", "")

  /** The tokens around the whole of a video, for the formats that have them. */
  def videoMarkers: Option[Markers[String]] = None

  /** Where the rows of a recording go among the tokens, if the format supports sound.
    *
    * @param withImages whether the model takes images too
    */
  def sound(withImages: Boolean): Option[SoundPosition] = None

/** How a model's chat format was found. */
enum ChatFormat:
  /** By the template of the model's family. */
  case OfFamily

  /** By the marks of a common format, whatever the family: plain turns. */
  case ByMarks

  /** Not at all: the model continues a text and holds no conversation. */
  case Unknown

/** Whether the model may, must not or must call a tool. */
enum ToolChoice:
  /** The model answers or calls, as it sees fit. */
  case Auto

  /** The model answers in words. Its tools are still in the prompt: a conversation begins with
    * them, and a request in that conversation without calls is meant to reuse that beginning.
    */
  case Never

  /** The model has to call one of the tools. */
  case Required

  /** The model has to call this function. */
  case Function(name: String)

  /** Whether the reply has to contain a call. */
  def demandsCall: Boolean = this match
    case Required | Function(_) => true
    case Auto | Never           => false

/** How a model family writes tool calls in its output. */
trait ToolSyntax:
  /** Whether the arguments of a call are written as one JSON object. */
  def jsonArguments: Boolean = false

  /** The beginning of a call, either of the named function (up to where its arguments start) or
    * of any function. An assistant turn opened with it leaves the model nothing to do but
    * complete the call.
    */
  def openingParts(function: Option[String], tools: Seq[ujson.Value] = Nil): PromptText
  final def opening(function: Option[String], tools: Seq[ujson.Value] = Nil): String = openingParts(function, tools).text

  /** The text that opens and closes a call, or `None` when a call is the entire message. */
  def markers: Option[Markers[String]]

  /** Reads the calls from the text between the markers, or from the whole message when there are
    * no markers. Formats that need sampled token IDs to authenticate a call return an empty
    * sequence here.
    */
  def parse(text: String, tools: Seq[ujson.Value]): Seq[ToolCall]

object ChatTemplate:
  /** The function description inside a tool object; bare function objects are accepted too. */
  private[scallama] def functionObject(tool: ujson.Value): Option[ujson.Obj] =
    tool.objOpt.map(_.getOrElse("function", tool)).collect { case fn: ujson.Obj => fn }

  private[tokenizer] def function(tool: ujson.Value): ujson.Value =
    functionObject(tool).getOrElse(throw IllegalArgumentException("a tool must contain a function object"))

  /** Runs of consecutive tool results are rendered together, so messages are grouped first. */
  private[tokenizer] def grouped(messages: Seq[Message]): Seq[Seq[Message]] =
    messages.foldLeft(Vector.empty[Vector[Message]]) { (groups, m) =>
      val previous = if m.role == Role.Tool then groups.lastOption else None
      previous match
        case Some(last) if last.head.role == Role.Tool => groups.init :+ (last :+ m)
        case _ => groups :+ Vector(m)
    }

  private[tokenizer] def trimNewlines(s: String): String = s.dropWhile(_ == '\n').reverse.dropWhile(_ == '\n').reverse

  export templates.{Flint, Gemma2, Gemma3, Gemma4, Gemma4Bare, Gemma4Family, Glm4, Granite4, Inkling2, Llama3, MuseGlimmer, NemoChonk, Qwen3, Qwen3Family, Qwen3Instruct, Qwen3Thinking, Qwen35, Qwen35Thinking, ReasonedChatMl, Turns}
  export templates.ReasonedChatMl.{Lfm2Moe, Lfm2MoeBare, Lfm3, Lfm3Audio, MiMo}

  /** Picks the template for a model, if its chat format is one that is known here. A family
    * with a template of its own gets that template (`ofFamily`). Any other model is recognized
    * by the marks of its format, whatever its architecture (`byMarks`). A model's size and name
    * can distinguish variants when a file lacks its template.
    */
  def select(architecture: String, hasSpecialToken: String => Boolean, ownTemplate: Option[String] = None,
      @unroll modelLabels: Seq[String] = Nil): Option[ChatTemplate] =
    ofFamily(architecture, hasSpecialToken, ownTemplate, modelLabels).orElse(fallback(architecture, hasSpecialToken, ownTemplate))

  // An incomplete Lightning vocabulary must not silently lose a stop or a delimiter.
  private def fallback(architecture: String, special: String => Boolean, template: Option[String]): Option[ChatTemplate] =
    if architecture == "nemotron_h_moe" then None else byMarks(architecture, special, template)

  /** How the format of a model was found. A user of a model that was never tried is told this. */
  def found(architecture: String, hasSpecialToken: String => Boolean, ownTemplate: Option[String] = None,
      @unroll modelLabels: Seq[String] = Nil): ChatFormat =
    if ofFamily(architecture, hasSpecialToken, ownTemplate, modelLabels).isDefined then ChatFormat.OfFamily
    else if fallback(architecture, hasSpecialToken, ownTemplate).isDefined then ChatFormat.ByMarks
    else ChatFormat.Unknown

  /** The template of a model's family. The engine tells apart families that changed format
    * over time by the special tokens in the vocabulary, or by the template the file carries
    * (`ownTemplate`, which is not interpreted).
    */
  private[tokenizer] def ofFamily(architecture: String, hasSpecialToken: String => Boolean, ownTemplate: Option[String],
      modelLabels: Seq[String]): Option[ChatTemplate] =
    def own(mark: String) = ownTemplate.exists(_.contains(mark))
    architecture match
      case "gpt-oss" => Some(templates.Harmony.fromTemplate(ownTemplate))
      case "muse-glimmer" => Some(templates.MuseGlimmer.fromTemplate(ownTemplate))
      case "nemochonk" => Some(NemoChonk())
      case "nemotron_h_moe" if Seq("</s>", "<|im_start|>", "<|im_end|>", "<think>", "</think>").forall(hasSpecialToken) =>
        Some(templates.Nemotron)
      case "inkling2_loop" => Some(templates.Inkling2())
      case "qwen4exp" =>
        val flashNext = ownTemplate.filter(templates.Qwen35Format.recognizes).map(templates.Qwen35Format.of(_).copy(thinksUnasked = true))
        flashNext.orElse(Some(templates.Qwen4()))
      case "flint"    => Some(templates.Flint)
      case "deepseek2" if templates.Glm4.recognizes(hasSpecialToken, ownTemplate) => Some(templates.Glm4)
      case "qwen3" | "qwen3moe" | "qwen3vl" | "qwen35" | "qwen35moe" =>
        Some(ownTemplate.fold[ChatTemplate](Qwen3)(qwen(architecture, _)))
      case "clef" => Some(Qwen3)
      case "lfm2moe" => templates.Lfm2MoeTemplate.select(ownTemplate, modelLabels)
      // Audio uses think tags in history only. The other LFM3 templates also append them to the generation prompt.
      case "lfm3" if ownTemplate.exists(answersAtOnce)          => Some(Lfm3Audio)
      case "lfm3"                                            => Some(Lfm3)
      case "granite" if hasSpecialToken("<|im_start|>")      => Some(Granite4)
      case "granite" if templates.Granite3.recognizes(hasSpecialToken) => Some(templates.Granite3)
      // Whether an empty reasoning block is pre-filled shows in the file's own template.
      case "gemma4" if ownTemplate.exists(!_.contains("<|channel>thought\\n<channel|>")) => Some(Gemma4Bare)
      case "gemma4"                                          => Some(Gemma4)
      case "gemma3"                                          => Some(Gemma3)
      case "gemma2"                                          => Some(Gemma2)
      case "llama" if own("<end_of_utterance>") && hasSpecialToken("<fake_token_around_image>") => Some(templates.SmolVLM)
      case "llama" if hasSpecialToken("<|start_header_id|>") => Some(Llama3)
      case "mistral3" if ownTemplate.exists(NemoChonk.recognizes(_, hasSpecialToken)) => Some(NemoChonk())
      case "mistral3"                                        => Some(templates.Mistral.of(hasSpecialToken, ownTemplate))
      case _                                                 => None

  /** Whether a file's own template writes nothing about thoughts where a new answer begins. Past turns may have some. */
  private def answersAtOnce(template: String): Boolean =
    template.lastIndexOf("add_generation_prompt") > template.lastIndexOf("<think>")

  private def qwen(architecture: String, template: String): ChatTemplate =
    def xmlCalls = template.contains("<function=") && template.contains("<parameter=")
    def opensThought = template.contains("assistant\\n<think>\\n")
    architecture match
      case "qwen3moe" if xmlCalls => templates.Qwen3Coder(template)
      case "qwen35" | "qwen35moe" if template.contains("'<think></think>'") => MiMo
      case "qwen35" | "qwen35moe" if xmlCalls => templates.Qwen35Format.of(template)
      // DeepSeek distilled R1 0528 into a Qwen3 model, which writes DeepSeek's turns.
      case "qwen3" if template.contains("<｜User｜>") => Turns.DeepSeek0528
      case _ if opensThought => Qwen3Thinking
      case _ if answersAtOnce(template) => Qwen3Instruct
      case _ => Qwen3

  /** A common format, recognized by its marks in a vocabulary or in the file's own template.
    * Most are plain turns without tool calls. The formats of Llama 3, NemoChonk and Mistral do
    * have tool calls, and a model of another family may write in one of these.
    */
  private[tokenizer] def byMarks(architecture: String, hasSpecialToken: String => Boolean, ownTemplate: Option[String]): Option[ChatTemplate] =
    // Ordinary ChatML cannot say whether the first generated words are reasoning or an answer.
    if architecture == "lfm2moe" then None
    else if hasSpecialToken("<|start_header_id|>") then Some(Llama3)
    // DeepSeek's models keep the vocabulary of the model they were distilled into, so the
    // engine looks for their own marks first.
    else if hasSpecialToken("<｜User｜>") then Some(Turns.DeepSeek)
    // Phi 4 has ChatML's marks and a separator of its own.
    else if hasSpecialToken("<|im_start|>") && hasSpecialToken("<|im_sep|>") then Some(Turns.Phi4)
    else if hasSpecialToken("<|im_start|>") then Some(Turns.chatMl(ownTemplate.flatMap(Turns.defaultSystemOf)))
    else if hasSpecialToken("<start_of_turn>") then Some(Gemma3)
    else if hasSpecialToken("<|assistant|>") && hasSpecialToken("<|end|>") then Some(Turns.phi(ownTemplate))
    // A file can carry NemoChonk's template alongside a decoder of another family.
    else if ownTemplate.exists(NemoChonk.recognizes(_, hasSpecialToken)) then Some(NemoChonk())
    // Mistral's instruct models are recognized by the control tokens in the vocabulary, or by
    // the file's own template for the first generation whose tags are text. Llama 2's format
    // has the same tags, and a `<<SYS>>` block.
    else if hasSpecialToken("[INST]") || hasSpecialToken("[SYSTEM_PROMPT]") then Some(templates.Mistral.of(hasSpecialToken, ownTemplate))
    else ownTemplate.filter(_.contains("[INST]")).map { own =>
      if own.contains("<<SYS>>") then Turns.Llama2 else templates.Mistral.of(hasSpecialToken, ownTemplate)
    }
