package scallama.tokenizer.templates

import scallama.tokenizer.*
import scallama.tokenizer.PromptText.*

/** Mistral's instruction format, as Mistral's own tokenizer library writes it
  * (`mistral-common`, `tokens/tokenizers/instruct.py`). The models were trained on this format.
  * The generations of that tokenizer differ in three things: whether the tags are text or control
  * tokens, where a system text goes, and who writes the spaces.
  *
  *   - `V1` (Mistral 7B Instruct v0.1 and v0.2, Mixtral 8x7B): the tags are text, with a space
  *     inside them (`[INST] text [/INST]`). A system text opens the first user turn, with a blank
  *     line after it.
  *   - `V3` (Mistral 7B Instruct v0.3, Small 22B, Codestral, NeMo, Ministral 8B): the tags are
  *     control tokens with nothing between them and the text. A system text opens the LAST
  *     user turn.
  *   - `V7` (Small 24B and later, Ministral 3, Magistral, Devstral): as `V3`, and a system text
  *     has a block of its own between `[SYSTEM_PROMPT]` and `[/SYSTEM_PROMPT]`, where it is in
  *     the conversation.
  *
  * Every generation writes tool calls in another form, and so do some versions within `V7`.
  * Here is the form of Ministral 3 and of Devstral since July 2025 (`tools`):
  * `[AVAILABLE_TOOLS]…[/AVAILABLE_TOOLS]` before the first instruction, calls as
  * `[TOOL_CALLS]name[ARGS]{…}`, and results as `[TOOL_RESULTS]…[/TOOL_RESULTS]`. Small 3.2 gives
  * calls an id (`[CALL_ID]`), and Small 3 writes them as a JSON list. A file that does not show
  * its form is refused when tools are used.
  *
  * SentencePiece puts a space before the text after each control token, and Tekken puts none. The
  * file of a SentencePiece model can leave that space to its template, as those of Large 2411 do. Then
  * it is written here (`spaced`). Templates of model files
  * differ from this in spaces, in where the system text goes, and in the end-of-text token
  * after an answer in the history (`docs/models.md`). `MistralReferenceSuite` holds each
  * generation to the library's token ids.
  *
  * The templates of Instruct files also supply a long default system message with today's and
  * yesterday's dates. The engine does not write it, so a conversation without a system message
  * has none, and a conversation that needs it passes it. The template of a Reasoning file has
  * no date and asks for the thought. Without it the model does not think, so it is written
  * (`defaultSystem`).
  */
final case class Mistral(generation: Mistral.Generation, tools: Boolean, separate: Boolean = false,
    format: Mistral.Format = Mistral.Format.Plain, reasoning: Boolean = false, defaultSystem: Option[String] = None, spaced: Boolean = false) extends ChatTemplate:
  import Mistral.Generation.*
  import Mistral.Format.*
  import PromptText.*
  val stops: Seq[String] = Seq("</s>")

  // The forms of the tools have not been checked with such a file.
  override private[scallama] def writtenFor(tokenizer: Tokenizer): Mistral =
    copy(spaced = generation == V7 && !tools && tokenizer.unprefixedSentencePiece)

  override def thinksUnasked: Boolean = reasoning
  override def reasoningMarkers: Markers[String] =
    if reasoning then Markers("[THINK]", "[/THINK]") else super.reasoningMarkers
  override val pixtralImages = true

  override def unfit(messages: Seq[Message], toolList: Seq[ujson.Value]): Option[String] =
    val usesTools = toolList.nonEmpty || messages.exists(m => m.role == Role.Tool || m.toolCalls.nonEmpty)
    if usesTools && !tools then Some("tool calls are not supported in this Mistral chat format")
    else if toolList.nonEmpty && !separate && !messages.exists(_.role == Role.User) then
      Some("this Mistral template needs a user message to list the tools")
    else Option.when(messages.dropRight(1).exists(m => m.role == Role.Assistant && m.content.isEmpty && m.toolCalls.isEmpty &&
      !(reasoning && m.reasoning.exists(_.nonEmpty))))("an earlier answer of the assistant is empty")
      .orElse(MistralHistory.ordered(messages, format != Plain).left.toOption)

  override def toolSyntax: Option[ToolSyntax] = Option.when(tools)(if format == Plain then MistralTools else MistralTools.WithIds(format))

  /** The media of `messages`, in the order of the positions where they are rendered. Tool results
    * can move them.
    */
  private[scallama] def mediaInOrder(messages: Seq[Message]): Seq[Media] =
    MistralHistory.ordered(messages, format != Plain).toOption.getOrElse(messages).flatMap(_.media)

  override def renderParts(messages: Seq[Message], thinking: Boolean, toolList: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    // Before the library writes a history, it normalizes it (`normalize.py`). Messages of one
    // role that follow each other become one turn, with a blank line between them. A system
    // message between two user messages keeps them apart, even where the system message is
    // then moved.
    val ordered = MistralHistory.ordered(messages, format != Plain).fold(problem => throw IllegalArgumentException(problem), identity)
    val grouped = ordered.foldLeft(Vector.empty[Mistral.Turn]) { (turns, m) =>
      val calls = MistralTools.calls(m.toolCalls, format)
      val thought = Option.when(reasoning && m.role == Role.Assistant)(m.reasoning.filter(_.nonEmpty)).flatten
      val body =
        if m.role == Role.Tool then MistralTools.result(m, format)
        else (thought.fold(m.body(m.content))(t => pt"[THINK]$t[/THINK]" ++ m.body(m.content))) ++ calls
      turns.lastOption match
        case Some(last) if !separate && !(format.list && last.afterCall) && last.role == m.role && m.role != Role.System && m.role != Role.Tool =>
          val text =
            if generation != V7 then last.text ++ template("\n\n") ++ body
            else if reasoning then
              if last.afterCall || thought.nonEmpty || m.content.isEmpty || last.content.isEmpty then last.text ++ body
              else Mistral.join(last.text, body)
            else if last.afterCall || m.content.isEmpty then last.text ++ body
            else Mistral.join(last.text, body)
          turns.init :+ last.copy(text = text, content = m.content, afterCall = calls.nonEmpty)
        case _ => turns :+ Mistral.Turn(m.role, body, m.content, calls.nonEmpty)
    }
    // In the generations before V7's system block, a system text has no turn of its own. Every
    // system text that says something is gathered, in order, into one user turn. A request of
    // system texts alone gets that turn.
    val gathered = if generation == V7 then Vector.empty else grouped.filter(t => t.role == Role.System && t.content.nonEmpty)
    val spoken   = if generation == V7 then grouped else grouped.filterNot(_.role == Role.System)
    val turns    = if gathered.nonEmpty && !spoken.exists(_.role == Role.User) then Mistral.Turn(Role.User, empty, "") +: spoken else spoken
    val carrier  = if generation == V1 then turns.indexWhere(_.role == Role.User) else turns.lastIndexWhere(_.role == Role.User)
    // The publisher's GGUF template writes the tools after the initial system block.
    // Its grouped template writes them at the first user message instead. The forms with call
    // ids and with a JSON list write them at the last user message.
    val declarations =
      if separate then turns.segmentLength(_.role == Role.System, 0)
      else if format != Plain then turns.lastIndexWhere(_.role == Role.User)
      else turns.indexWhere(_.role == Role.User)
    val out      = PromptBuilder()
    // A group of adjacent messages gets one prefix, even if the caller already wrote a space.
    def body(text: PromptText): PromptText =
      if spaced && text.nonEmpty then template(" ") ++ text else text
    if thinking && !ordered.headOption.exists(_.role == Role.System) then
      defaultSystem.foreach(text => out ++= s"[SYSTEM_PROMPT]$text[/SYSTEM_PROMPT]")
    turns.zipWithIndex.foreach { (turn, i) =>
      if i == declarations then out.add(MistralTools.availableTools(toolList, format, separate))
      turn.role match
        case Role.System =>
          out ++= "[SYSTEM_PROMPT]"
          out.add(body(turn.text))
          out ++= "[/SYSTEM_PROMPT]"
        case Role.User | Role.Developer =>
          // V1 reads every instruction as a text of its own. When one instruction follows
          // another, the space in front is written here. After a control token, the tokenizer
          // puts it there.
          if generation == V1 && i > 0 && turns(i - 1).role == Role.User then out ++= " "
          out ++= (if generation == V1 then "[INST] " else "[INST]")
          if i == carrier then gathered.foreach { system =>
            out.add(system.text)
            out ++= "\n\n"
          }
          out.add(body(turn.text))
          out ++= (if generation == V1 then " [/INST]" else "[/INST]")
        case Role.Assistant =>
          // V1 reads an answer as a text of its own, with a space in front. The later
          // generations remove the spaces at the end of a finished answer. A last answer is
          // one to continue from, so it is left as it is and left open.
          val last = !separate && !turn.afterCall && i == turns.length - 1
          if generation == V1 then out ++= " "
          val text = if separate || last || generation == V1 then turn.text else Mistral.withoutTrailingSpaces(turn.text)
          out.add(body(text))
          if !last then out ++= "</s>"
        case Role.Tool =>
          out ++= "[TOOL_RESULTS]"
          out.add(turn.text)
          out ++= "[/TOOL_RESULTS]"
    }
    if declarations == turns.length then out.add(MistralTools.availableTools(toolList, format, separate))
    out.text

object Mistral:
  // Mistral v11 gives a call and its result the same nine ASCII letters or digits.
  private[scallama] inline val CallIdLength = 9
  private val CallId = s"[A-Za-z0-9]{$CallIdLength}"
  private[tokenizer] def validId(id: String): Boolean = id.matches(CallId)

  enum Format:
    case Plain, Id, ListJson, ListContent
    def list: Boolean = this == ListJson || this == ListContent

  enum Generation:
    case V1, V3, V7

  /** A generation as its newest models write it. */
  def apply(generation: Generation): Mistral = new Mistral(generation, generation == Generation.V7)

  /** A turn as it is written: the messages of one role that follow each other. `content` is
    * the text of the last of them; it says whether a system text says anything. A call breaks
    * a run of text.
    */
  private final case class Turn(role: Role, text: PromptText, content: String, afterCall: Boolean = false)

  /** A finished answer without the spaces at its end. */
  private def withoutTrailingSpaces(text: PromptText): PromptText =
    text.slice(0, text.text.lastIndexWhere(_ != ' ') + 1)

  /** Two texts of one turn, with a blank line between them when neither is empty. */
  private def join(before: PromptText, after: PromptText): PromptText =
    if before.isEmpty then after else if after.isEmpty then before else before ++ template("\n\n") ++ after

  /** The generation of a model, from the control tokens in its vocabulary. Whether it calls
    * tools in the form used here is read from the file's own template. A file without a template
    * refuses tool calls.
    */
  def of(hasSpecialToken: String => Boolean, ownTemplate: Option[String]): Mistral =
    val generation =
      if hasSpecialToken("[SYSTEM_PROMPT]") then Generation.V7
      else if hasSpecialToken("[INST]") then Generation.V3
      else Generation.V1
    val format = ownTemplate.flatMap(MistralFormat.detect(_, generation == Generation.V7, hasSpecialToken))
    val separate = format.contains(Format.Plain) && ownTemplate.exists { source =>
      val compact = source.filterNot(_.isWhitespace)
      compact.contains("{{-tools_definition}}") || compact.contains("{{-tools_description}}")
    }
    val reasoning = ownTemplate.exists(_.contains("[THINK]"))
    val system = ownTemplate.filter(_ => reasoning && generation == Generation.V7).flatMap(MistralFormat.defaultSystem)
    new Mistral(generation, format.nonEmpty, separate, format.getOrElse(Format.Plain), reasoning, system)
