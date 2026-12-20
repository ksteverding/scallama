package scallama.tokenizer.templates

import scallama.tokenizer.*

/** Mistral's instruction format as Mistral's own tokenizer library writes it
  * (`mistral-common`, `tokens/tokenizers/instruct.py`), which is what the models were trained
  * on. The generations of that tokenizer differ in three things: whether the tags are text or
  * control tokens, where a system text goes, and who writes the spaces.
  *
  *   - `V1` (Mistral 7B Instruct v0.1 and v0.2, Mixtral 8x7B): the tags are text, with a space
  *     inside them (`[INST] text [/INST]`); a system text opens the first user turn, a blank
  *     line after it.
  *   - `V3` (Mistral 7B Instruct v0.3, Small 22B, Codestral, NeMo, Ministral 8B): the tags are
  *     control tokens with nothing between them and the text; a system text opens the LAST
  *     user turn.
  *   - `V7` (Small 24B and later, Ministral 3, Magistral, Devstral): as `V3`, and a system text
  *     has a block of its own between `[SYSTEM_PROMPT]` and `[/SYSTEM_PROMPT]`, where it stands.
  *
  * The space in front of a text behind a control token is the tokenizer's (SentencePiece puts
  * one, Tekken none), so none is written here: written out as well, it would be a token the
  * model never saw. Templates of model files and of other engines differ from this in spaces,
  * in the place of the system text and in the end-of-text token after an answer in the history
  * (`docs/models.md`); `MistralReferenceSuite` holds each generation to the library's token ids.
  */
final case class Mistral(generation: Mistral.Generation) extends ChatTemplate:
  import Mistral.Generation.*
  import PromptText.*
  val stops: Seq[String] = Seq("</s>")

  /** The library writes tool calls and results in a form of their own for each generation,
    * which is not here yet: such a history is refused, not shown as something else. It also
    * refuses an earlier answer with no text.
    */
  override def unfit(messages: Seq[Message], tools: Seq[ujson.Value]): Option[String] =
    if tools.nonEmpty || messages.exists(m => m.role == Role.Tool || m.toolCalls.nonEmpty) then Some("tool calls are not supported in Mistral's chat format")
    else Option.when(messages.dropRight(1).exists(m => m.role == Role.Assistant && m.content.isEmpty))("an earlier answer of the assistant is empty")

  override def renderParts(messages: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    // What the library does to a history before it writes it (`normalize.py`): messages of one
    // role that follow each other are one turn, a blank line between them. A system message
    // between two user messages keeps them apart, also where it is then moved.
    val grouped = messages.map(_.asSystem).foldLeft(Vector.empty[Mistral.Turn]) { (turns, m) =>
      val body = m.body(m.content)
      turns.lastOption match
        case Some(last) if last.role == m.role && m.role != Role.System => turns.init :+ last.copy(text = last.text ++ template("\n\n") ++ body, content = m.content)
        case _                                                            => turns :+ Mistral.Turn(m.role, body, m.content)
    }
    // Before the system block of V7 a system text has no turn: every one that says something
    // is gathered, in order, for one user turn. A request of system texts alone gets that turn.
    val gathered = if generation == V7 then Vector.empty else grouped.filter(t => t.role == Role.System && t.content.nonEmpty)
    val spoken   = if generation == V7 then grouped else grouped.filterNot(_.role == Role.System)
    val turns    = if gathered.nonEmpty && !spoken.exists(_.role == Role.User) then Mistral.Turn(Role.User, empty, "") +: spoken else spoken
    val carrier  = if generation == V1 then turns.indexWhere(_.role == Role.User) else turns.lastIndexWhere(_.role == Role.User)
    val out      = PromptBuilder()
    turns.zipWithIndex.foreach { (turn, i) =>
      turn.role match
        case Role.System =>
          out ++= "[SYSTEM_PROMPT]"
          out.add(turn.text)
          out ++= "[/SYSTEM_PROMPT]"
        case Role.Assistant =>
          // V1 reads an answer as a text of its own, with a space in front. The later
          // generations drop the spaces at the end of a finished answer. A last answer is
          // one to go on with: it is left as it is and left open.
          val last = i == turns.length - 1
          if generation == V1 then out ++= " "
          out.add(if last || generation == V1 then turn.text else Mistral.withoutTrailingSpaces(turn.text))
          if !last then out ++= "</s>"
        case _ =>
          // V1 reads every instruction as a text of its own: behind another instruction the
          // space in front is written, where behind a control token the tokenizer puts it.
          if generation == V1 && i > 0 && turns(i - 1).role == Role.User then out ++= " "
          out ++= (if generation == V1 then "[INST] " else "[INST]")
          if i == carrier then gathered.foreach { system =>
            out.add(system.text)
            out ++= "\n\n"
          }
          out.add(turn.text)
          out ++= (if generation == V1 then " [/INST]" else "[/INST]")
    }
    out.text

object Mistral:
  enum Generation:
    case V1, V3, V7

  /** A turn as it is written: the messages of one role that follow each other. `content` is
    * the text of the last of them, which says whether a system text says anything.
    */
  private final case class Turn(role: Role, text: PromptText, content: String)

  /** A finished answer without the spaces at its end. */
  private def withoutTrailingSpaces(text: PromptText): PromptText =
    text.slice(0, text.text.lastIndexWhere(_ != ' ') + 1)

  /** The generation of a model, from what its vocabulary holds as control tokens. */
  def of(hasSpecialToken: String => Boolean): Mistral =
    Mistral(
      if hasSpecialToken("[SYSTEM_PROMPT]") then Generation.V7
      else if hasSpecialToken("[INST]") then Generation.V3
      else Generation.V1
    )
