package scallama.tokenizer.templates

import scallama.tokenizer.*
import scallama.tokenizer.PromptText.*

/** Chat formats that are turns and nothing more: every message sits between what opens a turn
  * of its role and what closes it, and the prompt ends with the opening of the assistant's turn.
  * They serve the model families that have no template of their own here, which is most of what
  * a model store holds. They have no tool calls: those differ too much between families to be
  * had this way.
  *
  * @param open          what a turn of a role begins with
  * @param close         what it ends with
  * @param stops         special tokens that end the assistant's turn
  * @param defaultSystem the system message of a conversation that brings none, for models
  *                      whose own template supplies one
  * @param systemTurn    whether a system message is a turn of its own. If not, it opens the
  *                      first user turn, followed by a blank line
  * @param reasoning     whether the family reasons before every answer, inside the usual markers
  * @param answerOpening what the prompt ends with, where that is not what opens an assistant
  *                      turn in the history
  * @param worded        what a turn holds of a message's text: all of it, unless the marks or the
  *                      template of the family take away white space
  * @param instructions  what surrounds the leading system messages where they open the first user
  *                      turn
  * @param start         the token a conversation begins with, where the file's tokenizer does
  *                      not put it there and the family's own template does
  */
final case class Turns(
    open: Role => String,
    close: Role => String,
    stops: Seq[String],
    defaultSystem: Option[String] = None,
    systemTurn: Boolean = true,
    reasoning: Boolean = false,
    answerOpening: Option[String] = None,
    worded: String => String = identity,
    instructions: Markers[String] = Markers("", ""),
    skipsEmptySystem: Boolean = false,
    start: String = "",
) extends HistoryTemplate:
  override def alwaysThinks: Boolean = reasoning

  override protected def renderTurns(history: RenderHistory, thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    val asked    = history.messages.map(_.asSystem)
    val messages = if skipsEmptySystem then asked.filterNot(m => m.role == Role.System && worded(m.content).isEmpty) else asked
    val leading = messages.takeWhile(_.role == Role.System)
    val rest    = messages.drop(leading.length)
    val stated  = if leading.nonEmpty then leading.map(m => m.body(worded(m.content))) else defaultSystem.toSeq.map(PromptText.template)
    def body(m: Message): PromptText =
      val text = if reasoning && m.role == Role.Assistant then history.splitThinking(m).answer else m.content
      m.body(worded(text))
    val out = PromptBuilder()
    out ++= start
    def turn(role: Role, content: PromptText): Unit =
      out ++= open(role)
      out.add(content)
      out ++= close(role)
    val marked = systemTurn && open(Role.System).nonEmpty
    if marked then
      stated.foreach(text => turn(Role.System, text))
      rest.foreach(m => turn(if m.role == Role.Tool then Role.User else m.role, body(m)))
    else
      val opening = Option.when(stated.nonEmpty)(template(instructions.open) ++ stated.joined("\n\n") ++ template(instructions.close))
      if systemTurn then opening.foreach(out.add)
      Turns.userTurns(rest, if systemTurn then Nil else opening.toSeq)(body)(turn)
    out ++= answerOpening.getOrElse(open(Role.Assistant))
    out.text

object Turns:
  /** Without a system marker, instructions open the following user (or tool-result) turn.
    * Before an assistant or at the end, they need a user turn of their own.
    */
  private[templates] def userTurns(messages: Seq[Message], leading: Seq[PromptText])(body: Message => PromptText)
      (turn: (Role, PromptText) => Unit): Unit =
    def flush(instructions: Seq[PromptText]): Unit =
      if instructions.nonEmpty then turn(Role.User, instructions.joined("\n\n"))
    val remaining = messages.foldLeft(leading) { (instructions, m) =>
      m.role match
        case Role.System | Role.Developer => instructions :+ body(m)
        case Role.Assistant =>
          flush(instructions)
          turn(Role.Assistant, body(m))
          Nil
        case Role.User | Role.Tool =>
          turn(Role.User, (instructions :+ body(m)).joined("\n\n"))
          Nil
    }
    flush(remaining)

  /** ChatML is the format of Qwen before version 3 and of many models trained after it. A turn
    * is `<|im_start|>role`, a line break, the text, `<|im_end|>`.
    */
  def chatMl(defaultSystem: Option[String]): Turns =
    Turns(role => s"<|im_start|>${role.tag}\n", _ => "<|im_end|>\n", Seq("<|im_end|>", "<|endoftext|>"), defaultSystem)

  /** The system message that a model file's ChatML template supplies when a conversation has
    * none: the text of a system turn that the template writes out literally.
    */
  def defaultSystemOf(template: String): Option[String] =
    // The line break after the role is written out or escaped, depending on who wrote the template.
    """<\|im_start\|>system(?:\\n|\n)([^'"{}<\\]+)<\|im_end\|>""".r.findFirstMatchIn(template).map(_.group(1).trim).filter(_.nonEmpty)

  /** DeepSeek's reasoning models: a system text without markers, then the turns, each opened by
    * a token. The model opens its reasoning block itself.
    */
  val DeepSeek: Turns = Turns(
    open = {
      case Role.Assistant => "<｜Assistant｜>"
      case Role.System    => ""
      case _              => "<｜User｜>"
    },
    close = role => if role == Role.Assistant then "<｜end▁of▁sentence｜>" else "",
    stops = Seq("<｜end▁of▁sentence｜>"),
    reasoning = true,
  )

  /** The same turns in R1 0528, whose Qwen3 file lets its template write the first token. */
  val DeepSeek0528: Turns = DeepSeek.copy(start = "<｜begin▁of▁sentence｜>")

  /** Phi 3 Mini and Phi 4 Mini: `<|role|>`, the text, `<|end|>`. Microsoft's templates for Phi 3
    * put a line break after each mark, which its tokenizer takes away again (the marks strip
    * what follows them), so the tokens are these. What a text begins with is removed the same
    * way; what it ends with stays.
    */
  val Phi: Turns = Turns(role => s"<|${role.tag}|>", _ => "<|end|>", Seq("<|end|>", "<|endoftext|>"), worded = _.stripLeading)

  /** Phi 3 Medium has no system turn and leaves a system message out: here a system message
    * opens the first user turn, as in every family without such a turn. Its own template opens
    * the assistant's turn after every user message and not before an answer, so two user
    * messages in a row have the mark between them.
    */
  val PhiMedium: Turns = Turns(
    open = role => if role == Role.Assistant then "" else "<|user|>",
    close = role => if role == Role.Assistant then "<|end|>" else "<|end|><|assistant|>",
    stops = Phi.stops,
    systemTurn = false,
    answerOpening = Some(""),
    worded = Phi.worded,
    skipsEmptySystem = true,
  )

  /** Phi 4 uses ChatML's marks with a separator token where ChatML has a line break, and nothing
    * after the mark that ends a turn. Its marks take away the blank on both sides of them.
    */
  val Phi4: Turns = Turns(role => s"<|im_start|>${role.tag}<|im_sep|>", _ => "<|im_end|>", Seq("<|im_end|>", "<|endoftext|>"), worded = _.trim)

  /** Which of Phi's two formats with `<|role|>` marks a file is written in. Medium's own template
    * is known by what it lacks: an opening of the answer at the end of the prompt, because it
    * has already written one after each user message. The others write that opening on request
    * (`add_generation_prompt`).
    */
  def phi(ownTemplate: Option[String]): Turns =
    if ownTemplate.exists(own => own.contains("<|assistant|>") && !own.contains("add_generation_prompt")) then PhiMedium else Phi

  /** Llama 2: a question in brackets, the answer after it closed by the end-of-text token. Each
    * question begins with the start token, and the first one with the system text in a block.
    */
  val Llama2: Turns = Turns(
    open = role => if role == Role.Assistant then " " else "<s>[INST] ",
    close = role => if role == Role.Assistant then " </s>" else " [/INST]",
    stops = Seq("</s>"),
    systemTurn = false,
    answerOpening = Some(""), // the space before an answer is the model's to write
    worded = _.strip(),
    instructions = Markers("<<SYS>>\n", "\n<</SYS>>"),
  )
