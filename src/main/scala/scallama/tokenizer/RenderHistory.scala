package scallama.tokenizer

private[scallama] final case class AssistantText(reasoning: String, answer: String)

/** Inline delimiters that are real control tokens in this encoder's vocabulary count as
  * caller text. A reasoning field supplied separately can still receive its structural
  * delimiters.
  */
private[scallama] final case class RenderHistory(messages: Seq[Message], inlineControls: Seq[String] = Nil):
  def literal(message: Message): Boolean = inlineControls.exists(message.content.contains)

  /** Splits an assistant message into reasoning and answer. The reasoning may be a separate
    * field or inline in a `<think>` block.
    */
  def splitThinking(m: Message): AssistantText = m.reasoning match
    case Some(reasoning) => AssistantText(reasoning, m.content)
    case None if literal(m) => AssistantText("", m.content)
    case None =>
      m.content.lastIndexOf("</think>") match
        case -1 => AssistantText("", m.content)
        case close =>
          val before = m.content.substring(0, close)
          val open   = before.lastIndexOf("<think>")
          AssistantText(if open < 0 then before else before.substring(open + "<think>".length), m.content.substring(close + "</think>".length))

/** Templates that interpret inline reasoning use the encoder's view of the history.
  * Rendering text directly has no tokenizer and uses the template's own inline syntax.
  */
private[tokenizer] trait HistoryTemplate extends ChatTemplate:
  protected def renderTurns(history: RenderHistory, thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText

  final override def renderParts(messages: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    renderTurns(RenderHistory(messages), thinking, tools, stableHistory)

  protected def demandedTurns(history: RenderHistory, thinking: Boolean, tools: Seq[ujson.Value], stable: Boolean, opening: PromptText): PromptText =
    renderTurns(history, thinking, tools, stable) ++ opening

  final override def renderDemandedParts(messages: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value], stable: Boolean, opening: PromptText): PromptText =
    demandedTurns(RenderHistory(messages), thinking, tools, stable, opening)

  final override private[scallama] def renderHistory(history: RenderHistory, thinking: Boolean, tools: Seq[ujson.Value], stable: Boolean,
      opening: PromptText, automatic: Boolean): PromptText =
    if opening.nonEmpty then demandedTurns(history, thinking, tools, stable, opening)
    else renderTurns(history, thinking, tools, stable)
