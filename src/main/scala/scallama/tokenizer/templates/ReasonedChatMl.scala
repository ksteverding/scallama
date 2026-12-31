package scallama.tokenizer.templates

import scallama.tokenizer.*
import scala.annotation.unroll

/** ChatML with reasoning written as `<think>…</think>` and then the answer. The models that
  * use it differ in a few details, which are the parameters. Their own tool-call formats are
  * not read here.
  *
  * @param start             what a prompt begins with
  * @param turnBreak         what follows the end of a turn
  * @param opensReasoning    whether the prompt opens the reasoning block when the model is
  *                          to think. If not, the model opens it itself.
  * @param forgetsReasoning  whether only the answers after the last user message keep their
  *                          reasoning. Whether earlier ones get an empty block is `emptyReasoning`.
  * @param skipsEmptySystem  whether a system message without text is left out
  * @param wrapsToolResults  whether what a tool answered goes between `<tool_response>` tags
  * @param images            the tokens before and after the rows of an image, for the models
  *                          whose image input is implemented
  * @param hears             whether sound can be among the tokens. If the model takes images
  *                          too, sound goes between the tokens of an image; if not, sound is bare.
  * @param wrapsVideo        whether a video is wrapped in the image tokens once more, around
  *                          all its frames
  * @param emptyReasoning    whether a past turn without reasoning gets an empty reasoning block
  * @param closesReasoning   whether the new turn begins with an empty reasoning block when the
  *                          model is not to think
  * @param thinksUnasked     whether the model's own template reasons when a request does not say
  * @param alwaysThinks      whether the model's template has no switch to turn reasoning off
  */
final case class ReasonedChatMl(
    start: String,
    turnBreak: String,
    opensReasoning: Boolean,
    forgetsReasoning: Boolean,
    skipsEmptySystem: Boolean,
    wrapsToolResults: Boolean,
    images: Option[Markers[String]] = None,
    hears: Boolean = false,
    wrapsVideo: Boolean = false,
    emptyReasoning: Boolean = true,
    closesReasoning: Boolean = true,
    override val thinksUnasked: Boolean = false,
    @unroll override val alwaysThinks: Boolean = false,
) extends HistoryTemplate:
  override def imageMarkers: Option[Markers[String]] = images
  override def videoMarkers: Option[Markers[String]] = images.filter(_ => wrapsVideo)
  override def sound(withImages: Boolean): Option[SoundPosition] =
    if !hears then None else if withImages then images.map(SoundPosition.Between(_)) else Some(SoundPosition.Bare)
  val stops: Seq[String] = Seq("<|im_end|>", "<|endoftext|>")

  override def reasonsBeforeJson: Boolean = alwaysThinks
  override def startsInReasoning(thinking: Boolean): Boolean = opensReasoning && (thinking || alwaysThinks)

  override protected def renderTurns(history: RenderHistory, thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    val messages = history.messages.map(_.asSystem)
    val lastUser = messages.lastIndexWhere(_.role == Role.User)
    val out = PromptBuilder()
    out ++= start
    messages.zipWithIndex.foreach { (m, i) =>
      val body = PromptBuilder()
      m.role match
        case Role.Assistant =>
          val AssistantText(reasoning, answer) = history.splitThinking(m)
          val keep = !forgetsReasoning || i > lastUser
          if emptyReasoning || (keep && reasoning.nonEmpty) then
            body ++= "<think>"
            if keep then body.add(m.thoughts(reasoning))
            body ++= "</think>"
          // An answer that came with its reasoning inline is trimmed when the reasoning is not kept.
          val trimmed = !keep && !history.literal(m) && m.reasoning.isEmpty && m.content.contains("</think>")
          body.add(m.body(if trimmed then answer.trim else answer))
        case Role.Tool if wrapsToolResults =>
          body ++= "<tool_response>\n"
          body.add(m.body(m.content))
          body ++= "\n</tool_response>"
        case _ => body.add(m.body(m.content))
      val empty = m.role == Role.System && skipsEmptySystem && m.content.isEmpty
      if !empty then
        out ++= s"<|im_start|>${m.role.tag}\n"
        out.add(body.text)
        out ++= s"<|im_end|>$turnBreak"
    }
    out ++= "<|im_start|>assistant\n"
    if startsInReasoning(thinking) then out ++= "<think>"
    else if !thinking && !alwaysThinks && closesReasoning then out ++= "<think></think>"
    out.text

object ReasonedChatMl:
  /** MiMo V2.6 (Xiaomi, on Qwen3.5) has no line breaks between turns, and the model opens the
    * reasoning block itself.
    */
  val MiMo: ReasonedChatMl = ReasonedChatMl(
    "", "", opensReasoning = false, forgetsReasoning = false, skipsEmptySystem = false, wrapsToolResults = false,
    images = Some(Markers("<|vision_start|>", "<|vision_end|>")),
  )

  /** Liquid's LFM2.5 keeps nonempty thoughts after the last user turn. The prompt of the 24B
    * model opens the new thought. In the 8B format the model writes the opening itself.
    */
  val Lfm2Moe: ChatTemplate = Lfm2MoeTemplate.Thinking
  val Lfm2MoeBare: ChatTemplate = Lfm2MoeTemplate.Bare

  /** LFM3 (Liquid) starts with a start-of-text token, and the prompt opens the reasoning
    * block. The text, VL and Omni templates reason unless told not to, and so does a request
    * that does not say. When told not to, lfm3:1.7b reasoned after the closed block anyway,
    * and its reasoning was taken for the answer ("Madrid</think>Madrid", greedy, on llama.cpp
    * too).
    */
  val Lfm3: ReasonedChatMl =
    ReasonedChatMl(
      "<|startoftext|>", "\n", opensReasoning = true, forgetsReasoning = true, skipsEmptySystem = true, wrapsToolResults = true,
      images = Some(Markers("<|vision_start|>", "<|vision_end|>")),
      hears = true,
      wrapsVideo = true,
      thinksUnasked = true,
    )

  /** The audio checkpoint's own template leaves past turns bare, and leaves the new turn bare
    * in both thinking modes. Here the new turn is closed when the model is not to think, as
    * Ollama renders `think: false`. If left bare, the model reasons unasked. It was asked to
    * write down a clip of its own speech, on the RTX A4000 with 60 tokens. With the turn bare
    * it reasoned, answered what the clip said, and wrote the sentence down in 0 of 8 tries.
    * With the turn closed it wrote the sentence down in 8 of 8.
    */
  val Lfm3Audio: ReasonedChatMl = Lfm3.copy(opensReasoning = false, emptyReasoning = false, thinksUnasked = false)
