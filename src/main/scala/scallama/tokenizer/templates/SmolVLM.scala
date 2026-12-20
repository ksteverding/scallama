package scallama.tokenizer.templates

import scallama.tokenizer.*

/** SmolVLM-256M-Instruct's typed-content template. It writes BOS once for the conversation.
  * An image at the start of a turn immediately follows the colon.
  */
object SmolVLM extends ChatTemplate:
  val stops = Seq("<end_of_utterance>")
  override val imageMarkers = Some(Markers("<fake_token_around_image>", "<fake_token_around_image>"))

  override def renderParts(incoming: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    val out = PromptBuilder()
    out ++= "<|im_start|>"
    incoming.map(_.asSystem).foreach { m =>
      val space = if m.content.startsWith(Message.MediaMark) then "" else " "
      out ++= s"${m.role.tag.capitalize}:$space"
      out.add(m.body(m.content))
      out ++= "<end_of_utterance>\n"
    }
    out ++= "Assistant:"
    out.text
