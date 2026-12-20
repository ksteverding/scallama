package scallama.tokenizer.templates

import java.time.LocalDate
import java.time.format.DateTimeFormatter
import java.util.Locale
import scallama.tokenizer.*

/** Granite 3.3 Instruct. The checkpoint's default system message
  * includes today's date. Supplying a system turn replaces it.
  */
object Granite3 extends Granite3Format(() => LocalDate.now())

private[tokenizer] class Granite3Format(today: () => LocalDate) extends ChatTemplate:
  private val start = "<|start_of_role|>"
  private val end = "<|end_of_role|>"
  private val stop = "<|end_of_text|>"
  private val date = DateTimeFormatter.ofPattern("MMMM dd, yyyy", Locale.ENGLISH)
  val stops: Seq[String] = Seq(stop)

  def recognizes(has: String => Boolean): Boolean = has(start) && has(end) && has(stop)

  override def renderParts(messages: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    val out = PromptBuilder()
    val turns = messages.map(_.asSystem)
    def open(role: Role): String = start + role.tag + end
    def turn(role: Role, content: PromptText): Unit =
      out ++= open(role)
      out.add(content)
      out ++= stop ++= "\n"
      ()
    if !turns.headOption.exists(_.role == Role.System) then
      val day = today().format(date)
      turn(Role.System, PromptText.template(s" Knowledge Cutoff Date: April 2024.\n Today's Date: $day. You are Granite, developed by IBM. You are a helpful AI assistant."))
    turns.foreach(m => turn(m.role, m.body(m.content)))
    out ++= open(Role.Assistant)
    out.text
