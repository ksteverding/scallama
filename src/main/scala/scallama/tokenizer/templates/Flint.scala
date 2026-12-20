package scallama.tokenizer.templates

import scallama.tokenizer.*
import PromptText.*
import scallama.tokenizer.ChatTemplate.function
import scala.annotation.tailrec

/** Flint 1.1's turns as the template in its header writes them: role markers with no line
  * breaks, reasoning in `<think>…</think>`, calls as `<tool_call>name<arg_key>…</arg_key>
  * <arg_value>…</arg_value></tool_call>`, and tool results as observations. User, system,
  * developer and tool text loses NUL and think markers and has role tags escaped.
  */
object Flint extends HistoryTemplate:
  // An answer ends where the model opens the next turn, a user's or a tool's, as a reference
  // implementation stops Flint; the end of text closes it too.
  val stops: Seq[String] = Seq("<|end_of_text|>", "<|user|>", "<|observation|>")

  private val RoleTags = Seq(
    "<|begin_of_text|>", "<|end_of_text|>", "<|system|>", "<|developer|>", "<|user|>", "<|assistant|>", "<|observation|>",
  )

  private def escaped(tag: String): String = "&lt;" + tag.substring(1, tag.length - 1) + "&gt;"

  private def cleanText(text: String): String =
    val stripped = text.replace("\u0000", "").replace("<think>", "").replace("</think>", "")
    RoleTags.foldLeft(stripped)((current, tag) => current.replace(tag, escaped(tag)))

  private def clean(text: PromptText): PromptText =
    PromptText(text.parts.map {
      case PromptPart.Caller(value)   => PromptPart.Caller(cleanText(value))
      case PromptPart.Template(value) => PromptPart.Template(cleanText(value))
      case PromptPart.MediaSlot       => PromptPart.MediaSlot
    })

  private def argument(value: ujson.Value): PromptText = value match
    case ujson.Str(text) => caller(text)
    case other           => caller(PyJson.render(other, None, HistoryJson.scalar))

  private val KeyOpen    = "<arg_key>"
  private val KeyClose   = "</arg_key>"
  private val ValueOpen  = "<arg_value>"
  private val ValueClose = "</arg_value>"

  private def parse(text: String, tools: Seq[ujson.Value]): Seq[ToolCall] =
    val trimmed = text.stripLeading().stripTrailing()
    val nameEnd = trimmed.indexWhere(c => c == '<' || c.isWhitespace)
    val name    = (if nameEnd < 0 then trimmed else trimmed.substring(0, nameEnd)).trim
    if name.isEmpty then Nil
    else
      def declared(key: String): Option[String] =
        tools.iterator.map(function).find(_.obj.get("name").contains(ujson.Str(name)))
          .flatMap(_.obj.get("parameters")).flatMap(_.objOpt).flatMap(_.get("properties")).flatMap(_.objOpt)
          .flatMap(_.get(key)).flatMap(_.objOpt).flatMap(_.get("type")).flatMap(_.strOpt)
      @tailrec def loop(from: Int, fields: Seq[(String, ujson.Value)]): Option[Seq[(String, ujson.Value)]] =
        val at = trimmed.indexWhere(!_.isWhitespace, from)
        if at < 0 then Some(fields)
        else if !trimmed.startsWith(KeyOpen, at) then None
        else
          val keyStart = at + KeyOpen.length
          val keyEnd   = trimmed.indexOf(KeyClose, keyStart)
          if keyEnd < 0 then None
          else
            val valOpen = trimmed.indexWhere(!_.isWhitespace, keyEnd + KeyClose.length)
            if valOpen < 0 || !trimmed.startsWith(ValueOpen, valOpen) then None
            else
              val valStart = valOpen + ValueOpen.length
              val valEnd   = trimmed.indexOf(ValueClose, valStart)
              if valEnd < 0 then None
              else
                val key = trimmed.substring(keyStart, keyEnd).trim
                val raw = trimmed.substring(valStart, valEnd)
                val value =
                  if declared(key).contains("string") then ujson.Str(raw)
                  else BoundedJson.read(raw.trim, BoundedJson.depth).getOrElse(ujson.Str(raw))
                loop(valEnd + ValueClose.length, fields :+ (key -> value))
      val from = if nameEnd < 0 then trimmed.length else nameEnd
      loop(from, Nil).fold(Nil)(fields => Seq(ToolCall(name, ujson.Obj.from(fields))))

  override val toolSyntax: Option[ToolSyntax] = Some(new ToolSyntax:
    val markers = Some(Markers("<tool_call>", "</tool_call>"))
    def openingParts(function: Option[String], tools: Seq[ujson.Value]): PromptText =
      template("<tool_call>") ++ function.fold(empty)(name => caller(name))
    def parse(text: String, tools: Seq[ujson.Value]): Seq[ToolCall] =
      Flint.parse(text, tools)
  )

  override protected def renderTurns(history: RenderHistory, thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    val sb = PromptBuilder()
    def preamble(): Unit =
      if tools.nonEmpty then
        sb ++= "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        sb ++= "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        tools.foreach { tool =>
          sb.add(PyJson.parts(function(tool)))
          sb ++= "\n"
        }
        sb ++= "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n"
        sb ++= "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>...</tool_call>\n"
    def call(c: ToolCall): Unit =
      sb ++= "<tool_call>"
      sb.call(c.name)
      c.arguments.objOpt.foreach(_.foreach { (key, value) =>
        sb ++= "<arg_key>"
        sb.call(key)
        sb ++= "</arg_key><arg_value>"
        sb.add(argument(value))
        sb ++= "</arg_value>"
      })
      sb ++= "</tool_call>"
    val pending = history.messages.foldLeft(tools.nonEmpty) { (waiting, m) =>
      val emit = waiting && m.role != Role.System
      if emit then preamble()
      m.role match
        case Role.System =>
          sb ++= "<|system|>"
          sb.add(clean(m.body(m.content)))
        case Role.Developer =>
          sb ++= "<|developer|>"
          sb.add(clean(m.body(m.content)))
        case Role.User =>
          sb ++= "<|user|>"
          sb.add(clean(m.body(m.content)))
        case Role.Assistant =>
          sb ++= "<|assistant|>"
          m.reasoning.filter(_.nonEmpty).foreach { reasoning =>
            sb ++= "<think>"
            sb.add(PromptText.caller(reasoning))
            sb ++= "</think>"
          }
          if m.content.nonEmpty then sb.add(m.body(m.content))
          m.toolCalls.foreach(call)
        case Role.Tool =>
          sb ++= "<|observation|><tool_response>"
          sb.add(clean(m.body(m.content)))
          sb ++= "</tool_response>"
      if emit then false else waiting
    }
    if pending then preamble()
    sb ++= "<|assistant|>"
    sb.text
