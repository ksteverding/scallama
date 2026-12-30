package scallama.tokenizer.templates

import scallama.tokenizer.*
import PromptText.*
import scallama.tokenizer.ChatTemplate.function

/** Flint 1.1's turns as the template in its header writes them. Role markers have no line
  * breaks. Reasoning sits in `<think>…</think>`. Calls are written as `<tool_call>name<arg_key>…</arg_key>
  * <arg_value>…</arg_value></tool_call>`. Tool results are observations. User, system, developer
  * and tool text loses NUL and think markers, and role tags in it are escaped.
  */
object Flint extends HistoryTemplate:
  // An answer ends where the model opens the next turn, either a user turn or a tool turn.
  // A reference implementation stops Flint there as well. The end of text closes it too.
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
    case other           => caller(PyJson.render(other))

  private val KeyOpen    = "<arg_key>"
  private val KeyClose   = "</arg_key>"
  private val ValueOpen  = "<arg_value>"
  private val ValueClose = "</arg_value>"

  private def parse(text: String, tools: Seq[ujson.Value]): Seq[ToolCall] =
    val (start, arguments) = text.strip.span(c => c != '<' && !c.isWhitespace)
    val name = start.trim
    if name.isEmpty then Nil
    else
      val offered = tools.iterator.map(function).find(_.obj.get("name").contains(ujson.Str(name)))
      val schema  = offered.flatMap(_.obj.get("parameters"))
      TextCursor(arguments).repeated(_.end)(field(_, schema))
        .fold(Nil)((fields, _) => Seq(ToolCall(name, ujson.Obj.from(fields))))

  private def field(from: TextCursor, schema: Option[ujson.Value]): Option[((String, ujson.Value), TextCursor)] =
    for
      start         <- from.past(KeyOpen)
      (name, after) <- start.upTo(KeyClose)
      inside        <- after.skipSpace.past(ValueOpen)
      (raw, rest)   <- inside.upTo(ValueClose)
    yield
      val key = name.trim
      val value = DeclaredTypes.read(raw, schema.fold(Set.empty)(DeclaredTypes.of(_, key))).getOrElse(ujson.Str(raw))
      (key -> value, rest)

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
        // Its template has line breaks here, which transformers takes out when it renders (`trim_blocks`).
        sb ++= "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
        tools.foreach(tool => sb.add(PyJson.parts(function(tool))))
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
