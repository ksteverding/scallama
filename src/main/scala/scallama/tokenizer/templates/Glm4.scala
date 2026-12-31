package scallama.tokenizer.templates

import scallama.tokenizer.*
import PromptText.*
import scallama.tokenizer.ChatTemplate.function

/** GLM-4.7-Flash's chat format as written in its GGUF template. Prompts begin with `[gMASK]<sop>`.
  * Role markers have no line breaks. The generation prompt opens `<think>` when thinking is on and
  * writes `</think>` when thinking is off; requests reason unless asked not to. Earlier assistant
  * reasoning is cleared through the last user turn unless `stableHistory` preserves it. Consecutive
  * tool results share one `<|observation|>` marker.
  */
object Glm4 extends HistoryTemplate:
  // GLM-4.7-Flash stops on <|endoftext|>, <|user|> (EOT) and <|observation|> (EOM).
  val stops: Seq[String] = Seq("<|endoftext|>", "<|user|>", "<|observation|>")

  override def startsInReasoning(thinking: Boolean): Boolean = thinking
  override val thinksUnasked: Boolean = true

  private val RequiredTokens = Seq(
    "[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>", "<think>", "</think>",
  )

  /** Distinguishes GLM-4.7-Flash from other `deepseek2` checkpoints (such as DeepSeek-V2/V3/R1). */
  def recognizes(hasSpecialToken: String => Boolean, ownTemplate: Option[String]): Boolean =
    RequiredTokens.forall(hasSpecialToken) &&
      ownTemplate.forall(t => t.contains("[gMASK]<sop>") && t.contains("<|assistant|>") && t.contains("</think>"))

  private val KeyOpen    = "<arg_key>"
  private val KeyClose   = "</arg_key>"
  private val ValueOpen  = "<arg_value>"
  private val ValueClose = "</arg_value>"

  private def argument(value: ujson.Value): PromptText = value match
    case ujson.Str(text) => caller(text)
    case other           => caller(PyJson.render(other))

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
      template("<tool_call>") ++ function.fold(empty)(caller)
    def parse(text: String, tools: Seq[ujson.Value]): Seq[ToolCall] =
      Glm4.parse(text, tools)
  )

  override protected def renderTurns(history: RenderHistory, thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    val messages = history.messages.map(_.asSystem)
    val lastUser = messages.lastIndexWhere(_.role == Role.User)
    val sb = PromptBuilder()
    sb ++= "[gMASK]<sop>"
    if tools.nonEmpty then
      sb ++= "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
      sb ++= "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
      tools.foreach { tool =>
        sb.add(PyJson.parts(tool))
        sb ++= "\n"
      }
      sb ++= "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n"
      sb ++= "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>"
      sb ++= "<arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>"

    def call(c: ToolCall): Unit =
      sb ++= "<tool_call>"
      sb.call(c.name)
      c.arguments.objOpt.foreach(_.foreach { (key, value) =>
        sb ++= KeyOpen
        sb.call(key)
        sb ++= KeyClose
        sb ++= ValueOpen
        sb.add(argument(value))
        sb ++= ValueClose
      })
      sb ++= "</tool_call>"

    messages.zipWithIndex.foreach { (m, index) =>
      m.role match
        case Role.System | Role.Developer =>
          sb ++= "<|system|>"
          sb.add(m.body(m.content))
        case Role.User =>
          sb ++= "<|user|>"
          sb.add(m.body(m.content))
        case Role.Assistant =>
          sb ++= "<|assistant|>"
          val AssistantText(reasoning, answer) = history.splitThinking(m)
          // The template asks whether there is any text, blanks included, and strips it only as it
          // writes it. Of thoughts in the content it has dropped the line breaks at both ends by then.
          val thoughts = if m.reasoning.isDefined then reasoning else ChatTemplate.trimNewlines(reasoning)
          if (stableHistory || index > lastUser) && thoughts.nonEmpty then
            sb ++= "<think>"
            sb.add(m.thoughts(thoughts.strip()))
            sb ++= "</think>"
          else sb ++= "</think>"
          val content = answer.strip()
          if content.nonEmpty then sb.add(m.body(content))
          m.toolCalls.foreach(call)
        case Role.Tool =>
          if index == 0 || messages(index - 1).role != Role.Tool then sb ++= "<|observation|>"
          sb ++= "<tool_response>"
          sb.add(m.body(m.content))
          sb ++= "</tool_response>"
    }
    sb ++= (if thinking then "<|assistant|><think>" else "<|assistant|></think>")
    sb.text
