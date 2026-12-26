package scallama.tokenizer.templates

import java.time.LocalDate
import java.time.format.DateTimeFormatter
import java.util.Locale
import scallama.tokenizer.*
import PromptText.*

/** Muse Glimmer 1.5's recipient chat format: each message is framed by `<|start|>role to=...`
  * and `<|message|>`, with `<|eom|>` ending a message and `<|eot|>` the turn. `to=self` is
  * reasoning, `to=user` the answer and `to=NAME` a call in `<atem:function_calls>` XML. The
  * reasoning effort is a line of the system message.
  *
  * @param firstRelease whether the file is of release 1.0: another system turn, and tool
  *                     definitions in a form that is not rendered here
  * @param answerSchema the schema of a JSON answer, which 1.5 states in the system turn
  */
final case class MuseGlimmer(
    effort: ReasoningEffort = MuseGlimmer.DefaultEffort,
    today: () => LocalDate = () => LocalDate.now(),
    firstRelease: Boolean = false,
    answerSchema: Option[ujson.Value] = None,
) extends ChatTemplate:
  import MuseGlimmer.*

  override def withEffort(level: Option[ReasoningEffort]): MuseGlimmer =
    copy(effort = level.fold(ReasoningEffort.Low)(mapEffort))
  override def defaultEffort: Option[ReasoningEffort] = Some(if firstRelease then ReasoningEffort.High else MuseGlimmer.DefaultEffort)
  override def withAnswerSchema(schema: Option[ujson.Value]): MuseGlimmer = copy(answerSchema = schema)
  override val stops: Seq[String] = Seq(Eot)
  override def jsonOpening: PromptText = template(" to=user" + Message)
  override def frameTokens: Seq[String] = MuseGlimmer.frameTokens
  override def frameOpening: String = Start + "assistant"
  override val toolSyntax: Option[ToolSyntax] = Option.unless(firstRelease)(MuseGlimmerTools)
  override val hasCommentary: Boolean = !firstRelease
  override val imageMarkers: Option[Markers[String]] = Option.unless(firstRelease)(Markers("<|image_start|>", "<|image_end|>"))
  /** The opening follows the `<|start|>assistant` with which a prompt ends. */
  override val reasoningMarkers: Markers[String] = Markers(" to=self" + Message, Eom)

  override def unfit(messages: Seq[Message], tools: Seq[ujson.Value]): Option[String] =
    val usesTools = tools.nonEmpty || messages.exists(m => m.role == Role.Tool || m.toolCalls.nonEmpty)
    if firstRelease && usesTools then Some("tool calls are not supported for the chat template of Muse Glimmer 1.0")
    else
      val names = toolNames(messages)
      Option.when(messages.indices.exists(i => messages(i).role == Role.Tool && !names.contains(i)))(
        "a Muse Glimmer tool result needs its preceding function call")

  override def renderParts(messages: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    unfit(messages, tools).foreach(problem => throw IllegalArgumentException(problem))
    val (instructions, rest) = messages.headOption match
      case Some(first) if first.role == Role.System || first.role == Role.Developer =>
        (Option.when(first.content.nonEmpty)(instructionsText(first.content)), messages.tail.zipWithIndex.map((m, i) => m -> (i + 1)))
      case _ => (None, messages.zipWithIndex)
    val names = toolNames(messages)
    val sb = PromptBuilder()
    sb ++= (Start + "system" + Message)
    sb.add(if firstRelease then firstSystem(messages) else system(instructions, tools))
    sb ++= Eot
    rest.zipWithIndex.foreach { case ((m, index), i) =>
      val endToken = if rest.lift(i + 1).exists(_._1.role == m.role) then Eom else Eot
      m.role match
        case Role.System | Role.Developer =>
          sb ++= (Start + m.role.tag + Message)
          sb.add(m.body(esc(m.content)))
          sb ++= Eot
        case Role.User =>
          sb ++= (Start + "user" + Message)
          sb.add(m.body(esc(m.content)))
          sb ++= Eot
        case Role.Tool =>
          val name = names.getOrElse(index, throw IllegalArgumentException("a Muse Glimmer tool result needs its preceding function call"))
          sb ++= (Start + "tool ")
          sb.call(escHeader(name))
          sb ++= (Message + "<tool_output name=\"")
          sb.call(escAttr(name))
          sb ++= "\">\n"
          sb.add(m.body(esc(m.content)))
          sb ++= ("\n</tool_output>" + Eot)
        case Role.Assistant =>
          val reasoning = m.reasoning.filter(_.nonEmpty)
          val commentary = m.commentary.filter(_.nonEmpty)
          reasoning.foreach { text =>
            sb ++= (Start + "assistant to=self" + Message)
            sb.call(esc(text))
            sb ++= Eom
          }
          val body = m.body(esc(m.content))
          if m.toolCalls.nonEmpty then
            (commentary.map(renderContent).toSeq ++ Option.when(body.nonEmpty)(body)).foreach { text =>
              sb ++= (Start + "assistant to=commentary" + Message)
              sb.add(text)
              sb ++= Eom
            }
            m.toolCalls.zipWithIndex.foreach { (call, j) =>
              sb ++= (Start + "assistant to=")
              sb.call(escHeader(call.name))
              sb ++= Message
              sb.add(renderAtem(call))
              sb ++= (if j == m.toolCalls.size - 1 then endToken else Eom)
            }
          else
            commentary.foreach { text =>
              sb ++= (Start + "assistant to=commentary" + Message)
              sb.add(renderContent(text))
              sb ++= Eom
            }
            if body.nonEmpty || (reasoning.isEmpty && commentary.isEmpty) then
              sb ++= (Start + "assistant to=user" + Message)
              sb.add(body)
              sb ++= Eot
    }
    sb ++= (Start + "assistant")
    sb.text

  private def system(instructions: Option[PromptText], tools: Seq[ujson.Value]): PromptText =
    val parts = Vector.newBuilder[PromptText]
    parts += template("You are an open source large language model trained by Meta Superintelligence Labs")
    parts += template(s"Knowledge cutoff: $CutoffDate.")
    parts += template(s"Current date: ${today().format(DateFormatter)}.")
    instructions.foreach(parts += _)
    if tools.nonEmpty then parts += renderToolDefs(tools)
    answerSchema.foreach { schema =>
      parts += template("In your final response to the user's latest message the output must adhere to the following json schema: ") ++ PromptText.caller(esc(toJson(schema)))
    }
    if !instructions.exists(_.text.toLowerCase(Locale.ROOT).contains("reasoning strength:")) then
      parts += template(s"Reasoning strength: ${effortValue(effort)}.")
    parts += renderValidRecipients(tools)
    parts.result().joined("\n\n")

  /** The system turn of 1.0: the caller's text, or the model's own where there is none. */
  private def firstSystem(messages: Seq[Message]): PromptText =
    val opening = messages.headOption.filter(m => m.role == Role.System || m.role == Role.Developer).fold(
      template(s"You are a helpful AI assistant.\nKnowledge cutoff: $FirstCutoff.\nCurrent date: ${today().format(DateFormatter)}."))(m => renderContent(m.content))
    Vector(opening, template(s"Reasoning strength: ${effort.tag}."), template("# Valid recipients: \"self\", \"user\".")).joined("\n\n")

object MuseGlimmer:
  val DefaultEffort: ReasoningEffort = ReasoningEffort.XHigh
  val Start = "<|start|>"
  val Message = "<|message|>"
  val Eom = "<|eom|>"
  val Eot = "<|eot|>"
  val frameTokens: Seq[String] = Seq(Start, Message, Eom, Eot)
  private[scallama] val CommentaryOpening: PromptText = template(" to=commentary" + Message)
  private val CutoffDate = "2026-02-28"
  private val FirstCutoff = "2026-01-04"
  private val DateFormatter = DateTimeFormatter.ISO_LOCAL_DATE

  def fromTemplate(template: Option[String], today: () => LocalDate = () => LocalDate.now()): MuseGlimmer =
    // Both releases state a "Reasoning strength:"; only 1.5 has the commentary recipient.
    val firstRelease = template.exists(!_.contains("to=commentary"))
    val made = MuseGlimmer(today = today, firstRelease = firstRelease)
    made.withEffort(made.defaultEffort)

  private[templates] def mapEffort(level: ReasoningEffort): ReasoningEffort = level match
    case ReasoningEffort.Max => ReasoningEffort.XHigh
    case other               => other

  private def effortValue(level: ReasoningEffort): Int = level match
    case ReasoningEffort.Low    => 8
    case ReasoningEffort.Medium => 32
    case ReasoningEffort.High   => 256
    case ReasoningEffort.XHigh | ReasoningEffort.Max => 512

  private[tokenizer] def esc(value: String): String =
    value.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")

  private[tokenizer] def escHeader(value: String): String =
    esc(value).replace("\r", " ").replace("\n", " ")

  private[tokenizer] def escAttr(value: String): String =
    escHeader(value).replace("&", "&amp;").replace("\"", "&quot;").replace("'", "&#39;").replace("<", "&lt;").replace(">", "&gt;")

  private def renderContent(content: String): PromptText = PromptText.caller(esc(content))

  private def instructionsText(content: String): PromptText =
    PromptText.caller(esc(content)
      .replace("Reasoning effort", "Reasoning strength")
      .replace("Reasoning Effort", "Reasoning Strength")
      .replace("reasoning effort", "reasoning strength")
      .replace("REASONING EFFORT", "REASONING STRENGTH"))

  private def renderAtem(call: ToolCall): PromptText =
    val fields = call.arguments.objOpt.getOrElse(throw IllegalArgumentException("a Muse Glimmer tool call needs an arguments object"))
    val out = PromptBuilder()
    out ++= "<atem:function_calls>\n<atem:invoke name=\""
    out.call(escAttr(call.name))
    out ++= "\">\n"
    fields.foreach { (key, value) =>
      out ++= "<atem:parameter name=\""
      out.call(escAttr(key))
      out ++= "\">"
      out.add(atemValue(value))
      out ++= "</atem:parameter>\n"
    }
    out ++= "</atem:invoke>\n</atem:function_calls>"
    out.text

  private def atemValue(value: ujson.Value): PromptText = value match
    case ujson.Bool(flag) => template(if flag then "true" else "false")
    case ujson.Null       => template("null")
    case _: ujson.Obj | _: ujson.Arr => PromptText.caller(esc(PyJson.render(value, None, HistoryJson.scalar)))
    case ujson.Str(text)  => PromptText.caller(esc(text))
    case n: ujson.Num     => PromptText.caller(esc(HistoryJson.scalar(n)))

  private def field(value: ujson.Value, key: String): Option[ujson.Value] = value.objOpt.flatMap(_.get(key))

  private def toJson(value: ujson.Value): String = PyJson.render(value, None, HistoryJson.scalar)

  private def fnLine(name: String, fn: ujson.Value, deferred: Boolean): PromptText =
    val desc = field(fn, "description").flatMap(_.strOpt).filter(_.nonEmpty).getOrElse("")
    val out = PromptBuilder()
    if deferred then
      val shown = desc + " " + "[deferred: use tool_search to load full schema]"
      out ++= "\n{\"name\": "
      out.call(esc(toJson(ujson.Str(name))))
      out ++= ", \"description\": "
      out.call(esc(toJson(ujson.Str(shown))))
      out ++= ", \"defer_loading\": true}"
    else
      val params = field(fn, "parameters") match
        case Some(obj: ujson.Obj) if obj.value.isEmpty => """{"type": "object", "properties": {}, "additionalProperties": false}"""
        case Some(obj: ujson.Obj) if !obj.value.contains("additionalProperties") =>
          toJson(obj).stripSuffix("}") + ", \"additionalProperties\": false}"
        case Some(value) if value != ujson.Null => toJson(value)
        case _ => """{"type": "object", "properties": {}, "additionalProperties": false}"""
      out ++= "\n{\"name\": "
      out.call(esc(toJson(ujson.Str(name))))
      out ++= ", \"description\": "
      out.call(esc(toJson(ujson.Str(desc))))
      out ++= ", \"parameters\": "
      out.call(esc(params))
      out ++= "}"
    out.text

  private def renderToolDefs(tools: Seq[ujson.Value]): PromptText =
    val out = PromptBuilder()
    out ++= "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
    out ++= "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
    out ++= "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
    out ++= "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
    out ++= "Here are the functions available in JSONSchema format:\n"
    out ++= "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas"
    tools.foreach { tool =>
      val fn = ChatTemplate.functionObject(tool).getOrElse(tool)
      out.add(fnLine(field(fn, "name").flatMap(_.strOpt).getOrElse(""), fn, field(fn, "defer_loading").exists(_.boolOpt.contains(true))))
    }
    out ++= "\n\n"
    out ++= "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
    out ++= "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
    out ++= "to=example_tool_name_1.example_function_name_1\n\n"
    out ++= "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
    out ++= "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
    out ++= "</atem:invoke>\n</atem:function_calls>\n\n"
    out ++= "to=example_tool_name_2.example_function_name_2\n\n"
    out ++= "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
    out ++= "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
    out ++= "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
    out ++= "</atem:invoke>\n</atem:function_calls>\n\n"
    out ++= "Tool Use Constraints:\n"
    out ++= "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."
    out.text

  private def renderValidRecipients(tools: Seq[ujson.Value]): PromptText =
    val out = PromptBuilder()
    out ++= "Use the appropriate recipient for each message:\n\n"
    out ++= "- \"self\": private reasoning and tool planning.\n"
    out ++= "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n"
    val recipients = Vector.newBuilder[String]
    recipients += "\"self\""
    recipients += "\"commentary\""
    if tools.nonEmpty then
      val example = field(ChatTemplate.functionObject(tools.head).getOrElse(tools.head), "name").flatMap(_.strOpt).getOrElse("")
      recipients += s"\"[func_name] (e.g., ${escHeader(example)})\""
      out ++= "- \"tool\" or \"[tool name]\": the name of the tool to call.\n"
    recipients += "\"user\""
    out ++= "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n"
    out ++= "\n# Valid recipients: "
    out ++= recipients.result().mkString(", ")
    out ++= "."
    out.text

  private def toolNames(messages: Seq[Message]): Map[Int, String] =
    messages.zipWithIndex.flatMap { (m, i) =>
      if m.role == Role.Assistant && m.toolCalls.nonEmpty then
        val following = messages.indices.drop(i + 1).takeWhile(j => messages(j).role == Role.Tool)
        following.zip(m.toolCalls).map((j, call) => j -> call.name)
      else Nil
    }.toMap
