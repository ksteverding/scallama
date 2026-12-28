package scallama.tokenizer.templates

import scallama.tokenizer.*
import PromptText.*
import Mistral.Format

/** Mistral's name and JSON argument format, also used by NemoChonk. */
private[templates] object MistralTools extends ToolSyntax:
  val CallOpening = "[TOOL_CALLS]"
  val ArgsOpening = "[ARGS]"

  /** The GGUF and older templates serialize the declarations as supplied. */
  def availableTools(tools: Seq[ujson.Value], format: Format = Format.Plain, separate: Boolean = false): PromptText =
    if tools.isEmpty then empty
    else
      val normalized = tools.map { tool =>
        val fn = ChatTemplate.functionObject(tool).getOrElse(ujson.Obj())
        val name = fn.obj.get("name").getOrElse(ujson.Str(""))
        val description = fn.obj.get("description").filterNot(_.isNull).getOrElse(ujson.Str(""))
        val parameters = fn.obj.get("parameters").filterNot(_.isNull).getOrElse(ujson.Obj())
        if separate || format == Format.Id then tool
        else if format == Format.ListJson then ujson.Obj("type" -> "function", "function" -> ujson.Obj.from(fn.obj.filterNot(_._1 == "return")))
        else ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name, "description" -> description, "parameters" -> parameters))
      }
      template("[AVAILABLE_TOOLS]") ++ PyJson.parts(ujson.Arr.from(normalized)) ++ template("[/AVAILABLE_TOOLS]")

  /** The arguments of a call as the template writes them. A string is written as it is, and
    * an empty string as `{}`. Any other JSON value is written as Python writes it.
    */
  private def arguments(value: ujson.Value, scalar: ujson.Value => String): PromptText = value match
    case ujson.Str(s) => if s.isEmpty then template("{}") else caller(s)
    case other        => PyJson.parts(other, None, scalar)

  def callParts(call: ToolCall, scalar: ujson.Value => String = HistoryJson.scalar): PromptText =
    val args = call.rawArguments.fold(call.arguments)(ujson.Str(_))
    pt"[TOOL_CALLS]${call.name}[ARGS]${arguments(args, scalar)}"

  override val jsonArguments = true
  val markers = Some(Markers(CallOpening, ""))
  /** Ends before the brace. The vocabulary has `{"` as one token, and a model that is led past
    * the brace alone continues with a name that has no quote. Ministral 3 3B did this.
    */
  def openingParts(function: Option[String], tools: Seq[ujson.Value]): PromptText =
    template(CallOpening) ++ function.fold(empty)(name => caller(name) ++ template(ArgsOpening))
  def parse(text: String, tools: Seq[ujson.Value]): Seq[ToolCall] =
    MistralToolStream.parse(text, tools.flatMap(ChatTemplate.functionObject).flatMap(_.obj.get("name")).flatMap(_.strOpt))

  def calls(batch: Seq[ToolCall], format: Format): PromptText =
    if batch.isEmpty then empty
    else if format == Format.Plain then batch.map(callParts(_)).joined()
    else
      val entries = batch.map { c =>
        val id = c.id.get
        val args = arguments(c.rawArguments.fold(c.arguments)(ujson.Str(_)), HistoryJson.scalar)
        if format.list then
          val json = if c.rawArguments.exists(raw => !BoundedJson.generated(raw).exists(_.objOpt.nonEmpty)) then PyJson.parts(c.arguments) else args
          pt"""{"name": ${PyJson.string(c.name)}, "arguments": $json, "id": "${id}"}"""
        else pt"[TOOL_CALLS]${c.name}[CALL_ID]${id}[ARGS]$args"
      }
      if format.list then pt"[TOOL_CALLS][${entries.joined(", ")}]" else entries.joined()

  def result(message: Message, format: Format): PromptText =
    val body = message.body(message.content)
    format match
      case Format.Plain => body
      case Format.ListJson => pt"""{"content": $body, "call_id": "${message.toolCallId.get}"}"""
      case _ => pt"${message.toolCallId.get}[TOOL_CONTENT]$body"

  final case class WithIds(format: Format) extends ToolSyntax:
    val markers = MistralTools.markers
    def openingParts(function: Option[String], tools: Seq[ujson.Value]): PromptText =
      template(CallOpening) ++ function.fold(empty) { name =>
        if format.list then pt"""[{"name": ${PyJson.string(name)}, "arguments": """
        // If the id is left to the model to write, Small 3.2 at times skips it; the client gets the server's id.
        else pt"$name[CALL_ID]000000000[ARGS]"
      }
    def parse(text: String, tools: Seq[ujson.Value]): Seq[ToolCall] =
      MistralToolStream.parse(text, tools.flatMap(ChatTemplate.functionObject).flatMap(_.obj.get("name")).flatMap(_.strOpt), format)
