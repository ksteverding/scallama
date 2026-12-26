package scallama.tokenizer.templates

import scallama.tokenizer.*
import PromptText.*

/** Inkling 2's chat format. A message is a role token, behind it the name of the tool where
  * the message is a tool's result or a call, a token that says what the message holds (text,
  * reasoning, a call as JSON, the tools that are declared) and `<|end_message|>`. The model
  * writes its own role token, so a prompt ends with its last message, and the model's turn
  * ends with `<|content_model_end_sampling|>`. How much the model reasons is a number from 0
  * to 0.99 in a system message before the first message that is not one. A picture is a message
  * of its own between the words before and behind it, from the user or a tool.
  *
  * @param effort how much the model reasons where a request lets it
  */
final case class Inkling2(effort: ReasoningEffort = Inkling2.DefaultEffort) extends ChatTemplate:
  import Inkling2.*

  override def withEffort(level: Option[ReasoningEffort]): Inkling2 = copy(effort = level.getOrElse(DefaultEffort))
  override def defaultEffort: Option[ReasoningEffort] = Some(DefaultEffort)
  /** The model's own template states the default effort where a request states none. */
  override val thinksUnasked: Boolean = true
  override val stops: Seq[String] = Seq(EndTurn)
  override def frameTokens: Seq[String] = Inkling2.frameTokens
  override def frameOpening: String = Model
  override def statesEffort: Boolean = true
  override def answerFrame: Option[Markers[String]] = Some(Markers(Model + Text, EndMessage))
  override def jsonOpening: PromptText = template(Model + Text)
  override val toolSyntax: Option[ToolSyntax] = Some(Inkling2Tools)
  /** The opening is a whole header: the model writes its role token itself. */
  override val reasoningMarkers: Markers[String] = Markers(Model + Thinking, EndMessage)

  /** A picture's message ends as every message does. */
  override val imageMarkers: Option[Markers[String]] = Some(Markers(Picture, EndMessage))

  override def unfit(messages: Seq[Message], tools: Seq[ujson.Value]): Option[String] =
    Option.when(messages.exists(_.toolCalls.exists(_.arguments.objOpt.isEmpty)))("an Inkling 2 tool call needs an arguments object")
      .orElse(Option.when(messages.exists(m => m.media.nonEmpty && m.role != Role.User && m.role != Role.Tool))("Inkling 2 takes images in messages of the user and of tools only"))

  override def renderParts(messages: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    unfit(messages, tools).foreach(problem => throw IllegalArgumentException(problem))
    val turns = messages.map(_.asSystem)
    val names = toolNames(turns)
    val sb    = PromptBuilder()
    if tools.nonEmpty then
      sb ++= (System + "tool_declare" + Xml)
      sb.add(PyJson.parts(ujson.Arr.from(tools.map(declared)), dense = true, sorted = true))
      sb ++= EndMessage
    def effortStated(): Unit = sb ++= (System + Text + "Thinking effort level: " + (if thinking then effortValue(effort) else "0") + EndMessage): Unit
    def said(header: String, name: Option[String], kind: String, body: PromptText): Unit =
      sb ++= header
      name.foreach(sb.call)
      sb ++= kind
      sb.add(body)
      sb ++= EndMessage: Unit
    /** The words and pictures of a message in their order, each under the message's header. */
    def shown(header: String, name: Option[String], m: Message): Unit =
      val words = m.body(m.content).aroundMedia
      words.zipWithIndex.foreach { (stretch, i) =>
        if i > 0 then
          sb ++= header
          name.foreach(sb.call)
          sb.add(PromptText(Vector(PromptPart.MediaSlot)))
        if stretch.nonEmpty || words.sizeIs == 1 then said(header, name, Text, stretch)
      }
    // The effort stands before the first message that is not the system's, or behind them all.
    val first = turns.indexWhere(_.role != Role.System)
    turns.zipWithIndex.foreach { (m, i) =>
      if i == first then effortStated()
      m.role match
        case Role.System | Role.Developer => said(System, None, Text, m.body(m.content))
        case Role.User                    => shown(User, None, m)
        case Role.Tool                    => shown(Tool, names.get(i), m)
        case Role.Assistant =>
          val reasoning = m.reasoning.filter(_.nonEmpty)
          reasoning.foreach(text => said(Model, None, Thinking, caller(text)))
          if m.content.nonEmpty || (m.toolCalls.isEmpty && reasoning.isEmpty) then said(Model, None, Text, m.body(m.content))
          m.toolCalls.foreach(call => said(Model, Some(call.name), InvokeJson, invoked(call)))
          sb ++= EndTurn
    }
    if first < 0 then effortStated()
    sb.text

object Inkling2:
  /** What the model's own template states where a request names no effort. */
  val DefaultEffort: ReasoningEffort = ReasoningEffort.High
  val User         = "<|message_user|>"
  val Model        = "<|message_model|>"
  val System       = "<|message_system|>"
  val Tool         = "<|message_tool|>"
  val Text         = "<|content_text|>"
  val Picture      = "<|content_image|>"
  val Thinking     = "<|content_thinking|>"
  val Xml          = "<|content_xml|>"
  val InvokeJson   = "<|content_invoke_tool_json|>"
  val InvokeText   = "<|content_invoke_tool_text|>"
  val EndMessage   = "<|end_message|>"
  val EndTurn      = "<|content_model_end_sampling|>"
  /** What a response's reader takes by sampled ID: the model's header, what a message holds, and the ends. */
  val frameTokens: Seq[String] = Seq(Model, Text, Thinking, InvokeJson, InvokeText, EndMessage, EndTurn)

  /** The model's own template has a tenth for `minimal`, which is `low` to the engine. */
  private def effortValue(level: ReasoningEffort): String = level match
    case ReasoningEffort.Low    => "0.2"
    case ReasoningEffort.Medium => "0.7"
    case ReasoningEffort.High   => "0.9"
    case ReasoningEffort.XHigh | ReasoningEffort.Max => "0.99"

  private def field(value: ujson.Value, key: String): Option[ujson.Value] = value.objOpt.flatMap(_.get(key))

  /** Whether a template counts the value as one that is there: Python's truth of it. */
  private def stated(value: ujson.Value): Boolean = value match
    case ujson.Null       => false
    case ujson.Str(text)  => text.nonEmpty
    case ujson.Obj(items) => items.nonEmpty
    case ujson.Arr(items) => items.nonEmpty
    case ujson.Bool(flag) => flag
    case ujson.Num(n)     => n != 0

  /** A tool as it is declared: its description, name, parameters and type, and nothing else of it. */
  private def declared(tool: ujson.Value): ujson.Value =
    val fn = ChatTemplate.functionObject(tool).getOrElse(tool)
    def or(of: ujson.Value, key: String, otherwise: ujson.Value) = field(of, key).filter(stated).getOrElse(otherwise)
    ujson.Obj("description" -> or(fn, "description", ujson.Str("")), "name" -> field(fn, "name").getOrElse(ujson.Str("")),
      "parameters" -> or(fn, "parameters", ujson.Obj()), "type" -> or(tool, "type", ujson.Str("function")))

  /** A call as the model writes it: the arguments in the order of their names, each as it was given. */
  private def invoked(call: ToolCall): PromptText =
    val arguments = call.arguments.obj.toSeq.sortBy(_(0))(using PyJson.byCodePoints)
    template("{\"name\":") ++ PyJson.string(call.name) ++ template(",\"args\":{") ++
      arguments.map((key, value) => PyJson.string(key) ++ template(":") ++ PyJson.parts(value, dense = true)).joined(",") ++ template("}}")

  /** The tool each result answers: the calls of the assistant's message before it, in their order. */
  private def toolNames(messages: Seq[Message]): Map[Int, String] =
    messages.zipWithIndex.flatMap { (m, i) =>
      if m.role == Role.Assistant && m.toolCalls.nonEmpty then
        messages.indices.drop(i + 1).takeWhile(j => messages(j).role == Role.Tool).zip(m.toolCalls).map((j, call) => j -> call.name)
      else Nil
    }.toMap

/** Calls of Inkling 2: a message of the model under the tool's name that holds
  * `{"name":NAME,"args":{...}}`.
  */
private[tokenizer] object Inkling2Tools extends ToolSyntax:
  import Inkling2.{EndMessage, InvokeJson}

  val markers: Option[Markers[String]] = Some(Markers(InvokeJson, EndMessage))

  /** Behind the model's role token: the name, and the call up to its arguments. */
  def openingParts(function: Option[String], tools: Seq[ujson.Value]): PromptText =
    function.fold(PromptText.empty)(name => caller(name) ++ template(InvokeJson + "{\"name\":") ++ PyJson.string(name) ++ template(",\"args\":"))

  def parse(text: String, tools: Seq[ujson.Value]): Seq[ToolCall] = read(text, "").toSeq

  /** The call a message holds, under the name the message stands under, which is the one a client can
    * demand; the name in the JSON counts where the message has none. A call without arguments is one with none.
    */
  def read(text: String, headed: String): Option[ToolCall] =
    for
      call <- BoundedJson.generated(text).flatMap(_.objOpt)
      name <- Option.when(headed.nonEmpty)(headed).orElse(call.get("name").flatMap(_.strOpt))
      arguments = call.get("args").getOrElse(ujson.Obj())
      if arguments.objOpt.isDefined
    yield ToolCall(name, arguments)
