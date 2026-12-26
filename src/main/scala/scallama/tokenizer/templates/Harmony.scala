package scallama.tokenizer.templates

import java.time.LocalDate
import scallama.tokenizer.*
import PromptText.*

/** Harmony encodes the channel and optional recipient in the header of each message.
  * The Ollama tag carries its template in a separate layer. GGUFs with the publisher's
  * recipient-first template spell function headers and developer messages differently.
  */
final case class Harmony private (
    recipientFirst: Boolean, effort: Option[ReasoningEffort], today: () => LocalDate, source: Option[String],
) extends ChatTemplate:
  import Harmony.*

  override def withEffort(level: Option[ReasoningEffort]): Harmony = copy(effort = level)
  override def defaultEffort: Option[ReasoningEffort] = Some(Harmony.DefaultEffort)
  override def refusesEffort(level: ReasoningEffort): Option[String] =
    Option.when(level == ReasoningEffort.XHigh)("this model's reasoning efforts are low, medium and high: it knows no xhigh")
  override val stops = Seq(EndText, Return, Call)
  override def frameTokens: Seq[String] = Harmony.frameTokens
  override def frameOpening: String = Harmony.Turn
  override def answerFrame: Option[Markers[String]] = Some(Markers(Harmony.Turn + Harmony.Channel + "final" + Harmony.Body, Harmony.Return))
  override def hasCommentary: Boolean = true
  private[tokenizer] val functions = HarmonyTools(recipientFirst, source)
  override val toolSyntax = Some(functions)
  override val reasoningMarkers = Markers(Channel + "analysis" + Body, End)

  private def prefill(messages: Seq[Message]): Option[String] =
    messages.lastOption.filter(m => !recipientFirst && m.role == Role.Assistant && m.toolCalls.isEmpty).flatMap { m =>
      Option.when(m.content.nonEmpty)("final")
        .orElse(m.commentary.filter(_.nonEmpty).map(_ => "commentary"))
        .orElse(m.reasoning.filter(_.nonEmpty).map(_ => "analysis"))
    }

  override def responseOpening(messages: Seq[Message]): PromptText = template(prefill(messages).fold("")(Channel + _ + Body))

  // One result per call in call order. The HTTP reader has already resolved tool_call_id.
  private def resultNames(messages: Seq[Message]): Map[Int, String] =
    messages.zipWithIndex.flatMap { (m, i) =>
      val following = messages.indices.drop(i + 1).takeWhile(j => messages(j).role == Role.Tool)
      following.zip(m.toolCalls).map((j, call) => j -> call.name)
    }.toMap

  /** What follows a call's opening: native Python code as the code itself, JSON otherwise. */
  private def callBody(call: ToolCall): String =
    if functions.nativePython(call.name) then call.arguments.objOpt.flatMap(_.get("code")).flatMap(_.strOpt).getOrElse(call.argumentsJson)
    else call.argumentsJson

  override def unfit(messages: Seq[Message], tools: Seq[ujson.Value]): Option[String] =
    val names = resultNames(messages)
    Option.when(messages.indices.exists(i => messages(i).role == Role.Tool && !names.contains(i)))("a Harmony tool result needs its preceding function call")

  override def renderParts(messages: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    renderTurns(messages, tools, stableHistory, prefill(messages))

  override def renderDemandedParts(messages: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value], stable: Boolean, opening: PromptText): PromptText =
    renderTurns(messages, tools, stable, None) ++ opening

  private def renderTurns(incoming: Seq[Message], tools: Seq[ujson.Value], stableHistory: Boolean,
      continuing: Option[String]): PromptText =
    val messages = incoming.map(_.asSystem)
    val leading = messages.takeWhile(_.role == Role.System)
    val system = Seq("You are ChatGPT, a large language model trained by OpenAI.", "Knowledge cutoff: 2024-06",
      s"Current date: ${today()}").mkString("\n")
    val channels = "# Valid channels: analysis, commentary, final. Channel must be included for every message."
    val (builtins, ordinary) = tools.partition(t => functions.builtin(ChatTemplate.function(t)("name").str))
    val toolChannel = if ordinary.isEmpty then "" else "\nCalls to these tools must go to the commentary channel: 'functions'."
    val out = PromptBuilder()
    out ++= Start + "system" + Body + system
    effort.foreach(level => out ++= "\n\nReasoning: " + (if level == ReasoningEffort.Max then ReasoningEffort.High else level).tag)
    if builtins.nonEmpty then
      out ++= "\n\n"
      out.add(functions.builtinDefinitions(builtins))
    out ++= "\n\n" + channels + toolChannel + End

    val instructions = leading.filter(_.content.nonEmpty).map(m => m.body(m.content)).joined("\n\n")
    val rules = if instructions.nonEmpty then pt"# Instructions\n\n$instructions" else empty
    val definitions = if ordinary.nonEmpty then functions.definitions(ordinary) else empty
    val developer = if rules.isEmpty then definitions
      else if recipientFirst then rules ++ template("\n\n") ++ definitions
      else definitions ++ template("\n\n") ++ rules
    if developer.nonEmpty then
      out ++= Start + "developer" + Body
      out.add(developer)
      out ++= End

    val lastUser = messages.lastIndexWhere(_.role == Role.User)
    val names = resultNames(messages)
    def assistant(channel: String, text: PromptText, open: Boolean): Unit =
      out ++= Start + "assistant" + Channel + channel + Body
      out.add(text)
      if !open then out ++= End
    messages.zipWithIndex.foreach { (m, i) =>
      val last = i == messages.size - 1
      m.role match
        case Role.System | Role.Developer =>
          if i >= leading.length && m.content.nonEmpty then
            out ++= Start + "developer" + Body
            out.add(m.body(m.content))
            out ++= End
        case Role.User =>
          out ++= Start + "user" + Body
          out.add(m.body(m.content))
          out ++= End
        case Role.Tool =>
          out ++= Start
          out.add(functions.recipient(names(i)))
          out ++= " to=assistant"
          if recipientFirst then
            out ++= Channel + "commentary" + Body
            out.add(m.body(ujson.Str(m.content).render()))
          else
            out ++= Body
            out.add(m.body(m.content))
          out ++= End
        case Role.Assistant =>
          val keepReasoning = stableHistory || (if recipientFirst then
            m.toolCalls.nonEmpty && !messages.drop(i + 1).exists(next => next.role == Role.Assistant && next.toolCalls.isEmpty)
          else i > lastUser)
          for analysis <- m.reasoning if analysis.nonEmpty && keepReasoning do
            assistant("analysis", caller(analysis), last && continuing.contains("analysis"))
          for text <- m.commentary if text.nonEmpty do
            assistant("commentary", caller(text), last && continuing.contains("commentary"))
          if m.content.nonEmpty then assistant("final", m.body(m.content), last && continuing.contains("final"))
          m.toolCalls.foreach { c =>
            out ++= Start + "assistant"
            out.add(functions.openingParts(Some(c.name)))
            out.call(callBody(c))
            out ++= Call
          }
    }
    if continuing.isEmpty then out ++= Start + "assistant"
    out.text

object Harmony:
  val DefaultEffort: ReasoningEffort = ReasoningEffort.Medium
  val Start = "<|start|>"
  /** What opens a message of the assistant, here and in Muse Glimmer's format. */
  val Turn = Start + "assistant"
  val Channel = "<|channel|>"
  val Body = "<|message|>"
  val End = "<|end|>"
  val Return = "<|return|>"
  val Call = "<|call|>"
  val EndText = "<|endoftext|>"
  val Constrain = "<|constrain|>"
  private[scallama] val frameTokens = Seq(Start, Channel, Constrain, Body, End, Return, Call, EndText)
  private[scallama] val builtinNames = Set("python", "browser.search", "browser.open", "browser.find")

  def fromTemplate(template: Option[String], today: () => LocalDate = () => LocalDate.now()): Harmony =
    Harmony(template.exists(_.contains("to=assistant" + Channel + "commentary")), Some(DefaultEffort), today, template)
