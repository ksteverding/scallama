package scallama.tokenizer.templates

import scallama.tokenizer.*
import PromptText.*
import scala.annotation.tailrec

/** NemoChonk writes settings and tools once, just before the first user message. Its
  * template has three levels of effort and no switch to turn reasoning off.
  */
final case class NemoChonk(effort: ReasoningEffort = ReasoningEffort.High, schema: Option[ujson.Value] = None) extends ChatTemplate:
  import MistralTools.*
  import NemoChonk.Rendered

  override val stops = Seq("</s>")
  override val thinksUnasked = true
  override val statesEffort = true
  override val reasoningMarkers = Markers("[THINK]", "[/THINK]")
  override val pixtralImages = true
  override val toolSyntax: Option[ToolSyntax] = Some(NemoChonk.Tools)
  override val defaultEffort = Some(ReasoningEffort.High)

  // Prompt.Chat supplies Medium when a Scala caller leaves the effort out.
  override def withEffort(level: Option[ReasoningEffort]): NemoChonk =
    copy(effort = level.filterNot(_ == ReasoningEffort.Medium).getOrElse(ReasoningEffort.High))
  override def withAnswerSchema(value: Option[ujson.Value]): NemoChonk = copy(schema = value)
  override def refusesEffort(level: ReasoningEffort): Option[String] =
    Option.when(level == ReasoningEffort.XHigh)(
      s"NemoChonk's reasoning effort must be low, high or max (got '${level.tag}')")

  override def unfit(messages: Seq[Message], tools: Seq[ujson.Value]): Option[String] =
    Option.when(tools.nonEmpty && !messages.exists(_.role == Role.User))(
      "NemoChonk needs a user message to list the tools")
      .orElse(Option.when(messages.exists(m => m.media.nonEmpty && m.role != Role.User && m.role != Role.Tool))(
        "NemoChonk takes images in messages of the user and of tools only"))
      .orElse(Option.when(messages.exists(m => m.media.nonEmpty && m.content.count(_ == Message.MediaMark.head) != m.media.length))(
        "each message needs one place for each image"))

  override def renderParts(messages: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    renderWithMedia(messages, tools).text

  /** Tool results can move. Take their pictures in the order in which we write the results. */
  private[scallama] def renderWithMedia(messages: Seq[Message], tools: Seq[ujson.Value]): Rendered =
    val out = PromptBuilder()
    val media = Vector.newBuilder[Media]
    def body(m: Message): PromptText =
      media ++= m.media
      m.body(m.content)

    def settings(): Unit =
      out.add(availableTools(tools))
      val fields = schema.fold(ujson.Obj())(s => ujson.Obj("json_schema" -> s))
      fields("reasoning_effort") = effort.tag
      out.add(pt"[MODEL_SETTINGS]${PyJson.parts(fields)}[/MODEL_SETTINGS]"): Unit

    // Text in separate messages of one turn has a blank line between the messages. A thought
    // or a picture breaks the run of text, and an empty message leaves the run as it is.
    def content(turn: Seq[Message]): Unit =
      turn.foldLeft(false) { (afterText, m) =>
        val thought = m.reasoning.filter(_ => m.role == Role.Assistant).filter(_.nonEmpty)
        thought.foreach(text => out.add(pt"[THINK]$text[/THINK]"))
        val separate = afterText && thought.isEmpty
        val part = body(m)
        if separate && part.parts.headOption.exists(_ != PromptPart.MediaSlot) then out ++= "\n\n"
        out.add(part)
        part.parts.lastOption.fold(separate)(_ != PromptPart.MediaSlot)
      }: Unit

    // Without thoughts, the last text of the turn loses the spaces at its end.
    def unpadded(turn: Seq[Message]): Seq[Message] = turn.lastIndexWhere(_.content.nonEmpty) match
      case -1   => turn
      case last => turn.updated(last, turn(last).copy(content = turn(last).content.reverse.dropWhile(_ == ' ').reverse))

    @tailrec def render(rest: List[Message], firstUser: Boolean, calls: Seq[ToolCall]): Unit = rest match
      case Nil => ()
      case m :: _ =>
        val (turn, next) = rest.span(_.role == m.role)
        m.role match
          case Role.System | Role.Developer =>
            turn.foreach(s => out.add(pt"[SYSTEM_PROMPT]${s.body(s.content)}[/SYSTEM_PROMPT]"))
            render(next, firstUser, calls)
          case Role.User =>
            if firstUser then settings()
            out ++= "[INST]"
            content(turn)
            out ++= "[/INST]"
            render(next, false, calls)
          case Role.Assistant =>
            content(if turn.forall(_.reasoning.forall(_.isEmpty)) then unpadded(turn) else turn)
            val made = turn.flatMap(_.toolCalls)
            made.foreach { call =>
              out.add(callParts(call))
            }
            out ++= "</s>"
            render(next, firstUser, made)
          case Role.Tool =>
            val ids = calls.flatMap(_.id).filter(_.nonEmpty)
            val byId = turn.groupBy(_.toolCallId)
            val matched = ids.flatMap(id => byId.getOrElse(Some(id), Nil))
            val known = ids.toSet
            val other = turn.filterNot(_.toolCallId.exists(known))
            (matched ++ other).foreach(result => out.add(pt"[TOOL_RESULTS]${body(result)}[/TOOL_RESULTS]"))
            render(next, firstUser, Nil)
    render(messages.iterator.map(_.asSystem).toList, true, Nil)
    Rendered(out.text, media.result())

object NemoChonk:
  import MistralTools.*
  /** Mistral's calls, with a named call opened up to and including the brace of its arguments. */
  private object Tools extends ToolSyntax:
    override val jsonArguments = true
    val markers = MistralTools.markers
    def openingParts(function: Option[String], tools: Seq[ujson.Value]): PromptText =
      MistralTools.openingParts(function, tools) ++ function.fold(empty)(_ => template("{"))
    def parse(text: String, tools: Seq[ujson.Value]): Seq[ToolCall] = MistralTools.parse(text, tools)

  private[scallama] final case class Rendered(text: PromptText, media: Seq[Media])

  /** Earlier Mistral templates can share the vocabulary but write different calls. */
  private[tokenizer] def recognizes(source: String, hasToken: String => Boolean): Boolean =
    source.contains("reasoning_effort") && !source.contains("[CALL_ID]") &&
      Seq("[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
        "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[INST]", "[/INST]", "[THINK]", "[/THINK]",
        CallOpening, ArgsOpening, "[TOOL_RESULTS]", "[/TOOL_RESULTS]").forall(tag => source.contains(tag) && hasToken(tag))
