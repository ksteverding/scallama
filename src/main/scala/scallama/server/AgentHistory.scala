package scallama.server

import scallama.tokenizer.{ChatTemplate, HistoryJson}
import scala.collection.mutable

/** Conversation history shared by the agent protocols. It holds leading system messages,
  * assistant turns in the order a model wrote them, and tool results. It also holds what a
  * model without media support takes in place of an attachment.
  */
private[server] object AgentHistory:
  extension (obj: ujson.Obj)
    private def get(name: String): Option[ujson.Value] = obj.value.get(name)

  /** What the target model accepts. Whether it has a channel for commentary its template says, and nobody else. */
  final case class Capabilities(images: Boolean, template: Option[ChatTemplate]):
    val commentary: Boolean = template.exists(_.hasCommentary)

  /** Fields that would change the answer and that neither agent protocol honours. The
    * protocols accept an empty `mcp_servers` list.
    */
  private val RefusedFields = Seq("previous_response_id", "conversation", "item_reference", "prompt", "container",
    "mcp_servers", "tool_addition", "tool_removal")

  def refused(obj: ujson.Obj): Either[HttpError, Unit] =
    RefusedFields.find { name =>
      obj.get(name).exists(value => !value.isNull && !(name == "mcp_servers" && value.arrOpt.exists(_.isEmpty)))
    } match
      case Some(name) => Left(HttpError.invalid(s"'$name' is not supported"))
      case None if obj.get("background").flatMap(_.boolOpt).contains(true) => Left(HttpError.invalid("'background' is not supported"))
      case None => Right(())

  /** A piece of message content before adjacent text pieces are joined: text or a media part. */
  enum ContentPiece:
    case Text(text: String)
    case Part(part: ujson.Obj)

  /** Adjacent text pieces become one, joined by a blank line. */
  def mergeContent(pieces: Vector[ContentPiece]): Vector[ContentPiece] =
    val out = Vector.newBuilder[ContentPiece]
    val texts = mutable.ArrayBuffer.empty[String]
    def flush(): Unit =
      if texts.nonEmpty then
        out += ContentPiece.Text(texts.mkString("\n\n"))
        texts.clear()
    pieces.foreach {
      case ContentPiece.Text(words) => texts += words
      case part @ ContentPiece.Part(_) =>
        flush()
        out += part
    }
    flush()
    out.result()

  /** The image, or a text in its place for a model that takes no images. */
  def imagePiece(data: String, caps: Capabilities): ContentPiece =
    if caps.images then ContentPiece.Part(imagePart(data)) else ContentPiece.Text(ImagePlaceholder)

  /** Chat requests know three levels of effort, the agent protocols also some below and above them. */
  def chatEffort(effort: String): String = effort match
    case "minimal"       => "low"
    case "xhigh" | "max" => "max"
    case other           => other

  def chatMessage(role: String, content: ujson.Value): ujson.Obj = ujson.Obj("role" -> role, "content" -> content)

  /** A content value built from pieces. One text piece becomes a plain string, zero pieces
    * become `empty`, and anything else becomes a list of parts.
    */
  def contentValue(pieces: Vector[ContentPiece], empty: ujson.Value): ujson.Value =
    pieces match
      case Vector() => empty
      case Vector(ContentPiece.Text(words)) => ujson.Str(words)
      case _ => ujson.Arr.from(pieces.map {
        case ContentPiece.Text(words) => textPart(words)
        case ContentPiece.Part(part) => part
      })

  /** One part of an assistant turn, before it is grouped into a chat message. */
  enum AssistantPart:
    case Reasoning(text: String)
    case Commentary(text: String)
    case Text(text: String)
    case Call(id: Option[String], name: String, arguments: ujson.Value)

  private final case class Group(reasoning: Vector[String], commentary: Vector[String], text: Vector[String], calls: Vector[ujson.Obj])

  private def empty = Group(Vector.empty, Vector.empty, Vector.empty, Vector.empty)

  private def rank(part: AssistantPart): Int = part match
    case _: AssistantPart.Reasoning  => 0
    case _: AssistantPart.Commentary => 1
    case _: AssistantPart.Text       => 2
    case _: AssistantPart.Call       => 3

  private def add(group: Group, part: AssistantPart): Group = part match
    case AssistantPart.Reasoning(text) => group.copy(reasoning = group.reasoning :+ text)
    case AssistantPart.Commentary(text) => group.copy(commentary = group.commentary :+ text)
    case AssistantPart.Text(text) => group.copy(text = group.text :+ text)
    case AssistantPart.Call(id, name, arguments) =>
      val fn = ujson.Obj("name" -> name, "arguments" -> arguments)
      val call = ujson.Obj("type" -> "function", "function" -> fn)
      id.foreach(value => call("id") = value)
      group.copy(calls = group.calls :+ call)

  private def message(group: Group): ujson.Obj =
    val content = group.text.mkString("\n\n")
    val out = ujson.Obj("role" -> "assistant")
    val reasoning = group.reasoning.mkString("\n\n")
    val commentary = group.commentary.mkString("\n\n")
    if reasoning.nonEmpty then out("reasoning_content") = reasoning
    if commentary.nonEmpty then out("commentary") = commentary
    if content.nonEmpty || group.calls.isEmpty then out("content") = content
    if group.calls.nonEmpty then out("tool_calls") = ujson.Arr.from(group.calls)
    out

  private final case class Open(group: Group, lastRank: Int)

  private final case class Draft(done: Vector[Group], current: Option[Open]):
    def append(part: AssistantPart): Draft =
      val next = rank(part)
      def appendTo(group: Group) = Some(Open(add(group, part), next))
      current match
        case Some(open) if next < open.lastRank => Draft(done :+ open.group, appendTo(empty))
        case Some(open)                         => Draft(done, appendTo(open.group))
        case None                               => Draft(done, appendTo(empty))

    def messages: Seq[ujson.Obj] = (done ++ current.map(_.group)).map(message)

  /** Assistant blocks in the canonical order: reasoning, commentary, text, calls. A block
    * that is out of that order starts another message, so a model gets back the turns it wrote.
    */
  def assistant(parts: Seq[AssistantPart], caps: Capabilities): Seq[ujson.Obj] =
    val lastCall = parts.lastIndexWhere { case _: AssistantPart.Call => true; case _ => false }
    val normalized = parts.zipWithIndex.map { (part, index) =>
      part match
        case AssistantPart.Commentary(text) if !caps.commentary => AssistantPart.Text(text)
        case AssistantPart.Text(text) if caps.commentary && index < lastCall => AssistantPart.Commentary(text)
        case other => other
    }
    normalized.foldLeft(Draft(Vector.empty, None))(_.append(_)).messages

  def toolMessage(id: String, content: ujson.Value): ujson.Obj =
    ujson.Obj("role" -> "tool", "tool_call_id" -> id, "content" -> content)

  private def callIds(message: ujson.Obj): Seq[ujson.Value] = message.get("tool_calls").toSeq.flatMap(_.arr).flatMap(_.obj.get("id"))

  /** Puts each result directly behind the message that holds its call, in the order of the
    * calls. This covers three cases: a turn that became two messages keeps its results in
    * one of them, a hook may write in between, and a result may stand before its call. The
    * first call for an id takes its first result.
    */
  def resultsBehindCalls(messages: Vector[ujson.Obj]): Vector[ujson.Obj] =
    val results = messages.indices.filter(messages(_).get("tool_call_id").isDefined).groupBy(messages(_)("tool_call_id"))
      .map((id, places) => id -> places.iterator)
    val behind = messages.map(callIds(_).flatMap(id => results.get(id).flatMap(_.nextOption())))
    val moved = behind.flatten.toSet
    messages.indices.toVector.filterNot(moved).flatMap(at => messages(at) +: behind(at).map(messages))

  /** A result whose call is not in the history becomes a user message that names the call
    * id, so no model refuses it. Such a result can come from a compacted or cut history, or
    * from an item that was skipped. Its images stand behind its text.
    */
  def withoutOrphans(messages: Seq[ujson.Obj]): Seq[ujson.Obj] =
    val called = messages.flatMap(callIds).flatMap(_.strOpt).toSet
    messages.map { message =>
      message.get("role").flatMap(_.strOpt) match
        case Some("tool") if !message.get("tool_call_id").flatMap(_.strOpt).exists(called.contains) =>
          val id = message("tool_call_id").str
          val result = message("content") match
            case ujson.Null => ""
            case list: ujson.Arr => contentText(list)
            case ujson.Str(words) => words
            case other => HistoryJson.compact(other)
          val said = s"Tool result for call $id (its call is not in this history):\n$result"
          val media = message("content").arrOpt.toSeq.flatten.filterNot(_.objOpt.exists(_.contains("text")))
          ujson.Obj("role" -> "user", "content" -> (if media.isEmpty then ujson.Str(said) else ujson.Arr.from(textPart(said) +: media)))
        case _ => message
    }

  /** Tool call arguments are objects; anything else a history holds is kept under `unparsed`. */
  def arguments(value: Option[ujson.Value]): ujson.Value = value match
    case Some(obj: ujson.Obj) => obj
    case Some(ujson.Null) | None => ujson.Obj()
    case Some(ujson.Str(text)) => ujson.Obj("unparsed" -> text)
    case Some(other) => ujson.Obj("unparsed" -> HistoryJson.compact(other))

  def text(parts: Seq[String]): String = parts.mkString("\n\n")

  def textPart(text: String): ujson.Obj = ujson.Obj("type" -> "text", "text" -> text)

  def imagePart(data: String): ujson.Obj = ujson.Obj("type" -> "image_url", "image_url" -> ujson.Obj("data" -> data))

  val ImagePlaceholder = "[image left out: this model takes no images]"
  val DocumentPlaceholder = "[document left out: this model takes no documents]"

  private def contentText(value: ujson.Value): String = value match
    case ujson.Str(text) => text
    case ujson.Arr(parts) => text(parts.toSeq.flatMap(_.objOpt.flatMap(_.get("text")).flatMap(_.strOpt)))
    case _ => ""

  /** The leading sequence of system and developer messages becomes one system message. */
  def mergeLeadingSystem(messages: Seq[ujson.Obj]): Seq[ujson.Obj] =
    val leading = messages.takeWhile(message => message.get("role").flatMap(_.strOpt).exists(role => role == "system" || role == "developer"))
    if leading.isEmpty then messages
    else
      val merged = text(leading.map(message => contentText(message("content"))).filter(_.nonEmpty))
      val rest = messages.drop(leading.length)
      if merged.isEmpty then rest else ujson.Obj("role" -> "system", "content" -> merged) +: rest
