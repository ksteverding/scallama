package scallama.tokenizer

import scala.annotation.tailrec
import templates.Mistral.{CallIdLength, Format, validId}

/** Mistral writes its calls either as one JSON list or with a marker for each call. A call with
  * its own marker ends at the closing brace of its arguments.
  */
private[tokenizer] object MistralToolStream:
  val Opening = "[TOOL_CALLS]"
  private val ArgumentsMarker = "[ARGS]"
  private val IdMarker = "[CALL_ID]"

  sealed trait State
  /** A function name being read, up to `limit` characters. `offered` are the functions of the request. */
  final case class Header(limit: Int, scanned: Int, offered: Set[String]) extends State
  final case class BeforeArgs(name: String, raw: StringBuilder) extends State
  final case class Args(name: String, raw: StringBuilder, body: JsonToolStream.ObjectBody) extends State
  final case class BadArgs(name: String, raw: StringBuilder) extends State

  /** Keeps the list in the reader's input until every call is valid. Each entry has exactly
    * one object as a direct child, its arguments. It remembers where that object lies in the
    * text, so numbers reach the client with the spelling the model gave them, including long
    * decimals.
    */
  private final case class Span(from: Int, until: Int)
  private final case class ListBody(at: Int = 0, level: Int = 0, quoted: Boolean = false, escaped: Boolean = false,
                                    fields: Int = 0, start: Int = 0, spans: List[Span] = Nil, done: Boolean = false) extends State:
    @tailrec final def scan(input: StringBuilder, i: Int): ListBody =
      if i == input.length then copy(at = i)
      else input(i) match
        case c if level == 0 && c != '[' && !" \t\r\n".contains(c) => copy(at = i + 1, done = true)
        case ']' if !quoted && level == 1 => copy(at = i + 1, done = true)
        case c =>
          val next = c match
            case _ if escaped      => copy(escaped = false)
            case '\\' if quoted    => copy(escaped = true)
            case '"'               => copy(quoted = !quoted)
            case _ if quoted       => this
            case ':' if level == 2 => copy(fields = fields + 1)
            case '{' if level == 2 => copy(level = 3, start = i)
            case '}' if level == 3 => copy(level = 2, spans = Span(start, i + 1) :: spans)
            case '[' | '{'         => copy(level = level + 1)
            case ']' | '}'         => copy(level = level - 1)
            case _                 => this
          next.scan(input, i + 1)

    def decode(raw: String, multiple: Boolean): Option[Seq[ToolCall]] =
      def call(entry: ujson.Value, span: Span) =
        for
          obj <- entry.objOpt
          name <- obj.get("name").flatMap(_.strOpt) if !name.isBlank
          args <- obj.get("arguments") if args.objOpt.isDefined
          // As in Small 3.2, a call without an id gets one from the server. A wrong id makes the call invalid.
          id = obj.get("id")
          native = id.flatMap(_.strOpt).filter(validId)
          if native.isDefined == id.isDefined && obj.size == 2 + id.size
        yield ToolCall(name, args, native, Some(raw.substring(span.from, span.until)))
      for
        entries <- BoundedJson.generated(raw).flatMap(_.arrOpt)
        if entries.nonEmpty && (multiple || entries.size == 1)
        // Count before JSON decoding folds duplicate fields into one.
        if fields == entries.iterator.flatMap(_.objOpt).map(_.size).sum && spans.size == entries.size
        calls = entries.iterator.zip(spans.reverseIterator).flatMap((entry, span) => call(entry, span)).toVector
        if calls.size == entries.size
      yield calls

  final case class Cursor(streaming: Boolean, depth: Int, state: State, format: Format, multiple: Boolean, id: Option[String] = None):

    /** Finds the next opening marker in the remaining input, after any header has been consumed.
      * With token IDs only a sampled marker can interrupt a malformed call.
      */
    def read(input: StringBuilder, openingAt: Int => Int): (Option[Cursor], Seq[ResponseEvent]) = state match
      case list: ListBody =>
        val next = list.scan(input, list.at)
        if !next.done then (Some(copy(state = next)), Nil)
        else
          val raw = input.substring(0, next.at)
          input.delete(0, next.at)
          BoundedJson.atDepth(depth)(next.decode(raw, multiple)) match
            case None => (None, unfinished(raw))
            case Some(calls) if streaming =>
              val pieces = calls.flatMap(call => Seq(ResponseEvent.CallStart(call.name), ResponseEvent.Arguments(call.rawArguments.getOrElse(call.argumentsJson)), ResponseEvent.CallEnd(true)))
              (None, pieces)
            case Some(calls) => (None, Seq(ResponseEvent.Calls(calls)))
      case Header(limit, scanned, offered) =>
        // A delimiter can straddle the last cut. Only that overlap needs another look.
        val from = (scanned - Opening.length + 1).max(0)
        val at = input.indexOf(ArgumentsMarker, from)
        val following = openingAt(from)
        // Ministral 3 3B Reasoning often leaves the marker out. An offered name in front of a brace
        // is a call all the same.
        val brace = if format == Format.Plain then input.indexOf("{", scanned) else -1
        if brace >= 0 && (at < 0 || brace < at) && (following < 0 || brace < following) && offered(input.substring(0, brace)) then
          input.insert(brace, ArgumentsMarker)
          read(input, openingAt)
        else if at >= 0 && at <= limit && (following < 0 || at < following) then
          val header = input.substring(0, at)
          val split = if format == Format.Id then header.indexOf(IdMarker) else -1
          val found = Option.when(split > 0)(header.substring(split + IdMarker.length)).filter(validId)
          // Small 3.2 at times leaves the id out. The server gives such a call one of its own.
          val bare = split < 0 && offered(header)
          val name = if format != Format.Id || bare then header else found.fold("")(_ => header.take(split))
          input.delete(0, at + ArgumentsMarker.length)
          // A protocol may announce the function as soon as it sees CallStart.
          // Keep a nameless call as text, still tracking quotes in its object.
          val start =
            if name.isBlank then Seq(ResponseEvent.Content(Opening + header + ArgumentsMarker))
            else if streaming then Seq(ResponseEvent.CallStart(name)) else Nil
          val (next, pieces) = copy(state = BeforeArgs(name, new StringBuilder), id = found).read(input, openingAt)
          (next, start ++ pieces)
        else if (following >= 0 && following <= limit) || input.length - limit >= Opening.length then
          // Leave any new opener, even a partial one, for the answer reader.
          val end = if following < 0 then limit else following.min(limit)
          val pending = input.substring(0, end)
          input.delete(0, end)
          (None, unfinished(pending))
        else (Some(copy(state = Header(limit, input.length, offered))), Nil)
      case BeforeArgs(name, raw) =>
        val spaces = input.segmentLength(c => " \t\r\n".contains(c), 0)
        val opened = spaces < input.length && input(spaces) == '{'
        val end = if opened then spaces + 1 else spaces
        val prefix = input.substring(0, end)
        input.delete(0, end)
        if !name.isBlank then
          if !streaming then raw ++= prefix
          else if opened then raw += '{'
        val fragments = fragment(name, prefix)
        if !opened && input.isEmpty then (Some(this), fragments)
        else
          val state = if opened then Args(name, raw, JsonToolStream.ObjectBody()) else BadArgs(name, raw)
          val (next, pieces) = copy(state = state).read(input, openingAt)
          (next, fragments ++ pieces)
      case BadArgs(name, raw) =>
        val at = openingAt(0)
        // Hold a partial opener for the next chunk, even after malformed arguments.
        val end = if at >= 0 then at else
          val from = input.lastIndexOf("[")
          if from >= 0 && Opening.startsWith(input.substring(from)) then from else input.length
        val text = input.substring(0, end)
        input.delete(0, end)
        if !streaming && !name.isBlank then raw ++= text
        val fragments = fragment(name, text)
        if at < 0 then (Some(this), fragments)
        else (None, fragments ++ unfinished(""))
      case Args(name, raw, body) =>
        def marker(at: Int): Boolean =
          input(at) == '[' && (
            if input.length - at < Opening.length then Opening.startsWith(input.substring(at))
            else input.startsWith(Opening, at) && openingAt(at) == at)
        val (used, next) = body.scanUntil(input, marker)
        val text = if used > 0 then input.substring(0, used) else ""
        if used > 0 then input.delete(0, used)
        if !name.isBlank then raw ++= text
        val fragments = fragment(name, text)
        if next.depth == 0 && name.isBlank then (None, fragments :+ ResponseEvent.CallEnd(false))
        else if next.depth == 0 then
          val rawText = raw.result()
          val decoded = BoundedJson.atDepth(depth)(BoundedJson.generated(rawText)).filter(_.objOpt.isDefined)
          val pieces =
            if streaming then fragments :+ ResponseEvent.CallEnd(decoded.isDefined)
            else decoded match
              case Some(args) => fragments :+ ResponseEvent.Calls(Seq(ToolCall(name, args, id, id.map(_ => rawText))))
              case None       => Seq(ResponseEvent.CallStart(name), ResponseEvent.Arguments(rawText), ResponseEvent.CallEnd(false))
          (None, pieces)
        else if input.startsWith(Opening) then (None, fragments ++ unfinished(""))
        else if used > 0 then (Some(copy(state = Args(name, raw, next))), fragments)
        else (Some(this), Nil)

    /** The end of the message arrived inside the call. */
    def unfinished(pending: String): Seq[ResponseEvent] = state match
      case _: Header | _: ListBody => Seq(ResponseEvent.Content(Opening + pending), ResponseEvent.CallEnd(false))
      case BeforeArgs(name, raw) =>
        broken(name, raw, pending)
      case BadArgs(name, raw) =>
        broken(name, raw, pending)
      case Args(name, raw, _) =>
        broken(name, raw, pending)

    private def fragment(name: String, text: String): Seq[ResponseEvent] =
      if text.isEmpty then Nil
      else if name.isBlank then Seq(ResponseEvent.Content(text))
      else if streaming then Seq(ResponseEvent.Arguments(text)) else Nil

    private def broken(name: String, raw: StringBuilder, pending: String): Seq[ResponseEvent] =
      if streaming || name.isBlank then fragment(name, pending) :+ ResponseEvent.CallEnd(false)
      else
        val text = raw.result() + pending
        Seq(ResponseEvent.CallStart(name)) ++ Option.when(text.nonEmpty)(ResponseEvent.Arguments(text)) :+ ResponseEvent.CallEnd(false)

  // Strict Mistral names are ASCII and have at most `MaxStrictNameLength` characters. An ordinary
  // tool can have a longer declared name.
  def begin(streaming: Boolean, depth: Int, names: Iterable[String] = Nil, format: Format = Format.Plain, multiple: Boolean = true): Cursor =
    val state = if format.list then ListBody() else
      val extra = if format == Format.Id then IdMarker.length + CallIdLength else 0
      Header(names.iterator.map(_.length).foldLeft(ToolCall.MaxStrictNameLength)(_.max(_)) + extra, 0, names.toSet)
    Cursor(streaming, depth, state, format, multiple)

  /** Parses the payload after the first opening marker, or a complete sequence of calls. */
  def parse(text: String, names: Iterable[String], format: Format = Format.Plain): Seq[ToolCall] =
    val input = new StringBuilder(text.stripPrefix(Opening))
    @tailrec def loop(calls: Vector[ToolCall]): Seq[ToolCall] =
      val (_, pieces) = begin(streaming = false, BoundedJson.depth, names, format).read(input, from => input.indexOf(Opening, from))
      pieces match
        case Seq(ResponseEvent.Calls(found)) =>
          input.delete(0, input.segmentLength(_.isWhitespace, 0))
          if input.isEmpty then calls ++ found
          else if !format.list && input.startsWith(Opening) then
            input.delete(0, Opening.length)
            loop(calls ++ found)
          else Nil
        case _ => Nil
    loop(Vector.empty)
