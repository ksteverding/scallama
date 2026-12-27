package scallama.tokenizer

import scala.annotation.tailrec

/** Reads Mistral's tool calls: `[TOOL_CALLS]name[ARGS]{…}` with no closing marker. A call
  * ends when its arguments object closes; the next call or the end of the message follows.
  */
private[tokenizer] object MistralToolStream:
  val Opening = "[TOOL_CALLS]"
  private val ArgumentsMarker = "[ARGS]"

  sealed trait State
  final case class Header(limit: Int, scanned: Int) extends State
  final case class BeforeArgs(name: String, raw: StringBuilder) extends State
  final case class Args(name: String, raw: StringBuilder, body: JsonToolStream.ObjectBody) extends State
  final case class BadArgs(name: String, raw: StringBuilder) extends State

  final case class Cursor(streaming: Boolean, depth: Int, state: State):

    /** The next opener is located in the remaining input, after any header was consumed.
      * With token IDs only a sampled marker can interrupt a malformed call.
      */
    def read(input: StringBuilder, openingAt: Int => Int): (Option[Cursor], Seq[Piece]) = state match
      case Header(limit, scanned) =>
        // A delimiter can straddle the last cut. Only that overlap needs another look.
        val from = (scanned - Opening.length + 1).max(0)
        val at = input.indexOf(ArgumentsMarker, from)
        val following = openingAt(from)
        if at >= 0 && at <= limit && (following < 0 || at < following) then
          val name = input.substring(0, at)
          input.delete(0, at + ArgumentsMarker.length)
          // A protocol may announce the function as soon as it sees CallStart.
          // Keep a nameless call as text, still tracking quotes in its object.
          val start =
            if name.isBlank then Seq(Piece.Content(Opening + name + ArgumentsMarker))
            else if streaming then Seq(Piece.CallStart(name)) else Nil
          val (next, pieces) = copy(state = BeforeArgs(name, new StringBuilder)).read(input, openingAt)
          (next, start ++ pieces)
        else if (following >= 0 && following <= limit) || input.length - limit >= Opening.length then
          // Leave any new opener, even a partial one, for the answer reader.
          val end = if following < 0 then limit else following.min(limit)
          val pending = input.substring(0, end)
          input.delete(0, end)
          (None, unfinished(pending))
        else (Some(copy(state = Header(limit, input.length))), Nil)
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
        if next.depth == 0 && name.isBlank then (None, fragments :+ Piece.CallEnd(false))
        else if next.depth == 0 then
          val rawText = raw.result()
          val decoded = BoundedJson.atDepth(depth)(BoundedJson.generated(rawText)).filter(_.objOpt.isDefined)
          val pieces =
            if streaming then fragments :+ Piece.CallEnd(decoded.isDefined)
            else decoded match
              case Some(args) => fragments :+ Piece.Calls(Seq(ToolCall(name, args)))
              case None       => Seq(Piece.CallStart(name), Piece.Arguments(rawText), Piece.CallEnd(false))
          (None, pieces)
        else if input.startsWith(Opening) then (None, fragments ++ unfinished(""))
        else if used > 0 then (Some(Cursor(streaming, depth, Args(name, raw, next))), fragments)
        else (Some(this), Nil)

    /** The end of the message arrived inside the call. */
    def unfinished(pending: String): Seq[Piece] = state match
      case Header(_, _) => Seq(Piece.Content(Opening + pending), Piece.CallEnd(false))
      case BeforeArgs(name, raw) =>
        broken(name, raw, pending)
      case BadArgs(name, raw) =>
        broken(name, raw, pending)
      case Args(name, raw, _) =>
        broken(name, raw, pending)

    private def fragment(name: String, text: String): Seq[Piece] =
      if text.isEmpty then Nil
      else if name.isBlank then Seq(Piece.Content(text))
      else if streaming then Seq(Piece.Arguments(text)) else Nil

    private def broken(name: String, raw: StringBuilder, pending: String): Seq[Piece] =
      if streaming || name.isBlank then fragment(name, pending) :+ Piece.CallEnd(false)
      else
        val text = raw.result() + pending
        Seq(Piece.CallStart(name)) ++ Option.when(text.nonEmpty)(Piece.Arguments(text)) :+ Piece.CallEnd(false)

  // Strict names fit in 64 characters. An ordinary tool can have a longer declared name.
  def begin(streaming: Boolean, depth: Int, names: Iterable[String] = Nil): Cursor =
    Cursor(streaming, depth, Header(names.iterator.map(_.length).foldLeft(64)(_.max(_)), 0))

  /** The payload after the first opening marker, or a complete sequence of calls. */
  def parse(text: String, names: Iterable[String]): Seq[ToolCall] =
    val input = new StringBuilder(text.stripPrefix(Opening))
    @tailrec def loop(calls: Vector[ToolCall]): Seq[ToolCall] =
      val (_, pieces) = begin(streaming = false, BoundedJson.depth, names).read(input, from => input.indexOf(Opening, from))
      pieces match
        case Seq(Piece.Calls(found)) =>
          input.delete(0, input.segmentLength(_.isWhitespace, 0))
          if input.isEmpty then calls ++ found
          else if input.startsWith(Opening) then
            input.delete(0, Opening.length)
            loop(calls ++ found)
          else Nil
        case _ => Nil
    loop(Vector.empty)
