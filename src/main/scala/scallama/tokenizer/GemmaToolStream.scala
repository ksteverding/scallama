package scallama.tokenizer

import templates.Gemma4
import scala.annotation.tailrec

/** Translates a Gemma envelope into argument fragments for the SDK. Between quote tokens, a
  * native string holds literal Unicode, including the text of any other marker.
  */
private[tokenizer] object GemmaToolStream:
  private val close = "<tool_call|>"
  private val quote = Gemma4.quoteMarker
  private val words = Map("true" -> "true", "True" -> "true", "false" -> "false", "False" -> "false",
    "null" -> "null", "None" -> "null")

  /** Ordinary calls also allow bare text and numbers written outside JSON. */
  private def ordinaryScalar(word: String): String =
    words.getOrElse(word, word.toDoubleOption match
      case Some(number) if BoundedJson.read(word, 0).isLeft => ujson.Num(number).render()
      case Some(_) => word
      case None => ujson.Str(word).render()
    )

  private enum Part:
    case Header, Value, Colon, StringBody, Number, End, Invalid
    case Key(seen: Set[String], mayEnd: Boolean)
    case Item(mayEnd: Boolean)
    case AfterObject(seen: Set[String])
    case AfterItem

  import Part.*
  private val rejected = List(Invalid)

  def begin(names: Option[Set[String]], streaming: Boolean, depth: Int): Cursor =
    require(!streaming || names.isDefined, "ordinary Gemma calls are delivered whole")
    // Ordinary calls are delivered whole. Keep the text as it arrived until a call is recognized.
    val raw = Option.when(names.isEmpty)(StringBuilder("<|tool_call>"))
    Cursor(names, streaming, depth, List(Header), "", StringBuilder(), raw)

  def parse(payload: String): Seq[ToolCall] =
    val input = StringBuilder(payload + close)
    begin(None, streaming = false, depth = BoundedJson.depth).read(input) match
      case (None, Seq(ResponseEvent.Calls(calls))) if input.isEmpty => calls
      case _ => Nil

  final class Cursor private[GemmaToolStream] (names: Option[Set[String]], streaming: Boolean, depth: Int, parts: List[Part], name: String,
                                              json: StringBuilder, raw: Option[StringBuilder]):
    private def completed(fn: String): Option[ResponseEvent] = BoundedJson.read(json.result(), depth).toOption.map { args =>
      if streaming then ResponseEvent.CallEnd(true) else ResponseEvent.Calls(Seq(ToolCall(fn, args)))
    }

    private def invalid(pending: String): ResponseEvent = raw.fold[ResponseEvent](ResponseEvent.CallEnd(false))(s => ResponseEvent.Content(s.result() + pending))

    def unfinished(pending: String): Seq[ResponseEvent] =
      Seq(invalid(pending))

    /** The input keeps only a suffix whose meaning is not decided yet. A missing cursor ends the envelope. */
    def read(input: StringBuilder): (Option[Cursor], Seq[ResponseEvent]) =
      type Reading = (Option[Cursor], Seq[ResponseEvent])
      val out = Vector.newBuilder[ResponseEvent]
      val from = json.length
      def finish(at: Int, rest: List[Part], fn: String, done: Option[Boolean] = None): Reading =
        raw.foreach(_ ++= input.substring(0, at))
        input.delete(0, at)
        if streaming && json.length > from then out += ResponseEvent.Arguments(json.substring(from))
        done match
          case None => (Some(Cursor(names, streaming, depth, rest, fn, json, raw)), out.result())
          case Some(valid) =>
            out += (if valid then completed(fn).getOrElse(invalid("")) else invalid(""))
            (None, out.result())

      def suffix(marker: String, from: Int): Int =
        (1 to math.min(marker.length - 1, input.length - from)).reverseIterator.find(n =>
          input.endsWith(marker.take(n))).getOrElse(0)
      def scalars(s: String) = s.codePoints().noneMatch(cp => cp >= 0xd800 && cp <= 0xdfff)
      def space(c: Char) = c == ' ' || c == '\t' || c == '\n' || c == '\r'
      def numberChar(c: Char) = c >= '0' && c <= '9' || "-+.eE".contains(c)
      def until(at: Int, p: Char => Boolean) =
        val end = input.indexWhere(p, at)
        if end < 0 then input.length else end

      @tailrec def scan(at: Int, todo: List[Part], fn: String): Reading =
        if at == input.length then finish(at, todo, fn)
        else
          val c = input(at)

          // Inline the handlers so that every call to scan remains a tail call.
          inline def reject(): Reading = scan(at, rejected, fn)

          inline def takeChar(inline next: List[Part]): Reading =
            json += c
            scan(at + 1, next, fn)

          inline def closeContainer(rest: List[Part]): Reading =
            if json.endsWith(",") then json.setLength(json.length - 1)
            takeChar(rest)

          inline def readStringBody(rest: List[Part]): Reading =
            val end = input.indexOf(quote, at)
            val limit = if end >= 0 then end else input.length - suffix(quote, at)
            // A caller may split a UTF-16 surrogate pair between feed calls.
            val safe = if end < 0 && limit > at && Character.isHighSurrogate(input(limit - 1)) then limit - 1 else limit
            val text = input.substring(at, safe)
            if !scalars(text) then reject()
            else
              if text.nonEmpty then json ++= ujson.Str(text).render().drop(1).dropRight(1)
              if end < 0 then finish(safe, todo, fn)
              else
                json += '"'
                scan(end + quote.length, rest, fn)

          inline def readNumber(rest: List[Part]): Reading =
            val end = until(at, c => !numberChar(c))
            json ++= input.substring(at, end)
            if end == input.length then finish(end, todo, fn)
            else scan(end, rest, fn)

          inline def skipInvalid(): Reading =
            val end = input.indexOf(close, at)
            if end < 0 then finish(input.length - suffix(close, at), todo, fn)
            else finish(end + close.length, Nil, fn, Some(false))

          inline def readHeader(): Reading =
            val brace = input.indexOf("{", at)
            val end = input.indexOf(close, at)
            if end >= 0 && (brace < 0 || end < brace) then reject()
            else if brace < 0 then finish(at, todo, fn)
            else
              val header = input.substring(at, brace)
              val selected = if names.isEmpty then header.trim.stripPrefix("call:").trim else header.stripPrefix("call:")
              val prefixed = if names.isEmpty then header.trim.startsWith("call:") else header.startsWith("call:")
              if selected.isEmpty || !prefixed || names.exists(offered => !offered(selected)) then reject()
              else
                if streaming then out += ResponseEvent.CallStart(selected)
                json += '{'
                scan(brace + 1, List(Key(Set.empty, true), End), selected)

          inline def readKey(seen: Set[String], mayEnd: Boolean, rest: List[Part]): Reading =
            if c == '}' && mayEnd then closeContainer(rest)
            else
              val quoted = input.startsWith(quote, at)
              val end =
                if quoted then input.indexOf(quote, at + quote.length)
                else until(at, c => c == ':' || (names.nonEmpty && space(c)) || c == '}')
              val closer = if quoted then -1 else input.indexOf(close, at)
              if closer >= 0 && closer < end then reject()
              else if end < 0 || end == input.length then finish(at, todo, fn)
              else
                val key = if quoted then input.substring(at + quote.length, end) else input.substring(at, end).trim
                if names.nonEmpty && (seen(key) || (if quoted then !scalars(key) else !Gemma4.bareKey(key))) then reject()
                else
                  json ++= ujson.Str(key).render()
                  scan(if quoted then end + quote.length else end, Colon :: Value :: AfterObject(seen + key) :: rest, fn)

          inline def readColon(rest: List[Part]): Reading =
            if c == ':' then takeChar(rest) else reject()

          inline def readItem(mayEnd: Boolean, rest: List[Part]): Reading =
            if c == ']' && mayEnd then closeContainer(rest)
            else scan(at, Value :: AfterItem :: rest, fn)

          // Ordinary models can write unquoted words, not only numbers and constants.
          inline def readBareValue(rest: List[Part]): Reading =
            val end = until(at, c => ",}]".contains(c) || space(c))
            val closer = input.indexOf(close, at)
            if closer >= 0 && closer < end then reject()
            else if end == input.length then finish(at, todo, fn)
            else if end == at then reject()
            else
              json ++= ordinaryScalar(input.substring(at, end).trim)
              scan(end, rest, fn)

          inline def readConstant(rest: List[Part]): Reading =
            val end = until(at, c => !c.isLetter)
            val word = input.substring(at, end)
            words.get(word) match
              case Some(value) =>
                json ++= value
                scan(end, rest, fn)
              case None if end == input.length && words.keysIterator.exists(_.startsWith(word)) => finish(at, todo, fn)
              case _ => reject()

          inline def readValue(rest: List[Part]): Reading = c match
            case '{' => takeChar(Key(Set.empty, true) :: rest)
            case '[' => takeChar(Item(true) :: rest)
            case '<' if input.startsWith(quote, at) =>
              json += '"'
              scan(at + quote.length, StringBody :: rest, fn)
            case '<' if quote.startsWith(input.substring(at)) => finish(at, todo, fn)
            case _ if names.isEmpty => readBareValue(rest)
            case '-' => scan(at, Number :: rest, fn)
            case d if d >= '0' && d <= '9' => scan(at, Number :: rest, fn)
            case _ => readConstant(rest)

          inline def afterObject(seen: Set[String], rest: List[Part]): Reading = c match
            case '}' => takeChar(rest)
            case ',' => takeChar(Key(seen, names.isEmpty) :: rest)
            case _   => reject()

          inline def afterItem(rest: List[Part]): Reading = c match
            case ']' => takeChar(rest)
            case ',' => takeChar(Item(names.isEmpty) :: rest)
            case _   => reject()

          inline def readEnd(): Reading =
            if input.startsWith(close, at) then finish(at + close.length, Nil, fn, Some(true))
            else if close.startsWith(input.substring(at)) then finish(at, todo, fn)
            else reject()

          todo match
            case StringBody :: rest        => readStringBody(rest)
            case Number :: rest            => readNumber(rest)
            case Invalid :: _              => skipInvalid()
            case Header :: _               => readHeader()
            case _ if space(c)             => scan(until(at, c => !space(c)), todo, fn)
            case Key(seen, mayEnd) :: rest => readKey(seen, mayEnd, rest)
            case Colon :: rest             => readColon(rest)
            case Item(mayEnd) :: rest      => readItem(mayEnd, rest)
            case Value :: rest             => readValue(rest)
            case AfterObject(seen) :: rest => afterObject(seen, rest)
            case AfterItem :: rest         => afterItem(rest)
            case End :: Nil                => readEnd()
            case _                         => reject()

      scan(0, parts, name)
