package scallama.tokenizer

import scala.annotation.tailrec
import scala.collection.mutable

/** Reads LFM2.5's call block, `[name(arg=value, ...), ...]`, whole or as it arrives. Values are
  * strings in single or double quotes with escapes, numbers whose spelling is kept, booleans
  * and null in Python and JSON spellings, and nested lists and objects. If a block does not
  * parse, the reader returns it as text.
  */
private[tokenizer] object Lfm2MoeToolStream:
  final case class ParsedCall(name: String, argumentsJson: String, call: ToolCall)

  def parse(payload: String, tools: Seq[ujson.Value]): Seq[ToolCall] =
    parseCalls(payload).map(_.call)

  private def parseCalls(payload: String): Seq[ParsedCall] =
    parseBlock(payload, BoundedJson.depth).getOrElse(Nil)

  private sealed trait Value:
    def json: String

  private final case class VString(value: String) extends Value:
    def json: String = ujson.Str(value).render()

  private final case class VNumber(raw: String) extends Value:
    def json: String = raw

  private final case class VBool(value: Boolean) extends Value:
    def json: String = if value then "true" else "false"

  private case object VNull extends Value:
    def json: String = "null"

  private final case class VArray(items: Vector[Value]) extends Value:
    def json: String = items.iterator.map(_.json).mkString("[", ",", "]")

  private final case class VObject(fields: Vector[(String, Value)]) extends Value:
    def json: String = fields.iterator.map((key, value) => ujson.Str(key).render() + ":" + value.json).mkString("{", ",", "}")

  private val words: Seq[(String, Value)] = Seq(
    "True" -> VBool(true), "False" -> VBool(false), "None" -> VNull,
    "true" -> VBool(true), "false" -> VBool(false), "null" -> VNull,
  )

  private def isSpace(c: Char): Boolean = c == ' ' || c == '\t' || c == '\n' || c == '\r'

  @tailrec private def skipSpaces(text: String, at: Int): Int =
    if at < text.length && isSpace(text.charAt(at)) then skipSpaces(text, at + 1) else at

  private inline def has(text: String, at: Int, c: Char): Boolean =
    at < text.length && text.charAt(at) == c

  private def isNameStop(c: Char): Boolean = isSpace(c) || "()[]{},='\"".contains(c)

  /** One item and the position just past it. Only a complete block reaches these readers. */
  private final case class Read[+A](item: A, next: Int)

  private def readName(text: String, at: Int): Option[Read[String]] =
    val end = text.indexWhere(isNameStop, at) match
      case -1 => text.length
      case i  => i
    Option.when(end > at)(Read(text.substring(at, end), end))

  private def parseBlock(text: String, limit: Int): Option[Seq[ParsedCall]] =
    val start = skipSpaces(text, 0)
    if !has(text, start, '[') then None
    else
      for
        calls <- items(text, start, ']')(parseCall(text, _, limit))
        if skipSpaces(text, calls.next) == text.length
      yield if calls.item.isEmpty then Nil else calls.item

  /** A comma-separated list may be empty. A comma always needs another item after it. */
  private def items[A](text: String, open: Int, close: Char)(read: Int => Option[Read[A]]): Option[Read[Vector[A]]] =
    @tailrec def next(at: Int, done: Vector[A]): Option[Read[Vector[A]]] = read(at) match
      case None => None
      case Some(found) =>
        val end = skipSpaces(text, found.next)
        if has(text, end, ',') then next(skipSpaces(text, end + 1), done :+ found.item)
        else if has(text, end, close) then Some(Read(done :+ found.item, end + 1))
        else None
    val first = skipSpaces(text, open + 1)
    if has(text, first, close) then Some(Read(Vector.empty, first + 1))
    else next(first, Vector.empty)

  private def parseCall(text: String, at: Int, limit: Int): Option[Read[ParsedCall]] =
    for
      name <- readName(text, at)
      args <- arguments(text, skipSpaces(text, name.next), limit - 1)
      call <- makeCall(name.item, args.item)
    yield Read(call, args.next)

  /** Only the arguments of a single call must have distinct names. */
  private def arguments(text: String, open: Int, limit: Int): Option[Read[Vector[(String, Value)]]] =
    if !has(text, open, '(') then None
    else
      val seen = mutable.Set.empty[String]
      items(text, open, ')') { at =>
        for
          name  <- readName(text, at) if seen.add(name.item)
          value <- fieldValue(text, name.next, '=', limit)
        yield Read(name.item -> value.item, value.next)
      }

  private def member(text: String, at: Int, limit: Int): Option[Read[(String, Value)]] =
    for
      key   <- parseString(text, at)
      value <- fieldValue(text, key.next, ':', limit)
    yield Read(key.item -> value.item, value.next)

  private def fieldValue(text: String, after: Int, separator: Char, limit: Int): Option[Read[Value]] =
    val at = skipSpaces(text, after)
    if has(text, at, separator) then parseValue(text, skipSpaces(text, at + 1), limit) else None

  private def parseValue(text: String, at: Int, limit: Int): Option[Read[Value]] =
    if at >= text.length then None
    else text.charAt(at) match
      case quote @ ('\'' | '"') => quoted(text, at + 1, quote).map(s => Read(VString(s.item), s.next))
      case '[' | '{' if limit <= 0 => None
      case '[' => items(text, at, ']')(parseValue(text, _, limit - 1)).map(xs => Read(VArray(xs.item), xs.next))
      case '{' => items(text, at, '}')(member(text, _, limit - 1)).map(xs => Read(VObject(xs.item), xs.next))
      case c if c == '-' || c.isDigit => parseNumber(text, at)
      case _ => parseWord(text, at)

  private def parseWord(text: String, at: Int): Option[Read[Value]] =
    words.iterator.collectFirst {
      case (word, value) if text.startsWith(word, at) &&
          (at + word.length == text.length || !isWordChar(text.charAt(at + word.length))) => Read(value, at + word.length)
    }

  private def isWordChar(c: Char): Boolean = c.isLetterOrDigit || c == '_'

  private def parseNumber(text: String, at: Int): Option[Read[Value]] =
    @tailrec def skipDigits(i: Int): Int =
      if i < text.length && text.charAt(i).isDigit then skipDigits(i + 1) else i
    def digits(from: Int): Option[Int] =
      val end = skipDigits(from)
      Option.when(end > from)(end)
    def exponent(i: Int): Option[Int] =
      if has(text, i, 'e') || has(text, i, 'E') then
        val signed = has(text, i + 1, '+') || has(text, i + 1, '-')
        digits(if signed then i + 2 else i + 1)
      else Some(i)
    val start = if has(text, at, '-') then at + 1 else at
    if start >= text.length || !text.charAt(start).isDigit then None
    else if text.charAt(start) == '0' && start + 1 < text.length && text.charAt(start + 1).isDigit then None
    else
      val whole = skipDigits(start + 1)
      for
        afterFraction <- if has(text, whole, '.') then digits(whole + 1) else Some(whole)
        end           <- exponent(afterFraction)
      yield Read(VNumber(text.substring(at, end)), end)

  private def parseString(text: String, at: Int): Option[Read[String]] =
    if at >= text.length then None
    else text.charAt(at) match
      case quote @ ('\'' | '"') => quoted(text, at + 1, quote)
      case _                    => None

  private def quoted(text: String, from: Int, quote: Char): Option[Read[String]] =
    val out = new StringBuilder
    @tailrec def loop(i: Int): Option[Read[String]] =
      if i >= text.length then None
      else text.charAt(i) match
        case c if c == quote => Some(Read(out.result(), i + 1))
        case '\\' if i + 1 == text.length => None
        case '\\' if has(text, i + 1, 'u') || has(text, i + 1, 'x') =>
          val digits = if text.charAt(i + 1) == 'u' then 4 else 2
          unicodeEscape(text, i + 2, digits) match
            case None => None
            case Some(s) =>
              out ++= s.item
              loop(s.next)
        case '\\' =>
          out ++= escape(text.charAt(i + 1))
          loop(i + 2)
        case c =>
          out += c
          loop(i + 1)
    loop(from)

  private def escape(c: Char): String = c match
    case '\\' => "\\"
    case '\'' => "'"
    case '"'  => "\""
    case 'n'  => "\n"
    case 'r'  => "\r"
    case 't'  => "\t"
    case 'b'  => "\b"
    case 'f'  => "\f"
    case '/'  => "/"
    case other => "\\" + other

  private def unicodeEscape(text: String, at: Int, count: Int): Option[Read[String]] =
    def hex(from: Int, n: Int): Option[(Int, Int)] =
      if from + n > text.length then None
      else
        val digits = text.substring(from, from + n)
        if digits.forall(c => Character.digit(c, 16) >= 0) then Some((Integer.parseInt(digits, 16), from + n)) else None
    hex(at, count).flatMap { (code, next) =>
      if count == 4 && code >= 0xd800 && code <= 0xdbff && next + 6 <= text.length &&
          text.charAt(next) == '\\' && text.charAt(next + 1) == 'u' then
        hex(next + 2, 4).flatMap { (low, after) =>
          if low >= 0xdc00 && low <= 0xdfff then
            Some(Read(new String(Character.toChars(0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00))), after))
          else Some(Read(code.toChar.toString, next))
        }
      else Some(Read(code.toChar.toString, next))
    }

  private def makeCall(name: String, args: Vector[(String, Value)]): Option[ParsedCall] =
    val json = VObject(args).json
    BoundedJson.generated(json).filter(_.objOpt.isDefined).map(value => ParsedCall(name, json, ToolCall(name, value)))

  private def pieces(calls: Seq[ParsedCall], streaming: Boolean): Seq[ResponseEvent] =
    if !streaming then Seq(ResponseEvent.Calls(calls.map(_.call)))
    else calls.flatMap(call => Seq(ResponseEvent.CallStart(call.name), ResponseEvent.Arguments(call.argumentsJson), ResponseEvent.CallEnd(true)))

  final class Cursor private[Lfm2MoeToolStream] (streaming: Boolean, depth: Int, markers: Markers[String]):
    // The first closing marker ends the block. Only then can we parse it or give it back as text.
    private val payload = new StringBuilder

    /** None means the closing marker was read. */
    def read(input: StringBuilder): (Option[Cursor], Seq[ResponseEvent]) =
      val close = markers.close
      val n = input.length
      val length = close.length
      @tailrec def scan(at: Int): (Option[Cursor], Seq[ResponseEvent]) =
        if at == n || n - at < length && close.startsWith(input.substring(at)) then
          payload ++= input.substring(0, at)
          input.delete(0, at)
          (Some(this), Nil)
        else if input.startsWith(close, at) then
          payload ++= input.substring(0, at)
          input.delete(0, at + length)
          val text = payload.result()
          val calls = BoundedJson.atDepth(depth) { parseCalls(text) }
          val out =
            if calls.nonEmpty then pieces(calls, streaming)
            else Seq(ResponseEvent.Content(markers.open + text + close))
          (None, out)
        else scan(at + 1)
      scan(0)

    def unfinished(pending: String): Seq[ResponseEvent] =
      Seq(ResponseEvent.Content(markers.open + payload.result() + pending)) ++ Option.when(streaming)(ResponseEvent.CallEnd(false))

  def begin(streaming: Boolean, depth: Int, markers: Markers[String]): Cursor =
    new Cursor(streaming, depth, markers)
