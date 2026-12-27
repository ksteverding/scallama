package scallama.tokenizer

import scala.annotation.tailrec

/** Reads LFM2.5's call block, `[name(arg=value, ...), ...]`, whole or as it arrives. Values are
  * strings in single or double quotes with escapes, numbers with their spelling kept, Python
  * and JSON spellings of booleans and null, and nested lists and objects. A block that does not
  * parse is returned as text by the reader.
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

  private def isNameStop(c: Char): Boolean = isSpace(c) || "()[]{},='\"".contains(c)

  private def readName(text: String, at: Int): Option[(String, Int)] =
    val end = text.indexWhere(isNameStop, at) match
      case -1 => text.length
      case i  => i
    Option.when(end > at)(text.substring(at, end) -> end)

  private def parseBlock(text: String, limit: Int): Option[Seq[ParsedCall]] =
    val start = skipSpaces(text, 0)
    if start >= text.length || text.charAt(start) != '[' then None
    else
      val inside = skipSpaces(text, start + 1)
      if inside < text.length && text.charAt(inside) == ']' then
        Option.when(skipSpaces(text, inside + 1) == text.length)(Nil)
      else parseCalls(text, inside, limit, Vector.empty).flatMap { (calls, after) =>
        val close = skipSpaces(text, after)
        Option.when(close < text.length && text.charAt(close) == ']' && skipSpaces(text, close + 1) == text.length)(calls)
      }

  private def parseCalls(text: String, at: Int, limit: Int, acc: Vector[ParsedCall]): Option[(Vector[ParsedCall], Int)] =
    parseCall(text, at, limit).flatMap { (call, after) =>
      val next = skipSpaces(text, after)
      if next < text.length && text.charAt(next) == ',' then
        parseCalls(text, skipSpaces(text, next + 1), limit, acc :+ call)
      else Some((acc :+ call, next))
    }

  private def parseCall(text: String, at: Int, limit: Int): Option[(ParsedCall, Int)] =
    val start = skipSpaces(text, at)
    readName(text, start).flatMap { (name, afterName) =>
      val open = skipSpaces(text, afterName)
      if open >= text.length || text.charAt(open) != '(' then None
      else
        val inside = skipSpaces(text, open + 1)
        if inside < text.length && text.charAt(inside) == ')' then
          makeCall(name, Vector.empty).map(call => (call, inside + 1))
        else
          parseArgs(text, inside, limit - 1, Vector.empty, Set.empty).flatMap { (args, afterArgs) =>
            val close = skipSpaces(text, afterArgs)
            if close < text.length && text.charAt(close) == ')' then makeCall(name, args).map(call => (call, close + 1))
            else None
          }
    }

  private def parseArgs(text: String, at: Int, limit: Int, acc: Vector[(String, Value)], seen: Set[String]): Option[(Vector[(String, Value)], Int)] =
    val start = skipSpaces(text, at)
    readName(text, start).flatMap { (name, afterName) =>
      if seen(name) then None
      else
        val eq = skipSpaces(text, afterName)
        if eq >= text.length || text.charAt(eq) != '=' then None
        else
          parseValue(text, skipSpaces(text, eq + 1), limit).flatMap { (value, afterValue) =>
            val next = skipSpaces(text, afterValue)
            if next < text.length && text.charAt(next) == ',' then
              parseArgs(text, skipSpaces(text, next + 1), limit, acc :+ (name -> value), seen + name)
            else Some((acc :+ (name -> value), next))
          }
    }

  private def parseValue(text: String, at: Int, limit: Int): Option[(Value, Int)] =
    val start = skipSpaces(text, at)
    if start >= text.length then None
    else text.charAt(start) match
      case '\'' | '"' => parseString(text, start).map((s, next) => (VString(s), next))
      case '['        => parseArray(text, start, limit)
      case '{'        => parseObject(text, start, limit)
      case c if c == '-' || c.isDigit => parseNumber(text, start)
      case _          => parseWord(text, start)

  private def parseWord(text: String, at: Int): Option[(Value, Int)] =
    words.iterator.collectFirst {
      case (word, value) if text.startsWith(word, at) &&
          (at + word.length == text.length || !isWordChar(text.charAt(at + word.length))) => (value, at + word.length)
    }

  private def isWordChar(c: Char): Boolean = c.isLetterOrDigit || c == '_'

  private def parseArray(text: String, at: Int, limit: Int): Option[(Value, Int)] =
    if limit <= 0 then None
    else
      val inside = skipSpaces(text, at + 1)
      if inside < text.length && text.charAt(inside) == ']' then Some((VArray(Vector.empty), inside + 1))
      else parseItems(text, inside, limit - 1, Vector.empty).map((items, next) => (VArray(items), next))

  private def parseItems(text: String, at: Int, limit: Int, acc: Vector[Value]): Option[(Vector[Value], Int)] =
    parseValue(text, at, limit).flatMap { (value, after) =>
      val next = skipSpaces(text, after)
      if next < text.length && text.charAt(next) == ',' then
        parseItems(text, skipSpaces(text, next + 1), limit, acc :+ value)
      else if next < text.length && text.charAt(next) == ']' then Some((acc :+ value, next + 1))
      else None
    }

  private def parseObject(text: String, at: Int, limit: Int): Option[(Value, Int)] =
    if limit <= 0 then None
    else
      val inside = skipSpaces(text, at + 1)
      if inside < text.length && text.charAt(inside) == '}' then Some((VObject(Vector.empty), inside + 1))
      else parseMembers(text, inside, limit - 1, Vector.empty).map((fields, next) => (VObject(fields), next))

  private def parseMembers(text: String, at: Int, limit: Int, acc: Vector[(String, Value)]): Option[(Vector[(String, Value)], Int)] =
    val start = skipSpaces(text, at)
    if start >= text.length || (text.charAt(start) != '\'' && text.charAt(start) != '"') then None
    else parseString(text, start).flatMap { (key, afterKey) =>
      val colon = skipSpaces(text, afterKey)
      if colon >= text.length || text.charAt(colon) != ':' then None
      else
        parseValue(text, skipSpaces(text, colon + 1), limit).flatMap { (value, afterValue) =>
          val next = skipSpaces(text, afterValue)
          if next < text.length && text.charAt(next) == ',' then
            parseMembers(text, skipSpaces(text, next + 1), limit, acc :+ (key -> value))
          else if next < text.length && text.charAt(next) == '}' then Some((acc :+ (key -> value), next + 1))
          else None
        }
    }

  private def parseNumber(text: String, at: Int): Option[(Value, Int)] =
    def digits(from: Int): (String, Int) =
      val d = text.substring(from).takeWhile(_.isDigit)
      (d, from + d.length)
    def fraction(i: Int): Option[Int] =
      if i < text.length && text.charAt(i) == '.' then
        val (d, next) = digits(i + 1)
        Option.when(d.nonEmpty)(next)
      else Some(i)
    def exponent(i: Int): Option[Int] =
      if i < text.length && (text.charAt(i) == 'e' || text.charAt(i) == 'E') then
        val j = if i + 1 < text.length && (text.charAt(i + 1) == '+' || text.charAt(i + 1) == '-') then i + 2 else i + 1
        val (d, next) = digits(j)
        Option.when(d.nonEmpty)(next)
      else Some(i)
    val start = if at < text.length && text.charAt(at) == '-' then at + 1 else at
    if start >= text.length || !text.charAt(start).isDigit then None
    else if text.charAt(start) == '0' && start + 1 < text.length && text.charAt(start + 1).isDigit then None
    else
      val (_, afterWhole) = digits(start)
      for
        afterFraction <- fraction(afterWhole)
        end           <- exponent(afterFraction)
      yield (VNumber(text.substring(at, end)), end)

  private def parseString(text: String, at: Int): Option[(String, Int)] =
    if at >= text.length || (text.charAt(at) != '\'' && text.charAt(at) != '"') then None
    else
      val quote = text.charAt(at)
      val out = new StringBuilder
      @tailrec def loop(i: Int): Option[(String, Int)] =
        if i >= text.length then None
        else
          val c = text.charAt(i)
          if c == quote then Some((out.result(), i + 1))
          else if c == '\\' then
            if i + 1 >= text.length then None
            else
              text.charAt(i + 1) match
                case 'u' =>
                  unicodeEscape(text, i + 2, 4) match
                    case Some((s, next)) => out ++= s; loop(next)
                    case None            => None
                case 'x' =>
                  unicodeEscape(text, i + 2, 2) match
                    case Some((s, next)) => out ++= s; loop(next)
                    case None            => None
                case e =>
                  out ++= escape(e)
                  loop(i + 2)
          else
            out += c
            loop(i + 1)
      loop(at + 1)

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

  private def unicodeEscape(text: String, at: Int, count: Int): Option[(String, Int)] =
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
            Some((new String(Character.toChars(0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00))), after))
          else Some((code.toChar.toString, next))
        }
      else Some((code.toChar.toString, next))
    }

  private def makeCall(name: String, args: Vector[(String, Value)]): Option[ParsedCall] =
    val json = VObject(args).json
    BoundedJson.generated(json).filter(_.objOpt.isDefined).map(value => ParsedCall(name, json, ToolCall(name, value)))

  private def pieces(calls: Seq[ParsedCall], streaming: Boolean): Seq[Piece] =
    if !streaming then Seq(Piece.Calls(calls.map(_.call)))
    else calls.flatMap(call => Seq(Piece.CallStart(call.name), Piece.Arguments(call.argumentsJson), Piece.CallEnd(true)))

  private enum Scan:
    case Found(at: Int)
    case NeedMore(at: Int, quote: Char, escaped: Boolean)

  final class Cursor private[Lfm2MoeToolStream] (streaming: Boolean, depth: Int, markers: Markers[String], payload: StringBuilder,
      quote: Char, escaped: Boolean):
    private def next(payload: StringBuilder, quote: Char, escaped: Boolean): Cursor =
      new Cursor(streaming, depth, markers, payload, quote, escaped)

    /** None means the closing marker was read. */
    def read(input: StringBuilder): (Option[Cursor], Seq[Piece]) =
      val close = markers.close
      val n = input.length
      @tailrec def scan(i: Int, q: Char, esc: Boolean): Scan =
        if i >= n then Scan.NeedMore(n, q, esc)
        else if q == 0 && input.startsWith(close, i) then Scan.Found(i)
        else if q == 0 && close.startsWith(input.substring(i)) then Scan.NeedMore(i, q, esc)
        else
          val c = input.charAt(i)
          if q != 0 then
            if esc then scan(i + 1, q, false)
            else if c == '\\' then scan(i + 1, q, true)
            else if c == q then scan(i + 1, 0, false)
            else scan(i + 1, q, false)
          else scan(i + 1, 0, false)
      scan(0, quote, escaped) match
        case Scan.Found(at) =>
          payload ++= input.substring(0, at)
          input.delete(0, at + close.length)
          val text = payload.result()
          val calls = BoundedJson.atDepth(depth) { parseCalls(text) }
          val out =
            if calls.nonEmpty then pieces(calls, streaming)
            else Seq(Piece.Content(markers.open + text + close))
          (None, out)
        case Scan.NeedMore(at, q, esc) =>
          payload ++= input.substring(0, at)
          input.delete(0, at)
          (Some(next(payload, q, esc)), Nil)

    def unfinished(pending: String): Seq[Piece] =
      Seq(Piece.Content(markers.open + payload.result() + pending)) ++ Option.when(streaming)(Piece.CallEnd(false))

  def begin(streaming: Boolean, depth: Int, markers: Markers[String]): Cursor =
    new Cursor(streaming, depth, markers, new StringBuilder, 0, false)
