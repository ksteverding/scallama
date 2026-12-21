package scallama.sampling

import scala.annotation.tailrec

/** A branchable prefix. The stack describes what may follow it, including unfinished tokens,
  * and the spacing how much white space the current run between two tokens may still take.
  */
final class JsonState private (pending: List[JsonState.Rule], spacing: JsonState.Spacing):
  import JsonState.*
  import Rule.*

  def complete: Boolean = pending match
    case Nil                => true
    case Number(num) :: Nil => num.canEnd
    case _                  => false

  /** The same prefix with no white space allowed before the next token: a reply starts with its value. */
  private[sampling] def unspaced: JsonState = new JsonState(pending, Spacing.spent)

  private[sampling] def byte(b: Int): Option[JsonState] =
    val run = if separates(pending, b) then spacing.next(b, depth(pending)) else Some(Spacing.fresh)
    for room <- run; next <- consume(pending, b) yield new JsonState(next, room)

  def step(bytes: Array[Byte]): Option[JsonState] = JsonState.walked(bytes, this)(_.byte(_))

object JsonState:
  private[sampling] def walked[S](bytes: Array[Byte], from: S)(byte: (S, Int) => Option[S]): Option[S] =
    @tailrec def read(at: Int, state: S): Option[S] =
      if at == bytes.length then Some(state)
      else byte(state, bytes(at) & 0xff) match
        case Some(next) => read(at + 1, next)
        case None       => None
    read(0, from)

  private enum Rule:
    case Value(shape: JsonShape)
    case Quoted(text: JsonString)
    case Word(word: String, at: Int)
    case Number(part: NumberPart)
    case Colon
    case FirstItem(item: JsonShape)
    case AfterItem(item: JsonShape)
    case Key(fields: JsonFields, allowEnd: Boolean)
    case AfterProperty(fields: JsonFields)
    case OpenKey(levelsLeft: Int, allowEnd: Boolean)
    case AfterOpenProperty(levelsLeft: Int)

  import Rule.*

  private[sampling] def initial(shape: JsonShape): JsonState = new JsonState(Value(shape) :: Nil, Spacing.fresh)

  /** White space between tokens is bounded as llama.cpp bounds it (`"\n"{1,2} [ \t]{0,20}`),
    * so that a model which would rather write prose cannot fill its tokens with blanks. A run
    * may break the line twice (CR LF counts once) and indent each line by up to
    * `indent` columns for each level of nesting it is in, enough for any pretty printer.
    */
  private[sampling] final case class Spacing(breaks: Int, width: Int):
    /** The run with `b` added, if it still fits at this many levels of nesting. */
    def next(b: Int, depth: Int): Option[Spacing] =
      if b == '\n' then Option.when(breaks < Spacing.breaks)(Spacing(breaks + 1, 0))
      else Option.when(width < Spacing.indent * (depth + 1))(copy(width = width + 1))

  private[sampling] object Spacing:
    val breaks = 2
    val indent = 8
    val fresh: Spacing = Spacing(0, 0)
    val spent: Spacing = Spacing(breaks, Int.MaxValue)

  private def space(b: Int): Boolean = b == ' ' || b == '\t' || b == '\n' || b == '\r'

  /** White space outside a string is never part of a token: it ends a number or lies between two. */
  private def separates(stack: List[Rule], b: Int): Boolean = space(b) && (stack match
    case Quoted(_) :: _ => false
    case _              => true)

  private def depth(stack: List[Rule]): Int = stack.count {
    case FirstItem(_) | AfterItem(_) | Key(_, _) | AfterProperty(_) | OpenKey(_, _) | AfterOpenProperty(_) => true
    case _ => false
  }

  /** A number has at most the digits JavaScript writes for a double (ECMAScript
    * Number::toString): 21 before the point (it uses an exponent from 1e21 on), 22 after it
    * (down to 1e-6 it writes up to 5 zeros, then up to 17 significant digits) and 3 in the
    * exponent (up to 324).
    * llama.cpp bounds the same parts at 16 digits. A model that would rather write "2.1 million"
    * in an integer field otherwise writes digits until its tokens run out.
    */
  private[sampling] val wholeDigits = 21
  private[sampling] val fractionDigits = 22
  private[sampling] val exponentDigits = 3

  private enum NumberPart(val canEnd: Boolean):
    case FirstDigit(integer: Boolean) extends NumberPart(false)
    case Whole(integer: Boolean, zero: Boolean, digits: Int) extends NumberPart(true)
    case Point extends NumberPart(false)
    case Fraction(digits: Int) extends NumberPart(true)
    case ExponentMark extends NumberPart(false)
    case ExponentSign extends NumberPart(false)
    case ExponentDigits(digits: Int) extends NumberPart(true)

    def next(b: Int): Option[NumberPart] =
      val digit = b >= '0' && b <= '9'
      this match
        case FirstDigit(integer)                 => Option.when(digit)(Whole(integer, b == '0', 1))
        case Whole(integer, false, n) if digit   => Option.when(n < wholeDigits)(Whole(integer, false, n + 1))
        case Whole(false, _, _) if b == '.'      => Some(Point)
        case Whole(false, _, _) | Fraction(_) if b == 'e' || b == 'E' => Some(ExponentMark)
        case Point                               => Option.when(digit)(Fraction(1))
        case Fraction(n)                         => Option.when(digit && n < fractionDigits)(Fraction(n + 1))
        case ExponentMark if b == '-' || b == '+' => Some(ExponentSign)
        case ExponentMark | ExponentSign         => Option.when(digit)(ExponentDigits(1))
        case ExponentDigits(n)                   => Option.when(digit && n < exponentDigits)(ExponentDigits(n + 1))
        case _ => None

  private def number(b: Int, integer: Boolean, rest: List[Rule]): Option[List[Rule]] =
    val first = NumberPart.FirstDigit(integer)
    (if b == '-' then Some(first) else first.next(b)).map(n => Number(n) :: rest)

  private def hasKey(fields: JsonFields): Boolean = fields.names.end.nonEmpty || fields.names.next.nonEmpty

  @tailrec
  private def consume(stack: List[Rule], b: Int): Option[List[Rule]] = stack match
    case Quoted(text) :: rest =>
      if text.closes(b) then text.ending.map {
        case JsonEnding.Value                  => rest
        case JsonEnding.Property(value, later) => Colon :: Value(value) :: AfterProperty(later) :: rest
      }
      else text.read(b).map(s => Quoted(s) :: rest)
    case Word(word, at) :: rest =>
      Option.when(b == word(at))(if at + 1 == word.length then rest else Word(word, at + 1) :: rest)
    case Number(part) :: rest => part.next(b) match
      case Some(next)          => Some(Number(next) :: rest)
      case None if part.canEnd => consume(rest, b)
      case None                => None
    case _ if space(b) => Some(stack)
    case Value(shape) :: rest => shape match
      case JsonShape.Integer => number(b, true, rest)
      case JsonShape.Decimal => number(b, false, rest)
      case JsonShape.Bool => b match
        case 't' => Some(Word("true", 1) :: rest)
        case 'f' => Some(Word("false", 1) :: rest)
        case _   => None
      case JsonShape.NullValue      => Option.when(b == 'n')(Word("null", 1) :: rest)
      case JsonShape.Text(names)    => Option.when(b == '"')(Quoted(JsonString(names)) :: rest)
      case JsonShape.Items(item)    => Option.when(b == '[')(FirstItem(item) :: rest)
      case JsonShape.Record(fields) => Option.when(b == '{')(Key(fields, fields.canEnd) :: rest)
      case JsonShape.OpenObject     => Option.when(b == '{')(OpenKey(JsonGrammar.maxDepth - 1, true) :: rest)
      case JsonShape.AnyValue(levels) => b match
        case '{'       => Option.when(levels > 0)(OpenKey(levels - 1, true) :: rest)
        case '['       => Option.when(levels > 0)(FirstItem(JsonShape.AnyValue(levels - 1)) :: rest)
        case '"'       => Some(Quoted(JsonString(None)) :: rest)
        case 't' | 'f' => consume(Value(JsonShape.Bool) :: rest, b)
        case 'n'       => consume(Value(JsonShape.NullValue) :: rest, b)
        case _         => number(b, false, rest)
    case FirstItem(item) :: rest =>
      if b == ']' then Some(rest) else consume(Value(item) :: AfterItem(item) :: rest, b)
    case AfterItem(item) :: rest => b match
      case ']' => Some(rest)
      case ',' => Some(Value(item) :: stack)
      case _   => None
    case Key(fields, allowEnd) :: rest =>
      if b == '}' && allowEnd then Some(rest)
      else Option.when(b == '"' && hasKey(fields))(Quoted(JsonString(Some(fields.names))) :: rest)
    case Colon :: rest => Option.when(b == ':')(rest)
    case AfterProperty(fields) :: rest =>
      if b == '}' && fields.canEnd then Some(rest)
      else Option.when(b == ',' && hasKey(fields))(Key(fields, false) :: rest)
    case OpenKey(levels, allowEnd) :: rest =>
      if b == '}' && allowEnd then Some(rest)
      else Option.when(b == '"')(Quoted(JsonString(None)) :: Colon :: Value(JsonShape.AnyValue(levels)) :: AfterOpenProperty(levels) :: rest)
    case AfterOpenProperty(levels) :: rest => b match
      case '}' => Some(rest)
      case ',' => Some(OpenKey(levels, false) :: rest)
      case _   => None
    case Nil => None
