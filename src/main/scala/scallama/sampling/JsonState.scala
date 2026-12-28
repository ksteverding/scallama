package scallama.sampling

import scala.annotation.tailrec

private[sampling] inline def jsonSpace(b: Int): Boolean = b == ' ' || b == '\t' || b == '\n' || b == '\r'

/** A JSON prefix that can be read in more than one way. Each stack of rules describes what may
  * follow the prefix, including unfinished tokens. There are several stacks while the text fits
  * several alternatives of the schema. The spacing says how much white space the current run
  * between two tokens may still take. The spacing, whether a string is open and how deeply the
  * text is nested all belong to the text, so all stacks share them.
  */
final class JsonState private (readings: List[List[JsonState.Rule]], spacing: JsonState.Spacing):
  import JsonState.*
  import Rule.*

  def complete: Boolean = readings.exists {
    case Nil                 => true
    case Literal(num) :: Nil => num.canEnd
    case _                   => false
  }

  /** Complete, and not a number that can still grow (12, 120, 12.3, 12e3). */
  private[sampling] def closed: Boolean = complete && !"0123456789.eE".exists(byte(_).isDefined)

  /** The same prefix with no white space allowed before the next token: a reply starts with its value. */
  private[sampling] def unspaced: JsonState = new JsonState(readings, Spacing.spent)

  private[sampling] def byte(b: Int): Option[JsonState] =
    val run = if separates(readings.head, b) then spacing.next(b, depth(readings.head)) else Some(Spacing.fresh)
    run.flatMap { room =>
      val next = readings match
        case only :: Nil => consume(only, b)
        case several     => merged(several.flatMap(consume(_, b)), b)
      Option.when(next.nonEmpty)(new JsonState(next, room))
    }

  def step(bytes: Array[Byte]): Option[JsonState] =
    @tailrec
    def read(at: Int, state: JsonState): Option[JsonState] =
      if at == bytes.length then Some(state)
      else state.byte(bytes(at) & 0xff) match
        case Some(next) => read(at + 1, next)
        case None       => None
    read(0, this)

object JsonState:
  private enum Rule:
    case Value(shape: JsonShape)
    case Quoted(text: JsonString)
    case Word(word: String, at: Int)
    case Literal(rest: JsonLiteral)
    case Colon
    case FirstItem(items: JsonItems)
    /** @param count items so far, this one included */
    case AfterItem(items: JsonItems, count: Int)
    case Key(fields: JsonFields, allowEnd: Boolean)
    case AfterProperty(fields: JsonFields)
    case OpenKey(values: JsonItems, allowEnd: Boolean)
    case AfterOpenProperty(values: JsonItems)

  import Rule.*

  private[sampling] def initial(shape: JsonShape): JsonState = new JsonState((Value(shape) :: Nil) :: Nil, Spacing.fresh)

  /** White space between tokens is bounded, as it is in llama.cpp (there `"\n"{1,2} [ \t]{0,20}`).
    * The bound stops a model that would rather write prose from filling its tokens with blanks.
    * A run may break the line twice (CR LF counts once). It may indent each line by up to
    * `indent` columns for each level of nesting in the text, which is enough for any pretty printer.
    */
  private[sampling] final case class Spacing(breaks: Int, width: Int):
    /** The white space run with `b` added, if it still fits at this many levels of nesting. */
    def next(b: Int, depth: Int): Option[Spacing] =
      if b == '\n' then Option.when(breaks < Spacing.breaks)(Spacing(breaks + 1, 0))
      else Option.when(width < Spacing.indent * (depth + 1))(copy(width = width + 1))

  private[sampling] object Spacing:
    val breaks = 2
    val indent = 8
    val fresh: Spacing = Spacing(0, 0)
    val spent: Spacing = Spacing(breaks, Int.MaxValue)

  /** White space outside a string is never part of a token: it ends a number or lies between two. */
  private def separates(stack: List[Rule], b: Int): Boolean = jsonSpace(b) && (stack match
    case Quoted(_) :: _ => false
    case _              => true)

  private def depth(stack: List[Rule]): Int = stack.count {
    case FirstItem(_) | AfterItem(_, _) | Key(_, _) | AfterProperty(_) | OpenKey(_, _) | AfterOpenProperty(_) => true
    case _ => false
  }

  /** Different readings of a text can meet again where a value ends. The elements of an array
    * that is `integer` or `number` are read alike from the comma on. Kept apart, the readings
    * would double with every element. Beyond the limit, the readings declared first stay. Each of
    * them can be finished, so what is written still follows the schema.
    */
  private def merged(readings: List[List[Rule]], b: Int): List[List[Rule]] =
    val crowded = readings.lengthIs > JsonSchemas.mostOptions
    if readings.lengthIs < 2 || !crowded && b != ',' && b != ']' && b != '}' then readings
    else distinctReadings(readings).toList

  private[sampling] inline def distinctReadings[A](readings: Iterable[A]): Vector[A] =
    readings.foldLeft(Vector.empty[A]) { (kept, reading) =>
      if kept.size == JsonSchemas.mostOptions || kept.contains(reading) then kept else kept :+ reading
    }

  private[sampling] inline def choice[A](values: Vector[A])(inline several: Vector[A] => A): Option[A] =
    if values.isEmpty then None else Some(if values.size == 1 then values.head else several(values))

  private def options(shapes: Vector[JsonShape], rest: List[Rule], b: Int): List[List[Rule]] =
    shapes.iterator.flatMap(shape => consume(Value(shape) :: rest, b)).toList

  private def one(b: Int, expected: Int)(next: => List[Rule]): List[List[Rule]] = if b == expected then next :: Nil else Nil

  /** What may follow the byte, in each way it can be read; Nil where it does not fit. */
  @tailrec
  private def consume(stack: List[Rule], b: Int): List[List[Rule]] = stack match
    case Quoted(text) :: rest =>
      if text.closes(b) then text.ending.toList.map {
        case JsonEnding.Value                  => rest
        case JsonEnding.Property(field, later) => Colon :: Value(field.shape) :: AfterProperty(later) :: rest
      }
      else text.read(b) match
        case Some(next) => (Quoted(next) :: rest) :: Nil
        case None       => Nil
    case Word(word, at) :: rest => one(b, word(at))(if at + 1 == word.length then rest else Word(word, at + 1) :: rest)
    case Literal(part) :: rest => part.next(b) match
      case Some(next)          => (Literal(next) :: rest) :: Nil
      case None if part.canEnd => consume(rest, b)
      case None                => Nil
    case _ if jsonSpace(b) => stack :: Nil
    case Value(shape) :: rest => shape match
      case JsonShape.Integer        => consume(Literal(JsonLiteral.integer) :: rest, b)
      case JsonShape.Decimal        => consume(Literal(JsonLiteral.decimal) :: rest, b)
      case JsonShape.Literal(first) => consume(Literal(first) :: rest, b)
      case JsonShape.Bool => b match
        case 't' => (Word("true", 1) :: rest) :: Nil
        case 'f' => (Word("false", 1) :: rest) :: Nil
        case _   => Nil
      case JsonShape.NullValue       => one(b, 'n')(Word("null", 1) :: rest)
      case JsonShape.Text(text)      => one(b, '"')(Quoted(JsonString(text)) :: rest)
      case JsonShape.Items(items)    => one(b, '[')(FirstItem(items) :: rest)
      case JsonShape.Record(record)  => one(b, '{')(Key(record.first, record.first.canEnd) :: rest)
      case JsonShape.Choice(shapes)  => options(shapes, rest, b)
      case JsonShape.Dictionary(values) => one(b, '{')(OpenKey(values, true) :: rest)
      case JsonShape.AnyValue(levels) => b match
        case '{' if levels > 0 => (OpenKey(JsonShape.any(levels - 1), true) :: rest) :: Nil
        case '[' if levels > 0 => (FirstItem(JsonShape.any(levels - 1)) :: rest) :: Nil
        case '{' | '['         => Nil
        case '"'       => (Quoted(JsonString.free) :: rest) :: Nil
        case 't' | 'f' => consume(Value(JsonShape.Bool) :: rest, b)
        case 'n'       => consume(Value(JsonShape.NullValue) :: rest, b)
        case _         => consume(Literal(JsonLiteral.decimal) :: rest, b)
    case FirstItem(items) :: rest =>
      if b == ']' then (if items.least == 0 then rest :: Nil else Nil)
      else if items.most == 0 then Nil
      else consume(Value(items.item) :: AfterItem(items, 1) :: rest, b)
    case AfterItem(items, count) :: rest => b match
      case ']' if count >= items.least => rest :: Nil
      case ',' if count < items.most   => (Value(items.item) :: AfterItem(items, count + 1) :: rest) :: Nil
      case _                           => Nil
    case Key(fields, allowEnd) :: rest =>
      if b == '}' && allowEnd then rest :: Nil
      else if fields.names.isEmpty then Nil
      else one(b, '"')(Quoted(JsonString(fields.names)) :: rest)
    case Colon :: rest => one(b, ':')(rest)
    case AfterProperty(fields) :: rest =>
      if b == '}' && fields.canEnd then rest :: Nil
      else if fields.names.isEmpty then Nil
      else one(b, ',')(Key(fields, false) :: rest)
    case OpenKey(values, allowEnd) :: rest =>
      if b == '}' && allowEnd then rest :: Nil
      else one(b, '"')(Quoted(JsonString.free) :: Colon :: Value(values.item) :: AfterOpenProperty(values) :: rest)
    case AfterOpenProperty(values) :: rest => b match
      case '}' => rest :: Nil
      case ',' => (OpenKey(values, false) :: rest) :: Nil
      case _   => Nil
    case Nil => Nil
