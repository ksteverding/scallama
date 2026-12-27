package scallama.sampling

/** Positions of LFM2.5's call notation. */
private[sampling] trait Lfm2MoePosition extends ByteState:
  def byte(b: Int): Option[Lfm2MoePosition]
  def canStop: Boolean = false
  def closed: Boolean = false

/** Values of LFM2.5's call notation. Scalars use both Python and JSON spellings; containers
  * are JSON, whose state machine is reused for nested values.
  */
private[sampling] object Lfm2MoeToolGrammarValue:
  import Lfm2MoeToolGrammarState.*

  private def space(b: Int): Boolean = b == ' ' || b == '\t' || b == '\r' || b == '\n'

  def value(shape: JsonShape, next: Lfm2MoePosition): Lfm2MoePosition = shape match
    case JsonShape.Text(text)          => StringStart(text, next, allowDouble = true)
    case JsonShape.Bool                => BoolStart(next)
    case JsonShape.NullValue           => NullStart(next)
    case JsonShape.Integer | JsonShape.Decimal | JsonShape.Literal(_) =>
      Number(JsonState.initial(shape), next)
    case JsonShape.Items(_) | JsonShape.Record(_) | JsonShape.Dictionary(_) =>
      JsonValue(JsonState.initial(shape), next)
    case JsonShape.Choice(options)     => Several(options.map(value(_, next)))
    case JsonShape.AnyValue(levels) =>
      Several(Vector(
        JsonValue(JsonState.initial(JsonShape.AnyValue(levels)), next),
        StringStart(JsonText.Free, next, allowDouble = false),
        Literal("True", 0, next), Literal("False", 0, next), Literal("None", 0, next),
      ))

  private def quoteChar(c: Int): Boolean = c == '\'' || c == '"'

  final case class StringStart(text: JsonText, next: Lfm2MoePosition, allowDouble: Boolean) extends Lfm2MoePosition:
    def byte(b: Int): Option[Lfm2MoePosition] =
      if b == '\'' || (allowDouble && b == '"') then Some(InString(JsonString(text), b, next)) else None

  final case class InString(json: JsonString, quote: Int, next: Lfm2MoePosition) extends Lfm2MoePosition:
    private def plain = json.closes('"')
    def byte(b: Int): Option[Lfm2MoePosition] =
      if plain then
        if b == quote then Option.when(json.ending.isDefined)(next)
        else if b == '\\' then Some(Escape(json, quote, next))
        else json.read(b).map(InString(_, quote, next))
      else json.read(b).map(InString(_, quote, next))

  final case class Escape(json: JsonString, quote: Int, next: Lfm2MoePosition) extends Lfm2MoePosition:
    private def escaped(b: Int): Option[JsonString] = b match
      case '\''                        => json.read('\'')
      case '"'                         => json.read('"')
      case '\\'                        => json.read('\\').flatMap(_.read('\\'))
      case '/'                         => json.read('\\').flatMap(_.read('/'))
      case 'b' | 'f' | 'n' | 'r' | 't' => json.read('\\').flatMap(_.read(b))
      case 'u'                         => json.read('\\').flatMap(_.read('u'))
      case _                           => None
    def byte(b: Int): Option[Lfm2MoePosition] =
      if b == 'u' then escaped(b).map(Hex(_, 4, quote, next))
      else escaped(b).map(InString(_, quote, next))

  final case class Hex(json: JsonString, left: Int, quote: Int, next: Lfm2MoePosition) extends Lfm2MoePosition:
    def byte(b: Int): Option[Lfm2MoePosition] =
      json.read(b).map(nextJson => if left == 1 then InString(nextJson, quote, next) else Hex(nextJson, left - 1, quote, next))

  final case class BoolStart(next: Lfm2MoePosition) extends Lfm2MoePosition:
    def byte(b: Int): Option[Lfm2MoePosition] = b match
      case 't' | 'T' => Some(Literal("rue", 0, next))
      case 'f' | 'F' => Some(Literal("alse", 0, next))
      case _         => None

  final case class NullStart(next: Lfm2MoePosition) extends Lfm2MoePosition:
    def byte(b: Int): Option[Lfm2MoePosition] = b match
      case 'n' => Some(Literal("ull", 0, next))
      case 'N' => Some(Literal("one", 0, next))
      case _   => None

  final case class Number(json: JsonState, next: Lfm2MoePosition) extends Lfm2MoePosition:
    def byte(b: Int): Option[Lfm2MoePosition] =
      if b == ',' || b == ')' || b == ']' || b == '}' || space(b) then
        Option.when(json.complete)(next).flatMap(_.byte(b))
      else json.byte(b).map(Number(_, next))

  final case class JsonValue(json: JsonState, next: Lfm2MoePosition) extends Lfm2MoePosition:
    def byte(b: Int): Option[Lfm2MoePosition] =
      if json.closed && (b == ',' || b == ')' || b == ']' || b == '}' || space(b)) then next.byte(b)
      else json.byte(b).map(JsonValue(_, next))

  final case class Several(readings: Vector[Lfm2MoePosition]) extends Lfm2MoePosition:
    def byte(b: Int): Option[Lfm2MoePosition] =
      val next = readings.flatMap(_.byte(b))
      next.foldLeft(Vector.empty[Lfm2MoePosition]) { (kept, reading) =>
        if kept.size == JsonSchemas.mostOptions || kept.contains(reading) then kept else kept :+ reading
      } match
        case Vector()      => None
        case Vector(only)  => Some(only)
        case many          => Some(Several(many))
    override def canStop: Boolean = readings.exists(_.canStop)
    override def closed: Boolean = readings.exists(_.closed)
