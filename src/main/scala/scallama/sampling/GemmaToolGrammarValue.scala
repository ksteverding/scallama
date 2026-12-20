package scallama.sampling

import scallama.tokenizer.templates.Gemma4
import java.nio.charset.StandardCharsets.UTF_8

private[sampling] object GemmaToolGrammarValue:
  import GemmaToolGrammarState.*

  private def quote = Gemma4.quoteMarker

  enum Kind:
    case Scalar(shape: JsonShape)
    case Items(item: Kind)
    case Obj(fields: Fields)
    case AnyValue(levels: Int)

  final case class Field(name: String, kind: Kind, required: Boolean):
    val spellings: Vector[Array[Byte]] =
      (Vector(quote + name + quote) ++ Option.when(Gemma4.bareKey(name))(name)).map(_.getBytes(UTF_8))

  sealed trait Fields:
    def canEnd: Boolean
    def canAdd: Boolean
    def key(next: Position): Position

  final case class Declared(remaining: Vector[Field]) extends Fields:
    val canEnd = !remaining.exists(_.required)
    def canAdd = remaining.nonEmpty
    private lazy val names = remaining.flatMap(field => field.spellings.map(_ -> field))
    def key(next: Position): Position = KnownKey(names, 0, this, next)

  final case class Open(levels: Int, used: Set[String]) extends Fields:
    def canEnd = true
    def canAdd = true
    def key(next: Position): Position = NewKey(this, next)
    def field(name: String, next: Position): Option[Position] =
      Option.unless(used(name))(Colon(Value(Kind.AnyValue(levels), AfterField(copy(used = used + name), next))))

  final case class Members(fields: Fields, first: Boolean, next: Position) extends Position:
    def byte(b: Int) =
      if space(b) then gap(this, b)
      else if b == '}' && first && fields.canEnd then Some(next)
      else if fields.canAdd then fields.key(next).byte(b)
      else None

  private final case class AfterField(fields: Fields, next: Position) extends Position:
    def byte(b: Int) =
      if space(b) then gap(this, b)
      else if b == '}' && fields.canEnd then Some(next)
      else Option.when(b == ',' && fields.canAdd)(Members(fields, false, next))

  private final case class Colon(value: Position) extends Position:
    def byte(b: Int) = if space(b) then gap(this, b) else Option.when(b == ':')(value)

  private final case class KnownKey(names: Vector[(Array[Byte], Field)], at: Int, fields: Declared, next: Position) extends Position:
    def byte(b: Int): Option[Position] =
      val ended = if b == ':' || space(b) then names.collectFirst { case (word, field) if word.length == at => field }
                  else None
      ended match
        case Some(field) =>
          val later = Declared(fields.remaining.filterNot(_.name == field.name))
          Colon(Value(field.kind, AfterField(later, next))).byte(b)
        case None =>
          val kept = names.filter((word, _) => at < word.length && (word(at) & 255) == b)
          Option.when(kept.nonEmpty)(copy(names = kept, at = at + 1))

  private final case class Value(kind: Kind, next: Position) extends Position:
    def byte(b: Int): Option[Position] =
      if space(b) then gap(this, b)
      else kind match
        case Kind.Scalar(JsonShape.Text(names)) =>
          Literal(quote, 0, Quoted(Some(Text(JsonString(names), next)), 0, None)).byte(b)
        case Kind.Scalar(JsonShape.Bool) => b match
          case 't' => Some(Literal("true", 1, next))
          case 'T' => Some(Literal("True", 1, next))
          case 'f' => Some(Literal("false", 1, next))
          case 'F' => Some(Literal("False", 1, next))
          case _ => None
        case Kind.Scalar(JsonShape.NullValue) => b match
          case 'n' => Some(Literal("null", 1, next))
          case 'N' => Some(Literal("None", 1, next))
          case _ => None
        case Kind.Scalar(shape) => JsonState.initial(shape).byte(b).map(Number(_, next))
        case Kind.Obj(fields) => Option.when(b == '{')(Members(fields, true, next))
        case Kind.Items(item) => Option.when(b == '[')(Item(item, true, next))
        case Kind.AnyValue(levels) => b match
          case '{' => Option.when(levels > 0)(Members(Open(levels - 1, Set.empty), true, next))
          case '[' => Option.when(levels > 0)(Item(Kind.AnyValue(levels - 1), true, next))
          case '<' => Value(Kind.Scalar(JsonShape.Text(None)), next).byte(b)
          case 't' | 'T' | 'f' | 'F' => Value(Kind.Scalar(JsonShape.Bool), next).byte(b)
          case 'n' | 'N' => Value(Kind.Scalar(JsonShape.NullValue), next).byte(b)
          case _ => Value(Kind.Scalar(JsonShape.Decimal), next).byte(b)

  private final case class Number(json: JsonState, next: Position) extends Position:
    def byte(b: Int) =
      if b == ',' || b == '}' || b == ']' || space(b) then Option.when(json.complete)(next).flatMap(_.byte(b))
      else json.byte(b).map(Number(_, next))

  private final case class Item(item: Kind, first: Boolean, next: Position) extends Position:
    def byte(b: Int) =
      if space(b) then gap(this, b)
      else if b == ']' && first then Some(next)
      else Value(item, AfterItem(item, next)).byte(b)

  private final case class AfterItem(item: Kind, next: Position) extends Position:
    def byte(b: Int) =
      if space(b) then gap(this, b)
      else if b == ']' then Some(next)
      else Option.when(b == ',')(Item(item, false, next))

  private sealed trait Characters:
    def read(b: Int): Option[Characters]
    def canEnd: Boolean
    def end: Option[Position]

  private final case class Text(text: JsonString, next: Position) extends Characters:
    def read(b: Int) = CoderValue.rawByte(text, b).map(Text(_, next))
    def canEnd = text.closes('"') && text.ending.isDefined
    def end = Option.when(canEnd)(next)

  // The first full quote delimiter always closes the native string. Until its final
  // byte, the same prefix might still belong to the enum value or the ordinary key.
  private final case class Quoted(raw: Option[Characters], matched: Int, ending: Option[Characters]) extends Position:
    def byte(b: Int): Option[Position] =
      val count = if b == '<' then 1 else if matched > 0 && quote(matched) == b then matched + 1 else 0
      val close = if b == '<' then raw.filter(_.canEnd) else if count > 0 then ending else None
      if count == quote.length then close.flatMap(_.end)
      else
        val continued = raw.flatMap(_.read(b))
        Option.when(continued.nonEmpty || close.nonEmpty)(Quoted(continued, count, close))

  private final case class KeyText(text: JsonString, reversed: List[Byte], fields: Open, next: Position) extends Characters:
    def read(b: Int): Option[KeyText] = CoderValue.rawByte(text, b).map(s => copy(text = s, reversed = b.toByte :: reversed))
    def canEnd = text.closes('"')
    def end = Option.when(canEnd)(new String(reversed.reverse.toArray, UTF_8)).flatMap(fields.field(_, next))

  private final case class NewKey(fields: Open, next: Position) extends Position:
    def byte(b: Int) =
      val key = KeyText(JsonString(None), Nil, fields, next)
      if b == '<' then Some(Literal(quote, 1, Quoted(Some(key), 0, None)))
      else Bare(key, 0, 0).byte(b)

  // A token may end partway through a bare identifier. Mask a prefix immediately
  // when none of its possible Unicode scalars is a letter or digit.
  private lazy val bareUnicode =
    val bits = new java.util.BitSet
    (128 to Character.MAX_CODE_POINT).foreach(cp => if Character.isLetterOrDigit(cp) then bits.set(cp))
    bits

  private final case class Bare(key: KeyText, scalar: Int, left: Int) extends Position:
    def byte(b: Int): Option[Position] =
      if b == ':' || space(b) then
        Option.when(key.reversed.nonEmpty)(key).flatMap(_.end).flatMap(_.byte(b))
      else
        val cp = if b < 128 then b else if b < 192 then (scalar << 6) | (b & 63)
                 else if b < 224 then b & 31 else if b < 240 then b & 15 else b & 7
        val more = if b < 128 then 0 else if b < 192 then left - 1 else if b < 224 then 1 else if b < 240 then 2 else 3
        key.read(b).filter { _ =>
          if more == 0 then Gemma4.bareKey(Character.toString(cp))
          else
            val bits = more * 6
            val first = bareUnicode.nextSetBit(cp << bits)
            first >= 0 && first < ((cp + 1) << bits)
        }.map(Bare(_, cp, more))
