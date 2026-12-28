package scallama.sampling

import scallama.tokenizer.{DeclaredTypes, ToolCall}
import java.nio.charset.StandardCharsets.UTF_8

/** Compiled parameters for one function whose calls are written in tags: Qwen3-Coder's, or another format's [[CallTags]]. */
final class CoderToolGrammar private (private val members: CoderToolGrammar.Members)

object CoderToolGrammar:
  private val opener = "<tool_call>"

  def validName(name: String): Boolean =
    CallTags.Coder.spells(name) && name.strip() == name && name.codePointCount(0, name.length) <= ToolCall.MaxStrictNameLength

  def compile(schema: ujson.Value): Either[String, CoderToolGrammar] = compile(schema, CallTags.Coder)

  private[sampling] def compile(schema: ujson.Value, tags: CallTags): Either[String, CoderToolGrammar] =
    JsonSchemas.read(schema).flatMap { read => (read.members, read.shape) match
      case (Some(members), JsonShape.Record(record)) =>
        members.flatMap { member =>
          val path = s"$$.properties.${member.name}"
          if !tags.spells(member.name) then Some(s"$path cannot be spelled in a ${if tags == CallTags.Coder then "Coder " else ""}parameter tag")
          else CoderValue.problem(read.options(member.schema), tags).map(why => s"$path $why")
        }.headOption.toLeft(new CoderToolGrammar(Strict(record.first, tags)))
      case (None, JsonShape.Dictionary(values)) =>
        read.dictionary.flatMap(value => CoderValue.problem(read.options(value), tags).map(why => s"$$.additionalProperties $why"))
          .toLeft(new CoderToolGrammar(Dictionary(CoderValue(values.item, tags), Set.empty, tags)))
      case _ => Left("$ must be an object schema for tool parameters")
    }

  /** An ordinary tool still needs the reader's value types. Unknown names have raw string values. */
  def loose(parameters: ujson.Value): CoderToolGrammar =
    val names = parameters.objOpt.flatMap(_.get("properties")).flatMap(_.objOpt).fold(Vector.empty)(_.keysIterator.toVector)
    new CoderToolGrammar(Loose(names.map(key => key -> CoderValue.ordinary(DeclaredTypes.of(parameters, key))).toMap, Set.empty, CallTags.Coder))

  /** An ordinary tool whose reader takes any text for a value: the grammar holds only the tags. */
  private[sampling] def tagged(tags: CallTags): CoderToolGrammar = new CoderToolGrammar(Loose(Map.empty, Set.empty, tags))

  /** What may follow the opening of a call of `tool`. The call closes when its envelope does. */
  private[sampling] def body(tool: CoderToolGrammar): ByteState = Member(tool.members)

  private[sampling] def start(tools: Map[String, CoderToolGrammar], forced: Option[String], multiple: Boolean = false,
                              granite: Boolean = false, thinking: Boolean = false, required: Boolean = false, thoughts: Boolean = false): OutputState =
    val reads = granite || thoughts
    forced match
      case Some(name) => Member(offered(tools(name), granite))
      case None =>
        val functions = named(tools, granite)
        val first = if required then functions else Prose(functions, "", false, JsonString.free, 0, reads, reads && thinking)
        if multiple then RepeatedCalls(first, opener, Header(functions, afterProse = false)) else first

  /** What follows the token that opens a call. */
  private[sampling] def afterOpening(tools: Map[String, CoderToolGrammar], granite: Boolean): ByteState =
    Header(named(tools, granite), afterProse = false)

  private def named(tools: Map[String, CoderToolGrammar], granite: Boolean): Functions =
    Functions(tools.iterator.map((name, g) => (name.getBytes(UTF_8), offered(g, granite))).toVector, 0)

  // Ordinary Granite can always fall back to raw text, including for a typed parameter.
  private def offered(tool: CoderToolGrammar, granite: Boolean): Members = tool.members match
    case _: Loose if granite => Loose(Map.empty, Set.empty, CallTags.Coder)
    case fields              => fields

  private sealed trait Position extends ByteState:
    def byte(b: Int): Option[Position]
    def canStop: Boolean = false
    def closed: Boolean = false

  private def space(b: Int): Boolean = b == ' ' || b >= 9 && b <= 13

  /** White space between tags, bounded as between JSON tokens. */
  private final case class Gap(at: Position, run: JsonState.Spacing) extends Position:
    override def canStop = at.canStop
    def byte(b: Int) = if space(b) then run.next(b, 1).map(more => copy(run = more)) else at.byte(b)

  private def gap(at: Position, b: Int): Option[Position] = Gap(at, JsonState.Spacing.fresh).byte(b)

  private final case class Literal(text: String, at: Int, next: Position) extends Position:
    def byte(b: Int) =
      Option.when(text(at) == b)(if at + 1 == text.length then next else copy(at = at + 1))

  private val coderTags = Seq(opener)
  private val thoughtEnd = "</think>"
  private val thoughtTags = Seq(thoughtEnd)
  private val answerTags = Seq(opener, "<think>", thoughtEnd)

  /** @param thoughts whether the reader drops a thought from the answer; a call marker in a thought opens no call */
  private final case class Prose(functions: Functions, prefix: String, shown: Boolean, text: JsonString, scalar: Int,
                                 thoughts: Boolean, thinking: Boolean)
      extends Position:
    override def canStop = text.closes('"')
    def byte(b: Int) = CoderValue.rawByte(text, b).map { decoded =>
      val seen = if prefix.nonEmpty || b == '<' then prefix + b.toChar else ""
      if !thinking && seen == opener then Header(functions, shown)
      else if thoughts && (seen == thoughtEnd || (!thinking && seen == "<think>")) then
        copy(prefix = "", thinking = seen != thoughtEnd, text = decoded, scalar = 0)
      else
        val tags = if thinking then thoughtTags else if thoughts then answerTags else coderTags
        val pending = seen.nonEmpty && tags.exists(_.startsWith(seen))
        val next = if pending then seen else if b == '<' then "<" else ""
        // The reader withholds a marker prefix. Only emitted answer text permits an orphan.
        val cp = if b < 128 then b else if b < 192 then (scalar << 6) | (b & 63)
                 else if b < 224 then b & 31 else if b < 240 then b & 15 else b & 7
        val visible = shown || !thinking && (prefix.nonEmpty && !pending ||
          next.isEmpty && decoded.closes('"') && !Character.isWhitespace(cp))
        copy(prefix = next, shown = visible, text = decoded, scalar = cp)
    }

  private final case class Header(functions: Functions, afterProse: Boolean) extends Position:
    override def canStop = afterProse
    def byte(b: Int) =
      if space(b) then if afterProse then Some(this) else gap(this, b)
      else if b == '<' then Some(Literal("function=", 0, functions))
      else if afterProse then orphan.byte(b)
      else None

  // The native header regex takes ASCII whitespace. Its orphan check at EOF uses
  // String.isBlank, so Unicode whitespace can finish prose but cannot precede a function.
  private lazy val orphan =
    val blanks = (0 to Character.MAX_CODE_POINT).iterator.filter(Character.isWhitespace).foldLeft(JsonNames.empty) {
      (names, cp) => names.add(Character.toString(cp), JsonEnding.Value)
    }
    Orphan(JsonString(blanks), true)

  private final case class Orphan(text: JsonString, override val canStop: Boolean) extends Position:
    def byte(b: Int): Option[Position] = CoderValue.rawByte(text, b).map { next =>
      if next.closes('"') && next.ending.nonEmpty then orphan else Orphan(next, false)
    }

  private final case class Functions(choices: Vector[(Array[Byte], Members)], at: Int) extends Position:
    def byte(b: Int) =
      if b == '>' then choices.collectFirst { case (name, members) if name.length == at => Member(members) }
      else
        val next = choices.filter((name, _) => at < name.length && (name(at) & 255) == b)
        Option.when(next.nonEmpty)(Functions(next, at + 1))

  private sealed trait Members:
    def tags: CallTags
    def canEnd: Boolean
    def key: Option[Position]

  private final case class Strict(fields: JsonFields, tags: CallTags) extends Members:
    def canEnd = fields.canEnd
    def key = Option.unless(fields.names.isEmpty)(StrictKey(JsonString(fields.names), tags))

  /** Members whose names the model chooses. */
  private sealed trait Open extends Members:
    def canEnd = true
    def key = Some(LooseKey(this, Nil, JsonString.free))
    def field(name: String): Option[Value]

  private final case class Loose(known: Map[String, Option[CoderValue]], seen: Set[String], tags: CallTags) extends Open:
    def field(name: String): Option[Value] =
      Option.unless(seen(name))(known.getOrElse(name, Some(CoderValue.free))).flatten.map { value =>
        Value(CoderValue.Cursor(value, tags), copy(seen = seen + name))
      }

  /** A dictionary: every name has a value of one schema. */
  private final case class Dictionary(value: CoderValue, seen: Set[String], tags: CallTags) extends Open:
    def field(name: String): Option[Value] =
      Option.unless(seen(name))(value).map { found =>
        Value(CoderValue.Cursor(found, tags), copy(seen = seen + name))
      }

  private final case class Member(fields: Members) extends Position:
    def byte(b: Int) = if space(b) then gap(this, b) else Option.when(b == '<')(MemberTag(fields))

  private final case class MemberTag(fields: Members) extends Position:
    def byte(b: Int) =
      if b == '/' then Option.when(fields.canEnd)(Literal(fields.tags.call, 2, End(fields.tags)))
      else fields.key.flatMap(Literal(fields.tags.member, 1, _).byte(b))

  /** The value after the name's tag; the tag's first character is already read. */
  private def named(tags: CallTags, value: Value): Position =
    if tags.named.length == 1 then value else Literal(tags.named, 1, value)

  private final case class StrictKey(text: JsonString, tags: CallTags) extends Position:
    def byte(b: Int) =
      if b == tags.named.head then text.ending.collect { case JsonEnding.Property(field, later) if text.closes('"') =>
        named(tags, Value(CoderValue.Cursor(CoderValue(field.shape, tags), tags), Strict(later, tags)))
      }
      else CoderValue.rawByte(text, b).map(StrictKey(_, tags))

  private final case class LooseKey(fields: Open, reversed: List[Byte], text: JsonString) extends Position:
    def byte(b: Int) = b match
      case _ if b == fields.tags.named.head =>
        Option.when(reversed.nonEmpty && text.closes('"'))(new String(reversed.reverse.toArray, UTF_8)).flatMap(fields.field).map(named(fields.tags, _))
      case '<' | '\r' | '\n' => None
      case _ => CoderValue.rawByte(text, b).map(next => LooseKey(fields, b.toByte :: reversed, next))

  private final case class Value(cursor: CoderValue.Cursor, later: Members) extends Position:
    def byte(b: Int) = cursor.byte(b).map(next => if next.closed then Member(later) else Value(next, later))

  private final case class End(tags: CallTags) extends Position:
    def byte(b: Int) = if space(b) then gap(this, b) else Literal(tags.close, 0, Done).byte(b)

  private object Done extends Position:
    override def closed = true
    override def canStop = true
    def byte(b: Int) = Option.when(space(b))(this)
