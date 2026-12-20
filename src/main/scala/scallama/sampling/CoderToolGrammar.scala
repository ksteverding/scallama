package scallama.sampling

import scallama.tokenizer.templates.Qwen3CoderXml
import java.nio.charset.StandardCharsets.UTF_8

/** Compiled parameters for one native Qwen3-Coder function. */
final class CoderToolGrammar private (private val members: CoderToolGrammar.Members)

object CoderToolGrammar:
  private val opener = "<tool_call>"

  private def tagName(name: String): Boolean =
    name.nonEmpty && !name.exists(c => c == '<' || c == '>' || c == '\r' || c == '\n') &&
      name.codePoints().noneMatch(cp => cp >= 0xd800 && cp <= 0xdfff)

  def validName(name: String): Boolean =
    tagName(name) && name.strip() == name && name.codePointCount(0, name.length) <= 64

  def compile(schema: ujson.Value): Either[String, CoderToolGrammar] =
    JsonGrammar.compileShape(schema).flatMap {
      case JsonShape.Record(fields) =>
        val properties = schema.obj.get("properties").iterator.flatMap(_.obj.iterator)
        val problem = properties.collectFirst {
          case (key, _) if !tagName(key) => s"$$.properties.$key cannot be spelled in a Coder parameter tag"
          case (key, value) if value.obj.get("enum").exists(_.arr.exists(_.str.contains(CoderValue.terminator))) =>
            s"$$.properties.$key.enum contains the reserved Coder delimiter ${CoderValue.terminator}"
        }
        problem.toLeft(new CoderToolGrammar(Strict(fields)))
      case _ => Left("$.type must be object for Coder tool parameters")
    }

  /** An ordinary tool still needs the reader's value types. Unknown names have raw string values. */
  def loose(parameters: ujson.Value): CoderToolGrammar =
    val props = parameters.objOpt.flatMap(_.get("properties")).flatMap(_.objOpt)
    val known = props.iterator.flatMap(_.iterator).map { (key, spec) =>
      key -> CoderValue.ordinary(Qwen3CoderXml.types(spec))
    }.toMap
    new CoderToolGrammar(Loose(known, Set.empty))

  private[sampling] def start(tools: Map[String, CoderToolGrammar], forced: Option[String], multiple: Boolean = false,
                              granite: Boolean = false, thinking: Boolean = false, required: Boolean = false): OutputState =
    // Ordinary Granite can always fall back to raw text, including for a typed parameter.
    def members(tool: CoderToolGrammar): Members = tool.members match
      case _: Loose if granite => Loose(Map.empty, Set.empty)
      case fields              => fields
    forced match
      case Some(name) => Member(members(tools(name)))
      case None =>
        val names = tools.iterator.map((name, g) => (name.getBytes(UTF_8), members(g))).toVector
        val functions = Functions(names, 0)
        val first = if required then functions else Prose(functions, "", false, JsonString(None), 0, granite, granite && thinking)
        if multiple then RepeatedCalls(first, opener, Header(functions, afterProse = false)) else first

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
  private val graniteTags = Seq(opener, "<think>", thoughtEnd)

  private final case class Prose(functions: Functions, prefix: String, shown: Boolean, text: JsonString, scalar: Int,
                                 granite: Boolean, thinking: Boolean)
      extends Position:
    override def canStop = text.closes('"')
    def byte(b: Int) = CoderValue.rawByte(text, b).map { decoded =>
      val seen = if prefix.nonEmpty || b == '<' then prefix + b.toChar else ""
      if !thinking && seen == opener then Header(functions, shown)
      else if granite && (seen == thoughtEnd || (!thinking && seen == "<think>")) then
        copy(prefix = "", thinking = seen != thoughtEnd, text = decoded, scalar = 0)
      else
        val tags = if thinking then thoughtTags else if granite then graniteTags else coderTags
        val pending = seen.nonEmpty && tags.exists(_.startsWith(seen))
        val next = if pending then seen else if b == '<' then "<" else ""
        // The reader withholds a possible marker. Only emitted answer text permits an orphan.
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

  // The native header regex accepts ASCII whitespace. At EOF its orphan check uses
  // String.isBlank, so Unicode whitespace can finish prose but cannot precede a function.
  private lazy val orphan =
    val blanks = (0 to Character.MAX_CODE_POINT).iterator.filter(Character.isWhitespace).foldLeft(JsonNames.empty) {
      (names, cp) => names.add(Character.toString(cp), JsonEnding.Value)
    }
    Orphan(JsonString(Some(blanks)), true)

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
    def canEnd: Boolean
    def key: Option[Position]

  private final case class Strict(fields: JsonFields) extends Members:
    def canEnd = fields.canEnd
    def key = Option.when(fields.names.next.nonEmpty)(StrictKey(JsonString(Some(fields.names))))

  private final case class Loose(known: Map[String, Option[CoderValue]], seen: Set[String]) extends Members:
    def canEnd = true
    def key = Some(LooseKey(this, Nil, JsonString(None)))
    def field(name: String): Option[Position] =
      Option.unless(seen(name))(known.getOrElse(name, Some(CoderValue.free))).flatten.map { value =>
        Value(CoderValue.Cursor(value), copy(seen = seen + name))
      }

  private final case class Member(fields: Members) extends Position:
    def byte(b: Int) = if space(b) then gap(this, b) else Option.when(b == '<')(MemberTag(fields))

  private final case class MemberTag(fields: Members) extends Position:
    def byte(b: Int) = b match
      case '/' if fields.canEnd => Some(Literal("function>", 0, End))
      case 'p' => fields.key.map(Literal("arameter=", 0, _))
      case _ => None

  private final case class StrictKey(text: JsonString) extends Position:
    def byte(b: Int) =
      if b == '>' then text.ending.collect { case JsonEnding.Property(shape, later) if text.closes('"') =>
        Value(CoderValue.Cursor(CoderValue(shape)), Strict(later))
      }
      else CoderValue.rawByte(text, b).map(StrictKey(_))

  private final case class LooseKey(fields: Loose, reversed: List[Byte], text: JsonString) extends Position:
    def byte(b: Int) = b match
      case '>' => Option.when(reversed.nonEmpty && text.closes('"'))(new String(reversed.reverse.toArray, UTF_8)).flatMap(fields.field)
      case '<' | '\r' | '\n' => None
      case _ => CoderValue.rawByte(text, b).map(next => LooseKey(fields, b.toByte :: reversed, next))

  private final case class Value(cursor: CoderValue.Cursor, later: Members) extends Position:
    def byte(b: Int) = cursor.byte(b).map(next => if next.closed then Member(later) else Value(next, later))

  private object End extends Position:
    def byte(b: Int) = if space(b) then gap(this, b) else Literal("</tool_call>", 0, Done).byte(b)

  private object Done extends Position:
    override def closed = true
    override def canStop = true
    def byte(b: Int) = Option.when(space(b))(this)
