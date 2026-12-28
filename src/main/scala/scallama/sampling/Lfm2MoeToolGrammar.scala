package scallama.sampling

import java.nio.charset.StandardCharsets.UTF_8

/** Compiled parameters for one LFM2.5 function. */
final class Lfm2MoeToolGrammar private (private val fields: Lfm2MoeToolGrammar.Fields)

object Lfm2MoeToolGrammar:
  import Lfm2MoeToolGrammarState.*

  val markers: Seq[String] = Seq("<|tool_call_start|>", "<|tool_call_end|>", "<think>", "</think>")

  def validName(name: String): Boolean = ConstrainedSampler.validDottedName(name)

  private def spellable(name: String): Boolean =
    name.nonEmpty && name.codePoints().allMatch(cp =>
      !Character.isWhitespace(cp) && !Character.isISOControl(cp) && !"()[]{},='\"".contains(cp.toChar))

  def compile(parameters: ujson.Value): Either[String, Lfm2MoeToolGrammar] =
    JsonSchemas.read(parameters).flatMap { read => read.shape match
      case JsonShape.Record(record) =>
        record.fields.find(f => !spellable(f.name)).map(f => s"$$.properties.${f.name} cannot be spelled as an LFM2.5 argument name")
          .toLeft(new Lfm2MoeToolGrammar(Declared(record)))
      case JsonShape.Dictionary(values) => Right(new Lfm2MoeToolGrammar(Open(values, Set.empty)))
      case _ => Left("$ must be an object schema for LFM2.5 tool parameters")
    }

  /** An ordinary tool whose arguments are still checked as one value each. */
  def loose(parameters: ujson.Value): Lfm2MoeToolGrammar =
    new Lfm2MoeToolGrammar(Open(JsonShape.any(JsonGrammar.maxDepth - 1), Set.empty))

  final case class Field(declared: JsonField):
    val bytes: Array[Byte] = declared.name.getBytes(UTF_8)

  sealed trait Fields:
    def canEnd: Boolean
    def canAdd: Boolean
    def key(next: Lfm2MoePosition): Lfm2MoePosition
    def field(name: String, next: Lfm2MoePosition): Option[Lfm2MoePosition]

  final case class Declared(remaining: Vector[Field]) extends Fields:
    val canEnd = !remaining.exists(_.declared.required)
    def canAdd = remaining.nonEmpty
    private lazy val names = remaining.map(field => field.bytes -> field)
    def key(next: Lfm2MoePosition): Lfm2MoePosition = KnownKey(names, 0, this, next)
    def field(name: String, next: Lfm2MoePosition): Option[Lfm2MoePosition] =
      remaining.find(_.declared.name == name).map { field =>
        val later = Declared(remaining.filterNot(_ == field))
        gap(Lfm2MoeToolGrammarValue.value(field.declared.shape, AfterField(later, next)))
      }

  object Declared:
    def apply(record: JsonRecord): Declared = Declared(record.fields.map(Field(_)))

  final case class Open(values: JsonItems, used: Set[String]) extends Fields:
    def canEnd = true
    def canAdd = true
    def key(next: Lfm2MoePosition): Lfm2MoePosition = LooseKey(this, Vector.empty, next)
    def field(name: String, next: Lfm2MoePosition): Option[Lfm2MoePosition] =
      Option.unless(used(name))(gap(Lfm2MoeToolGrammarValue.value(values.item, AfterField(copy(used = used + name), next))))

  private final case class KnownKey(names: Vector[(Array[Byte], Field)], at: Int, fields: Declared, next: Lfm2MoePosition) extends Lfm2MoePosition:
    def byte(b: Int): Option[Lfm2MoePosition] =
      val ended = if b == '=' then names.collectFirst { case (word, field) if word.length == at => field }
                  else if space(b) then names.collectFirst { case (word, field) if word.length == at => field }
                  else None
      ended match
        case Some(field) =>
          val later = Declared(fields.remaining.filterNot(_ == field))
          if b == '=' then
            Some(gap(Lfm2MoeToolGrammarValue.value(field.declared.shape, AfterField(later, next))))
          else Some(KeyEquals(field, later, next))
        case None =>
          val kept = names.filter((word, _) => at < word.length && (word(at) & 255) == b)
          Option.when(kept.nonEmpty)(copy(names = kept, at = at + 1))

  private final case class KeyEquals(field: Field, later: Declared, next: Lfm2MoePosition) extends Lfm2MoePosition:
    def byte(b: Int): Option[Lfm2MoePosition] =
      if space(b) then Some(this)
      else if b == '=' then Some(gap(Lfm2MoeToolGrammarValue.value(field.declared.shape, AfterField(later, next))))
      else None

  private final case class LooseKey(fields: Open, reversed: Vector[Byte], next: Lfm2MoePosition) extends Lfm2MoePosition:
    def byte(b: Int): Option[Lfm2MoePosition] =
      if b == '=' && reversed.nonEmpty then fields.field(new String(reversed.reverse.toArray, UTF_8), next)
      else if b == '=' || space(b) || isKeyStop(b) then
        if space(b) && reversed.nonEmpty then Some(LooseEquals(fields, new String(reversed.reverse.toArray, UTF_8), next))
        else None
      else Some(copy(reversed = b.toByte +: reversed))

  private final case class LooseEquals(fields: Open, name: String, next: Lfm2MoePosition) extends Lfm2MoePosition:
    def byte(b: Int): Option[Lfm2MoePosition] =
      if space(b) then Some(this)
      else if b == '=' then fields.field(name, next)
      else None

  private def isKeyStop(b: Int): Boolean =
    b == ',' || b == ')' || b == '(' || b == '[' || b == ']' || b == '{' || b == '}' || b == '\'' || b == '"'

  private final case class Members(fields: Fields, first: Boolean, next: Lfm2MoePosition) extends Lfm2MoePosition:
    def byte(b: Int): Option[Lfm2MoePosition] =
      if space(b) then Some(gap(this))
      else if b == ')' && first && fields.canEnd then Some(next)
      else if fields.canAdd then fields.key(next).byte(b)
      else None

  private final case class AfterField(fields: Fields, next: Lfm2MoePosition) extends Lfm2MoePosition:
    def byte(b: Int): Option[Lfm2MoePosition] =
      if space(b) then Some(gap(this))
      else if b == ')' && fields.canEnd then Some(next)
      else if b == ',' && fields.canAdd then Some(Members(fields, first = false, next))
      else None

  private final case class AfterCall(choices: Vector[(Array[Byte], Lfm2MoeToolGrammar)], multiple: Boolean,
      afterBracket: Lfm2MoePosition) extends Lfm2MoePosition:
    def byte(b: Int): Option[Lfm2MoePosition] =
      if space(b) then Some(gap(this))
      else if b == ',' && multiple then Some(gap(Call(choices, this)))
      else if b == ']' then Some(afterBracket)
      else None

  private final case class Call(choices: Vector[(Array[Byte], Lfm2MoeToolGrammar)], after: Lfm2MoePosition) extends Lfm2MoePosition:
    def byte(b: Int): Option[Lfm2MoePosition] =
      if space(b) then Some(gap(this))
      else CallName(choices, 0, after).byte(b)

  private final case class CallName(choices: Vector[(Array[Byte], Lfm2MoeToolGrammar)], at: Int,
      after: Lfm2MoePosition) extends Lfm2MoePosition:
    def byte(b: Int): Option[Lfm2MoePosition] =
      if b == '(' then
        choices.collectFirst { case (name, grammar) if name.length == at =>
          Members(grammar.fields, first = true, next = after)
        }
      else if space(b) then
        choices.collectFirst { case (name, grammar) if name.length == at =>
          gap(OpenParen(grammar, after))
        }
      else
        val kept = choices.filter((name, _) => at < name.length && (name(at) & 255) == b)
        Option.when(kept.nonEmpty)(CallName(kept, at + 1, after))

  private final case class OpenParen(grammar: Lfm2MoeToolGrammar, after: Lfm2MoePosition) extends Lfm2MoePosition:
    def byte(b: Int): Option[Lfm2MoePosition] =
      Option.when(b == '(')(Members(grammar.fields, first = true, next = after))

  private final case class Prose(call: Lfm2MoePosition, thinking: Boolean, prefix: String) extends Lfm2MoePosition:
    private def active: Seq[String] = if thinking then Seq("</think>") else Seq("<|tool_call_start|>", "<think>")
    def byte(b: Int): Option[Lfm2MoePosition] =
      val candidate = prefix + b.toChar
      active.find(_ == candidate) match
        case Some(marker) if marker == "<|tool_call_start|>" => Some(call)
        case Some(marker) if marker == "<think>"              => Some(Prose(call, thinking = true, ""))
        case Some(marker) if marker == "</think>"             => Some(Prose(call, thinking = false, ""))
        case _ =>
          val keep = (1 to math.min(candidate.length, active.map(_.length).maxOption.getOrElse(0) - 1)).reverseIterator
            .map(candidate.takeRight).find(s => active.exists(_.startsWith(s))).getOrElse("")
          Some(Prose(call, thinking, keep))
    override def canStop: Boolean = !thinking

  private object Done extends Lfm2MoePosition:
    override def canStop = true
    override def closed = true
    def byte(b: Int): Option[Lfm2MoePosition] = None

  private def afterBracket: Lfm2MoePosition = gap(Literal("<|tool_call_end|>", 0, Done))

  private def afterCall(choices: Vector[(Array[Byte], Lfm2MoeToolGrammar)], multiple: Boolean): Lfm2MoePosition =
    AfterCall(choices, multiple, afterBracket)

  private def callStart(choices: Vector[(Array[Byte], Lfm2MoeToolGrammar)], multiple: Boolean): Lfm2MoePosition =
    Call(choices, afterCall(choices, multiple))

  private def blockStart(choices: Vector[(Array[Byte], Lfm2MoeToolGrammar)], multiple: Boolean): Lfm2MoePosition =
    gap(Literal("[", 0, gap(callStart(choices, multiple))))

  def start(tools: Map[String, Lfm2MoeToolGrammar], forced: Option[String], multiple: Boolean, required: Boolean,
      thinking: Boolean, inThought: Boolean): Lfm2MoePosition =
    val choices = tools.iterator.map((name, grammar) => name.getBytes(UTF_8) -> grammar).toVector
    forced match
      case Some(name) =>
        val grammar = tools(name)
        val after = AfterCall(Vector(name.getBytes(UTF_8) -> grammar), multiple = false, afterBracket)
        Members(grammar.fields, first = true, next = after)
      case None if required => callStart(choices, multiple)
      case None => Prose(blockStart(choices, multiple), thinking = inThought, prefix = "")

  def afterOpening(tools: Map[String, Lfm2MoeToolGrammar], multiple: Boolean): Lfm2MoePosition =
    val choices = tools.iterator.map((name, grammar) => name.getBytes(UTF_8) -> grammar).toVector
    blockStart(choices, multiple)

  def required(tools: Map[String, Lfm2MoeToolGrammar], multiple: Boolean): Lfm2MoePosition =
    val choices = tools.iterator.map((name, grammar) => name.getBytes(UTF_8) -> grammar).toVector
    callStart(choices, multiple)

private[sampling] object Lfm2MoeToolGrammarState:
  def space(b: Int): Boolean = b == ' ' || b == '\t' || b == '\r' || b == '\n'

  final case class Gap(at: Lfm2MoePosition, run: JsonState.Spacing) extends Lfm2MoePosition:
    def byte(b: Int): Option[Lfm2MoePosition] =
      if space(b) then run.next(b, 1).map(more => copy(run = more)) else at.byte(b)

  def gap(at: Lfm2MoePosition): Lfm2MoePosition = Gap(at, JsonState.Spacing.fresh)

  final case class Literal(text: String, at: Int, next: Lfm2MoePosition) extends Lfm2MoePosition:
    def byte(b: Int): Option[Lfm2MoePosition] =
      Option.when(at < text.length && text(at) == b)(if at + 1 == text.length then next else copy(at = at + 1))
