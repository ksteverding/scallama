package scallama.sampling

import scallama.tokenizer.ToolCall
import scallama.tokenizer.templates.Gemma4
import java.nio.charset.StandardCharsets.UTF_8

/** One offered function in Gemma's native notation. */
final class GemmaToolGrammar private (private val fields: GemmaToolGrammarValue.Fields)

object GemmaToolGrammar:
  import GemmaToolGrammarValue.*
  import GemmaToolGrammarState.*

  private val opening = "<|tool_call>"
  private val closing = "<tool_call|>"
  private val thought = "<|channel>thought\n"
  private val answer = "<channel|>"
  val markers: Seq[String] = Seq(opening, closing, Gemma4.quoteMarker, "<|channel>", answer)

  def validName(name: String): Boolean = name.codePointCount(0, name.length) <= ToolCall.MaxStrictNameLength && Gemma4.bareKey(name)

  def compile(parameters: ujson.Value): Either[String, GemmaToolGrammar] =
    JsonSchemas.read(parameters, reserved = Some(Gemma4.quoteMarker)).map(_.shape).flatMap {
      case JsonShape.Record(record) => Right(new GemmaToolGrammar(Declared(record)))
      case JsonShape.Dictionary(values) => Right(new GemmaToolGrammar(Open(values, Set.empty)))
      case _ => Left("$ must be an object schema for Gemma tool parameters")
    }

  // Gemma spells the type in each argument itself. An ordinary tool can take any native object.
  def loose(parameters: ujson.Value): GemmaToolGrammar =
    new GemmaToolGrammar(Open(JsonShape.any(JsonGrammar.maxDepth - 1), Set.empty))

  private[sampling] def start(tools: Map[String, GemmaToolGrammar], forced: Option[String], thinking: Boolean = false): ByteState =
    forced match
      case Some(name) => members(tools(name).fields)
      case None => Text(afterMarker(tools), "", thinking, JsonString.free)

  private[sampling] def afterOpening(tools: Map[String, GemmaToolGrammar]): ByteState = afterMarker(tools)

  private[sampling] def required(tools: Map[String, GemmaToolGrammar]): ByteState = functions(tools)

  private def afterMarker(tools: Map[String, GemmaToolGrammar]): Position = Literal("call:", 0, functions(tools))

  private def functions(tools: Map[String, GemmaToolGrammar]): Position =
    Names(tools.iterator.map((name, grammar) => (name.getBytes(UTF_8), grammar.fields)).toVector, 0)

  private final case class Names(names: Vector[(Array[Byte], Fields)], at: Int) extends Position:
    def byte(b: Int): Option[Position] =
      if b == '{' then names.collectFirst { case (name, fields) if name.length == at => members(fields) }
      else
        val kept = names.filter((name, _) => at < name.length && (name(at) & 255) == b)
        Option.when(kept.nonEmpty)(Names(kept, at + 1))

  private def members(fields: Fields): Position = Members(fields, true, End)

  private final case class Text(call: Position, prefix: String, inThought: Boolean, text: JsonString) extends Position:
    override def canStop = text.closes('"')
    def byte(b: Int) = CoderValue.rawByte(text, b).map { decoded =>
      if prefix.isEmpty && b != '<' then copy(text = decoded)
      else
        val seen = prefix + b.toChar
        if !inThought && seen == opening then call
        else if !inThought && seen == thought then Text(call, "", true, decoded)
        else if seen == answer then Text(call, "", false, decoded)
        else
          val keep = answer.startsWith(seen) || !inThought && (opening.startsWith(seen) || thought.startsWith(seen))
          Text(call, if keep then seen else if b == '<' then "<" else "", inThought, decoded)
    }

  private object End extends Position:
    def byte(b: Int) = if space(b) then gap(this, b) else Literal(closing, 0, Done).byte(b)

  private object Done extends Position:
    override def closed = true
    override def canStop = true
    def byte(b: Int) = None

private[sampling] object GemmaToolGrammarState:
  def space(b: Int): Boolean = b == ' ' || b == '\t' || b == '\r' || b == '\n'

  trait Position extends ByteState:
    def canStop: Boolean = false
    def closed: Boolean = false
    def byte(b: Int): Option[Position]

  /** White space before `at`. Gemma's own calls have none, and the grammar does not count
    * nesting, so a run is bounded as between JSON tokens three levels deep.
    */
  final case class Gap(at: Position, run: JsonState.Spacing) extends Position:
    def byte(b: Int) = if space(b) then run.next(b, 3).map(more => copy(run = more)) else at.byte(b)

  def gap(at: Position, b: Int): Option[Position] = Gap(at, JsonState.Spacing.fresh).byte(b)

  final case class Literal(word: String, at: Int, next: Position) extends Position:
    def byte(b: Int) = Option.when(word(at) == b)(if at + 1 == word.length then next else copy(at = at + 1))
