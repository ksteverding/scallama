package scallama.sampling

import scallama.sequence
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

  def validName(name: String): Boolean = name.codePointCount(0, name.length) <= 64 && Gemma4.bareKey(name)

  def compile(parameters: ujson.Value): Either[String, GemmaToolGrammar] =
    JsonGrammar.compileShape(parameters).flatMap {
      case JsonShape.Record(fields) => record(parameters, fields, "$").map(new GemmaToolGrammar(_))
      case _ => Left("$.type must be object for Gemma tool parameters")
    }

  // Gemma spells the type in each argument itself. An ordinary tool can take any native object.
  def loose(parameters: ujson.Value): GemmaToolGrammar =
    new GemmaToolGrammar(Open(JsonGrammar.maxDepth - 1, Set.empty))

  private def native(schema: ujson.Value, shape: JsonShape, path: String): Either[String, Kind] = shape match
    case JsonShape.Record(fields) => record(schema, fields, path).map(Kind.Obj(_))
    case JsonShape.Items(item) => native(schema("items"), item, s"$path.items").map(Kind.Items(_))
    case JsonShape.Text(_) if schema.obj.get("enum").exists(_.arr.exists(_.str.contains(Gemma4.quoteMarker))) =>
      Left(s"$path.enum contains Gemma's reserved string delimiter ${Gemma4.quoteMarker}")
    case _ => Right(Kind.Scalar(shape))

  // Recover each compiled child from the JSON grammar's declaration-order trie. Gemma
  // declarations and generated calls may order keys differently, so index children by key.
  private def record(schema: ujson.Value, first: JsonFields, path: String): Either[String, Fields] =
    val props = schema.obj.get("properties").iterator.flatMap(_.obj.iterator)
    val required = schema.obj.get("required").iterator.flatMap(_.arr.iterator.map(_.str)).toSet
    val (_, entries) = props.foldLeft((first, Vector.empty[Either[String, Field]])) { case ((fields, built), (key, spec)) =>
      val at = key.codePoints().toArray.foldLeft(fields.names)((node, cp) => node.next(cp))
      at.end match
        case Some(JsonEnding.Property(shape, later)) =>
          val where = s"$path.properties.$key"
          val field = if key.contains(Gemma4.quoteMarker) then Left(s"$where contains Gemma's reserved key delimiter")
                      else native(spec, shape, where).map(Field(key, _, required(key)))
          (later, built :+ field)
        case _ => (fields, built :+ Left(s"$path.properties.$key is missing from the compiled schema"))
    }
    entries.sequence.map(fields => Declared(fields.toVector))

  private[sampling] def start(tools: Map[String, GemmaToolGrammar], forced: Option[String], thinking: Boolean = false): ByteState =
    forced match
      case Some(name) => members(tools(name).fields)
      case None => Text(afterMarker(tools), "", thinking, JsonString(None))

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
