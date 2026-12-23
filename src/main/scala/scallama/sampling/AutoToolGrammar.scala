package scallama.sampling

import scallama.tokenizer.ChatTemplate
import scala.annotation.tailrec

/** The bytes a completion can still write and whether a model stop token is legal here. */
private[sampling] trait OutputState:
  def step(bytes: Array[Byte]): Option[OutputState]
  def special(bytes: Array[Byte]): Option[OutputState] = step(bytes)
  def canStop: Boolean
  def closed: Boolean
  /** The last call is complete. An opted-in sequence can still open another call here. */
  def atCallEnd: Boolean = closed

private[sampling] trait ByteState extends OutputState:
  def byte(b: Int): Option[ByteState]
  final def step(bytes: Array[Byte]): Option[OutputState] =
    @tailrec def read(at: Int, here: ByteState): Option[OutputState] =
      if at == bytes.length then Some(here)
      else here.byte(bytes(at) & 255) match
        case Some(next) => read(at + 1, next)
        case None       => None
    read(0, this)

private[sampling] object AutoToolGrammar:
  def apply(template: ChatTemplate, choices: Map[String, JsonGrammar], thinking: Boolean, multiple: Boolean = false,
            required: Boolean = false): Option[OutputState] =
    template match
      case _: ChatTemplate.Qwen3Family if template.toolSyntax.exists(_.jsonArguments) =>
        val grammar = new AutoToolGrammar(choices, tagged = true)
        val first = if required then grammar.selectName else grammar.answer(template.startsInReasoning(thinking || template.alwaysThinks))
        Some(if multiple then RepeatedCalls(first, "<tool_call>", grammar.afterOpening) else first)
      case ChatTemplate.Llama3 if !multiple && !required => Some(new AutoToolGrammar(choices, tagged = false).answer(false))
      case _ => None

  /** What follows the token that opens a tagged call. */
  def afterOpening(choices: Map[String, JsonGrammar]): ByteState = new AutoToolGrammar(choices, tagged = true).afterOpening

  val markers: Seq[String] = Seq("<tool_call>", "</tool_call>", "<|python_tag|>", "<think>", "</think>")

/** Matches native delimiters even when a token straddles text, header, arguments and suffix.
  * An unmarked Llama call occupies the whole answer. In Qwen text a call may follow prose.
  */
private final class AutoToolGrammar(choices: Map[String, JsonGrammar], tagged: Boolean):
  private sealed trait Position extends ByteState:
    def byte(b: Int): Option[Position]

  private val open = if tagged then "<tool_call>" else "<|python_tag|>"
  private val outside = Seq(open, "<think>", "</think>")
  private val inside = Seq("</think>")
  private def space(b: Int): Boolean = b == ' ' || b == '\n' || b == '\r' || b == '\t'

  def answer(thinking: Boolean): ByteState = Text("", thinking)
  def afterOpening: ByteState = Call(start)
  def selectName: ByteState = Call(List(Part.Name(choices.toVector, 0)))

  private object Plain extends Position:
    def canStop = true
    def closed = false
    def byte(b: Int): Option[Position] = Some(this)

  private case class Text(prefix: String, thinking: Boolean) extends Position:
    def canStop = true
    def closed = false

    def byte(b: Int): Option[Position] =
      if prefix.isEmpty && !thinking && !tagged && b == '{' then Some(llamaKeys)
      else if prefix.isEmpty && b != '<' then
        Some(if tagged || thinking || space(b) then this else Plain)
      else
        val seen = prefix + b.toChar
        val markers = if thinking then inside else outside
        if !thinking && seen == open then Some(Call(start))
        else if seen == "</think>" then Some(Text("", false))
        else if !thinking && seen == "<think>" then Some(Text("", true))
        else if markers.exists(_.startsWith(seen)) then Some(copy(prefix = seen))
        else if tagged || thinking then Some(copy(prefix = if b == '<' then "<" else ""))
        else Some(Plain)

  // A Llama object stays eligible for a text answer until its literal name/function
  // key closes. The 3.1 header can put a "type":"function" member before that key.
  private lazy val llamaKeys: Position =
    val names = Map("\"name\"" -> Call(afterKey), "\"function\"" -> Call(afterKey))
    val afterType = List(":", "\"function\"", ",").foldRight[Position](Probe(names)) { (word, next) =>
      Probe(Map(word -> next))
    }
    Probe(names.updated("\"type\"", afterType))

  private case class Probe(words: Map[String, Position], prefix: String = "") extends Position:
    def canStop = true
    def closed = false
    def byte(b: Int): Option[Position] =
      if prefix.isEmpty && space(b) then Some(this)
      else
        val seen = prefix + b.toChar
        Some(words.getOrElse(seen, if words.keysIterator.exists(_.startsWith(seen)) then copy(prefix = seen) else Plain))

  private enum Part:
    /** White space between the envelope's tokens, bounded as between JSON tokens. */
    case Space(run: JsonState.Spacing)
    case Literal(text: String, at: Int = 0)
    case Name(candidates: Vector[(String, JsonGrammar)], at: Int)
    case Arguments(json: JsonState)

  import Part.*

  private val gap = Space(JsonState.Spacing.fresh)

  private val argumentKey = if tagged then "\"arguments\"" else "\"parameters\""
  private val suffix = if tagged then List(gap, Literal("}"), gap, Literal("</tool_call>")) else List(gap, Literal("}"))
  private val afterKey = List(gap, Literal(":"), gap, Literal("\""), Name(choices.toVector, 0))
  private val start = gap :: Literal("{") :: gap :: Literal("\"name\"") :: afterKey

  private case class Call(parts: List[Part]) extends Position:
    def canStop: Boolean = parts.isEmpty
    def closed: Boolean = canStop

    def byte(b: Int): Option[Position] =
      @tailrec def consume(todo: List[Part]): Option[Position] = todo match
        case Nil => Option.when(space(b))(this)
        case Space(run) :: rest =>
          if space(b) then run.next(b, 1).map(more => Call(Space(more) :: rest)) else consume(rest)
        case Literal(text, at) :: rest =>
          Option.when(text(at) == b)(Call(if at + 1 == text.length then rest else Literal(text, at + 1) :: rest))
        case Name(candidates, at) :: rest =>
          if b == '"' then candidates.collectFirst { case (name, grammar) if name.length == at =>
            Call(List(gap, Literal(","), gap, Literal(argumentKey), gap, Literal(":"), Arguments(grammar.start)) ::: suffix ::: rest)
          }
          else
            val kept = candidates.filter((name, _) => at < name.length && name(at) == b)
            Option.when(kept.nonEmpty)(Call(Name(kept, at + 1) :: rest))
        case Arguments(json) :: rest =>
          json.byte(b).map(next => Call(if next.complete then rest else Arguments(next) :: rest))
      consume(parts)
