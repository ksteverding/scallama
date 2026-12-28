package scallama.sampling

import scallama.tokenizer.ChatTemplate
import scallama.tokenizer.templates.Mistral
import scallama.tokenizer.templates.Mistral.Format
import java.nio.charset.StandardCharsets.UTF_8

/** One sampled opener per name in the newer formats, one per array in the older ones. */
private[sampling] final class MistralToolGrammar(template: ChatTemplate, choices: Map[String, JsonGrammar], multiple: Boolean):
  private val format = template match
    case t: Mistral => t.format
    case _          => Format.Plain // NemoChonk
  private val opening = "[TOOL_CALLS]"
  private val arguments = "[ARGS]"
  private val callId = "[CALL_ID]"
  private val thoughts = template.thoughtMarkers
  private val headerMarks = format match
    case Format.Plain => Seq(arguments)
    case Format.Id    => Seq(callId, arguments)
    case _            => Nil
  val markers: Seq[String] = Seq(opening) ++ headerMarks ++ thoughts.toSeq.flatMap(m => Seq(m.open, m.close))

  /** A named call can prefill more than the opener. Consume exactly the prefix that was rendered. */
  def start(vocab: GrammarVocabulary, required: Boolean, forced: Option[String]): Option[OutputState] =
    val tokenOnly = vocab.specialToken(opening).nonEmpty
    val call = afterOpening(tokenOnly)
    forced match
      case Some(name) =>
        template.toolSyntax.flatMap(syntax => call.step(syntax.opening(Some(name)).stripPrefix(opening).getBytes(UTF_8)))
      case None => Some(if required then call else Text(call, "", tokenOnly))

  def afterOpening(tokenOnly: Boolean): ByteState =
    if format.list then fields("[")(entry)
    else if multiple then RepeatedCalls(header, opening, header, tokenOnly)
    else header

  private val header =
    val end = if format.list then "\"" else headerMarks.head
    Header(choices.iterator.map((name, grammar) => ((name + end).getBytes(UTF_8), grammar)).toVector, 0)

  private sealed trait Position extends ByteState:
    def byte(b: Int): Option[Position]
    def canStop: Boolean = false
    def closed: Boolean = false

  /** A call marker inside a thought is part of the thought, as in the reader. */
  private final case class Text(call: ByteState, prefix: String, tokenOnly: Boolean, thinking: Boolean = false) extends ByteState:
    def closed = false
    def canStop = true
    override def special(bytes: Array[Byte]): Option[OutputState] =
      if !thinking && String(bytes, UTF_8) == opening then Some(call) else step(bytes)
    def byte(b: Int): Option[ByteState] =
      val first = b == '[' || thoughts.exists(m => m.open.head == b || m.close.head == b)
      if prefix.isEmpty && !first then Some(this)
      else
        val seen = prefix + b.toChar
        if !tokenOnly && !thinking && seen == opening then Some(call)
        else thoughts match
          case Some(m) if seen == m.open || seen == m.close => Some(copy(prefix = "", thinking = seen == m.open))
          case Some(m) if m.open.startsWith(seen) || m.close.startsWith(seen) => Some(copy(prefix = seen))
          case _ if !tokenOnly && opening.startsWith(seen) => Some(copy(prefix = seen))
          case _ => Some(copy(prefix = if first then b.toChar.toString else ""))

  private final case class Header(candidates: Vector[(Array[Byte], JsonGrammar)], at: Int) extends Position:
    def byte(b: Int): Option[Position] =
      val complete = candidates.collectFirst { case (bytes, grammar) if bytes.length == at + 1 && (bytes(at) & 255) == b => grammar }
      complete match
        case Some(grammar) =>
          val args = Args(grammar.start)
          Some(format match
            case Format.Plain => args
            case Format.Id    => Id(Mistral.CallIdLength, Word(arguments, args))
            case _            => fields(",", "\"arguments\"", ":")(args))
        case None =>
          val kept = candidates.filter { case (bytes, _) => at < bytes.length && (bytes(at) & 255) == b }
          Option.when(kept.nonEmpty)(Header(kept, at + 1))

  private def space(b: Int): Boolean = b == ' ' || b == '\t' || b == '\r' || b == '\n'

  private final case class Args(json: JsonState, opened: Boolean = false) extends Position:
    override def canStop = json.complete
    override def closed = json.closed
    // A Scala caller's schema may admit scalars too. A tool call must still open an object.
    def byte(b: Int): Option[Position] =
      if opened || b == '{' then json.byte(b).map(next => if format.list && next.complete then suffix else Args(next, opened = true))
      else if space(b) then json.byte(b).map(Args(_))
      else None

  private final case class Id(left: Int, next: Position) extends Position:
    def byte(b: Int): Option[Position] =
      val valid = b >= '0' && b <= '9' || b >= 'A' && b <= 'Z' || b >= 'a' && b <= 'z'
      Option.when(valid)(if left == 1 then next else copy(left = left - 1))

  private final case class Word(text: String, next: Position, at: Int = 0) extends Position:
    def byte(b: Int): Option[Position] =
      Option.when(text(at) == b)(if at + 1 == text.length then next else copy(at = at + 1))

  /** List punctuation and keys admit whitespace between them, never inside a quoted name or ID. */
  private def fields(words: String*)(next: Position): Position =
    words.foldRight(next)((word, rest) => Gap(Word(word, rest)))

  private final case class Gap(next: Position, run: JsonState.Spacing = JsonState.Spacing.fresh) extends Position:
    def byte(b: Int): Option[Position] =
      if space(b) then run.next(b, 2).map(more => copy(run = more)) else next.byte(b)

  private lazy val entry = fields("{", "\"name\"", ":", "\"")(header)
  private lazy val suffix = fields(",", "\"id\"", ":", "\"")(Id(Mistral.CallIdLength, Word("\"", fields("}")(Gap(Between)))))

  private case object Between extends Position:
    def byte(b: Int): Option[Position] =
      if b == ']' then Some(End)
      else Option.when(multiple && b == ',')(entry)

  private case object End extends Position:
    override def closed = true
    override def canStop = true
    def byte(b: Int): Option[Position] = Option.when(space(b))(this)
