package scallama.sampling

import scallama.tokenizer.Markers

/** A turn that is either an answer held to a schema or a native tool call. The token that opens
  * a call decides: the reader takes only that token for a call, so its spelling in ordinary
  * characters is no way into one, and an answer cannot hold the token. A thought may come first.
  *
  * @param call     the opening token and what may follow it, where a tool call is allowed
  * @param thoughts the markers of a thought, where the reader takes one out of the answer
  */
private[sampling] final class AnswerOrCall(answer: JsonGrammar, call: Option[AnswerOrCall.Call], thoughts: Option[Markers[String]]):
  import AnswerOrCall.{space, text}

  private val marks = thoughts.toSeq.flatMap(m => Seq(m.open, m.close))
  private val initials = marks.flatMap(_.headOption).mkString

  /** @param inThought whether the prompt has opened a thought already */
  def start(thinking: Boolean, inThought: Boolean): OutputState = thoughts match
    case Some(Markers(_, close)) if inThought => Thought("", close, 0)
    case _                                    => Start(answer.start, thoughts.filter(_ => thinking))

  /** A thought can begin with an ordinary byte or a special token. Once it has begun,
    * Thought consumes the rest of the opening, even across token boundaries. A byte that may
    * begin the answer too (`[` of an array and of `[THINK]`) belongs to the answer.
    */
  private final case class Start(json: JsonState, thought: Option[Markers[String]]) extends ByteState:
    def canStop: Boolean = false
    def closed: Boolean = false
    def byte(b: Int): Option[ByteState] = thought match
      case Some(Markers(open, close)) if b == open.head && json.byte(b).isEmpty => Some(Thought(open.tail, close, 0))
      case _ if space(b) => json.byte(b).map(next => copy(json = next))
      case Some(_) if call.isEmpty => None
      case _ => Answer(json, "").byte(b)
    override def special(bytes: Array[Byte]): Option[OutputState] =
      val marker = text(bytes)
      call.filter(_.opens == marker).map(_.after)
        .orElse(thought.collect { case Markers(open, close) if open.startsWith(marker) => Thought(open.drop(marker.length), close, 0) })
        .orElse(step(bytes))

  /** @param opening what is left of the marker that opens it
    * @param close   the marker that closes it
    * @param at      how much of that the last bytes spell
    */
  private final case class Thought(opening: String, close: String, at: Int) extends ByteState:
    def canStop: Boolean = false
    def closed: Boolean = false
    def byte(b: Int): Option[ByteState] =
      if opening.nonEmpty then Option.when(opening.head == b)(copy(opening = opening.tail))
      else
        val spelled = if close(at) == b then at + 1 else if close.head == b then 1 else 0
        Some(if spelled == close.length then Start(answer.start, thought = None) else copy(at = spelled))

  /** The reader would take a thought's marker out of the answer even inside a string, so its last
    * character has to be escaped there, which JSON always allows.
    */
  private final case class Answer(json: JsonState, marker: String) extends ByteState:
    def canStop: Boolean = json.complete
    def closed: Boolean = json.closed
    def byte(b: Int): Option[ByteState] =
      val first = initials.indexOf(b) >= 0
      val seen = if marker.nonEmpty || first then marker + b.toChar else ""
      if marks.contains(seen) then None
      else
        val pending = seen.nonEmpty && marks.exists(_.startsWith(seen))
        json.byte(b).map(Answer(_, if pending then seen else if first then b.toChar.toString else ""))
    override def special(bytes: Array[Byte]): Option[OutputState] = if call.exists(_.opens == text(bytes)) then None else step(bytes)

private[sampling] object AnswerOrCall:
  final case class Call(opens: String, after: OutputState)
  private def space(b: Int): Boolean = b == ' ' || b == '\t' || b == '\n' || b == '\r'
  private def text(bytes: Array[Byte]): String = String(bytes, java.nio.charset.StandardCharsets.UTF_8)
