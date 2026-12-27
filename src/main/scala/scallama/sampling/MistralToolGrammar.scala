package scallama.sampling

import java.nio.charset.StandardCharsets.UTF_8

/** Mistral's calls: `[TOOL_CALLS]name[ARGS]{…}`, with no closing marker. */
private[sampling] object MistralToolGrammar:
  val opening = "[TOOL_CALLS]"
  private val arguments = "[ARGS]"
  private val think = "[THINK]"
  private val endThink = "[/THINK]"
  val markers: Seq[String] = Seq(opening, arguments, think, endThink)

  def start(choices: Map[String, JsonGrammar], multiple: Boolean, required: Boolean, tokenOnly: Boolean): OutputState =
    val after = header(choices)
    // The prompt of a required call ends with the opening marker; an automatic choice starts empty.
    val call = if multiple then RepeatedCalls(after, opening, after, tokenOnly) else after
    if required then call else Text(call, "", tokenOnly)

  def afterOpening(choices: Map[String, JsonGrammar]): ByteState = header(choices)

  private def header(choices: Map[String, JsonGrammar]): Header =
    Header(choices.iterator.map((name, grammar) => (name.getBytes(UTF_8) ++ arguments.getBytes(UTF_8), grammar)).toVector, 0)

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
      if prefix.isEmpty && b != '[' then Some(this)
      else
        val seen = prefix + b.toChar
        if !tokenOnly && !thinking && seen == opening then Some(call)
        else if seen == think || seen == endThink then Some(copy(prefix = "", thinking = seen == think))
        else if (!tokenOnly && opening.startsWith(seen)) || think.startsWith(seen) || endThink.startsWith(seen) then Some(copy(prefix = seen))
        else if b == '[' then Some(copy(prefix = "["))
        else Some(copy(prefix = ""))

  private final case class Header(candidates: Vector[(Array[Byte], JsonGrammar)], at: Int) extends Position:
    def byte(b: Int): Option[Position] =
      val complete = candidates.collectFirst { case (bytes, grammar) if bytes.length == at + 1 && (bytes(at) & 255) == b => grammar }
      complete match
        case Some(grammar) => Some(Args(grammar.start))
        case None =>
          val kept = candidates.filter { case (bytes, _) => at < bytes.length && (bytes(at) & 255) == b }
          Option.when(kept.nonEmpty)(Header(kept, at + 1))

  private final case class Args(json: JsonState, opened: Boolean = false) extends Position:
    override def canStop = json.complete
    override def closed = json.closed
    // A Scala caller's schema may admit scalars too. A tool call must still open an object.
    def byte(b: Int) =
      if opened || b == '{' then json.byte(b).map(Args(_, opened = true))
      else if b == ' ' || b == '\t' || b == '\r' || b == '\n' then json.byte(b).map(Args(_))
      else None
