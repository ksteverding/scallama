package scallama.tokenizer

import templates.{Harmony, HarmonyTools}
import scala.collection.mutable.ArrayBuffer

/** One assistant response. Only the vocabulary ID selects a control. Header fields and
  * call bodies remain attached to this reader until their closing token arrives.
  */
private[tokenizer] final class HarmonyStream(syntax: HarmonyTools, tools: Seq[ujson.Value], controls: Map[Int, String]) extends FramedStream:
  import Harmony.*
  private enum State:
    case Header(author: Boolean)
    case Analysis, Commentary, Final, Between, Ignore, Finished
    case Function(name: String, code: Boolean, channel: String)

  private var state: State = State.Header(author = false) // the prompt supplied start + assistant
  private val depth = scallama.Preparation.depth
  private val offered = tools.flatMap(t => ChatTemplate.function(t).objOpt.flatMap(_.get("name")).flatMap(_.strOpt)).toSet
  private val held = new StringBuilder
  private val fields = ArrayBuffer.empty[(String, String)]
  private val fragments = TokenFragments()

  private def clear(): Unit =
    held.clear()
    fields.clear()

  private val formats = Set("json", "code")

  private def channelState(channel: String): State = channel match
    case "analysis" => State.Analysis
    case "commentary" => State.Commentary
    case "final" => State.Final
    case _ => State.Ignore

  /** The recipient alone makes a call: gpt-oss:20b now and then writes one in the analysis channel, without
    * `functions.` or without its format. A call of a function that was not offered is read too: the client answers
    * that it has none of that name, and the model goes on. A recipient in the final channel or without a name is
    * text of its channel. Dropped, each of these would leave an empty answer.
    */
  private def recipient(channel: String, to: String, format: String): State =
    val name = to.stripPrefix("functions.")
    val prefixed = name != to
    val wellFormed = name.nonEmpty && !name.exists(_.isWhitespace)
    val named = offered(name) || tools.nonEmpty && wellFormed
    val python = !prefixed && syntax.nativePython(name) && format != "json"
    // An offered built-in tool is called by its own name alone; code is for native Python alone.
    val other = prefixed && offered(name) && syntax.builtin(name) && format != "code" ||
      !prefixed && format == "code" && !python && syntax.recipientFirst && offered(name)
    val knownFormat = format.isEmpty || formats(format)
    if !knownFormat then State.Ignore
    else if named && !other && (channel == "analysis" || channel == "commentary") then
      State.Function(name, python, channel)
    else if name.isEmpty && prefixed then channelState(channel)
    else if wellFormed && channel == "final" then State.Final
    else State.Ignore

  private def channel(prefix: String, body: String): State =
    if prefix.isEmpty then body match
      case "analysis" => State.Analysis
      case "commentary" => State.Commentary
      case "final" => State.Final
      case _ =>
        val (name, tail) = body.span(_ != ' ')
        if tail.startsWith(" to=") then
          val to = tail.drop(4)
          val format = to.substring(to.lastIndexOf(' ') + 1)
          if formats(format) then recipient(name, to.dropRight(format.length + 1), format) else recipient(name, to, "")
        else State.Ignore
    else if prefix.startsWith("to=") then
      val (name, format) = body.span(_ != ' ')
      recipient(name, prefix.drop(3), format.stripPrefix(" "))
    else State.Ignore

  private def header(author: Boolean): State =
    def read(before: String, after: String): State =
      if author && !before.startsWith("assistant") then State.Ignore
      else
        val prefix = if author then before.drop("assistant".length) else before
        if author && prefix.nonEmpty && !prefix.head.isWhitespace then State.Ignore
        else channel(prefix.stripLeading(), after)
    fields.toVector match
      case Vector((before, Channel)) => read(before, held.result())
      case Vector((before, Channel), (after, Constrain)) if held.result() == "json" =>
        read(before, after.stripSuffix(" ") + " json")
      case _ => State.Ignore

  private def endCall(terminator: Option[String]): Seq[Piece] = state match
    case State.Function(name, code, channel) =>
      if terminator.contains(End) && channel == "analysis" then
        Option.when(held.nonEmpty)(Piece.Reasoning(held.result())).toSeq
      else
        val call = terminator.contains(Call)
        val arguments = if !call then None
          else if code then Some(ujson.Obj("code" -> held.result()))
          else BoundedJson.read(held.result(), depth).toOption.filter(_.objOpt.isDefined)
        arguments match
          case Some(args) => Seq(Piece.Calls(Seq(ToolCall(name, args))))
          // The model closed the call, but its arguments are no JSON object: the client sees them as written.
          case None if call => Seq(Piece.CallStart(name), Piece.Arguments(held.result()), Piece.CallEnd(false))
          case None => Seq(Piece.CallEnd(false))
    case _ => Nil

  private def ordinary(text: String): Seq[Piece] = state match
    case State.Final => Seq(Piece.Content(text))
    case State.Analysis => Seq(Piece.Reasoning(text))
    case State.Commentary => Seq(Piece.Commentary(text))
    case State.Header(_) | State.Function(_, _, _) =>
      held ++= text
      Nil
    case _ => Nil

  private def special(id: Int, text: String): Seq[Piece] =
    controls.get(id) match
      case _ if state == State.Finished => Nil
      case Some(tag @ (Call | Return | End | EndText)) =>
        val pieces = endCall(Some(tag))
        clear()
        state = if tag == Return || tag == EndText then State.Finished else State.Between
        pieces
      case Some(Start) if state == State.Between || state == State.Header(false) && fields.isEmpty && held.isEmpty =>
        clear()
        state = State.Header(author = true)
        Nil
      case Some(Body) => state match
        case State.Header(author) =>
          state = header(author)
          clear()
          Nil
        case _ => ordinary(text)
      case other => state match
        case State.Header(_) =>
          other match
            case Some(tag @ (Channel | Constrain)) =>
              fields += held.result() -> tag
              held.clear()
            case _ => state = State.Ignore
          Nil
        case _ => ordinary(text)

  def feed(chunk: SampledText): Seq[Piece] =
    val pieces = Vector.newBuilder[Piece]
    fragments.read(chunk)(text => { pieces ++= ordinary(text); () }, (id, text) => { pieces ++= special(id, text); () })
    pieces.result()

  def finish(stop: Option[Int]): Seq[Piece] =
    val pieces = Vector.newBuilder[Piece]
    fragments.flush(text => { pieces ++= ordinary(text); () })
    pieces ++= endCall(stop.flatMap(controls.get))
    state = State.Finished
    clear()
    pieces.result()
