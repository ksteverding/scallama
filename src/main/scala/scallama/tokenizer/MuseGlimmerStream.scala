package scallama.tokenizer

import templates.MuseGlimmer

/** Reads one Muse Glimmer response: recipient frames, `<|eom|>` message ends and `<|eot|>`
  * turn ends. Only sampled control tokens open or close a frame; text that spells one stays
  * text.
  *
  * @param oneCall whether the turn ends for the reader with its first call: what the model writes
  *                after it is dropped
  */
private[tokenizer] final class MuseGlimmerStream(tools: Seq[ujson.Value], controls: Map[Int, String], oneCall: Boolean = false) extends FramedStream:
  import MuseGlimmer.*
  private enum Body:
    case Self, User, Commentary, Ignore
    case Function(name: String)
  private enum State:
    case Header(author: Boolean)
    case In(body: Body)
    case Between, Finished

  private var state: State = State.Header(author = false) // the prompt already supplied start + assistant
  private val held = new StringBuilder

  private def clear(): Unit = held.clear()

  /** Reads a call of a function that was not offered as well. The client answers that it has no
    * function of that name, and the model continues. If the call were dropped, the answer would
    * be empty.
    */
  private def recipient(name: String): Body = name match
    case "self"       => Body.Self
    case "user"       => Body.User
    case "commentary" => Body.Commentary
    case other if tools.nonEmpty && other.nonEmpty && !other.exists(_.isWhitespace) => Body.Function(other)
    case _            => Body.Ignore

  private def header(author: Boolean, raw: String): State =
    def stripAssistant(text: String): Option[String] =
      if text.startsWith("assistant") && (text.length == "assistant".length || text("assistant".length).isWhitespace) then
        Some(text.drop("assistant".length))
      else None
    val after =
      if author then stripAssistant(raw)
      else
        val trimmed = raw.trim
        stripAssistant(trimmed).orElse(Some(trimmed))
    after match
      case Some(rest) =>
        val text = rest.trim
        // A message without a recipient is for the user, as in llama.cpp's reader.
        if text.isEmpty then State.In(Body.User)
        else if text.startsWith("to=") then State.In(recipient(text.drop(3)))
        else State.In(Body.Ignore)
      case None => State.In(Body.Ignore)

  private def endMessage(complete: Boolean): Seq[ResponseEvent] = state match
    case State.In(Body.Function(name)) =>
      if !complete then Seq(ResponseEvent.CallEnd(false))
      else
        templates.MuseGlimmerTools.parse(held.result(), tools) match
          // The model closed the call, but it is not in the format: the client sees it as written.
          case Nil   => Seq(ResponseEvent.CallStart(name), ResponseEvent.Arguments(held.result()), ResponseEvent.CallEnd(false))
          case calls => Seq(ResponseEvent.Calls(if oneCall then calls.take(1) else calls))
    case _ => Nil

  protected def ordinary(text: String): Seq[ResponseEvent] = state match
    case State.In(Body.Self)       => Seq(ResponseEvent.Reasoning(text))
    case State.In(Body.User)       => Seq(ResponseEvent.Content(text))
    case State.In(Body.Commentary) => Seq(ResponseEvent.Commentary(text))
    case State.In(Body.Function(_)) | State.Header(_) =>
      held ++= text
      Nil
    case _ => Nil

  protected def special(id: Int, text: String): Seq[ResponseEvent] =
    controls.get(id) match
      case _ if state == State.Finished => Nil
      case Some(tag @ (Eom | Eot)) =>
        val pieces = endMessage(complete = true)
        clear()
        state = if tag == Eot || oneCall && pieces.nonEmpty then State.Finished else State.Between
        pieces
      case Some(Start) if state == State.Between || (state == State.Header(false) && held.isEmpty) =>
        clear()
        state = State.Header(author = true)
        Nil
      case Some(Message) => state match
        case State.Header(author) =>
          state = header(author, held.result())
          clear()
          Nil
        case _ => ordinary(text)
      case _ => state match
        case State.Header(_) => Nil
        case _               => ordinary(text)

  def finish(stop: Option[Int]): Seq[ResponseEvent] =
    val pieces = Vector.newBuilder[ResponseEvent]
    fragments.flush(text => { pieces ++= ordinary(text); () })
    // The model ends a turn with `<|eot|>` or with the vocabulary's own end token.
    pieces ++= endMessage(complete = stop.isDefined)
    state = State.Finished
    clear()
    pieces.result()
