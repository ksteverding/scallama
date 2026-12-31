package scallama.tokenizer

import templates.{Inkling2, Inkling2Tools}

/** Reads one response of Inkling 2. The response has messages behind the model's role token,
  * each of one kind and closed by `<|end_message|>`, up to the `<|content_model_end_sampling|>`
  * that ends the turn. Only sampled control tokens open or close a message; text that spells
  * one stays text.
  *
  * @param oneCall whether the turn ends for the reader with its first call: what the model
  *                writes after it is dropped
  */
private[tokenizer] final class Inkling2Stream(tools: Seq[ujson.Value], controls: Map[Int, String], oneCall: Boolean = false) extends FramedStream:
  import Inkling2.*
  private enum Body:
    case Reasoning, Answer, Ignore

    /** A call of the tool `name`. Its message is read to the end, as JSON or in a form the engine
      * does not read.
      */
    case Call(name: String, json: Boolean)
  private enum State:
    /** After a message, where the model's role token opens the next one. */
    case Between

    /** After the role token: the name of a tool, when the message is a call, up to the token
      * that says what the message holds.
      */
    case Header
    case In(body: Body)
    case Finished

  private var state: State = State.Between // the model writes its own header
  private val held = new StringBuilder

  /** A call of a function that was not offered is read too. The client answers that it has none
    * of that name, and the model goes on. Without tools, a call is nothing a client could take.
    */
  private def holding(kind: String, name: String): Body = kind match
    case Text     => Body.Answer
    case Thinking => Body.Reasoning
    case InvokeJson | InvokeText if tools.nonEmpty && name.nonEmpty => Body.Call(name, json = kind == InvokeJson)
    case _        => Body.Ignore

  private def endMessage(complete: Boolean): Seq[ResponseEvent] = state match
    case State.In(Body.Call(name, json)) =>
      if !complete then Seq(ResponseEvent.CallEnd(false))
      else
        Option.when(json)(held.result()).flatMap(Inkling2Tools.read(_, name)) match
          // The model closed the call, but it is not in the format: the client sees it as written.
          case None       => Seq(ResponseEvent.CallStart(name), ResponseEvent.Arguments(held.result()), ResponseEvent.CallEnd(false))
          case Some(call) => Seq(ResponseEvent.Calls(Seq(call)))
    case _ => Nil

  protected def ordinary(text: String): Seq[ResponseEvent] = state match
    case State.In(Body.Reasoning) => Seq(ResponseEvent.Reasoning(text))
    case State.In(Body.Answer)    => Seq(ResponseEvent.Content(text))
    case State.In(Body.Call(_, _)) | State.Header =>
      held ++= text
      Nil
    // Words that no header announced are still an answer. Blanks belong to the answer once words follow them.
    case State.Between =>
      held ++= text
      if text.isBlank then Nil
      else
        val words = held.result()
        held.clear()
        state = State.In(Body.Answer)
        Seq(ResponseEvent.Content(words))
    case State.In(Body.Ignore) | State.Finished => Nil

  protected def special(id: Int, text: String): Seq[ResponseEvent] =
    controls.get(id) match
      case _ if state == State.Finished => Nil
      case Some(tag @ (EndMessage | EndTurn)) =>
        val pieces = endMessage(complete = true)
        held.clear()
        state = if tag == EndTurn || oneCall && pieces.nonEmpty then State.Finished else State.Between
        pieces
      // A message that was not closed ends where the next one begins.
      case Some(Model) =>
        val pieces = endMessage(complete = true)
        held.clear()
        state = if oneCall && pieces.nonEmpty then State.Finished else State.Header
        pieces
      case Some(kind) if state == State.Header =>
        state = State.In(holding(kind, held.result().trim))
        held.clear()
        Nil
      // A kind token that says what a message holds, with no role token before it.
      case Some(kind) if state == State.Between =>
        held.clear()
        state = State.In(holding(kind, ""))
        Nil
      // Inside a message, no other mark of the format is text shown to the client.
      case Some(_) => Nil
      case None => state match
        case State.Header => Nil
        case _            => ordinary(text)

  def finish(stop: Option[Int]): Seq[ResponseEvent] =
    val pieces = Vector.newBuilder[ResponseEvent]
    fragments.flush(text => { pieces ++= ordinary(text); () })
    // The token that ends the turn is the vocabulary's end token. A call that it stopped is
    // complete if it reads.
    pieces ++= endMessage(complete = stop.isDefined)
    state = State.Finished
    held.clear()
    pieces.result()
