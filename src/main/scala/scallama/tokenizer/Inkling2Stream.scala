package scallama.tokenizer

import templates.{Inkling2, Inkling2Tools}

/** Reads one response of Inkling 2: messages behind the model's role token, each of one kind
  * and closed by `<|end_message|>`, to the `<|content_model_end_sampling|>` that ends the
  * turn. Only sampled control tokens open or close a message; text that spells one stays text.
  *
  * @param oneCall whether the turn ends for the reader with its first call: what the model writes
  *                after it is dropped
  */
private[tokenizer] final class Inkling2Stream(tools: Seq[ujson.Value], controls: Map[Int, String], oneCall: Boolean = false) extends FramedStream:
  import Inkling2.*
  private enum Body:
    case Reasoning, Answer, Ignore

    /** A call of the tool `name`, whose message is read to its end: as JSON, or in a form the engine does not read. */
    case Call(name: String, json: Boolean)
  private enum State:
    /** Behind a message, where the model's role token opens the next. */
    case Between

    /** Behind the role token: the name of a tool, where the message is a call, to the token that says what it holds. */
    case Header
    case In(body: Body)
    case Finished

  private var state: State = State.Between // the model writes its own header
  private val held = new StringBuilder
  private val fragments = TokenFragments()

  /** A call of a function that was not offered is read too: the client answers that it has none of
    * that name, and the model goes on. Without tools a call is nothing a client could take.
    */
  private def holding(kind: String, name: String): Body = kind match
    case Text     => Body.Answer
    case Thinking => Body.Reasoning
    case InvokeJson | InvokeText if tools.nonEmpty && name.nonEmpty => Body.Call(name, json = kind == InvokeJson)
    case _        => Body.Ignore

  private def endMessage(complete: Boolean): Seq[Piece] = state match
    case State.In(Body.Call(name, json)) =>
      if !complete then Seq(Piece.CallEnd(false))
      else
        Option.when(json)(held.result()).flatMap(Inkling2Tools.read(_, name)) match
          // The model closed the call, but it is not in the format: the client sees it as written.
          case None       => Seq(Piece.CallStart(name), Piece.Arguments(held.result()), Piece.CallEnd(false))
          case Some(call) => Seq(Piece.Calls(Seq(call)))
    case _ => Nil

  private def ordinary(text: String): Seq[Piece] = state match
    case State.In(Body.Reasoning) => Seq(Piece.Reasoning(text))
    case State.In(Body.Answer)    => Seq(Piece.Content(text))
    case State.In(Body.Call(_, _)) | State.Header =>
      held ++= text
      Nil
    // Words that no header announced are an answer all the same. Blanks belong to it once words follow them.
    case State.Between =>
      held ++= text
      if text.isBlank then Nil
      else
        val words = held.result()
        held.clear()
        state = State.In(Body.Answer)
        Seq(Piece.Content(words))
    case State.In(Body.Ignore) | State.Finished => Nil

  private def special(id: Int, text: String): Seq[Piece] =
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
      // What a message holds, said without the model's role token before it.
      case Some(kind) if state == State.Between =>
        held.clear()
        state = State.In(holding(kind, ""))
        Nil
      // Within a message no other mark of the format is text of the client's.
      case Some(_) => Nil
      case None => state match
        case State.Header => Nil
        case _            => ordinary(text)

  def feed(chunk: SampledText): Seq[Piece] =
    val pieces = Vector.newBuilder[Piece]
    fragments.read(chunk)(text => { pieces ++= ordinary(text); () }, (id, text) => { pieces ++= special(id, text); () })
    pieces.result()

  def finish(stop: Option[Int]): Seq[Piece] =
    val pieces = Vector.newBuilder[Piece]
    fragments.flush(text => { pieces ++= ordinary(text); () })
    // The token that ends the turn is the vocabulary's end token: a call that it stopped is complete if it reads.
    pieces ++= endMessage(complete = stop.isDefined)
    state = State.Finished
    held.clear()
    pieces.result()
