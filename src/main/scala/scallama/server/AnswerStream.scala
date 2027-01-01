package scallama.server

import scallama.{CompletionRequest, CompletionResult, FinishReason, Prompt, Rejection, TokenLogProb}
import scallama.model.LensReading
import scallama.tokenizer.{BoundedJson, ResponseEvent, ResponseReader, SampledText, ToolChoice}
import java.io.IOException
import scala.collection.mutable.ArrayBuffer
import scala.util.control.NonFatal
import scala.collection.mutable

/** The streaming answer and its repeated-call retry, shared by the routes. */
private[server] object AnswerStream:
  /** The event writer for one protocol. `start` opens the answer. `piece` writes one piece of
    * it. `finish` or `fail` closes it. A writer that reads `logProbs` receives the log
    * probabilities of the tokens since it last read them.
    */
  private[server] trait StreamWriter:
    /** Whether a client can tell commentary from the text of the answer. */
    def commentaryApart: Boolean = false
    def useRetry(): Unit = ()
    def start(events: Events): Unit
    def piece(piece: ResponseEvent, events: Events, logProbs: => Seq[TokenLogProb] = Nil): Unit
    def finish(result: CompletionResult, reason: String, includeUsage: Boolean, events: Events, logProbs: => Seq[TokenLogProb] = Nil): Unit
    def fail(refusal: HttpError, events: Events): Unit

  /** A writer whose protocol has events of its own for a stream with nothing to say yet. */
  private[server] trait LiveWriter extends StreamWriter:
    def alive(events: Events): Unit

  /** A writer whose whole answer is the response it has collected at the end. */
  private[server] trait WholeWriter extends LiveWriter:
    def answer: Option[Either[HttpError, ujson.Obj]]

  private[server] trait Events:
    def apply(data: String): Unit
    /** Called while there is nothing to send: opens the stream, or keeps a silent one alive. */
    def alive(): Unit = ()
    def end(data: Seq[String]): Unit =
      scallama.WorkScope.check()
      data.foreach(apply)
    /** One event of a protocol that names its events, and the last event of an answer. */
    def event(name: String, data: String): Unit = apply(data)
    def endEvent(name: String, data: String): Unit = end(Seq(data))

  /** The exchange writer formats batches and publishes the successful terminal events. */
  private[server] def streamEvents(parsed: Parsed, makeReader: Prompt.Chat => ResponseReader, writer: StreamWriter, event: Events,
      again: Option[(SampledText => Unit) => Either[Rejection, CompletionResult]] = None,
      logProbs: () => Seq[TokenLogProb] = () => Nil, refuseBeforeStart: HttpError => Boolean = _ => false)(
      generate: (SampledText => Unit) => Either[Rejection, CompletionResult],
  ): Unit =
    var started = false
    def startOnce(): Unit =
      if !started then
        started = true
        writer.start(event)
    def failed(refusal: HttpError): Unit =
      if !refuseBeforeStart(refusal) then
        startOnce()
        writer.fail(refusal, event)
    /** The single ending of a stream, taken from the answer that is actually sent. */
    def conclude(answer: StreamOutput, result: CompletionResult, reason: String, trailing: => Seq[TokenLogProb] = logProbs()): Unit =
      // What the model wrote in place of the call has already gone out, either as content
      // or as the fragments of a call that never closed. The stream ends with the error, as
      // it does with any other failure. It does not end with a finish that looks like an
      // answer.
      if answer.lacksCall(result.finish) then failed(noCall(result.text))
      else
        startOnce()
        writer.finish(result, reason, parsed.includeUsage, event, trailing)
    // A client reads the text of an answer held to a schema as JSON.
    val bareAnswer = parsed.request.jsonAnswer.nonEmpty && !writer.commentaryApart
    def write(piece: ResponseEvent, logs: Seq[TokenLogProb]): Unit = piece match
      case ResponseEvent.Commentary(_) if bareAnswer => ()
      case _ =>
        startOnce()
        writer.piece(piece, event, logs)

    val output = StreamOutput(parsed.request, makeReader, write, logProbs)
    try
      generate(output.feed) match
        case Left(rejection) => failed(HttpError.of(rejection))
        case Right(result) =>
          val reason = output.finish(result)
          again match
            case Some(generateAgain) if output.repeated =>
              // A stop token can have a log probability but no text of its own.
              val trailing = logProbs()
              val without = IdenticalCall.withoutTools(parsed.request)
              // The retry is held back until its result is known. A model that writes its call
              // again with the tools out of view gets the held call back, not that call as text.
              val held = ArrayBuffer.empty[(ResponseEvent, Seq[TokenLogProb])]
              val answer = StreamOutput(without, makeReader, (piece, logs) => held += piece -> logs, logProbs)
              generateAgain(answer.feed) match
                case Left(rejection)  => failed(HttpError.of(rejection))
                case Right(retried) if IdenticalCall.writesCall(parsed.request, retried, makeReader) =>
                  conclude(output, result, output.release(), trailing)
                case Right(retried) =>
                  val reason = answer.finish(retried)
                  writer.useRetry()
                  held.foreach((piece, logs) => write(piece, logs))
                  conclude(answer, retried, reason)
            case _ => conclude(output, result, reason)
    catch
      case gone: IOException => throw gone
      case _: scallama.ResponseMemory.Exceeded => failed(HttpError.of(Rejection.ResponseSize))
      // An error that should not have happened must not end the stream silently either.
      case NonFatal(e) =>
        scallama.WorkScope.check()
        Console.err.println(s"request failed: $e")
        failed(HttpError.failure(e))

  private val unsent = new Events:
    def apply(data: String): Unit = ()

  /** The whole answer, as the writer of a stream has collected it at its end.
    *
    * @param generate answers the request, and answers it once more without tools if it only repeats a call.
    */
  private[server] def answer(writer: WholeWriter, request: CompletionRequest, makeReader: Prompt.Chat => ResponseReader)(
      generate: CompletionRequest => Either[Rejection, CompletionResult]): Either[HttpError, ujson.Obj] =
    def fed(asked: CompletionRequest)(feed: SampledText => Unit) =
      generate(asked).map { result => feed(result.sampled); result }
    streamEvents(Parsed(request, stream = false, includeUsage = true), makeReader, writer, unsent,
      Some(fed(IdenticalCall.withoutTools(request))))(fed(request))
    writer.answer.get

  /** Native tool envelopes go through the template's reader. Forced JSON tools and
    * explicit JSON responses arrive from the engine as the raw JSON value.
    */
  private[server] def nativeReader(request: CompletionRequest, makeReader: Prompt.Chat => ResponseReader): Option[ResponseReader] = request.prompt match
    case chat: Prompt.Chat if !request.bareJson => Some(makeReader(chat))
    case _ => None

  /** Runs one completion into a stream handover. Text goes to `feed` and log probabilities
    * go to `tokens`. The reader shows the client that a silent stream is alive.
    */
  private[server] def generate(ring: scallama.OutputHandover, events: Events, tokens: Seq[TokenLogProb] => Unit = _ => (),
      readings: (Seq[LensReading], String) => Unit = (_, _) => ())(
      run: CompletionRequest => Either[Rejection, CompletionResult])(request: CompletionRequest)(feed: SampledText => Unit): Either[Rejection, CompletionResult] =
    ring.reading({
      case scallama.ResponsePart.Text(batch, logs, rows) =>
        readings(rows, batch.text)
        tokens(logs)
        if batch.text.nonEmpty then feed(batch)
      case _: scallama.ResponsePart.Sound => throw IllegalStateException("sound in a text completion")
    }, () => events.alive())(run(request))

  private[server] def toolReader(request: CompletionRequest, reader: ResponseReader, stream: Boolean): ResponseReader =
    if request.constrainedNativeTools then
      reader.constrained(request.parallelToolCalls, request.jsonAnswer.nonEmpty)
    else if request.oneCall then reader.single
    else if stream then reader.streaming else reader

  /** Whether the request demands a call: `tool_choice` is `required` or names a function. */
  private def demandsCall(request: CompletionRequest): Boolean = request.prompt match
    case chat: Prompt.Chat => chat.tools.nonEmpty && chat.choice.demandsCall
    case _                 => false

  /** Whether the request allows no call, though its prompt can offer tools: `tool_choice` is `none`. */
  private[server] def barsCalls(request: CompletionRequest): Boolean = request.prompt match
    case chat: Prompt.Chat => chat.choice == ToolChoice.Never
    case _                 => false

  /** A turn that demands a native call can contain several calls, unless its grammar limits it to one. */
  private[server] def demandedCalls(request: CompletionRequest): Option[DemandedCalls] =
    request.prompt match
      case chat: Prompt.Chat if demandsCall(request) && !request.bareJson &&
          (!request.constrainedNativeTools || request.parallelToolCalls) =>
        val name = chat.choice match
          case ToolChoice.Function(n) => Some(n)
          case _                      => None
        Some(DemandedCalls(name, request.constrainedNativeTools))
      case _ => None

  private[server] case class FinishedCall(pieces: Vector[ResponseEvent], keep: Boolean)

  /** Releases each call as soon as its envelope closes. After a failed envelope, it keeps
    * the remaining calls in order until `finish` decides whether to include partial calls.
    */
  private[server] case class DemandedCalls(name: Option[String], constrained: Boolean, pending: Vector[ResponseEvent] = Vector.empty,
                                           deferred: Vector[FinishedCall] = Vector.empty, completed: Boolean = false):
    // Only the first header is in the prompt. A later call can have a different name.
    private def wanted = name.forall(n => pending.headOption.contains(ResponseEvent.CallStart(n)))

    def feed(piece: ResponseEvent, emit: ResponseEvent => Unit): DemandedCalls = piece match
      case ResponseEvent.CallStart(_) | ResponseEvent.Arguments(_) => copy(pending = pending :+ piece)
      case ResponseEvent.CallEnd(_) if !wanted => copy(pending = Vector.empty)
      case ResponseEvent.CallEnd(valid) => close(pending :+ piece, valid, emit)
      case ResponseEvent.Calls(found) =>
        val accepted = found.filter(call => name.forall(_ == call.name))
        if accepted.isEmpty then this
        else close(Vector(ResponseEvent.Calls(accepted)), valid = true, emit)
      case text =>
        emit(text)
        this

    private def close(pieces: Vector[ResponseEvent], valid: Boolean, emit: ResponseEvent => Unit): DemandedCalls =
      if valid && deferred.isEmpty then
        pieces.foreach(emit)
        copy(pending = Vector.empty, completed = true)
      else
        // A grammar covers the whole turn. Only an ordinary call can be discarded when the
        // model retries it successfully.
        val call = FinishedCall(pieces, keep = valid || constrained)
        copy(pending = Vector.empty, deferred = deferred :+ call, completed = completed || valid)

    def finish(reason: FinishReason, emit: ResponseEvent => Unit): Unit =
      val keepPartial = reason != FinishReason.Stop || !completed
      deferred.filter(call => call.keep || keepPartial).foreach(_.pieces.foreach(emit))
      if keepPartial && pending.nonEmpty && wanted then
        pending.foreach(emit)
        emit(ResponseEvent.CallEnd(false))

  private[server] def missingCall(request: CompletionRequest, reason: FinishReason, started: Boolean, valid: Boolean): Boolean =
    val expected = request.strictTool.nonEmpty || demandsCall(request) || request.constrainedNativeTools && started
    reason == FinishReason.Stop && expected && !valid

  /** A demanded or constrained call failed on a normal stop. The request itself was valid. */
  private[server] def noCall(text: String): HttpError =
    HttpError(500, "tool_call_missing", s"the model ended its answer without a valid tool call; it wrote: ${text.take(200)}")

  /** The pieces of one completion. It counts the calls, whether they are sent now or held back. */
  private[server] final class StreamOutput(request: CompletionRequest, makeReader: Prompt.Chat => ResponseReader,
      write: (ResponseEvent, Seq[TokenLogProb]) => Unit, logProbs: () => Seq[TokenLogProb] = () => Nil):
    private val reader = nativeReader(request, makeReader).map(r => toolReader(request, r, stream = true))
    private val forced = request.strictTool.map(_ => new StringBuilder)
    private val depth = BoundedJson.depth
    private val guard  = IdenticalCall.guarded(request)
    private val barred = barsCalls(request)
    private case class Held(piece: ResponseEvent, logs: Seq[TokenLogProb])
    private case class Calls(sent: Int = 0, said: Boolean = false, valid: Boolean = true, held: Vector[Held] = Vector.empty,
                             repeated: Boolean = false, demanded: Option[DemandedCalls] = demandedCalls(request))
    private var calls = Calls()

    /** Whether to try the turn again without tools. */
    def repeated: Boolean = calls.repeated
    /** Sends the original turn when it wins, including when the retry also calls a tool. */
    def release(): String =
      calls.held.foreach(part => write(part.piece, part.logs))
      if calls.valid && calls.sent > 0 then "tool_calls" else FinishReason.Stop.tag

    /** A held call still counts and still decides whether the calls are valid, so its finish reason is the same
      * whether its deltas go out now or once the whole answer is known.
      */
    private def sendPiece(piece: ResponseEvent, emit: Boolean): Unit =
      piece match
        case ResponseEvent.CallStart(_)   => calls = calls.copy(sent = calls.sent + 1)
        case ResponseEvent.CallEnd(false) => calls = calls.copy(valid = false)
        case ResponseEvent.Calls(found)   => calls = calls.copy(sent = calls.sent + found.length)
        case ResponseEvent.Content(text)  => calls = calls.copy(said = calls.said || !text.isBlank)
        case _                    => ()
      // A call's closing marker has no chat delta. Leave its entries for the next chunk.
      def logs = piece match
        case ResponseEvent.CallEnd(_) => Nil
        case _ => logProbs()
      if emit then write(piece, logs)
      else if guard.nonEmpty then calls = calls.copy(held = calls.held :+ Held(piece, logs))

    private def forward(piece: ResponseEvent): Unit = calls.demanded match
      case Some(state) =>
        val next = state.feed(piece, sendPiece(_, emit = true))
        calls = calls.copy(demanded = Some(next))
      case None => forwardUnfiltered(piece)

    private def forwardUnfiltered(piece: ResponseEvent): Unit = piece match
      // A retry replaces the prose too. Leading reasoning can still go out as it arrives.
      case ResponseEvent.Reasoning(_) => sendPiece(piece, emit = guard.isEmpty || calls.held.isEmpty)
      case ResponseEvent.Content(_) | ResponseEvent.Commentary(_) => sendPiece(piece, emit = guard.isEmpty)
      case _ => sendPiece(piece, emit = guard.isEmpty && !barred)

    // A refused request has no call. For an admitted request, the first argument fragment announces the call.
    private lazy val header = request.strictTool.foreach(name => forward(ResponseEvent.CallStart(name)))

    val feed: SampledText => Unit = reader.map(_.sink(forward)).getOrElse { chunk =>
      request.strictTool match
        case Some(_) =>
          header
          forced.foreach(_ ++= chunk.text)
          forward(ResponseEvent.Arguments(chunk.text))
        case None => forward(ResponseEvent.Content(chunk.text))
    }

    /** After `finish`: whether the request demanded a call and the model ended without a
      * complete one. A call that started under a pre-filled name and did not become one
      * counts as none.
      */
    def lacksCall(reason: FinishReason): Boolean =
      missingCall(request, reason, calls.sent > 0, calls.valid && calls.sent > 0)

    def finish(reason: FinishReason, stoppedBy: Option[Int] = None): String =
      finish(reason, _.finish(reason, stoppedBy))

    def finish(result: CompletionResult): String = finish(result.finish, _.finish(result))

    private def finish(reason: FinishReason, tail: ResponseReader => Seq[ResponseEvent]): String =
      reader.foreach(r => tail(r).foreach(forward))
      calls.demanded.foreach(_.finish(reason, sendPiece(_, emit = true)))
      forced.foreach { arguments =>
        if reason == FinishReason.Stop then
          calls = calls.copy(valid = BoundedJson.read(arguments.result(), depth).exists(_.objOpt.isDefined))
      }
      guard.foreach { guarded =>
        val repeat = calls.sent > 0 && calls.valid &&
          BoundedJson.atDepth(depth)(IdenticalCall.onlyRepeats(guarded, callPairs(calls.held.view.map(_.piece))))
        if repeat then calls = calls.copy(repeated = true)
        else release(): Unit
      }
      if barred then calls = Calls(repeated = calls.sent > 0 && !calls.said)
      val success = !calls.repeated && calls.valid && calls.sent > 0 && ((!request.constrainedNativeTools && forced.isEmpty) || reason == FinishReason.Stop)
      if success then "tool_calls" else reason.tag

  /** The calls a sequence of pieces writes, as names and argument JSON. One reading serves
    * whole answers and the held pieces of a stream.
    */
  private[server] def callPairs(pieces: Iterable[ResponseEvent]): Seq[(String, String)] =
    val calls = mutable.ArrayBuffer.empty[(String, StringBuilder)]
    pieces.foreach {
      case ResponseEvent.CallStart(name) => calls += name -> new StringBuilder
      case ResponseEvent.Arguments(text) => if calls.nonEmpty then calls.last._2 ++= text
      case ResponseEvent.Calls(found)    => found.foreach(c => calls += c.name -> new StringBuilder(c.argumentsJson))
      case _                     => ()
    }
    calls.toVector.map((name, arguments) => name -> arguments.result())
