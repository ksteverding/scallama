package scallama.server

import com.sun.net.httpserver.{HttpExchange, HttpServer}
import scallama.{CompletionRequest, CompletionResult, Engine, FinishReason, Prompt, Rejection, TokenLogProb}
import scallama.tokenizer.{BoundedJson, Piece, ResponseReader, SampledText, ToolChoice}
import java.io.IOException
import java.net.InetSocketAddress
import java.util.UUID
import java.util.concurrent.Executors
import scala.util.control.NonFatal

/** An HTTP server speaking the OpenAI chat-completions protocol for a model and its optional embedding encoder.
  *
  * Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`,
  * `POST /v1/embeddings`, `POST /api/embed`, `POST /v1/audio/speech`, `POST /v1/systemone` (decision models),
  * and for monitoring `GET /stats` (JSON summary) and `GET /metrics` (Prometheus text format).
  * Each connection is handled on a virtual thread; the engine schedules the actual work.
  *
  * Chat answers are split into `content`, `reasoning_content` and `tool_calls`.
  */
final class OpenAiServer(engine: Engine, where: InetSocketAddress, @scala.annotation.unroll encoder: Option[Engine] = None) extends AutoCloseable:
  import OpenAiServer.*

  private val routes = OpenAiRoutes(engine, encoder, HttpIngress(engine.servingLimits), engine.workQueue)
  // The address is the one the caller resolved: the listener binds it without a name lookup.
  private val http = listener(where)
  http.setExecutor(Executors.newVirtualThreadPerTaskExecutor())
  http.createContext("/", ex => route(ex))

  private def route(ex: HttpExchange): Unit = routes.route(ex)
  def start(): Unit =
    Console.err.println(s"Serving limits ${engine.servingLimits.report}")
    http.start()
  def address: InetSocketAddress = http.getAddress
  def close(): Unit = http.stop(0)

object OpenAiServer:
  private[server] def now(): Int = (System.currentTimeMillis() / 1000).toInt

  /** The JDK's server sends a response in two writes, head and body, and by default leaves
    * Nagle's algorithm on: on a connection that a client keeps open, the body then waits
    * for the client's delayed acknowledgement of the head, 40 ms on Linux for every request.
    * The JDK reads this property once, when its first server is made; a value the user set
    * is left alone.
    */
  private[server] val NoDelay = "sun.net.httpserver.nodelay"

  private[server] def listener(address: InetSocketAddress): HttpServer =
    if Option(System.getProperty(NoDelay)).isEmpty then System.setProperty(NoDelay, "true"): Unit
    HttpServer.create(address, 64)

  private[server] trait Events:
    def apply(data: String): Unit
    def end(data: Seq[String]): Unit =
      scallama.WorkScope.check()
      data.foreach(apply)
    def finish(chunk: String, reply: Reply, usage: Option[ujson.Obj]): Unit =
      val extra = usage.map { counts =>
        val last = reply.envelope(reply.chunkKind, Nil)
        last("usage") = counts
        last.render()
      }
      end(Vector(chunk) ++ extra :+ "[DONE]")

  /** The exchange writer formats batches and publishes the successful terminal events. */
  private[server] def streamEvents(parsed: Parsed, reply: Reply, makeReader: Prompt.Chat => ResponseReader, event: Events,
      again: Option[(SampledText => Unit) => Either[Rejection, CompletionResult]] = None,
      logProbs: () => Seq[TokenLogProb] = () => Nil, refuseBeforeStart: Refusal => Boolean = _ => false)(
      generate: (SampledText => Unit) => Either[Rejection, CompletionResult],
  ): Unit =
    lazy val greeting: Unit =
      if reply.chat then event(reply.chunk(ujson.Obj("role" -> "assistant", "content" -> ""), "", ujson.Null).render())
    def chunk(delta: ujson.Obj, text: String, finish: ujson.Value): String =
      val lp = if reply.chat then logProbs() else Nil
      reply.chunk(delta, text, finish, Option.when(lp.nonEmpty)(LogProbsJson.content(lp))).render()

    def send(delta: ujson.Obj, text: String): Unit =
      greeting
      event(chunk(delta, text, ujson.Null))

    val output = StreamOutput(parsed.request, makeReader, send)
    def failed(refusal: Refusal): Unit =
      if !refuseBeforeStart(refusal) then { greeting; event.end(Seq(refusal.json().render())) }

    /** The one ending of a stream, from the answer that is actually sent. */
    def conclude(answer: StreamOutput, result: CompletionResult, reason: String): Unit =
      // What the model wrote in place of the call has gone out already, as content or as
      // the fragments of a call that never closed: the stream ends with the error, as with
      // any other failure, and not with a finish that looks like an answer.
      if answer.lacksCall(result.finish) then failed(noCall(result.text))
      else
        greeting
        event.finish(chunk(ujson.Obj(), "", reason), reply, Option.when(parsed.includeUsage)(usage(result)))
    try
      generate(output.feed) match
        case Left(rejection) => failed(Refusal.of(rejection))
        case Right(result) =>
          val reason = output.finish(result)
          again match
            case Some(generateAgain) if output.repeated =>
              // the first attempt's call was held back and never sent, so the log probabilities of its tokens are dropped with it
              logProbs(): Unit
              val without = IdenticalCall.withoutTools(parsed.request)
              // The retry is held until it is known: a model that writes its call again with the
              // tools out of view gets the held call back, not that call as text.
              val written = Vector.newBuilder[String]
              val answer = StreamOutput(without, makeReader, (delta, text) => written += chunk(delta, text, ujson.Null))
              generateAgain(answer.feed) match
                case Left(rejection)  => failed(Refusal.of(rejection))
                case Right(retried) if IdenticalCall.writesCall(parsed.request, retried, makeReader) =>
                  conclude(output, result, output.release())
                case Right(retried) =>
                  val reason = answer.finish(retried)
                  written.result().foreach { line => greeting; event(line) }
                  conclude(answer, retried, reason)
            case _ => conclude(output, result, reason)
    catch
      case gone: IOException => throw gone
      // Nor does an error that should not have happened end the stream without a word.
      case NonFatal(e) =>
        scallama.WorkScope.check()
        Console.err.println(s"request failed: $e")
        failed(Refusal.failure(e))

  /** What the responses to one request have in common. */
  private[server] final class Reply(model: String, val chat: Boolean):
    private val id      = (if chat then "chatcmpl-" else "cmpl-") + UUID.randomUUID().toString.replace("-", "")
    private val created = now()
    val kind: String      = if chat then "chat.completion" else "text_completion"
    val chunkKind: String = if chat then "chat.completion.chunk" else kind

    def envelope(objectType: String, choices: Seq[ujson.Obj]): ujson.Obj =
      ujson.Obj("id" -> id, "object" -> objectType, "created" -> created, "model" -> model, "choices" -> choices)

    /** A piece of a streamed answer: a chat delta, or text for a plain completion. */
    def chunk(delta: ujson.Obj, text: String, finish: ujson.Value, logprobs: Option[ujson.Obj] = None): ujson.Obj =
      val choice = ujson.Obj("index" -> 0, "finish_reason" -> finish)
      if chat then choice("delta") = delta else choice("text") = text
      logprobs.foreach(lp => if chat then choice("logprobs") = lp)
      envelope(chunkKind, Seq(choice))

  /** Native tool envelopes go through the template's reader. Forced JSON tools and
    * explicit JSON responses come from the engine as the raw JSON value.
    */
  private def nativeReader(request: CompletionRequest, makeReader: Prompt.Chat => ResponseReader): Option[ResponseReader] = request.prompt match
    case chat: Prompt.Chat if request.grammar.isEmpty && request.strictTool.isEmpty => Some(makeReader(chat))
    case _ => None

  private def toolReader(request: CompletionRequest, reader: ResponseReader, stream: Boolean): ResponseReader =
    if request.constrainedNativeTools then
      if request.parallelToolCalls then reader.parallel else reader.automatic
    else if stream then reader.streaming else reader

  /** Whether the request demands a call: `tool_choice` is `required` or names a function. */
  private def demandsCall(request: CompletionRequest): Boolean = request.prompt match
    case chat: Prompt.Chat => chat.tools.nonEmpty && chat.choice != ToolChoice.Auto
    case _                 => false

  /** A demanded native turn can contain several calls unless its grammar limits it to one. */
  private def demandedCalls(request: CompletionRequest): Option[DemandedCalls] =
    Option.when(demandsCall(request) && request.grammar.isEmpty && request.strictTool.isEmpty &&
      (!request.constrainedNativeTools || request.parallelToolCalls))(DemandedCalls())

  private case class FinishedCall(pieces: Vector[Piece], valid: Boolean)

  /** Release each call as soon as its envelope closes. After a failed envelope, keep the
    * remaining calls in order until the finish decides whether to include partial calls.
    */
  private case class DemandedCalls(pending: Vector[Piece] = Vector.empty, deferred: Vector[FinishedCall] = Vector.empty, completed: Boolean = false):
    def feed(piece: Piece, emit: Piece => Unit): DemandedCalls = piece match
      case Piece.CallStart(_) | Piece.Arguments(_) => copy(pending = pending :+ piece)
      case Piece.CallEnd(valid) => close(FinishedCall(pending :+ piece, valid), emit)
      case Piece.Calls(found) => close(FinishedCall(Vector(piece), found.nonEmpty), emit)
      case text =>
        emit(text)
        this

    private def close(call: FinishedCall, emit: Piece => Unit): DemandedCalls =
      if call.valid && deferred.isEmpty then
        call.pieces.foreach(emit)
        copy(pending = Vector.empty, completed = true)
      else copy(pending = Vector.empty, deferred = deferred :+ call, completed = completed || call.valid)

    def finish(reason: FinishReason, emit: Piece => Unit): Unit =
      val keepPartial = reason != FinishReason.Stop || !completed
      deferred.filter(call => call.valid || keepPartial).foreach(_.pieces.foreach(emit))
      if keepPartial && pending.nonEmpty then
        pending.foreach(emit)
        emit(Piece.CallEnd(false))

  private def missingCall(request: CompletionRequest, reason: FinishReason, hasCall: Boolean): Boolean =
    reason == FinishReason.Stop && (request.strictTool.nonEmpty || demandsCall(request)) && !hasCall

  /** The answer to a request that demanded a call and got none: the model ended its text
    * itself without one. The request was a valid one, so the failure is the server's.
    */
  private def noCall(text: String): Refusal =
    Refusal(500, "tool_call_missing", s"tool_choice demanded a tool call and the model ended its answer without one; it wrote: ${text.take(200)}")

  /** The choice of a whole answer, or the reason why there is none: a demanded call that the
    * model did not make. An answer cut by a limit stays an answer, with `length` as its reason.
    * On a normal stop the choice's finish reason records whether its reader found a whole call.
    */
  private[server] def answered(request: CompletionRequest, result: CompletionResult, makeReader: Prompt.Chat => ResponseReader): Either[Refusal, ujson.Obj] =
    val choice = answerChoice(request, result, makeReader)
    val missing = missingCall(request, result.finish, choice("finish_reason").str == "tool_calls")
    Either.cond(!missing, choice, noCall(result.text))

  /** A whole answer that only repeats calls already answered this round cannot carry the
    * answer forward, so it is generated again without tools. The retry stands as it is, even
    * if odd; there is no second retry, and a rejection of the retry is a refusal.
    */
  private[server] def recovered(request: CompletionRequest, result: CompletionResult, makeReader: Prompt.Chat => ResponseReader,
      again: CompletionRequest => Either[Rejection, CompletionResult]): Either[Rejection, (CompletionRequest, CompletionResult)] =
    IdenticalCall.guarded(request) match
      case Some(guard) if {
        val choice = answerChoice(request, result, makeReader)
        choice("finish_reason").str == "tool_calls" && IdenticalCall.onlyRepeats(guard, IdenticalCall.choiceCalls(choice))
      } =>
        val without = IdenticalCall.withoutTools(request)
        // A model that writes its call again with the tools out of view would hand the client
        // that call as text: the repeated call goes back instead, for the client's own loop guard.
        again(without).map(generated => if IdenticalCall.writesCall(request, generated, makeReader) then (request, result) else (without, generated))
      case _ => Right((request, result))

  private[server] def answerChoice(request: CompletionRequest, result: CompletionResult, makeReader: Prompt.Chat => ResponseReader): ujson.Obj =
    val choice = ujson.Obj("index" -> 0, "finish_reason" -> result.finish.tag)
    request.prompt match
      case _: Prompt.Raw => choice("text") = result.text
      case prompt: Prompt.Chat =>
        val message = ujson.Obj("role" -> "assistant", "content" -> ujson.Null)
        request.strictTool match
          case Some(name) =>
            message("tool_calls") = ujson.Arr(toolCallJson(name, result.text))
            if result.finish == FinishReason.Stop && BoundedJson.generated(result.text).exists(_.objOpt.isDefined) then choice("finish_reason") = "tool_calls"
          case None if request.grammar.nonEmpty => message("content") = result.text
          case None =>
            val reader    = toolReader(request, makeReader(prompt), stream = true)
            val sampled   = reader.replay(result)
            val pieces    = demandedCalls(request).fold(sampled) { calls =>
              val accepted = Vector.newBuilder[Piece]
              def emit(piece: Piece): Unit = accepted += piece: Unit
              sampled.foldLeft(calls)((state, piece) => state.feed(piece, emit)).finish(result.finish, emit)
              accepted.result()
            }
            val content   = pieces.collect { case Piece.Content(text) => text }.mkString
            val reasoning = pieces.collect { case Piece.Reasoning(text) => text }.mkString
            val commentary = pieces.collect { case Piece.Commentary(text) => text }.mkString
            if commentary.nonEmpty then message("commentary") = commentary
            val calls     = messageCalls(pieces)
            if content.nonEmpty || calls.isEmpty then message("content") = content
            if reasoning.nonEmpty then message("reasoning_content") = reasoning
            if calls.nonEmpty then
              message("tool_calls") = calls
              if !pieces.contains(Piece.CallEnd(false)) && (!request.constrainedNativeTools || result.finish == FinishReason.Stop) then
                choice("finish_reason") = "tool_calls"
        choice("message") = message
        // Includes reasoning tokens: log-prob entries follow generation order.
        if request.logProbs.isDefined then choice("logprobs") = LogProbsJson.content(result.logProbs)
    choice

  private def toolCallJson(name: String, arguments: String): ujson.Obj = ujson.Obj(
    "id"       -> s"call_${UUID.randomUUID().toString.replace("-", "").take(24)}",
    "type"     -> "function",
    "function" -> ujson.Obj("name" -> name, "arguments" -> arguments),
  )

  /** The calls a sequence of pieces writes, as names and argument JSON. One reading serves
    * whole answers, the held pieces of a stream and the deltas sent to a client.
    */
  private def callPairs(pieces: Seq[Piece]): Seq[(String, String)] =
    val calls = scala.collection.mutable.ArrayBuffer.empty[(String, StringBuilder)]
    pieces.foreach {
      case Piece.CallStart(name) => calls += name -> new StringBuilder
      case Piece.Arguments(text) => if calls.nonEmpty then calls.last._2 ++= text
      case Piece.Calls(found)    => found.foreach(c => calls += c.name -> new StringBuilder(c.argumentsJson))
      case _                     => ()
    }
    calls.toVector.map((name, arguments) => name -> arguments.result())

  private def messageCalls(pieces: Seq[Piece]): Seq[ujson.Obj] =
    callPairs(pieces).map((name, arguments) => toolCallJson(name, arguments))

  /** The OpenAI deltas for one completion. Each call keeps the index of its first delta. */
  private[server] final class StreamOutput(request: CompletionRequest, makeReader: Prompt.Chat => ResponseReader, send: (ujson.Obj, String) => Unit):
    private val reader = nativeReader(request, makeReader).map(r => toolReader(request, r, stream = true))
    private val forced = request.strictTool.map(_ => new StringBuilder)
    private val depth = BoundedJson.depth
    private val guard  = IdenticalCall.guarded(request)
    private case class Calls(sent: Int = 0, valid: Boolean = true, held: Seq[Piece] = Nil, repeated: Boolean = false,
                             demanded: Option[DemandedCalls] = demandedCalls(request), withheld: Seq[Piece] = Nil)
    private var calls = Calls()

    def repeated: Boolean = calls.repeated
    /** Sends the repeated call that was held back after all; its finish reason. */
    def release(): String =
      val back = calls.withheld
      calls = Calls()
      back.foreach(piece => sendPiece(piece, emit = true))
      if calls.valid && calls.sent > 0 then "tool_calls" else FinishReason.Stop.tag

    /** A held call still advances the index and validity, so its finish reason is the same
      * whether its deltas go out now or once the whole answer is known.
      */
    private def sendPiece(piece: Piece, emit: Boolean): Unit = piece match
      case Piece.Content(text)   => if emit then send(ujson.Obj("content" -> text), text)
      case Piece.Reasoning(text) => if emit then send(ujson.Obj("reasoning_content" -> text), "")
      case Piece.Commentary(text) => if emit then send(ujson.Obj("commentary" -> text), "")
      case Piece.CallStart(name) =>
        val call = toolCallJson(name, "")
        call("index") = calls.sent
        calls = calls.copy(sent = calls.sent + 1)
        if emit then send(ujson.Obj("tool_calls" -> ujson.Arr(call)), "")
      case Piece.Arguments(text) =>
        val delta = ujson.Obj("index" -> (calls.sent - 1), "function" -> ujson.Obj("arguments" -> text))
        if emit then send(ujson.Obj("tool_calls" -> ujson.Arr(delta)), "")
      case Piece.CallEnd(false) => calls = calls.copy(valid = false)
      case Piece.CallEnd(true)  => ()
      case Piece.Calls(found) =>
        val deltas = found.zipWithIndex.map { (call, i) =>
          val delta = toolCallJson(call.name, call.argumentsJson)
          delta("index") = calls.sent + i
          delta
        }
        calls = calls.copy(sent = calls.sent + found.length)
        if emit then send(ujson.Obj("tool_calls" -> deltas), "")

    private def forward(piece: Piece): Unit = calls.demanded match
      case Some(state) =>
        val next = state.feed(piece, sendPiece(_, emit = true))
        calls = calls.copy(demanded = Some(next))
      case None => forwardUnfiltered(piece)

    private def forwardUnfiltered(piece: Piece): Unit = piece match
      case Piece.Content(_) | Piece.Reasoning(_) | Piece.Commentary(_) => sendPiece(piece, emit = true)
      case call if guard.isEmpty                 => sendPiece(call, emit = true)
      case call =>
        calls = calls.copy(held = calls.held :+ call)
        sendPiece(call, emit = false)

    // A refused request has no call. The first argument fragment announces an admitted one.
    private lazy val header = request.strictTool.foreach(name => forward(Piece.CallStart(name)))

    val feed: SampledText => Unit = reader.map(_.sink(forward)).getOrElse { chunk =>
      request.strictTool match
        case Some(_) =>
          header
          forced.foreach(_ ++= chunk.text)
          forward(Piece.Arguments(chunk.text))
        case None => forward(Piece.Content(chunk.text))
    }

    /** After `finish`: whether the request demanded a call and the model ended without a
      * whole one. A call that began under a pre-filled name and did not become one counts as none.
      */
    def lacksCall(reason: FinishReason): Boolean =
      missingCall(request, reason, calls.valid && calls.sent > 0)

    def finish(reason: FinishReason, stoppedBy: Option[Int] = None): String =
      finish(reason, _.finish(reason, stoppedBy))

    def finish(result: CompletionResult): String = finish(result.finish, _.finish(result))

    private def finish(reason: FinishReason, tail: ResponseReader => Seq[Piece]): String =
      reader.foreach(r => tail(r).foreach(forward))
      calls.demanded.foreach(_.finish(reason, sendPiece(_, emit = true)))
      forced.foreach { arguments =>
        if reason == FinishReason.Stop then
          calls = calls.copy(valid = BoundedJson.read(arguments.result(), depth).exists(_.objOpt.isDefined))
      }
      guard.foreach { guarded =>
        val held = calls.held
        val repeat = calls.valid && BoundedJson.atDepth(depth)(IdenticalCall.onlyRepeats(guarded, callPairs(held)))
        // Holding advanced the counters; replay the pieces from a fresh state so the
        // released deltas get the indexes an unheld stream would have given them.
        calls = Calls().copy(repeated = repeat, withheld = if repeat then held else Nil)
        if !repeat then held.foreach(piece => sendPiece(piece, emit = true))
      }
      val success = calls.valid && calls.sent > 0 && ((!request.constrainedNativeTools && forced.isEmpty) || reason == FinishReason.Stop)
      if success then "tool_calls" else reason.tag

  private[server] def usage(r: CompletionResult): ujson.Obj = ujson.Obj(
    "prompt_tokens"         -> r.promptTokens,
    "completion_tokens"     -> r.completionTokens,
    "total_tokens"          -> (r.promptTokens + r.completionTokens),
    "prompt_tokens_details" -> ujson.Obj("cached_tokens" -> r.cachedTokens),
  )

  private[server] def timings(r: CompletionResult): ujson.Obj = ujson.Obj(
    "queue_ms"          -> r.queueMillis,
    "prompt_ms"         -> r.promptMillis,
    "first_token_ms"    -> r.firstTokenMillis,
    "generation_ms"     -> r.generationMillis,
    "tokens_per_second" -> r.tokensPerSecond,
  )
