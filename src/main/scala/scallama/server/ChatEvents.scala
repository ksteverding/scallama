package scallama.server

import scallama.{CompletionRequest, CompletionResult, FinishReason, Prompt, Rejection, TokenLogProb}
import scallama.model.LensReading
import scallama.tokenizer.{BoundedJson, ResponseEvent, ResponseReader, SampledText}
import java.util.UUID

/** The OpenAI chat-completions events and whole-answer choices. */
private[server] object ChatEvents:
  /** What the responses to one request have in common. */
  private[server] final class Reply(model: String, val chat: Boolean):
    private val id      = (if chat then "chatcmpl-" else "cmpl-") + UUID.randomUUID().toString.replace("-", "")
    private val created = OpenAiServer.now()
    val kind: String      = if chat then "chat.completion" else "text_completion"
    val chunkKind: String = if chat then "chat.completion.chunk" else kind

    def envelope(objectType: String, choices: Seq[ujson.Obj]): ujson.Obj =
      ujson.Obj("id" -> id, "object" -> objectType, "created" -> created, "model" -> model, "choices" -> choices)

    /** A piece of a streamed answer: a chat delta, or text for a plain completion. */
    def chunk(delta: ujson.Obj, text: String, finish: ujson.Value, logprobs: Option[ujson.Obj] = None, lens: Option[ujson.Obj] = None): ujson.Obj =
      val choice = ujson.Obj("index" -> 0, "finish_reason" -> finish)
      if chat then choice("delta") = delta else choice("text") = text
      logprobs.foreach(lp => if chat then choice("logprobs") = lp)
      lens.foreach(choice("lens") = _)
      envelope(chunkKind, Seq(choice))

  /** The deltas of one answer, and their call indexes. */
  private[server] final class DeltaSink:
    private var sent = 0

    def write(piece: ResponseEvent, sink: (ujson.Obj, String) => Unit): Unit = piece match
      case ResponseEvent.Content(text)   => sink(ujson.Obj("content" -> text), text)
      case ResponseEvent.Reasoning(text) => sink(ujson.Obj("reasoning_content" -> text), "")
      case ResponseEvent.Commentary(text) => sink(ujson.Obj("commentary" -> text), "")
      case ResponseEvent.CallStart(name) =>
        val call = toolCallJson(name, "")
        call("index") = sent
        sent += 1
        sink(ujson.Obj("tool_calls" -> ujson.Arr(call)), "")
      case ResponseEvent.Arguments(text) =>
        val delta = ujson.Obj("index" -> (sent - 1), "function" -> ujson.Obj("arguments" -> text))
        sink(ujson.Obj("tool_calls" -> ujson.Arr(delta)), "")
      case ResponseEvent.CallEnd(_) => ()
      case ResponseEvent.Calls(found) =>
        val deltas = found.zipWithIndex.map { (call, i) =>
          val delta = toolCallJson(call.name, call.argumentsJson)
          delta("index") = sent + i
          delta
        }
        sent += found.length
        sink(ujson.Obj("tool_calls" -> ujson.Arr.from(deltas)), "")

  /** The chat-completions SSE writer. `lens` puts what a lens has read into the shape of the answer, which
    * takes the model's tokenizer. A generated stream also sends readings with their text.
    */
  private[server] final class Writer(reply: Reply, lens: LensReading => Option[ujson.Obj] = _ => None,
      content: Option[StringBuilder] = None, live: Option[LensDeltas] = None) extends AnswerStream.LiveWriter:
    override def commentaryApart: Boolean = true
    override def useRetry(): Unit = live.foreach(_.useRetry())
    private val sink = DeltaSink()
    private var started = false

    private def chunk(delta: ujson.Obj, text: String, finish: ujson.Value, logProbs: Seq[TokenLogProb], read: Option[ujson.Obj]): String =
      reply.chunk(delta, text, finish, Option.when(logProbs.nonEmpty)(LogProbsJson.content(logProbs)), read).render()

    def start(events: AnswerStream.Events): Unit = if !started then
      started = true
      if reply.chat then events(reply.chunk(ujson.Obj("role" -> "assistant", "content" -> ""), "", ujson.Null).render())

    /** An empty delta: Qwen Code gives up a stream of comments alone after four minutes. */
    def alive(events: AnswerStream.Events): Unit =
      start(events)
      events(reply.chunk(ujson.Obj(), "", ujson.Null).render())

    def piece(piece: ResponseEvent, events: AnswerStream.Events, logProbs: => Seq[TokenLogProb] = Nil): Unit =
      sink.write(piece, (delta, text) => {
        content.foreach(_.append(text))
        def send(read: Option[ujson.Obj]): Unit = events(chunk(delta, text, ujson.Null, logProbs, read))
        live.fold(send(None))(_.write(piece)(send))
      })

    def finish(result: CompletionResult, reason: String, includeUsage: Boolean, events: AnswerStream.Events,
        logProbs: => Seq[TokenLogProb] = Nil): Unit =
      live.foreach(_.finish())
      val report = result.lens.flatMap(lens)
      if live.nonEmpty && result.lens.flatMap(_.answer).exists(_.size < result.completionTokens) then
        report.foreach(_("truncated") = true)
      finishLines(reply, events, chunk(ujson.Obj(), "", reason, logProbs, report), Option.when(includeUsage)(usage(result)))

    def fail(refusal: HttpError, events: AnswerStream.Events): Unit =
      events.end(Seq(refusal.json().render()))

  /** The chat-completions stream: the shared retry and pieces, with this protocol's writer. */
  private[server] def streamEvents(parsed: Parsed, reply: Reply, makeReader: Prompt.Chat => ResponseReader, event: AnswerStream.Events,
      again: Option[(SampledText => Unit) => Either[Rejection, CompletionResult]] = None,
      logProbs: () => Seq[TokenLogProb] = () => Nil, refuseBeforeStart: HttpError => Boolean = _ => false)(
      generate: (SampledText => Unit) => Either[Rejection, CompletionResult],
  ): Unit =
    AnswerStream.streamEvents(parsed, makeReader, Writer(reply), event, again, logProbs, refuseBeforeStart)(generate)

  /** The last lines of a streamed chat answer: the final chunk, its usage and `[DONE]`. */
  private[server] def finishLines(reply: Reply, events: AnswerStream.Events, chunk: String, counts: Option[ujson.Obj]): Unit =
    val extra = counts.map { usage =>
      val last = reply.envelope(reply.chunkKind, Nil)
      last("usage") = usage
      last.render()
    }
    events.end(Vector(chunk) ++ extra :+ "[DONE]")

  /** The choice of a whole answer, or the reason why there is no answer: a call that the request
    * demanded and the model did not make. An answer cut by a limit is still an answer, with
    * `length` as its reason. On a normal stop, the choice's finish reason records whether its
    * reader found a whole call.
    */
  private[server] def answered(request: CompletionRequest, result: CompletionResult, makeReader: Prompt.Chat => ResponseReader): Either[HttpError, ujson.Obj] =
    val choice = answerChoice(request, result, makeReader)
    val started = choice.obj.get("message").exists(_.obj.contains("tool_calls"))
    val missing = AnswerStream.missingCall(request, result.finish, started, choice("finish_reason").str == "tool_calls")
    Either.cond(!missing, choice, AnswerStream.noCall(result.text))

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
          case None if request.bareJson => message("content") = result.text
          case None =>
            val pieces    = answerPieces(request, result, makeReader(prompt))
            val content   = said(pieces)
            val reasoning = pieces.collect { case ResponseEvent.Reasoning(text) => text }.mkString
            val commentary = pieces.collect { case ResponseEvent.Commentary(text) => text }.mkString
            if commentary.nonEmpty then message("commentary") = commentary
            val calls     = if AnswerStream.barsCalls(request) then Nil else messageCalls(pieces)
            if content.nonEmpty || calls.isEmpty then message("content") = content
            if reasoning.nonEmpty then message("reasoning_content") = reasoning
            if calls.nonEmpty then
              message("tool_calls") = calls
              if !pieces.contains(ResponseEvent.CallEnd(false)) && (!request.constrainedNativeTools || result.finish == FinishReason.Stop) then
                choice("finish_reason") = "tool_calls"
        choice("message") = message
        // Includes reasoning tokens: log-prob entries follow generation order.
        if request.logProbs.isDefined then choice("logprobs") = LogProbsJson.content(result.logProbs)
    choice

  /** What a whole answer holds. A demanded call counts from its whole envelope. */
  private def answerPieces(request: CompletionRequest, result: CompletionResult, reader: ResponseReader): Seq[ResponseEvent] =
    val sampled = AnswerStream.toolReader(request, reader, stream = true).replay(result)
    AnswerStream.demandedCalls(request).fold(sampled) { calls =>
      val accepted = Vector.newBuilder[ResponseEvent]
      def emit(piece: ResponseEvent): Unit = accepted += piece: Unit
      sampled.foldLeft(calls)((state, piece) => state.feed(piece, emit)).finish(result.finish, emit)
      accepted.result()
    }

  private def said(pieces: Seq[ResponseEvent]): String = pieces.collect { case ResponseEvent.Content(text) => text }.mkString

  /** Whether the answer to a request that takes no call consists only of calls. */
  private def onlyBarred(request: CompletionRequest, result: CompletionResult, makeReader: Prompt.Chat => ResponseReader): Boolean =
    AnswerStream.barsCalls(request) && AnswerStream.nativeReader(request, makeReader).exists { reader =>
      val pieces = answerPieces(request, result, reader)
      said(pieces).isBlank && AnswerStream.callPairs(pieces).nonEmpty
    }

  /** A whole answer that only repeats calls already answered this round cannot move the
    * conversation forward. So it is generated again without tools. The same is done for an answer
    * that consists only of calls where the request takes no call. The retry is kept as it is, even
    * if it is odd. There is no second retry, and a rejection of the retry is a refusal.
    */
  private[server] def recovered(request: CompletionRequest, result: CompletionResult, makeReader: Prompt.Chat => ResponseReader,
      again: CompletionRequest => Either[Rejection, CompletionResult]): Either[Rejection, (CompletionRequest, CompletionResult)] =
    IdenticalCall.guarded(request) match
      case Some(guard) if {
        val choice = answerChoice(request, result, makeReader)
        choice("finish_reason").str == "tool_calls" && IdenticalCall.onlyRepeats(guard, IdenticalCall.choiceCalls(choice))
      } =>
        val without = IdenticalCall.withoutTools(request)
        // With the tools out of view, a model that writes its call again would hand the client
        // that call as text. Instead the repeated call goes back, for the client's own loop guard.
        again(without).map(generated => if IdenticalCall.writesCall(request, generated, makeReader) then (request, result) else (without, generated))
      case _ if onlyBarred(request, result, makeReader) =>
        val without = IdenticalCall.withoutTools(request)
        again(without).map(without -> _)
      case _ => Right((request, result))

  private[server] def toolCallJson(name: String, arguments: String): ujson.Obj = ujson.Obj(
    "id"       -> OpenAiServer.nextId("call_"),
    "type"     -> "function",
    "function" -> ujson.Obj("name" -> name, "arguments" -> arguments),
  )

  private def messageCalls(pieces: Seq[ResponseEvent]): Seq[ujson.Obj] =
    AnswerStream.callPairs(pieces).map((name, arguments) => toolCallJson(name, arguments))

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
