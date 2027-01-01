package scallama.server

import com.sun.net.httpserver.HttpExchange
import java.nio.charset.StandardCharsets.UTF_8
import scallama.{CompletionRequest, Engine, Prompt, TokenLogProb}
import scallama.decision.DecisionRequest
import scallama.model.{JacobianLens, LensPositions}
import scallama.tokenizer.{Media, Message, ReasoningEffort, Role, SampledText}
import java.util.Base64
import scala.collection.mutable

private[server] final class OpenAiRoutes(engine: Engine, encoder: Option[Engine], ingress: HttpIngress, queue: scallama.WorkQueue,
    lens: Option[JacobianLens] = None):
  import OpenAiServer.*
  import ChatEvents.*
  import ingress.{refuse, respond}

  private val started = now()
  private val parser = RequestParser(engine.modelName, engine.supportsTools, engine.supportsImages, engine.supportsAudio,
    toolFormat = engine.strictToolFormat, unknown = engine.unknownParts, checkModel = encoder.isDefined, noVideo = engine.noVideo, reasonsBeforeCall = engine.reasonsBeforeCall,
    thinksUnasked = engine.template.exists(_.thinksUnasked), reasonsBeforeJson = engine.template.exists(_.reasonsBeforeJson),
    defaultEffort = engine.template.flatMap(_.defaultEffort).orElse(Some(ReasoningEffort.Medium)))
  private val agent = AgentRoutes(engine, ingress, parser)
  private def ready = engine.state.ready && encoder.forall(_.state.ready)
  // Clients read the context length from either field, so they know when to shorten a conversation.
  // They read `architecture` to know whether they can send a picture.
  private def modelCard(model: Engine) =
    val takes = Seq("text") ++ Option.when(model.supportsImages)("image") ++ Option.when(model.supportsAudio)("audio") ++
      Option.when(model.supportsImages && model.noVideo.isEmpty)("video")
    val gives = if model.embeds then "embeddings" else if model.decides then "decisions" else "text"
    ujson.Obj("id" -> model.modelName, "object" -> "model", "created" -> started, "owned_by" -> "scallama",
      "context_length" -> model.slotContext, "meta" -> ujson.Obj("n_ctx" -> model.slotContext),
      "architecture" -> ujson.Obj("input_modalities" -> takes, "output_modalities" -> (Seq(gives) ++ Option.when(model.speaks)("audio"))))
  private def models(ex: HttpExchange)(answer: Seq[Engine] => Either[HttpError, ujson.Value]): Unit =
    if !ready then refuse(ex, HttpError(503, "engine_unavailable", s"${engine.modelName} is not available"))
    else answer(engine +: encoder.toSeq).fold(refuse(ex, _), respond(ex, 200, _))
  private def model(ex: HttpExchange): Unit =
    val id = ex.getRequestURI.getPath.stripPrefix(OneModel)
    models(ex)(_.find(_.modelName.stripSuffix(":latest") == id.stripSuffix(":latest")).map(modelCard)
      .toRight(HttpError(404, "model_not_found", s"model '$id' is not loaded")))
  private type Post = (HttpExchange, Array[Byte]) => Unit
  private def listed(ex: HttpExchange): Unit =
    models(ex)(loaded => Right(ujson.Obj("object" -> "list", "data" -> ujson.Arr.from(loaded.map(modelCard)))))
  // Programs that look for a server on this machine by themselves ask for the list without /v1.
  private val gets: Map[String, HttpExchange => Unit] = Map(
    "/health" -> { ex =>
      if ready then respond(ex, 200, ujson.Obj("status" -> "ok"))
      else respond(ex, 503, ujson.Obj("status" -> "unavailable"))
    },
    "/stats" -> (ex => respond(ex, 200, MetricsReport.json(engine))),
    "/metrics" -> (ex => ingress.bytes(ex, 200, "text/plain; version=0.0.4; charset=utf-8", MetricsReport.prometheus(engine).getBytes(UTF_8))),
    "/v1/models" -> listed, "/models" -> listed)
  private val OneModel = "/v1/models/"
  private val posts: Map[String, Post] = Map[String, Post](
    "/v1/chat/completions" -> (completion(_, _, chat = true)),
    "/v1/completions" -> (completion(_, _, chat = false)),
    "/v1/messages" -> ((ex, body) => agent.messages(ex, body)),
    "/v1/messages/count_tokens" -> ((ex, body) => agent.countTokens(ex, body)),
    "/v1/responses" -> ((ex, body) => agent.responses(ex, body)),
    "/v1/systemone" -> decisions, "/v1/audio/speech" -> speech) ++
    EmbeddingEndpoint.values.map { api =>
      val handle: Post = (ex, body) => embedding(ex, body, api)
      api.path -> handle
    }

  def route(ex: HttpExchange): Unit =
    val path = ex.getRequestURI.getPath
    val get = gets.get(path).orElse(Option.when(path.startsWith(OneModel))(model))
    val method = if get.isDefined then Some("GET") else Option.when(posts.contains(path))("POST")
    ingress.handle(ex, method, ready) { body =>
      get match
        case Some(handle) => handle(ex)
        case None => ScopedValue.where(scallama.WorkQueue.listener, queue).run { () =>
          if EmbeddingEndpoint.values.exists(_.path == path) then posts(path)(ex, body)
          else ingress.memory.during { claim =>
            val memory = scallama.ResponseMemory(claim.grow)
            try
              memory.charge(scallama.ResponseMemory.envelopeBytes(engine.modelName.length))
              ScopedValue.where(scallama.ResponseMemory.scope, memory).run(() => posts(path)(ex, body))
            catch case _: scallama.ResponseMemory.Exceeded => refuse(ex, HttpError.of(scallama.Rejection.ResponseSize))
          }
        }
    }

  private def embedding(ex: HttpExchange, bytes: Array[Byte], api: EmbeddingEndpoint): Unit = ingress.memory.during { reservation =>
    val scope = scallama.WorkScope.current
    api.answer(engine, bytes, encoder, () => scope.exists(_.cancelled), reservation) match
      case Left(error) => refuse(ex, error)
      case Right(body) => scallama.EncoderTiming("http-write", 1)(respond(ex, 200, body))
  }

  private val lensName: Option[String] = lens.map(j => "Jacobian lens" + j.madeFor.fold("")(m => s" made for $m"))

  private def withLens(parsed: Parsed): Parsed =
    if lens.isEmpty || parsed.request.lens.isEmpty then parsed
    else parsed.copy(request = parsed.request.copy(lens = parsed.request.lens.map(_.copy(matrices = lens))))

  private def completion(ex: HttpExchange, body: Array[Byte], chat: Boolean): Unit =
    parser.parse(body, chat) match
      case Left(refusal) => refuse(ex, refusal)
      case Right(raw) =>
        val parsed = withLens(raw)
        val reply = Reply(engine.modelName, chat)
        if parsed.parts then watched(ex, parsed.request, reply)
        else if parsed.aloud then spoken(ex, parsed, reply)
        else if parsed.stream then stream(ex, parsed, reply)
        else answer(ex, parsed.request, reply)

  /** An answer with audio, for a chat with a model that speaks. */
  private def spoken(ex: HttpExchange, parsed: Parsed, reply: Reply): Unit =
    if !reply.chat then refuse(ex, HttpError(400, "unsupported", "an answer with audio is a chat completion"))
    else if !engine.speaks then refuse(ex, HttpError.of(engine.mute))
    else if parsed.stream then aloudStream(ex, parsed, reply)
    else aloud(ex, parsed.request, reply)

  /** The answer to a question about a long video, which is looked at part by part. The request
    * is one user message that holds the video and the question. The answer includes the notes
    * on the parts as `video_notes`. It also includes the numbers of the parts looked at again
    * as `video_looked`.
    */
  private def watched(ex: HttpExchange, request: CompletionRequest, reply: Reply): Unit =
    val seen =
      for
        asked <- videoQuestion(request.prompt).toRight(HttpError.invalid("'video_parts' takes one user message with one video and a question"))
        seen  <- engine.watch(asked.video, asked.question)().left.map(HttpError.of)
      yield seen
    seen match
      case Left(refusal) => refuse(ex, refusal)
      case Right(seen) =>
        scallama.ResponseMemory.current.foreach(_.charge(seen.notes.foldLeft(0L)((n, note) => n + scallama.ResponseMemory.itemBytes(note.text))))
        val response = reply.envelope(reply.kind, Seq(ujson.Obj("index" -> 0, "finish_reason" -> seen.finish.tag, "message" -> ujson.Obj("role" -> "assistant", "content" -> seen.answer))))
        response("video_notes") = seen.notes.map(note => ujson.Obj("from" -> note.part.from, "to" -> note.part.until, "note" -> note.text))
        response("video_looked") = seen.looked.zip(seen.found).map((part, found) => ujson.Obj("part" -> part, "seen" -> found))
        respond(ex, 200, response)

  private final case class VideoQuestion(video: Array[Byte], question: String)

  /** The video and the question of a chat that consists of one user message with both. */
  private def videoQuestion(prompt: Prompt): Option[VideoQuestion] = prompt match
    case chat: Prompt.Chat => chat.messages match
      case Seq(message) if message.role == Role.User => message.media match
        case Seq(Media.Video(video, None)) => Some(VideoQuestion(video, message.content.replace(Message.MediaMark, "").trim))
        case _                             => None
      case _ => None
    case _ => None

  /** The answer as both words and speech. The words are the content and also the transcript
    * of the audio. The audio is a WAV file in base64, the way OpenAI's API gives audio.
    */
  private def aloud(ex: HttpExchange, request: CompletionRequest, reply: Reply): Unit =
    engine.completeAloud(request)() match
      case Left(rejection) => refuse(ex, HttpError.of(rejection))
      case Right(said) =>
        val audio    = ujson.Obj("id" -> s"audio-${java.util.UUID.randomUUID}", "data" -> Base64.getEncoder.encodeToString(SpeechFormat.Wav.encode(said)), "format" -> "wav", "transcript" -> said.text)
        val message  = ujson.Obj("role" -> "assistant", "content" -> said.text, "audio" -> audio)
        val response = reply.envelope(reply.kind, Seq(ujson.Obj("index" -> 0, "finish_reason" -> said.finish.tag, "message" -> message)))
        response("usage") = ujson.Obj("prompt_tokens" -> said.promptTokens, "completion_tokens" -> said.steps, "total_tokens" -> (said.promptTokens + said.steps))
        respond(ex, 200, response)

  /** The same answer while it is generated, as OpenAI's API streams audio. The words are in
    * `delta.audio.transcript` and also in `content`. The sound is in `delta.audio.data`,
    * which is base64 of 16-bit samples, low byte first, at the voice's rate.
    */
  private def aloudStream(ex: HttpExchange, parsed: Parsed, reply: Reply): Unit =
    ingress.streaming(ex)(ring => AudioStream(parsed, reply, ingress.events(ex, () => ring.ask()), ingress.refuseBeforeStart(ex)).run(ring)(engine.completeAloud(parsed.request)()))

  /** Reads a text out loud, as OpenAI's endpoint of this name does. `input` is the text,
    * `voice` is female or male, and `language` is a code or a name. The response is a WAV
    * file. With `"response_format": "pcm"` it is the bare samples (16 bits, low byte first).
    * With `"stream": true` it is sent while it is made. A WAV file then does not say how
    * long it is.
    */
  private def speech(ex: HttpExchange, body: Array[Byte]): Unit =
    val asked =
      for
        request <- SpeechRequest.read(body)
        rate    <- engine.speechRate.toRight(HttpError.of(engine.mute))
      yield (request, rate)
    asked match
      case Left(refusal) => refuse(ex, refusal)
      case Right((request, rate)) =>
        def read() = engine.readOut(request.text, request.voice, request.language)()
        if request.stream then RawSpeech.stream(ex, ingress, request.format, rate)(read())
        else read() match
          case Left(rejection) => refuse(ex, HttpError.of(rejection))
          case Right(said) =>
            val sound = request.format.encode(said)
            ex.getResponseHeaders.set("X-Scallama-Finish-Reason", said.finish.tag)
            ingress.bytes(ex, 200, request.format.contentType, sound)

  /** Answers from a decision model to questions about a state. The endpoint uses the protocol
    * of the llama.cpp and Ollama endpoints with the same name.
    */
  private def decisions(ex: HttpExchange, body: Array[Byte]): Unit =
    val answered =
      for
        json    <- RequestParser.document(body)
        _       <- Either.cond(engine.decides, (), HttpError(501, "unsupported", s"${engine.modelName} is not a decision model"))
        request <- DecisionRequest.parse(json).left.map(HttpError.invalid)
        _ = scallama.ResponseMemory.current.foreach(_.charge(DecisionMemory.bytes(request)))
        decided <- engine.decide(request).left.map(HttpError.of)
      yield decided
    answered match
      case Left(refusal) => refuse(ex, refusal)
      case Right(decided) =>
        val answers = ujson.Obj.from(decided.answers.map((id, answer) => id -> answer.toJson))
        respond(ex, 200, ujson.Obj("model" -> engine.modelName, "answers" -> answers, "usage" -> ujson.Obj("input_tokens" -> decided.tokens, "output_tokens" -> 0)))

  /** The whole answer in one response. */
  private def answer(ex: HttpExchange, request: CompletionRequest, reply: Reply): Unit =
    val made =
      for
        first              <- engine.complete(request)().left.map(HttpError.of)
        (asked, generated) <- ChatEvents.recovered(request, first, engine.reader, asked => engine.complete(asked)()).left.map(HttpError.of)
        choice             <- answered(asked, generated, engine.reader)
      yield (choice, generated)
    made match
      case Left(refusal) => refuse(ex, refusal)
      case Right((choice, result)) =>
        result.lens.foreach { reading =>
          val content = Option.when(reply.chat)(choice("message")("content").strOpt.getOrElse(""))
          choice("lens") = LensOption.content(engine.tokenizer, reading, lensName, content)
        }
        val response = reply.envelope(reply.kind, Seq(choice))
        response("usage") = usage(result)
        response("timings") = timings(result)
        respond(ex, 200, response)

  /** The answer as server-sent events while it is generated. */
  private def stream(ex: HttpExchange, parsed: Parsed, reply: Reply): Unit =
    val made = mutable.ArrayBuffer.empty[TokenLogProb]
    val drain = () => { val now = made.toSeq; made.clear(); now }
    ingress.streaming(ex) { ring =>
      val content = Option.when(reply.chat && parsed.request.lens.exists(_.watch.nonEmpty))(new StringBuilder)
      val live = Option.when(parsed.request.lens.exists(_.positions == LensPositions.Generated))(LensDeltas(engine.tokenizer, lensName, parsed.request.strictTool.nonEmpty))
      val writer = ChatEvents.Writer(reply, reading => Some(LensOption.content(engine.tokenizer, reading, lensName, content.map(_.result()))), content, live)
      lazy val events: AnswerStream.Events = ingress.events(ex, () => ring.ask(), Option.when(reply.chat)(() => writer.alive(events)))
      def generate(request: CompletionRequest)(feed: SampledText => Unit) =
        AnswerStream.generate(ring, events, tokens => made ++= tokens, (rows, text) => live.foreach(_.add(rows, text, request eq parsed.request)))(
          request => engine.complete(request)())(request)(feed)
      AnswerStream.streamEvents(parsed, engine.reader, writer, events,
        Some(feed => generate(IdenticalCall.withoutTools(parsed.request))(feed)),
        drain, ingress.refuseBeforeStart(ex))(generate(parsed.request))
    }
