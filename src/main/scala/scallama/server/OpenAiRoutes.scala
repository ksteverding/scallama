package scallama.server

import com.sun.net.httpserver.HttpExchange
import java.nio.charset.StandardCharsets.UTF_8
import scallama.{CompletionRequest, Engine, Prompt, TokenLogProb}
import scallama.decision.DecisionRequest
import scallama.tokenizer.ReasoningEffort

private[server] final class OpenAiRoutes(engine: Engine, encoder: Option[Engine], ingress: HttpIngress, queue: scallama.WorkQueue):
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
  private def models(ex: HttpExchange)(answer: Seq[Engine] => Either[Refusal, ujson.Value]): Unit =
    if !ready then refuse(ex, Refusal(503, "engine_unavailable", s"${engine.modelName} is not available"))
    else answer(engine +: encoder.toSeq).fold(refuse(ex, _), respond(ex, 200, _))
  private def model(ex: HttpExchange): Unit =
    val id = ex.getRequestURI.getPath.stripPrefix(OneModel)
    models(ex)(_.find(_.modelName.stripSuffix(":latest") == id.stripSuffix(":latest")).map(modelCard)
      .toRight(Refusal(404, "model_not_found", s"model '$id' is not loaded")))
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
            catch case _: scallama.ResponseMemory.Exceeded => refuse(ex, Refusal.of(scallama.Rejection.ResponseSize))
          }
        }
    }

  private def embedding(ex: HttpExchange, bytes: Array[Byte], api: EmbeddingEndpoint): Unit = ingress.memory.during { reservation =>
    val scope = scallama.WorkScope.current
    api.answer(engine, bytes, encoder, () => scope.exists(_.cancelled), reservation) match
      case Left(error) => refuse(ex, error)
      case Right(body) => scallama.EncoderTiming("http-write", 1)(respond(ex, 200, body))
  }

  private def completion(ex: HttpExchange, body: Array[Byte], chat: Boolean): Unit =
    parser.parse(body, chat) match
      case Left(refusal) => refuse(ex, refusal)
      case Right(parsed) =>
        val reply = Reply(engine.modelName, chat)
        if parsed.parts then watched(ex, parsed.request, reply)
        else if parsed.aloud then
          if !chat then refuse(ex, Refusal(400, "unsupported", "an answer with audio is a chat completion"))
          else if !engine.speaks then refuse(ex, Refusal.of(engine.mute))
          else if parsed.stream then aloudStream(ex, parsed, reply)
          else aloud(ex, parsed.request, reply)
        else if parsed.stream then stream(ex, parsed, reply)
        else answer(ex, parsed.request, reply)

  /** The answer to a question about a long video, which is looked at part by part. The request
    * is one user message that holds the video and the question. The answer includes the notes
    * on the parts as `video_notes`. It also includes the numbers of the parts looked at again
    * as `video_looked`.
    */
  private def watched(ex: HttpExchange, request: CompletionRequest, reply: Reply): Unit =
    val asked = Some(request.prompt).collect { case chat: Prompt.Chat if chat.messages.length == 1 && chat.messages.head.role == scallama.tokenizer.Role.User => chat.messages.head }.flatMap { message =>
      message.media match
        case Seq(scallama.tokenizer.Media.Video(video, None)) => Some((video, message.content.replace(scallama.tokenizer.Message.MediaMark, "").trim))
        case _                                                => None
    }
    asked.toRight(Refusal.invalid("'video_parts' takes one user message with one video and a question")).flatMap((video, question) => engine.watch(video, question)().left.map(Refusal.of)) match
      case Left(refusal) => refuse(ex, refusal)
      case Right(seen) =>
        scallama.ResponseMemory.current.foreach(_.charge(seen.notes.foldLeft(0L)((n, note) => n + scallama.ResponseMemory.itemBytes(note.text))))
        val response = reply.envelope(reply.kind, Seq(ujson.Obj("index" -> 0, "finish_reason" -> seen.finish.tag, "message" -> ujson.Obj("role" -> "assistant", "content" -> seen.answer))))
        response("video_notes") = seen.notes.map(note => ujson.Obj("from" -> note.part.from, "to" -> note.part.until, "note" -> note.text))
        response("video_looked") = seen.looked.zip(seen.found).map((part, found) => ujson.Obj("part" -> part, "seen" -> found))
        respond(ex, 200, response)

  /** A sound file from the speech of a model. */
  private def wav(said: scallama.Spoken): Array[Byte] = scallama.audio.Waveform.encode(said.samples, said.rate)

  /** The answer as both words and speech. The words are the content and also the transcript
    * of the audio. The audio is a WAV file in base64, the way OpenAI's API gives audio.
    */
  private def aloud(ex: HttpExchange, request: CompletionRequest, reply: Reply): Unit =
    engine.completeAloud(request)() match
      case Left(rejection) => refuse(ex, Refusal.of(rejection))
      case Right(said) =>
        val audio    = ujson.Obj("id" -> s"audio-${java.util.UUID.randomUUID}", "data" -> java.util.Base64.getEncoder.encodeToString(wav(said)), "format" -> "wav", "transcript" -> said.text)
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
        json   <- RequestParser.document(body).flatMap(_.objOpt.toRight(Refusal.invalid("request body must be a JSON object")))
        text   <- json.get("input").flatMap(_.strOpt).filter(_.nonEmpty).toRight(Refusal.invalid("'input' must be the text to read out"))
        format <- json.get("response_format").fold(Right("wav"))(_.strOpt.filter(Set("wav", "pcm")).toRight(Refusal.invalid("'response_format' is wav or pcm")))
        stream <- json.get("stream").fold(Right(false))(_.boolOpt.toRight(Refusal.invalid("'stream' is true or false")))
        rate   <- engine.speechRate.toRight(Refusal.of(engine.mute))
      yield (text, json.get("voice").flatMap(_.strOpt).getOrElse("female"), json.get("language").flatMap(_.strOpt).getOrElse("en"), format, stream, rate)
    asked match
      case Left(refusal) => refuse(ex, refusal)
      case Right((text, voice, language, format, stream, rate)) =>
        if stream then RawSpeech.stream(ex, ingress, format, rate)(engine.readOut(text, voice, language)())
        else engine.readOut(text, voice, language)() match
          case Left(rejection) => refuse(ex, Refusal.of(rejection))
          case Right(said) =>
            val bytes = if format == "wav" then wav(said) else scallama.audio.Waveform.pcm(said.samples)
            ex.getResponseHeaders.set("X-Scallama-Finish-Reason", said.finish.tag)
            ingress.bytes(ex, 200, s"audio/$format", bytes)

  /** Answers from a decision model to questions about a state. The endpoint uses the protocol
    * of the llama.cpp and Ollama endpoints with the same name.
    */
  private def decisions(ex: HttpExchange, body: Array[Byte]): Unit =
    val answered =
      for
        json    <- RequestParser.document(body)
        _       <- Either.cond(engine.decides, (), Refusal(501, "unsupported", s"${engine.modelName} is not a decision model"))
        request <- DecisionRequest.parse(json).left.map(Refusal.invalid)
        _ = scallama.ResponseMemory.current.foreach(_.charge(DecisionMemory.bytes(request)))
        decided <- engine.decide(request).left.map(Refusal.of)
      yield decided
    answered match
      case Left(refusal) => refuse(ex, refusal)
      case Right(decided) =>
        val answers = ujson.Obj.from(decided.answers.map((id, answer) => id -> answer.toJson))
        respond(ex, 200, ujson.Obj("model" -> engine.modelName, "answers" -> answers, "usage" -> ujson.Obj("input_tokens" -> decided.tokens, "output_tokens" -> 0)))

  /** The whole answer in one response. */
  private def answer(ex: HttpExchange, request: CompletionRequest, reply: Reply): Unit =
    engine.complete(request)().left.map(Refusal.of).flatMap { result =>
      ChatEvents.recovered(request, result, engine.reader, asked => engine.complete(asked)()).left.map(Refusal.of).flatMap { case (asked, generated) =>
        answered(asked, generated, engine.reader).map(choice => (choice, generated))
      }
    } match
      case Left(refusal) => refuse(ex, refusal)
      case Right((choice, result)) =>
        val response = reply.envelope(reply.kind, Seq(choice))
        response("usage") = usage(result)
        response("timings") = timings(result)
        respond(ex, 200, response)

  /** The answer as server-sent events while it is generated. */
  private def stream(ex: HttpExchange, parsed: Parsed, reply: Reply): Unit =
    val made = scala.collection.mutable.ArrayBuffer.empty[TokenLogProb]
    val drain = () => { val now = made.toSeq; made.clear(); now }
    ingress.streaming(ex) { ring =>
      val writer = ChatEvents.Writer(reply)
      lazy val events: AnswerStream.Events = ingress.events(ex, () => ring.ask(), Option.when(reply.chat)(() => writer.alive(events)))
      def generate(request: CompletionRequest)(feed: scallama.tokenizer.SampledText => Unit) =
        AnswerStream.generate(ring, events, tokens => made ++= tokens)(request => engine.complete(request)())(request)(feed)
      AnswerStream.streamEvents(parsed, engine.reader, writer, events,
        Some(feed => generate(IdenticalCall.withoutTools(parsed.request))(feed)),
        drain, ingress.refuseBeforeStart(ex))(generate(parsed.request))
    }
