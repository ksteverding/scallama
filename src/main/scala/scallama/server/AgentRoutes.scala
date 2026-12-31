package scallama.server

import com.sun.net.httpserver.HttpExchange
import scallama.{CompletionRequest, Engine, OutputHandover, Prompt}
import scallama.tokenizer.{ResponseReader, SampledText}

/** The HTTP routes of the agent protocols, which share the engine, admission and error reply formats. */
private[server] final class AgentRoutes(engine: Engine, ingress: HttpIngress, parser: RequestParser):
  import ingress.{refuse, respond}

  private val capabilities = AgentHistory.Capabilities(
    images = engine.supportsImages,
    commentary = engine.template.exists(_.hasCommentary),
  )

  def messages(ex: HttpExchange, body: Array[Byte]): Unit =
    MessagesRequest.parse(body, parser, capabilities) match
      case Left(refusal) => refuse(ex, refusal)
      case Right(reading) =>
        if reading.parsed.stream then stream(ex, reading.parsed, reading.reader(engine.reader)) { ring =>
          MessagesEvents.Writer(MessagesEvents.Reply(engine.modelName, reading.display, ring.promptTokens))
        }
        else whole(ex, reading.parsed.request, reading.reader(engine.reader),
          MessagesEvents.Writer(MessagesEvents.Reply(engine.modelName, reading.display, promptTokens = 0)))

  def countTokens(ex: HttpExchange, body: Array[Byte]): Unit =
    MessagesRequest.parse(body, parser, capabilities) match
      case Left(refusal) => refuse(ex, refusal)
      case Right(reading) =>
        engine.promptLength(reading.parsed.request) match
          case Left(rejection) => refuse(ex, HttpError.of(rejection))
          case Right(tokens) => respond(ex, 200, ujson.Obj("input_tokens" -> tokens))

  def responses(ex: HttpExchange, body: Array[Byte]): Unit =
    ResponsesRequest.parse(body, parser, capabilities) match
      case Left(refusal) => refuse(ex, refusal)
      case Right(reading) =>
        if reading.parsed.stream then stream(ex, reading.parsed, engine.reader)(_ => ResponsesEvents.Writer(ResponsesEvents.Reply(engine.modelName), reading.table))
        else whole(ex, reading.parsed.request, engine.reader,
          ResponsesEvents.Writer(ResponsesEvents.Reply(engine.modelName), reading.table))

  private def whole(ex: HttpExchange, request: CompletionRequest, reader: Prompt.Chat => ResponseReader, writer: AnswerStream.WholeWriter): Unit =
    AnswerStream.answer(writer, request, reader)(engine.complete(_)()) match
      case Left(refusal)   => refuse(ex, refusal)
      case Right(response) => respond(ex, 200, response)

  /** An answer as server-sent events. The engine prepares the prompt once, and the handover reports its length. */
  private def stream(ex: HttpExchange, parsed: Parsed, reader: Prompt.Chat => ResponseReader)(make: OutputHandover => AnswerStream.LiveWriter): Unit =
    ingress.streaming(ex) { ring =>
      val writer = make(ring)
      lazy val events: AnswerStream.Events = ingress.events(ex, () => ring.ask(),
        Some(() => if ring.promptKnown then writer.alive(events)),
        ending = Some(refusal => writer.fail(refusal, events)))
      def generate(req: CompletionRequest)(feed: SampledText => Unit): Either[scallama.Rejection, scallama.CompletionResult] =
        AnswerStream.generate(ring, events)(request => engine.complete(request)())(req)(feed)
      AnswerStream.streamEvents(parsed, reader, writer, events,
        Some(feed => generate(IdenticalCall.withoutTools(parsed.request))(feed)),
        refuseBeforeStart = ingress.refuseBeforeStart(ex))(generate(parsed.request))
    }

private[server] object AgentRoutes:
  /** The paths of the Messages protocol. */
  val Messages: Set[String] = Set("/v1/messages", "/v1/messages/count_tokens")
