package scallama.server

import java.nio.charset.StandardCharsets.UTF_8
import java.util.{Base64, UUID}
import java.util.concurrent.TimeUnit
import scallama.{CompletionResult, FinishReason, ResponseMemory, TokenLogProb}
import scallama.tokenizer.{BoundedJson, ResponseEvent}
import scala.collection.mutable.ArrayBuffer

/** The answers of the Anthropic Messages protocol. One writer sends the events of a stream and
  * collects the blocks of a whole answer. The two therefore cannot differ.
  */
private[server] object MessagesEvents:
  /** What an answer says of itself before its first token.
    *
    * @param display how the request wants reasoning shown. With `omitted` and `updates`, the text
    *                is empty and the signature carries it, so that the client can send it back.
    */
  private[server] final class Reply private (val model: String, display: Option[String], tokens: () => Int):
    def promptTokens: Int = tokens()
    val id: String = "msg_" + unique
    private val hidden = display.exists(Set("omitted", "updates"))
    def shown(reasoning: String): String = if hidden then "" else reasoning
    def signature(reasoning: String): String =
      if hidden then Base64.getEncoder.encodeToString(reasoning.getBytes(UTF_8)) else "scallama"

  private[server] object Reply:
    def apply(model: String, display: Option[String], promptTokens: => Int): Reply =
      new Reply(model, display, () => promptTokens)

  private def unique = UUID.randomUUID().toString.replace("-", "")

  private enum Kind:
    case Thinking, Text
    case Call(id: String, name: String)

  /** A block whose stop has not been sent. */
  private final class Open(val kind: Kind):
    val text = new StringBuilder

  private def usage(result: CompletionResult): ujson.Obj =
    usage(result.promptTokens - result.cachedTokens, result.cachedTokens, result.completionTokens)

  private def usage(read: Int, cached: Int, written: Int): ujson.Obj = ujson.Obj(
    "input_tokens"                -> read,
    "cache_creation_input_tokens" -> 0,
    "cache_read_input_tokens"     -> cached,
    "output_tokens"               -> written,
  )

  /** A call that did not parse is kept as it was written, the way an old one is read. */
  private def input(arguments: String): ujson.Value =
    if arguments.isBlank then ujson.Obj()
    else BoundedJson.read(arguments, BoundedJson.depth).toOption.filter(_.objOpt.isDefined)
      .getOrElse(AgentHistory.arguments(Some(ujson.Str(arguments))))

  private val PingNanos = TimeUnit.MINUTES.toNanos(10)

  /** @param clock when the answer began decides which sign of life a silent stream gets */
  private[server] final class Writer(reply: Reply, clock: () => Long = () => System.nanoTime()) extends AnswerStream.WholeWriter:
    /** The blocks that are complete. */
    private val blocks = ArrayBuffer.empty[ujson.Obj]
    private var open = Option.empty[Open]
    private var started = false
    private var ended = Option.empty[Either[HttpError, ujson.Obj]]
    private val began = clock()

    /** The whole answer once it has ended. */
    def answer: Option[Either[HttpError, ujson.Obj]] = ended

    private def send(events: AnswerStream.Events, name: String)(fields: (String, ujson.Value)*): Unit =
      events.event(name, ujson.Obj.from(("type" -> ujson.Str(name)) +: fields).render())

    /** An open block comes after the complete blocks. */
    private def delta(events: AnswerStream.Events, kind: String, field: String, text: String): Unit =
      send(events, "content_block_delta")("index" -> blocks.length, "delta" -> ujson.Obj("type" -> kind, field -> text))

    private def close(events: AnswerStream.Events): Unit = open.foreach { block =>
      val text = block.text.result()
      val whole = block.kind match
        case Kind.Thinking =>
          val signature = reply.signature(text)
          delta(events, "signature_delta", "signature", signature)
          ujson.Obj("type" -> "thinking", "thinking" -> reply.shown(text), "signature" -> signature)
        case Kind.Text => ujson.Obj("type" -> "text", "text" -> text)
        case Kind.Call(id, name) => ujson.Obj("type" -> "tool_use", "id" -> id, "name" -> name, "input" -> input(text))
      send(events, "content_block_stop")("index" -> blocks.length)
      blocks += whole
      open = None
    }

    /** The open block if it has this kind, or a new block after it. */
    private def in(kind: Kind, events: AnswerStream.Events): Open =
      open.filter(_.kind == kind).getOrElse {
        close(events)
        val start = kind match
          case Kind.Thinking       => ujson.Obj("type" -> "thinking", "thinking" -> "", "signature" -> "")
          case Kind.Text           => ujson.Obj("type" -> "text", "text" -> "")
          case Kind.Call(id, name) => ujson.Obj("type" -> "tool_use", "id" -> id, "name" -> name, "input" -> ujson.Obj())
        send(events, "content_block_start")("index" -> blocks.length, "content_block" -> start)
        val block = Open(kind)
        open = Some(block)
        block
      }

    private def write(block: Open, text: String): Unit =
      ResponseMemory.chargePiece(text)
      block.text ++= text

    def start(events: AnswerStream.Events): Unit = if !started then
      started = true
      send(events, "message_start")("message" -> ujson.Obj("id" -> reply.id, "type" -> "message", "role" -> "assistant", "model" -> reply.model,
        "content" -> ujson.Arr(), "stop_reason" -> ujson.Null, "stop_sequence" -> ujson.Null, "usage" -> usage(reply.promptTokens, 0, 0)))

    /** A sign of life for a silent stream is a `ping`. From ten minutes on, it is an empty delta of
      * a thinking block, unless a block of another kind is open. Claude Code gives up a stream of
      * pings alone after twelve and a half minutes.
      */
    def alive(events: AnswerStream.Events): Unit =
      start(events)
      if clock() - began < PingNanos || open.exists(_.kind != Kind.Thinking) then send(events, "ping")()
      else
        in(Kind.Thinking, events): Unit
        delta(events, "thinking_delta", "thinking", "")

    def piece(piece: ResponseEvent, events: AnswerStream.Events, logProbs: => Seq[TokenLogProb] = Nil): Unit = piece match
      case ResponseEvent.Content(text) =>
        write(in(Kind.Text, events), text)
        delta(events, "text_delta", "text", text)
      case ResponseEvent.Commentary(text) => this.piece(ResponseEvent.Content(text), events)
      case ResponseEvent.Reasoning(text) =>
        write(in(Kind.Thinking, events), text)
        delta(events, "thinking_delta", "thinking", reply.shown(text))
      case ResponseEvent.CallStart(name) => in(Kind.Call(OpenAiServer.nextId("toolu_"), name), events): Unit
      case ResponseEvent.Arguments(text) => open.foreach { call =>
        write(call, text)
        delta(events, "input_json_delta", "partial_json", text)
      }
      case ResponseEvent.CallEnd(_) => close(events)
      case ResponseEvent.Calls(found) => found.foreach { call =>
        val start = ResponseEvent.CallStart(call.name)
        val arguments = ResponseEvent.Arguments(call.argumentsJson)
        this.piece(start, events)
        this.piece(arguments, events)
        this.piece(ResponseEvent.CallEnd(true), events)
      }

    def finish(result: CompletionResult, reason: String, includeUsage: Boolean, events: AnswerStream.Events,
        logProbs: => Seq[TokenLogProb] = Nil): Unit =
      close(events)
      val called = blocks.exists(_("type").str == "tool_use")
      val sequence = result.stopSequence.filter(_ => result.finish == FinishReason.Stop)
      val stop = result.finish match
        case FinishReason.Length                  => "max_tokens"
        case FinishReason.Context                 => "model_context_window_exceeded"
        case FinishReason.Stop if sequence.nonEmpty => "stop_sequence"
        case FinishReason.Stop if called          => "tool_use"
        case FinishReason.Stop                    => "end_turn"
      val ending = Seq[(String, ujson.Value)]("stop_reason" -> stop, "stop_sequence" -> sequence.fold[ujson.Value](ujson.Null)(ujson.Str(_)))
      send(events, "message_delta")("delta" -> ujson.Obj.from(ending), "usage" -> usage(result))
      ended = Some(Right(ujson.Obj.from(Seq[(String, ujson.Value)]("id" -> reply.id, "type" -> "message", "role" -> "assistant", "model" -> reply.model,
        "content" -> ujson.Arr.from(blocks)) ++ ending :+ ("usage" -> usage(result)))))
      events.endEvent("message_stop", ujson.Obj("type" -> "message_stop").render())

    def fail(refusal: HttpError, events: AnswerStream.Events): Unit =
      start(events)
      ended = Some(Left(refusal))
      events.endEvent("error", refusal.messages.render())
