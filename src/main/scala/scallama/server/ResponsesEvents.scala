package scallama.server

import java.util.UUID
import scallama.{CompletionResult, FinishReason, TokenLogProb}
import scallama.ResponseMemory.chargePiece
import scallama.server.OpenAiServer.nextId
import scallama.tokenizer.{BoundedJson, ResponseEvent}
import scala.collection.mutable.ArrayBuffer

/** The OpenAI Responses events and whole answers, built from the same pieces. */
private[server] object ResponsesEvents:
  private[server] final class Reply(val model: String):
    val id: String = "resp_" + UUID.randomUUID().toString.replace("-", "")
    val createdAt: Int = OpenAiServer.now()

  /** An item whose done event has not been sent, and its text or arguments so far. */
  private sealed trait Open:
    def index: Int
    def id: String
    val text = new StringBuilder

  private final class OpenReasoning(val index: Int, val id: String) extends Open
  private final class OpenText(val index: Int, val id: String, val phase: Option[String]) extends Open
  private final class OpenCall(val index: Int, val id: String, val callId: String, val tool: ResponsesTools.Tool) extends Open

  private def textPart(text: String): ujson.Obj =
    ujson.Obj("type" -> "output_text", "text" -> text, "annotations" -> ujson.Arr())

  private def customInput(arguments: String): String =
    BoundedJson.read(arguments, BoundedJson.depth).toOption
      .flatMap(_.objOpt).flatMap(_.get("input")).flatMap(_.strOpt).getOrElse(arguments)

  private enum Status(val name: String):
    case InProgress extends Status("in_progress")
    case Incomplete extends Status("incomplete")
    case Completed extends Status("completed")
    case Failed extends Status("failed")

  private[server] final class Writer(reply: Reply, table: Map[String, ResponsesTools.Tool]) extends AnswerStream.WholeWriter:
    private val items = ArrayBuffer.empty[ujson.Obj]
    private var open: Option[Open] = None
    private var started = false
    private var ended: Option[Either[HttpError, ujson.Obj]] = None
    private var sequence = 0

    /** The whole answer once it has ended. */
    def answer: Option[Either[HttpError, ujson.Obj]] = ended

    private def usage(result: CompletionResult): ujson.Obj = ujson.Obj(
      "input_tokens" -> result.promptTokens,
      "input_tokens_details" -> ujson.Obj("cached_tokens" -> result.cachedTokens),
      "output_tokens" -> result.completionTokens,
      "total_tokens" -> (result.promptTokens + result.completionTokens),
    )

    private def responseObject(status: Status, result: Option[CompletionResult], extra: (String, ujson.Value)*): ujson.Obj =
      val obj = ujson.Obj("id" -> reply.id, "object" -> "response", "created_at" -> reply.createdAt,
        "status" -> status.name, "model" -> reply.model, "output" -> ujson.Arr.from(items), "store" -> false)
      result.foreach(r => obj("usage") = usage(r))
      extra.foreach((name, value) => obj(name) = value)
      obj

    /** An event takes its number only after it is written. An event stopped by the end of the work
      * therefore leaves no gap in the numbering.
      */
    private def send(write: (String, String) => Unit, kind: String, fields: Seq[(String, ujson.Value)]): Unit =
      write(kind, ujson.Obj.from(Seq[(String, ujson.Value)]("type" -> kind, "sequence_number" -> sequence) ++ fields).render())
      sequence += 1

    private def emit(events: AnswerStream.Events, kind: String, fields: (String, ujson.Value)*): Unit =
      send(events.event, kind, fields)

    private def terminal(events: AnswerStream.Events, kind: String, response: ujson.Obj): Unit =
      send(events.endEvent, kind, Seq("response" -> response))

    private def reasoningItem(item: OpenReasoning, status: Status, content: ujson.Value): ujson.Obj =
      ujson.Obj("id" -> item.id, "type" -> "reasoning", "summary" -> ujson.Arr(), "content" -> content, "status" -> status.name)

    private def textItem(item: OpenText, status: Status, content: ujson.Value): ujson.Obj =
      val obj = ujson.Obj("id" -> item.id, "type" -> "message", "role" -> "assistant", "content" -> content, "status" -> status.name)
      item.phase.foreach(phase => obj("phase") = phase)
      obj

    private def callItem(item: OpenCall, status: Status, payload: String): ujson.Obj =
      def fields(kind: String, name: String, namespace: Option[String], key: String) =
        val obj = ujson.Obj("id" -> item.id, "type" -> kind, "call_id" -> item.callId, "name" -> name)
        namespace.foreach(ns => obj("namespace") = ns)
        obj(key) = payload
        obj
      val obj = item.tool match
        case ResponsesTools.Tool.Function(name, ns) => fields("function_call", name, ns, "arguments")
        case ResponsesTools.Tool.Custom(name, ns)   => fields("custom_tool_call", name, ns, "input")
      obj("status") = status.name
      obj

    private def openItem(item: Open, events: AnswerStream.Events): Unit = item match
      case r: OpenReasoning =>
        emit(events, "response.output_item.added", "output_index" -> r.index, "item" -> reasoningItem(r, Status.InProgress, ujson.Arr()))
      case t: OpenText =>
        emit(events, "response.output_item.added", "output_index" -> t.index, "item" -> textItem(t, Status.InProgress, ujson.Arr()))
        emit(events, "response.content_part.added", "item_id" -> t.id, "output_index" -> t.index, "content_index" -> 0,
          "part" -> textPart(""))
      case c: OpenCall =>
        emit(events, "response.output_item.added", "output_index" -> c.index, "item" -> callItem(c, Status.InProgress, ""))

    private def done(item: Open, full: ujson.Obj, events: AnswerStream.Events): Unit =
      emit(events, "response.output_item.done", "output_index" -> item.index, "item" -> full)
      items += full

    private def closeCall(call: OpenCall, events: AnswerStream.Events): Unit =
      val arguments = call.text.result()
      val payload = call.tool match
        case _: ResponsesTools.Tool.Custom =>
          val input = customInput(arguments)
          emit(events, "response.custom_tool_call_input.delta", "item_id" -> call.id, "output_index" -> call.index, "delta" -> input)
          emit(events, "response.custom_tool_call_input.done", "item_id" -> call.id, "output_index" -> call.index, "input" -> input)
          input
        case _: ResponsesTools.Tool.Function =>
          emit(events, "response.function_call_arguments.done", "item_id" -> call.id, "output_index" -> call.index, "arguments" -> arguments)
          arguments
      done(call, callItem(call, Status.Completed, payload), events)

    private def closeOpen(events: AnswerStream.Events, incomplete: Boolean): Unit =
      open.foreach { item =>
        open = None
        val text = item.text.result()
        val status = if incomplete then Status.Incomplete else Status.Completed
        item match
          case r: OpenReasoning =>
            emit(events, "response.reasoning_text.done", "item_id" -> r.id, "output_index" -> r.index, "content_index" -> 0, "text" -> text)
            val full = reasoningItem(r, status, ujson.Arr(ujson.Obj("type" -> "reasoning_text", "text" -> text)))
            done(r, full, events)
          case t: OpenText =>
            emit(events, "response.output_text.done", "item_id" -> t.id, "output_index" -> t.index, "content_index" -> 0, "text" -> text)
            emit(events, "response.content_part.done", "item_id" -> t.id, "output_index" -> t.index, "content_index" -> 0,
              "part" -> textPart(text))
            val full = textItem(t, status, ujson.Arr(textPart(text)))
            done(t, full, events)
          case c: OpenCall =>
            if !incomplete then closeCall(c, events)
      }

    private def textPiece(text: String, phase: Option[String], events: AnswerStream.Events): Unit =
      chargePiece(text)
      val current = open match
        case Some(t: OpenText) if t.phase == phase => t
        case _ =>
          closeOpen(events, incomplete = false)
          val next = OpenText(items.length, nextId("msg_"), phase)
          open = Some(next)
          openItem(next, events)
          next
      current.text ++= text
      emit(events, "response.output_text.delta", "item_id" -> current.id, "output_index" -> current.index,
        "content_index" -> 0, "delta" -> text)

    def start(events: AnswerStream.Events): Unit =
      if !started then
        emit(events, "response.created", "response" -> responseObject(Status.InProgress, None))
        started = true
        emit(events, "response.in_progress", "response" -> responseObject(Status.InProgress, None))

    def alive(events: AnswerStream.Events): Unit =
      start(events)
      emit(events, "response.in_progress", "response" -> responseObject(Status.InProgress, None))

    def piece(part: ResponseEvent, events: AnswerStream.Events, logProbs: => Seq[TokenLogProb] = Nil): Unit = part match
      case ResponseEvent.Reasoning(text) if text.nonEmpty =>
        chargePiece(text)
        val current = open match
          case Some(r: OpenReasoning) => r
          case _ =>
            closeOpen(events, incomplete = false)
            val next = OpenReasoning(items.length, nextId("rs_"))
            open = Some(next)
            openItem(next, events)
            next
        current.text ++= text
        emit(events, "response.reasoning_text.delta", "item_id" -> current.id, "output_index" -> current.index,
          "content_index" -> 0, "delta" -> text)
      case ResponseEvent.Commentary(text) if text.nonEmpty => textPiece(text, Some("commentary"), events)
      case ResponseEvent.Content(text) if text.nonEmpty    => textPiece(text, None, events)
      case ResponseEvent.CallStart(name) =>
        closeOpen(events, incomplete = false)
        val tool = table.getOrElse(name, ResponsesTools.Tool.Function(name, None))
        val prefix = tool match
          case _: ResponsesTools.Tool.Custom => "ctc_"
          case _ => "fc_"
        val call = OpenCall(items.length, nextId(prefix), nextId("call_"), tool)
        open = Some(call)
        openItem(call, events)
      case ResponseEvent.Arguments(text) =>
        if text.nonEmpty then chargePiece(text)
        open match
          case Some(call: OpenCall) =>
            call.text ++= text
            call.tool match
              case _: ResponsesTools.Tool.Custom => ()
              case _ => if text.nonEmpty then
                emit(events, "response.function_call_arguments.delta", "item_id" -> call.id,
                  "output_index" -> call.index, "delta" -> text)
          case _ => ()
      case ResponseEvent.CallEnd(valid) =>
        open match
          case Some(call: OpenCall) if valid =>
            open = None
            closeCall(call, events)
          case _ => ()
      case ResponseEvent.Calls(found) =>
        found.foreach { call =>
          Seq(ResponseEvent.CallStart(call.name), ResponseEvent.Arguments(call.argumentsJson), ResponseEvent.CallEnd(true)).foreach(piece(_, events))
        }
      case _ => ()

    def finish(result: CompletionResult, reason: String, includeUsage: Boolean, events: AnswerStream.Events,
        logProbs: => Seq[TokenLogProb] = Nil): Unit =
      val cut = result.finish == FinishReason.Length || result.finish == FinishReason.Context
      val status = if cut then Status.Incomplete else Status.Completed
      val body =
        if cut then
          open match
            case Some(_: OpenCall) => open = None
            case _ => closeOpen(events, incomplete = true)
          responseObject(status, Some(result), "incomplete_details" -> ujson.Obj("reason" -> "max_output_tokens"))
        else
          closeOpen(events, incomplete = false)
          responseObject(status, Some(result))
      terminal(events, s"response.${status.name}", body)
      ended = Some(Right(body))

    def fail(refusal: HttpError, events: AnswerStream.Events): Unit =
      start(events)
      val body = responseObject(Status.Failed, None, "error" -> ujson.Obj("code" -> refusal.code, "message" -> refusal.message))
      terminal(events, "response.failed", body)
      ended = Some(Left(refusal))
