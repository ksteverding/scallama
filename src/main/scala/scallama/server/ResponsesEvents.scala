package scallama.server

import java.util.UUID
import scallama.{CompletionResult, FinishReason}
import scallama.tokenizer.{BoundedJson, Piece}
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
    BoundedJson.read(arguments, BoundedJson.depth).toOption match
      case Some(obj: ujson.Obj) => obj.value.get("input") match
        case Some(ujson.Str(text)) => text
        case _ => arguments
      case _ => arguments

  private[server] final class Writer(reply: Reply, table: Map[String, ResponsesTools.Tool]) extends AnswerStream.WholeWriter:
    private val items = ArrayBuffer.empty[ujson.Obj]
    private var open: Option[Open] = None
    private var started = false
    private var ended: Option[Either[Refusal, ujson.Obj]] = None
    private var sequence = 0

    /** The whole answer once it has ended. */
    def answer: Option[Either[Refusal, ujson.Obj]] = ended

    private def nextId(prefix: String): String = prefix + UUID.randomUUID().toString.replace("-", "").take(24)

    private def charge(text: String): Unit =
      scallama.ResponseMemory.current.foreach(_.charge(64L + 2L * text.length))

    private def usage(result: CompletionResult): ujson.Obj = ujson.Obj(
      "input_tokens" -> result.promptTokens,
      "input_tokens_details" -> ujson.Obj("cached_tokens" -> result.cachedTokens),
      "output_tokens" -> result.completionTokens,
      "total_tokens" -> (result.promptTokens + result.completionTokens),
    )

    private def responseObject(status: String, result: Option[CompletionResult], extra: (String, ujson.Value)*): ujson.Obj =
      val obj = ujson.Obj("id" -> reply.id, "object" -> "response", "created_at" -> reply.createdAt,
        "status" -> status, "model" -> reply.model, "output" -> ujson.Arr.from(items), "store" -> false)
      result.foreach(r => obj("usage") = usage(r))
      extra.foreach((name, value) => obj(name) = value)
      obj

    /** An event takes its number once it is written: one that the work's end stopped leaves no gap. */
    private def send(write: (String, String) => Unit, kind: String, fields: Seq[(String, ujson.Value)]): Unit =
      write(kind, ujson.Obj.from(Seq[(String, ujson.Value)]("type" -> kind, "sequence_number" -> sequence) ++ fields).render())
      sequence += 1

    private def emit(events: AnswerStream.Events, kind: String, fields: (String, ujson.Value)*): Unit =
      send(events.event, kind, fields)

    private def terminal(events: AnswerStream.Events, kind: String, response: ujson.Obj): Unit =
      send(events.endEvent, kind, Seq("response" -> response))

    private def reasoningItem(item: OpenReasoning, status: String, content: ujson.Value): ujson.Obj =
      ujson.Obj("id" -> item.id, "type" -> "reasoning", "summary" -> ujson.Arr(), "content" -> content, "status" -> status)

    private def textItem(item: OpenText, status: String, content: ujson.Value): ujson.Obj =
      val obj = ujson.Obj("id" -> item.id, "type" -> "message", "role" -> "assistant", "content" -> content, "status" -> status)
      item.phase.foreach(phase => obj("phase") = phase)
      obj

    private def callItem(item: OpenCall, status: String, arguments: String, input: String): ujson.Obj =
      val (kind, name, namespace) = item.tool match
        case ResponsesTools.Tool.Function(n, ns) => ("function_call", n, ns)
        case ResponsesTools.Tool.Custom(n, ns)   => ("custom_tool_call", n, ns)
      val obj = ujson.Obj("id" -> item.id, "type" -> kind, "call_id" -> item.callId, "name" -> name)
      namespace.foreach(ns => obj("namespace") = ns)
      if kind == "function_call" then obj("arguments") = arguments else obj("input") = input
      obj("status") = status
      obj

    private def openItem(item: Open, events: AnswerStream.Events): Unit = item match
      case r: OpenReasoning =>
        emit(events, "response.output_item.added", "output_index" -> r.index, "item" -> reasoningItem(r, "in_progress", ujson.Arr()))
      case t: OpenText =>
        emit(events, "response.output_item.added", "output_index" -> t.index, "item" -> textItem(t, "in_progress", ujson.Arr()))
        emit(events, "response.content_part.added", "item_id" -> t.id, "output_index" -> t.index, "content_index" -> 0,
          "part" -> textPart(""))
      case c: OpenCall =>
        emit(events, "response.output_item.added", "output_index" -> c.index, "item" -> callItem(c, "in_progress", "", ""))

    private def closeCall(call: OpenCall, status: String, events: AnswerStream.Events): Unit =
      val arguments = call.text.result()
      call.tool match
        case _: ResponsesTools.Tool.Custom =>
          val input = customInput(arguments)
          emit(events, "response.custom_tool_call_input.delta", "item_id" -> call.id, "output_index" -> call.index, "delta" -> input)
          emit(events, "response.custom_tool_call_input.done", "item_id" -> call.id, "output_index" -> call.index, "input" -> input)
          val full = callItem(call, status, arguments, input)
          emit(events, "response.output_item.done", "output_index" -> call.index, "item" -> full)
          items += full
        case _ =>
          emit(events, "response.function_call_arguments.done", "item_id" -> call.id, "output_index" -> call.index, "arguments" -> arguments)
          val full = callItem(call, status, arguments, "")
          emit(events, "response.output_item.done", "output_index" -> call.index, "item" -> full)
          items += full

    private def closeOpen(events: AnswerStream.Events, incomplete: Boolean): Unit =
      open.foreach { item =>
        open = None
        val text = item.text.result()
        item match
          case r: OpenReasoning =>
            emit(events, "response.reasoning_text.done", "item_id" -> r.id, "output_index" -> r.index, "content_index" -> 0, "text" -> text)
            val status = if incomplete then "incomplete" else "completed"
            val full = reasoningItem(r, status, ujson.Arr(ujson.Obj("type" -> "reasoning_text", "text" -> text)))
            emit(events, "response.output_item.done", "output_index" -> r.index, "item" -> full)
            items += full
          case t: OpenText =>
            emit(events, "response.output_text.done", "item_id" -> t.id, "output_index" -> t.index, "content_index" -> 0, "text" -> text)
            emit(events, "response.content_part.done", "item_id" -> t.id, "output_index" -> t.index, "content_index" -> 0,
              "part" -> textPart(text))
            val status = if incomplete then "incomplete" else "completed"
            val full = textItem(t, status, ujson.Arr(textPart(text)))
            emit(events, "response.output_item.done", "output_index" -> t.index, "item" -> full)
            items += full
          case c: OpenCall =>
            if !incomplete then closeCall(c, "completed", events)
      }

    private def textPiece(text: String, phase: Option[String], events: AnswerStream.Events): Unit =
      charge(text)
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
        emit(events, "response.created", "response" -> responseObject("in_progress", None))
        started = true
        emit(events, "response.in_progress", "response" -> responseObject("in_progress", None))

    def alive(events: AnswerStream.Events): Unit =
      start(events)
      emit(events, "response.in_progress", "response" -> responseObject("in_progress", None))

    def piece(part: Piece, events: AnswerStream.Events, logProbs: => Seq[scallama.TokenLogProb] = Nil): Unit = part match
      case Piece.Reasoning(text) if text.nonEmpty =>
        charge(text)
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
      case Piece.Commentary(text) if text.nonEmpty => textPiece(text, Some("commentary"), events)
      case Piece.Content(text) if text.nonEmpty    => textPiece(text, None, events)
      case Piece.CallStart(name) =>
        closeOpen(events, incomplete = false)
        val tool = table.getOrElse(name, ResponsesTools.Tool.Function(name, None))
        val prefix = tool match
          case _: ResponsesTools.Tool.Custom => "ctc_"
          case _ => "fc_"
        val call = OpenCall(items.length, nextId(prefix), nextId("call_"), tool)
        open = Some(call)
        openItem(call, events)
      case Piece.Arguments(text) =>
        if text.nonEmpty then charge(text)
        open match
          case Some(call: OpenCall) =>
            call.text ++= text
            call.tool match
              case _: ResponsesTools.Tool.Custom => ()
              case _ => if text.nonEmpty then
                emit(events, "response.function_call_arguments.delta", "item_id" -> call.id,
                  "output_index" -> call.index, "delta" -> text)
          case _ => ()
      case Piece.CallEnd(valid) =>
        open match
          case Some(call: OpenCall) if valid =>
            open = None
            closeCall(call, "completed", events)
          case _ => ()
      case Piece.Calls(found) =>
        found.foreach { call =>
          Seq(Piece.CallStart(call.name), Piece.Arguments(call.argumentsJson), Piece.CallEnd(true)).foreach(piece(_, events))
        }
      case _ => ()

    def finish(result: CompletionResult, reason: String, includeUsage: Boolean, events: AnswerStream.Events,
        logProbs: => Seq[scallama.TokenLogProb] = Nil): Unit =
      val cut = result.finish == FinishReason.Length || result.finish == FinishReason.Context
      if cut then
        open match
          case Some(_: OpenCall) => open = None
          case _ => closeOpen(events, incomplete = true)
        val body = responseObject("incomplete", Some(result), "incomplete_details" -> ujson.Obj("reason" -> "max_output_tokens"))
        terminal(events, "response.incomplete", body)
        ended = Some(Right(body))
      else
        closeOpen(events, incomplete = false)
        val body = responseObject("completed", Some(result))
        terminal(events, "response.completed", body)
        ended = Some(Right(body))

    def fail(refusal: Refusal, events: AnswerStream.Events): Unit =
      start(events)
      val body = responseObject("failed", None, "error" -> ujson.Obj("code" -> refusal.code, "message" -> refusal.message))
      terminal(events, "response.failed", body)
      ended = Some(Left(refusal))
