package scallama.server

import scallama.{OutputHandover, Rejection, ResponsePart, SpeechResult, WorkScope}
import scallama.audio.Waveform
import java.io.IOException
import java.util.{Base64, UUID}
import scala.util.control.NonFatal

/** One spoken answer is sent as server-sent events. Words go in `delta.audio.transcript` and
  * also as `content`. Sound goes in `delta.audio.data` as base64 of 16-bit samples, low byte
  * first. A failure after the status line ends the stream with one error event, and only while
  * the writer still works.
  */
private[server] final class AudioStream(parsed: Parsed, reply: ChatEvents.Reply, event: AnswerStream.Events, refuseBeforeStart: HttpError => Boolean):
  def run(ring: OutputHandover)(generate: => Either[Rejection, SpeechResult]): Unit =
    val id = s"audio-${UUID.randomUUID}"
    def send(delta: ujson.Obj, text: String = "", finish: ujson.Value = ujson.Null): Unit =
      event(reply.chunk(delta, text, finish).render())
    lazy val greeting = send(ujson.Obj("role" -> "assistant", "content" -> ""))
    def part(delta: ujson.Obj, text: String = ""): Unit =
      greeting
      send(delta, text)
    def endRefusal(refusal: HttpError, greet: Boolean): Unit =
      if !refuseBeforeStart(refusal) then
        if greet then greeting
        event.end(Seq(refusal.json().render()))
    try
      val said = ring.reading({
        case ResponsePart.Text(batch, _, _) if batch.text.nonEmpty =>
          part(ujson.Obj("content" -> batch.text, "audio" -> ujson.Obj("id" -> id, "transcript" -> batch.text)), batch.text)
        case _: ResponsePart.Text => ()
        case ResponsePart.Sound(samples) =>
          part(ujson.Obj("audio" -> ujson.Obj("id" -> id, "data" -> Base64.getEncoder.encodeToString(Waveform.pcm(samples)))))
      }, () => event.alive())(generate)
      said match
        case Left(rejection) =>
          endRefusal(HttpError.of(rejection), greet = true)
        case Right(all) =>
          greeting
          val usage = Option.when(parsed.includeUsage)(ujson.Obj("prompt_tokens" -> all.promptTokens, "completion_tokens" -> all.steps,
            "total_tokens" -> (all.promptTokens + all.steps)))
          ChatEvents.finishLines(reply, event, reply.chunk(ujson.Obj(), "", all.finish.tag).render(), usage)
    catch
      case gone: IOException => throw gone
      case NonFatal(e) =>
        WorkScope.check()
        Console.err.println(s"request failed: $e")
        endRefusal(HttpError.failure(e), greet = false)
