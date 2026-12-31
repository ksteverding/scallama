package scallama.server

import com.sun.net.httpserver.HttpExchange
import scallama.{Rejection, ResponsePart, SpeechResult}
import scallama.audio.Waveform

private[server] object RawSpeech:
  def stream(ex: HttpExchange, ingress: HttpIngress, format: SpeechFormat, rate: Int)(generate: => Either[Rejection, SpeechResult]): Unit =
    ingress.streaming(ex) { ring =>
      // A refusal may still replace the audio response until its first block.
      lazy val out =
        ex.getResponseHeaders.set("Content-Type", format.contentType)
        ingress.audioHeaders(ex)
        val body = ex.getResponseBody
        if format == SpeechFormat.Wav then body.write(Waveform.header(rate, None))
        body
      ring.reading {
        case ResponsePart.Sound(samples) => ingress.streamWrite {
          out.write(Waveform.pcm(samples))
          out.flush()
        }
        case _: ResponsePart.Text => ()
      }(generate) match
        case Left(rejection) =>
          // Once committed, ingress aborts the unfinished body on leaving the handler.
          if ex.getResponseCode < 0 then ingress.refuse(ex, HttpError.of(rejection))
        case Right(_) => ingress.finishAudio(out)
    }
