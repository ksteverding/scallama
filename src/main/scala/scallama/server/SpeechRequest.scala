package scallama.server

import scallama.SpeechResult
import scallama.audio.Waveform

/** The form in which `/v1/audio/speech` sends sound. `Pcm` is the bare samples: 16 bits, low byte first. */
private[server] enum SpeechFormat(val name: String):
  case Wav extends SpeechFormat("wav")
  case Pcm extends SpeechFormat("pcm")

  def contentType: String = s"audio/$name"

  def encode(said: SpeechResult): Array[Byte] = this match
    case Wav => Waveform.encode(said.samples, said.rate)
    case Pcm => Waveform.pcm(said.samples)

/** A request to read `text` aloud.
  *
  * @param voice    `female` or `male`
  * @param language a code or a name
  * @param stream   whether the sound is sent while it is made
  */
private[server] final case class SpeechRequest(text: String, voice: String, language: String, format: SpeechFormat, stream: Boolean)

private[server] object SpeechRequest:
  import JsonFields.Result

  def read(body: Array[Byte]): Result[SpeechRequest] =
    for
      json    <- RequestParser.document(body)
      request <- JsonFields.request(json)
      text    <- request.text("input").filter(_.nonEmpty).toRight(HttpError.invalid("'input' must be the text to read out"))
      format  <- format(request)
      stream  <- stream(request)
    yield SpeechRequest(text, request.text("voice").getOrElse("female"), request.text("language").getOrElse("en"), format, stream)

  private def format(request: JsonFields): Result[SpeechFormat] =
    request.raw("response_format").fold(Right(SpeechFormat.Wav)) { value =>
      SpeechFormat.values.find(format => value.strOpt.contains(format.name)).toRight(HttpError.invalid("'response_format' is wav or pcm"))
    }

  private def stream(request: JsonFields): Result[Boolean] =
    request.raw("stream").fold(Right(false))(_.boolOpt.toRight(HttpError.invalid("'stream' is true or false")))
