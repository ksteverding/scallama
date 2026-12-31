package scallama.server

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, IOException}
import java.net.{HttpURLConnection, InetSocketAddress, SocketTimeoutException, URI}
import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.CompletableFuture
import scala.util.Using
import scallama.{CompletionRequest, FinishReason, OutputHandover, Prompt, Rejection, ResponsePart, ServingLimits, SpeechResult}
import scallama.audio.Waveform
import scallama.tokenizer.SampledText

class SpeechHandoverSuite extends munit.FunSuite:
  private val rate = 24000
  private val samples = Array(0.25f, -0.5f)
  private val tail = Array(0.75f)
  private val end = SpeechResult("said", Array.emptyFloatArray, rate, 2, 3, FinishReason.Stop)

  /** Queue the last block before publishing the terminal result. Every slot is in use. */
  private def speak(): Either[Rejection, SpeechResult] =
    val ring = OutputHandover.current.get
    ring.offer(ResponsePart.Text(SampledText("said"), Nil))
    ring.offer(ResponsePart.Sound(samples))
    ring.offer(ResponsePart.Sound(tail))
    OutputHandover.await(CompletableFuture.completedFuture(Right(end)))

  test("spoken SSE drains transcript, samples and vocoder tail before finish and usage") {
    val events = Vector.newBuilder[String]
    val parsed = Parsed(CompletionRequest(Prompt.Raw("b")), stream = true, includeUsage = true, aloud = true)
    val writer = AudioStream(parsed, ChatEvents.Reply("voice", true), s => { events += s; () }, _ => false)
    writer.run(OutputHandover(3, 2048, () => fail("unexpected overflow")))(speak())
    val all = events.result()
    assertEquals(all.last, "[DONE]")
    val json = all.init.map(ujson.read(_))
    val deltas = json.init.map(_("choices")(0)("delta"))
    assertEquals(deltas(1)("audio")("transcript").str, "said")
    val blocks = deltas.slice(2, 4).flatMap(d => java.util.Base64.getDecoder.decode(d("audio")("data").str))
    assertEquals(blocks, Waveform.pcm(samples ++ tail).toVector)
    assertEquals(json(4)("choices")(0)("finish_reason").str, "stop")
    assertEquals(json.last("usage")("completion_tokens").num, 3d)
  }

  test("a speech exception before the first event gives an HTTP error") {
    val ingress = HttpIngress(ServingLimits.resolve(64L << 20, Map.empty))
    val wire = ByteArrayOutputStream()
    val ex = HttpIngressSuite.Exchange("/v1/chat/completions", ByteArrayInputStream(Array.emptyByteArray), wire)
    val parsed = Parsed(CompletionRequest(Prompt.Raw("b")), stream = true, includeUsage = false, aloud = true)
    Console.withErr(ByteArrayOutputStream()) {
      ingress.handle(ex, Some("POST"), true) { _ =>
        ingress.streaming(ex) { ring =>
          val writer = AudioStream(parsed, ChatEvents.Reply("voice", true), ingress.events(ex), ingress.refuseBeforeStart(ex))
          writer.run(ring)(throw IllegalStateException("voice failed"))
        }
      }
    }
    assertEquals(ex.status, 500)
    val error = ujson.read(wire.toByteArray)("error")
    assertEquals(error("code").str, "internal_error")
    assertEquals(error("message").str, "voice failed")
  }

  test("raw speech sends one WAV header or bare PCM and keeps the final block") {
    val limits = ServingLimits.resolve(64L << 20, Map.empty).copy(handoverEntries = 3)
    for format <- SpeechFormat.values do
      val ingress = HttpIngress(limits)
      val wire = ByteArrayOutputStream()
      val ex = HttpIngressSuite.Exchange("/v1/audio/speech", ByteArrayInputStream(Array.emptyByteArray), wire)
      ingress.handle(ex, Some("POST"), true)(_ => RawSpeech.stream(ex, ingress, format, rate)(speak()))
      val header = if format == SpeechFormat.Wav then Waveform.header(rate, None) else Array.emptyByteArray
      assertEquals(ex.status, 200)
      assertEquals(ex.headers.getFirst("Content-Type"), format.contentType)
      assertEquals(wire.toByteArray.toVector, (header ++ Waveform.pcm(samples ++ tail)).toVector)
  }

  test("a producer refusal after flushed PCM interrupts the HTTP body") {
    val ingress = HttpIngress(ServingLimits.resolve(64L << 20, Map.empty))
    val reply = CompletableFuture[Either[Rejection, SpeechResult]]()
    val path = "/v1/audio/speech"
    val http = OpenAiServer.listener(InetSocketAddress("127.0.0.1", 0))
    try
      http.createContext(path, ex => ingress.handle(ex, Some("POST"), true) { _ =>
        RawSpeech.stream(ex, ingress, SpeechFormat.Pcm, rate) {
          OutputHandover.current.get.offer(ResponsePart.Sound(samples))
          OutputHandover.await(reply)
        }
      })
      http.start()
      val connection = URI.create(s"http://127.0.0.1:${http.getAddress.getPort}$path").toURL.openConnection() match
        case client: HttpURLConnection => client
        case _ => fail("expected HTTP")
      try
        connection.setRequestMethod("POST")
        connection.setDoOutput(true)
        connection.setConnectTimeout(5000)
        connection.setReadTimeout(5000)
        connection.setRequestProperty("Content-Type", "application/json")
        val body = """{"input":"read this","stream":true,"response_format":"pcm"}""".getBytes(UTF_8)
        Using.resource(connection.getOutputStream)(_.write(body))
        assertEquals(connection.getResponseCode, 200)
        Using.resource(connection.getInputStream) { in =>
          val pcm = Waveform.pcm(samples)
          assertEquals(in.readNBytes(pcm.length).toVector, pcm.toVector)
          // Settle the producer only once the reader has received the first block.
          reply.complete(Left(Rejection.Closed)): Unit
          val error = intercept[IOException](in.read())
          assert(!error.isInstanceOf[SocketTimeoutException])
        }
      finally connection.disconnect()
    finally
      reply.complete(Left(Rejection.Closed)): Unit
      http.stop(0)
  }

  test("a six-frame block fits the minimum supported payload and leaves in bounded PCM slices") {
    val limits = ServingLimits.resolve(64L << 20, Map("SCALLAMA_SERVE_HANDOVER_BYTES" -> "49152"))
    val ring = OutputHandover(limits.handoverEntries, limits.handoverBytes, () => fail("one vocoder burst overflowed"))
    val pcm = Array.tabulate(6 * 1920)(_.toFloat)
    ring.offer(ResponsePart.Sound(pcm))
    val chunks = Vector.newBuilder[Array[Float]]
    ring.reading {
      case ResponsePart.Sound(block) => chunks += block
      case _ => fail("unexpected text")
    }(OutputHandover.await(CompletableFuture.completedFuture(())))
    val seen = chunks.result()
    assert(seen.size > 1)
    assertEquals(seen.flatten, pcm.toVector)
  }

  test("default bounds retain ten seconds of 24 kHz PCM interleaved with transcript") {
    val limits = ServingLimits.resolve(64L << 20, Map.empty)
    val ring = OutputHandover(limits.handoverEntries, limits.handoverBytes, () => fail("PCM exceeded defaults"))
    val pcm = Array.tabulate(rate * limits.streamWriteSeconds)(_.toFloat)
    pcm.grouped(6 * 1920).foreach { samples =>
      ring.offer(ResponsePart.Text(SampledText("word"), Nil))
      ring.offer(ResponsePart.Sound(samples))
    }
    val got = Array.newBuilder[Float]
    ring.reading {
      case ResponsePart.Sound(block) => got ++= block
      case _ => ()
    }(OutputHandover.await(CompletableFuture.completedFuture(())))
    assert(java.util.Arrays.equals(got.result(), pcm))
  }

  test("the smallest payload also accepts the whole vocoder burst with a one-cell handover") {
    val limits = ServingLimits.resolve(64L << 20, Map("SCALLAMA_SERVE_HANDOVER_BYTES" -> "49152")).copy(handoverEntries = 1)
    val ring = OutputHandover(limits.handoverEntries, limits.handoverBytes, () => fail("empty handover refused a burst"))
    val pcm = Array.fill(6 * 1920)(1f)
    ring.offer(ResponsePart.Sound(pcm))
    ring.reading {
      case ResponsePart.Sound(block) => assert(java.util.Arrays.equals(block, pcm))
      case _ => fail("unexpected text")
    }(OutputHandover.await(CompletableFuture.completedFuture(())))
  }

  test("a speech refusal greets the stream only if it could not be sent as an HTTP error"):
    for handled <- Seq(true, false) do
      val events = Vector.newBuilder[String]
      val parsed = Parsed(CompletionRequest(Prompt.Raw("b")), stream = true, includeUsage = false, aloud = true)
      val stream = new AnswerStream.Events:
        def apply(data: String): Unit = events += data
      def refuse(refusal: HttpError): Boolean =
        assertEquals(refusal, HttpError.of(Rejection.Busy))
        events += "refused"
        handled
      val writer = AudioStream(parsed, ChatEvents.Reply("voice", true), stream, refuse)
      writer.run(OutputHandover(1, 2048, () => fail("unexpected overflow")))(Left(Rejection.Busy))
      val all = events.result()
      if handled then assertEquals(all, Vector("refused"))
      else
        assertEquals(all.size, 3)
        assertEquals(all.head, "refused")
        assertEquals(ujson.read(all(1))("choices")(0)("delta")("role").str, "assistant")
        assertEquals(all.last, HttpError.of(Rejection.Busy).json().render())
