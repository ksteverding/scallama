package scallama.server

import java.nio.charset.StandardCharsets.UTF_8

class SpeechRequestSuite extends munit.FunSuite:
  private def read(json: String) = SpeechRequest.read(json.getBytes(UTF_8))

  private def refused(json: String): String = read(json).fold(_.message, request => fail(s"was read as $request"))

  test("a request with a text alone is a WAV file of the female voice in English") {
    assertEquals(read("""{"input": "Good morning."}"""), Right(SpeechRequest("Good morning.", "female", "en", SpeechFormat.Wav, stream = false)))
  }

  test("every field is read") {
    val json = """{"input": "Guten Morgen.", "voice": "male", "language": "de", "response_format": "pcm", "stream": true}"""
    assertEquals(read(json), Right(SpeechRequest("Guten Morgen.", "male", "de", SpeechFormat.Pcm, stream = true)))
  }

  test("a voice or a language that is no string is passed over") {
    assertEquals(read("""{"input": "a", "voice": 1, "language": null}"""), read("""{"input": "a"}"""))
  }

  test("what is wrong is named, and the first fault counts") {
    assertEquals(refused("[]"), "request body must be a JSON object")
    for json <- Seq("{}", """{"input": ""}""", """{"input": 1}""", """{"input": null, "stream": 1}""") do
      assertEquals(refused(json), "'input' must be the text to read out")
    for format <- Seq("\"mp3\"", "\"WAV\"", "null", "1") do
      assertEquals(refused(s"""{"input": "a", "response_format": $format, "stream": 1}"""), "'response_format' is wav or pcm")
    for stream <- Seq("\"true\"", "null", "1") do
      assertEquals(refused(s"""{"input": "a", "stream": $stream}"""), "'stream' is true or false")
  }
