package scallama

import java.net.URI
import java.net.http.{HttpClient, HttpRequest, HttpResponse}
import java.nio.charset.StandardCharsets.UTF_8
import scala.concurrent.duration.*
import scala.util.Using
import scallama.model.ModelStore
import scallama.server.{EmbeddingEndpoint, OpenAiServer, RequestParser}

/** The dual-model routes can be checked without binding a listener. The host run
  * also uses the socket, /v1/models and both workers under overlapping requests.
  */
class EncoderServingSuite extends munit.FunSuite:
  override val munitTimeout = 10.minutes

  test("a decoder and an encoder serve their own requests in one process") {
    val decoder = "qwen3:0.6b"
    val encoder = "all-minilm"
    val card = sys.env.get("SCALLAMA_ENCODER_CUDA").contains("1")
    val installed = Seq(decoder, encoder).forall(ModelStore.resolve(_).isRight)
    if card then assert(Fixtures.hasCuda && installed, s"card serving requires CUDA, $decoder and $encoder")
    assume(installed, s"requires $decoder and $encoder")
    val options = EngineOptions(device = if card then Device.Auto else Device.Cpu, contextSize = 64, parallel = 2)
    Using.Manager { use =>
      val vectors = use(Engine.load(encoder, options))
      val text = use(Engine.load(decoder, options))
      if card then assert(vectors.backendName.startsWith("cuda:") && text.backendName.startsWith("cuda:"))
      val body = ujson.Obj("model" -> encoder, "input" -> Seq("a red bag", "blue"))
      val bytes = ujson.write(body).getBytes(UTF_8)
      val native = EmbeddingEndpoint.Ollama.answer(text, bytes, Some(vectors)).toOption.get
      val openai = EmbeddingEndpoint.OpenAI.answer(text, bytes, Some(vectors)).toOption.get
      assertEquals(openai("model").str, encoder)
      assertEquals(native("embeddings"), ujson.Arr.from(openai("data").arr.map(_("embedding"))))
      val unknown = ujson.write(ujson.Obj("model" -> "missing", "input" -> "go")).getBytes(UTF_8)
      assertEquals(EmbeddingEndpoint.OpenAI.answer(text, unknown, Some(vectors)).left.toOption.get.status, 404)
      val parser = new RequestParser(decoder, false, false, false, checkModel = true)
      assertEquals(parser.parse(bytes, chat = false).left.toOption.get.status, 404)
      if sys.env.get("SCALLAMA_ENCODER_HTTP").contains("1") then
        val server = use(OpenAiServer(text, new java.net.InetSocketAddress("localhost", 0), Some(vectors)))
        server.start()
        Using.resource(new java.net.Socket("localhost", server.address.getPort)) { half =>
          half.setSoTimeout(10000)
          val head = s"POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Length: ${bytes.length}\r\nConnection: close\r\n\r\n"
          half.getOutputStream.write(head.getBytes(UTF_8) ++ bytes)
          half.shutdownOutput()
          val response = new String(half.getInputStream.readAllBytes(), UTF_8)
          assert(response.startsWith("HTTP/1.1 200"), response)
          assertEquals(ujson.read(response.split("\r\n\r\n", 2)(1))("data"), openai("data"))
        }
        val client = use(HttpClient.newHttpClient())
        def request(path: String) = HttpRequest.newBuilder(URI.create(s"http://localhost:${server.address.getPort}$path"))
        def post(path: String, payload: ujson.Value) = client.sendAsync(
          request(path).POST(HttpRequest.BodyPublishers.ofString(ujson.write(payload))).build(), HttpResponse.BodyHandlers.ofString())
        for path <- Seq("/api/embed", "/v1/embeddings") do
          // The publisher has no known length, so the JDK sends a chunked body.
          val huge = HttpRequest.BodyPublishers.ofInputStream(() => new java.io.ByteArrayInputStream(new Array[Byte]((4 << 20) + 8192)))
          val refused = client.send(request(path).POST(huge).build(), HttpResponse.BodyHandlers.ofString())
          assertEquals(refused.statusCode(), 413)
          val error = ujson.read(refused.body())("error")
          assert((if path == "/api/embed" then error.str else error("message").str).contains("body"))
        val listed = client.send(request("/v1/models").GET().build(), HttpResponse.BodyHandlers.ofString())
        assertEquals(ujson.read(listed.body())("data").arr.map(_("id").str).toSet, Set(decoder, encoder))
        for api <- EmbeddingEndpoint.values do
          val refused = post(api.path, ujson.Obj("model" -> "absent", "input" -> "go")).join()
          assertEquals(refused.statusCode(), 404)
          val error = ujson.read(refused.body())("error")
          if api == EmbeddingEndpoint.Ollama then assert(error.str.contains("absent"))
          else assertEquals(error("code").str, "model_not_found")
        val generated = post("/v1/completions", ujson.Obj("model" -> decoder, "prompt" -> "The capital of France is", "temperature" -> 0, "max_tokens" -> 1))
        val embedded = post("/v1/embeddings", body)
        assertEquals(embedded.join().statusCode(), 200)
        assertEquals(ujson.read(embedded.join().body())("data"), openai("data"))
        assertEquals(generated.join().statusCode(), 200)
        assertEquals(ujson.read(generated.join().body())("model").str, decoder)
      assertEquals(vectors.encoderCpuFallbacks, 0L)
    }.get
  }
