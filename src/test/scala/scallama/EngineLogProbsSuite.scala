package scallama

import scallama.sampling.{JsonGrammar, SamplingParams}
import Fixtures.ok
import scallama.server.OpenAiServer
import scallama.tokenizer.{Message, Role}
import java.net.URI
import java.net.http.{HttpClient, HttpRequest, HttpResponse}
import java.nio.charset.StandardCharsets.UTF_8
import scala.concurrent.duration.Duration
import scala.util.Using

/** End-to-end log-probability checks on a small local model. Skipped without the model or a CUDA device. */
class EngineLogProbsSuite extends munit.FunSuite:
  override val munitTimeout = Duration(5, "min")

  private val Model  = "qwen3:0.6b"
  private val prompt = Prompt.Chat(Seq(Message(Role.User, "What is the capital of France? Answer in one sentence.")))
  private val greedy = SamplingParams.Greedy

  private def ready(): Unit =
    assume(Fixtures.quantized.isDefined, s"model $Model is not available locally")
    assume(Fixtures.hasCuda, "no CUDA device")

  private val gpu = new Fixture[Engine]("gpu engine"):
    private var engine: Engine = null
    def apply(): Engine = { ready(); if engine == null then engine = Engine.load(Model); engine }
    override def afterAll(): Unit = if engine != null then engine.close()

  override def munitFixtures = List(gpu)

  test("greedy logprobs report chosen token, tops and bytes") {
    val request = CompletionRequest(prompt, greedy, maxTokens = 12, logProbs = Some(4))
    val result  = gpu().complete(request)().ok
    assertEquals(result.logProbs.length, result.completionTokens)
    result.logProbs.foreach { entry =>
      assert(entry.top.nonEmpty)
      assertEquals(entry.top.head.token, entry.token)
      assertEqualsDouble(entry.top.head.logProb, entry.logProb, 1e-9)
      assert(entry.logProb <= 0.0)
      assertEquals(entry.top.length, 4)
      entry.top.sliding(2).foreach {
        case Seq(a, b) => assert(a.logProb >= b.logProb)
        case _         => ()
      }
    }
    if result.finish == FinishReason.Length then
      val bytes = result.logProbs.flatMap(_.bytes.toSeq).toArray
      assertEquals(new String(bytes, UTF_8), result.text)

    val plain = gpu().complete(CompletionRequest(prompt, greedy, maxTokens = 12))().ok
    assertEquals(plain.logProbs, Nil)
    assertEquals(plain.text, result.text)
  }

  test("temperature 1 logprobs reflect the model softmax") {
    val sampling = SamplingParams(temperature = 1f, topK = 0, topP = 1f, seed = Some(7))
    val result = gpu().complete(CompletionRequest(prompt, sampling, maxTokens = 8, logProbs = Some(5)))().ok
    assert(result.logProbs.nonEmpty)
    result.logProbs.foreach { entry =>
      val probs = entry.top.map(alt => Math.exp(alt.logProb))
      probs.foreach(p => assert(p > 0.0 && p <= 1.0, p.toString))
      assert(probs.sum <= 1.0 + 1e-9, probs.sum.toString)
    }
  }

  test("logprobs with a JSON grammar are rejected") {
    val schema = ujson.Obj("type" -> "object", "properties" -> ujson.Obj("x" -> ujson.Obj("type" -> "string")))
    val grammar = JsonGrammar.compile(schema).toOption.get
    val result = gpu().complete(CompletionRequest(prompt, greedy, maxTokens = 8, grammar = Some(grammar), logProbs = Some(2)))()
    assert(result.left.exists(_.isInstanceOf[Rejection.Unsupported]))
  }

  test("HTTP logprobs: whole, streamed and structured refusal") {
    Using.resource(OpenAiServer(gpu(), new java.net.InetSocketAddress("127.0.0.1", 0))) { server =>
      server.start()
      val client = HttpClient.newHttpClient()
      def post(path: String, body: String): HttpResponse[String] =
        client.send(
          HttpRequest.newBuilder(URI.create(s"http://127.0.0.1:${server.address.getPort}$path")).POST(HttpRequest.BodyPublishers.ofString(body)).build(),
          HttpResponse.BodyHandlers.ofString(),
        )
      val base = """{"messages":[{"role":"user","content":"What is the capital of France? Answer in one sentence."}],"temperature":0,"max_tokens":8,"logprobs":true,"top_logprobs":2"""

      val plain = post("/v1/chat/completions", base + "}")
      assertEquals(plain.statusCode, 200)
      val json = ujson.read(plain.body)
      val content = json("choices")(0)("logprobs")("content").arr
      assertEquals(content.length, json("usage")("completion_tokens").num.toInt)
      content.foreach { entry =>
        assert(entry("token").str.nonEmpty)
        assert(entry("logprob").num <= 0.0)
        assert(entry("bytes").arr.nonEmpty)
        assertEquals(entry("top_logprobs").arr.length, 2)
      }

      val streamed = post("/v1/chat/completions", base + ""","stream":true}""")
      assertEquals(streamed.statusCode, 200)
      val events = streamed.body.split("\n\n").map(_.stripPrefix("data: ")).filter(_.nonEmpty)
      assertEquals(events.last, "[DONE]")
      val chunks = events.init.map(ujson.read(_)).flatMap(_("choices").arr)
      val streamContent = chunks.flatMap(_.obj.get("logprobs")).flatMap(_("content").arr)
      assertEquals(streamContent.length, content.length)
      assertEquals(streamContent.map(_("token").str).toList, content.map(_("token").str).toList)

      val refused = post("/v1/chat/completions", """{"messages":[{"role":"user","content":"hi"}],"logprobs":true,"response_format":{"type":"json_object"}}""")
      assertEquals(refused.statusCode, 400)
    }
  }
