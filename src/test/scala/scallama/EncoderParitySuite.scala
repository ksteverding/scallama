package scallama

import java.nio.{ByteBuffer, ByteOrder}
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import java.util.Base64
import scala.concurrent.duration.*
import scala.util.Using
import scallama.model.{Architecture, ModelStore, Pooling}
import scallama.server.{EmbeddingEndpoint, OpenAiServer}
import java.net.URI
import java.net.http.{HttpClient, HttpRequest, HttpResponse}

class EncoderParitySuite extends munit.FunSuite with EncoderChecks:
  override val munitTimeout = 10.minutes

  private val card = sys.env.get("SCALLAMA_ENCODER_CUDA").contains("1")
  private val device = if card then Device.Auto else Device.Cpu
  private val label = if card then "CUDA" else "CPU"
  private val fixtures = Path.of("tools/measure/fixtures")
  private def json(path: Path) = ujson.read(Files.readString(path))
  private lazy val cases = json(fixtures.resolve("encoder-inputs.json"))
  private lazy val inputs = cases("inputs").obj.toVector.map((k, v) => k -> v.str)
  private def reference(v: ujson.Value): Vector[Double] =
    val bytes = ByteBuffer.wrap(Base64.getDecoder.decode(v("f32le").str)).order(ByteOrder.LITTLE_ENDIAN)
    Vector.fill(bytes.remaining / 4)(bytes.getFloat().toDouble)
  private def dot(a: Seq[Double], b: Seq[Double]) = a.lazyZip(b).map(_ * _).sum
  private def cosine(a: Seq[Double], b: Seq[Double]) = dot(a, b) / math.sqrt(dot(a, a) * dot(b, b))

  private def fullWindow(endpoint: EndpointCheck, name: String, limit: Int): Unit =
    val boundary = "go " * (limit - 2)
    val exact = endpoint.answer(EmbeddingEndpoint.OpenAI, ujson.Obj("input" -> boundary))
    val over = endpoint.answer(EmbeddingEndpoint.Ollama, ujson.Obj("model" -> name, "input" -> (boundary + "go ")))
    assertEquals(exact("usage")("total_tokens").num.toInt, limit)
    assertEquals(over("prompt_eval_count").num.toInt, limit)
    assertEquals(over("embeddings")(0), exact("data")(0)("embedding"))
    println(s"$name exact fit and truncated input match at $limit tokens")

  private val models = Seq(
    ("all-minilm", Architecture.Bert, 6, 384, 12, 512, Pooling.Mean),
    ("mxbai-embed-large", Architecture.Bert, 24, 1024, 16, 512, Pooling.First),
    ("bge-m3", Architecture.Bert, 24, 1024, 16, 8192, Pooling.First),
    ("nomic-embed-text", Architecture.NomicBert, 12, 768, 12, 2048, Pooling.Mean),
  )

  for (name, arch, layers, width, heads, context, pool) <- models do test(s"$name $label embeddings and framed IDs against the reference") {
    val path = ModelStore.resolve(name).toOption
    if card then
      assert(Fixtures.hasCuda, "SCALLAMA_ENCODER_CUDA=1 requires a working NVIDIA device")
      assert(path.isDefined, s"card parity requires $name")
    assume(path.isDefined, s"$name is absent from the local Ollama store")
    val offline = json(fixtures.resolve("encoders").resolve(name + ".json"))
    assertEquals(path.get.getFileName.toString, offline("gguf").str.replace(':', '-'))
    val liveDir = Path.of(sys.env.getOrElse("SCALLAMA_ENCODER_REFERENCE", "target/encoder-reference"))
    val livePath = liveDir.resolve(name + ".json")
    val live = Option.when(Files.isRegularFile(livePath))(json(livePath))
    if card || sys.env.contains("SCALLAMA_ENCODER_REFERENCE") then assert(live.isDefined, s"missing capture $livePath")
    val options = EngineOptions(device = device, contextAsFits = true)
    val cpu = Option.when(card) {
      Using.resource(Engine.load(name, options.copy(device = Device.Cpu))) { processor =>
        val vectors = processor.embedAll(inputs.map(_._2)).fold(r => fail(r.message), identity)
        inputs.map(_._1).zip(vectors.map(_.vector.toVector.map(_.toDouble))).toMap
      }
    }
    val long = sys.env.get("SCALLAMA_ENCODER_LONG").contains("1")
    Using.resource(Engine.load(name, options)) { engine =>
      if card then assert(engine.backendName.startsWith("cuda:"), engine.backendName)
      Using.resource(EndpointCheck(engine)) { endpoint =>
        val config = engine.config
        assertEquals((config.architecture, config.layers, config.dim, config.heads, config.trainedContext, config.pooling), (arch, layers, width, heads, context, Some(pool)))
        assertEquals(config.layerNormEps, if name == "bge-m3" then 1e-5f else 1e-12f)
        assert(!config.causal && config.ffnDim == width * 4)
        assertEquals(engine.kvCacheFormat, "none")
        if arch == Architecture.NomicBert then assertEquals(config.attention(0).ropeBase, 1000f)
        else assertEquals(config.attention(0).rotated, Some(0))

        val limit = engine.slotContext
        assertEquals(limit, if name == "all-minilm" then 256 else context)
        val word = "go "
        val boundary = word * (limit - 2)
        val framed = engine.tokenizer.bos.toVector ++ engine.tokenizer.encode(boundary) ++ engine.tokenizer.closing
        assertEquals(framed.length, limit)
        assertEquals(engine.embed(boundary + word), Left(Rejection.ContextOverflow(limit + 1, limit)))
        val clipped = EmbeddingRequests.tokens(engine.tokenizer, Seq(boundary + word), limit, context, truncate = true)
        assertEquals(clipped.toOption.get.head.toVector, framed)
        // BGE's independent full-window oracle runs in EncoderContextSuite.
        if name != "bge-m3" && long then fullWindow(endpoint, name, limit)

        val counts = inputs.map { (key, sentence) =>
          val tokenizer = engine.tokenizer
          val ids = tokenizer.bos.toVector ++ tokenizer.encode(sentence) ++ tokenizer.closing
          assertEquals(ids, offline("inputs")(key)("ids").arr.toVector.map(_.num.toInt), s"$name $key IDs")
          ids.size
        }
        val request = ujson.Obj("model" -> (name + ":latest"), "input" -> inputs.map(_._2))
        val native = endpoint.answer(EmbeddingEndpoint.Ollama, request)
        assertEquals(native("model").str, name + ":latest")
        assertEquals(native("prompt_eval_count").num.toInt, counts.sum)
        val got = native("embeddings").arr.toVector.map(_.arr.toVector.map(_.num))
        if name == "mxbai-embed-large" || name == "nomic-embed-text" then
          val prefix = got.head.take(128)
          val norm = math.sqrt(dot(prefix, prefix))
          for api <- EmbeddingEndpoint.values do
            val reduced = endpoint.answer(api, ujson.Obj("model" -> name, "input" -> inputs.head._2, "dimensions" -> 128))
            val vector = if api == EmbeddingEndpoint.OpenAI then reduced("data")(0)("embedding") else reduced("embeddings")(0)
            val values = vector.arr.toVector.map(_.num)
            assertEquals(values.size, 128)
            assertEqualsDouble(dot(values, values), 1.0, 1e-5)
            values.lazyZip(prefix).foreach((got, x) => assertEqualsDouble(got, x / norm, if card then 0.001 else 1e-6))
        val tokenRows = inputs.map((key, _) => offline("inputs")(key)("ids"))
        val opened = endpoint.answer(EmbeddingEndpoint.OpenAI, ujson.Obj("model" -> name, "input" -> tokenRows))
        assertEquals(opened("usage")("total_tokens").num.toInt, counts.sum)
        assertEquals(opened("data").arr.size, inputs.size)
        opened("data").arr.zipWithIndex.foreach { (entry, i) =>
          assertEquals(entry("index").num.toInt, i)
          assertEquals(entry("embedding"), native("embeddings")(i))
        }
        val singles = inputs.indices.map { i =>
          val input = if inputs(i)._2.isEmpty then tokenRows(i) else ujson.Str(inputs(i)._2)
          val single = endpoint.answer(EmbeddingEndpoint.OpenAI, ujson.Obj("input" -> input))
          val vector = single("data")(0)("embedding").arr.toVector.map(_.num)
          sameEmbedding(vector, got(i), card, s"$name ${inputs(i)._1}")
          assertEqualsDouble(dot(vector, vector), 1.0, 1e-5)
          vector
        }
        if card then
          val closestFloor = singles.lazyZip(got).map(cosine).min
          val largestDelta = singles.lazyZip(got).flatMap((a, b) => a.lazyZip(b).map((x, y) => math.abs(x - y))).max
          println(f"$name alone vs packed: minimum cosine $closestFloor%.8f, largest component difference $largestDelta%.8f")
        val results = inputs.map(_._1).zip(got).toMap
        def check(label: String, oracle: Map[String, Seq[Double]]): Unit =
          val scores = inputs.zip(singles).map { case ((key, _), single) =>
            val v = results(key)
            assertEquals(v.size, width)
            assertEquals(oracle(key).size, width)
            assertEqualsDouble(dot(v, v), 1.0, 1e-5)
            val similarity = cosine(v, oracle(key))
            assert(similarity >= 0.999, s"$key $similarity")
            val alone = cosine(single, oracle(key))
            assert(alone >= 0.999, s"$key alone $alone")
            f"$similarity%.8f"
          }
          val documents = cases("documents").arr.toVector.map(_.str)
          val nearest = cases("queries").arr.toVector.map(_.str).map { query =>
            def similarities(v: Map[String, Seq[Double]]) = documents.map(d => cosine(v(query), v(d)))
            val scores = similarities(results)
            val expected = similarities(oracle)
            scores.lazyZip(expected).foreach((a, b) => assertEqualsDouble(a, b, 0.01))
            val ranked = documents.indices.sortBy(i => -scores(i))
            assert(scores(ranked(0)) > scores(ranked(1)) + 0.1, s"$name $query ordering")
            assertEquals(ranked.head, documents.indices.maxBy(expected))
            documents(ranked.head)
          }
          println(s"$name $label: ${scores.mkString(" ")}; nearest ${nearest.mkString(", ")}")
        check("bundled runner", inputs.map((k, _) => k -> reference(offline("inputs")(k))).toMap)
        cpu.foreach(check("scallama CPU", _))
        live.foreach { capture =>
          assertEquals(capture("source").str, "Ollama /api/embed")
          assertEquals(capture("tag").str, name + ":latest")
          val expected = inputs.zip(counts).map { case ((k, sentence), n) =>
            val row = capture("inputs")(k)
            assertEquals(row("text").str, sentence)
            assert(!row.obj.contains("error"), s"Ollama refused $name $k: ${row.obj.get("error")}")
            assertEquals(row("tokens").num.toInt, n)
            k -> row("vector").arr.toVector.map(_.num)
          }.toMap
          check("Ollama HTTP", expected)
        }
        assertEquals(engine.encoderCpuFallbacks, 0L)
        if name == "nomic-embed-text" then assert(cosine(results("nomic-query"), results("nomic-document")) < 0.999)
      }
    }
    // Exact mode exercises the same FP32 row products used below compute capability 6.1.
    cpu.foreach { processor =>
      Using.resource(Engine.load(name, options.copy(exact = true))) { portable =>
        assert(portable.backendName.startsWith("cuda:"), portable.backendName)
        val packed = portable.embedAll(inputs.map(_._2)).fold(r => fail(r.message), identity)
        assertEquals(packed.size, inputs.size)
        inputs.zip(packed).foreach { case ((key, text), vector) =>
          val single = portable.embed(text).fold(r => fail(r.message), identity)
          assertEquals(single.vector.toVector, vector.vector.toVector, key)
          val similarity = cosine(vector.vector.iterator.map(_.toDouble).toVector, processor(key))
          assert(similarity >= 0.999, s"$name FP32 CUDA $key $similarity")
        }
        assertEquals(portable.encoderCpuFallbacks, 0L)
      }
    }
    if name == "all-minilm" && long then
      Using.resource(Engine.load(name, options.copy(contextAsFits = false, contextSize = context))) { extended =>
        assertEquals(extended.slotContext, 512)
        assertEquals(extended.embed("go " * 511), Left(Rejection.ContextOverflow(513, 512)))
        Using.resource(EndpointCheck(extended))(fullWindow(_, name, context))
        assertEquals(extended.encoderCpuFallbacks, 0L)
      }
  }

  /** Enable the socket transport on a host that permits binding. Both routes use the same
    * handlers and normal Engine.load in the in-process run.
    */
  private final class EndpointCheck(engine: Engine) extends AutoCloseable:
    private val server = Option.when(sys.env.get("SCALLAMA_ENCODER_HTTP").contains("1")) {
      val listener = OpenAiServer(engine, new java.net.InetSocketAddress("localhost", 0))
      listener.start()
      listener
    }
    private lazy val client = HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1).build()
    def answer(api: EmbeddingEndpoint, body: ujson.Value): ujson.Value =
      val bytes = ujson.write(body).getBytes(UTF_8)
      server match
        case None => api.answer(engine, bytes).fold(r => fail(r.message), identity)
        case Some(http) =>
          val url = URI.create(s"http://localhost:${http.address.getPort}${api.path}")
          val req = HttpRequest.newBuilder(url).header("Content-Type", "application/json")
            .POST(HttpRequest.BodyPublishers.ofByteArray(bytes)).build()
          val response = client.send(req, HttpResponse.BodyHandlers.ofString())
          assertEquals(response.statusCode(), 200, response.body().take(500))
          ujson.read(response.body())
    def close(): Unit =
      server.foreach { s =>
        s.close()
        client.close()
      }
