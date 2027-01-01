package scallama.server

import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.atomic.AtomicInteger
import scala.util.Using
import scallama.{Device, Engine, EngineOptions, WorkQueue}
import scallama.backend.CpuBackend
import scallama.gguf.GgufFile
import scallama.model.{JacobianLens, LensWatchSuite}

/** Server-side Step 1 watch words: `lens.watch` on whole and streamed completions, server-level
  * Jacobian lens (`serve --lens FILE`), generated position alignment, `"last"` answer checking,
  * validation, and zero overhead on plain requests.
  */
class LensWatchServerSuite extends munit.FunSuite:
  private def postRaw(routes: OpenAiRoutes, path: String, body: ujson.Obj): (Int, String) =
    val bytes = body.render().getBytes(UTF_8)
    val out   = ByteArrayOutputStream()
    val ex    = new HttpIngressSuite.Exchange(path, ByteArrayInputStream(bytes), out)
    routes.route(ex)
    (ex.status, new String(out.toByteArray, UTF_8))

  private def post(routes: OpenAiRoutes, path: String, body: ujson.Obj): (Int, ujson.Value) =
    val (status, text) = postRaw(routes, path, body)
    (status, ujson.read(text))

  test("server lens.watch works whole and streamed with server Jacobian lens, aligns generated positions, and adds zero calls when unused") {
    LensWatchSuite.withWordModel { (modelPath, lensPath, _) =>
      val reads   = new AtomicInteger(0)
      val matmuls = new AtomicInteger(0)
      val counting = new CpuBackend:
        override def read(src: Buf, offset: Int, dst: Array[Float]): Unit = { reads.incrementAndGet(); super.read(src, offset, dst) }
        override def matmul(x: Buf, n: Int)(products: (Weight, Buf)*): Unit = { matmuls.incrementAndGet(); super.matmul(x, n)(products*) }

      val options = EngineOptions(device = Device.Cpu, contextSize = 128, parallel = 1)
      val gguf = GgufFile.open(modelPath)
      Using.resources(
        new Engine("test", gguf, _ => None, None, options, makeBackend = Some(() => counting)),
        JacobianLens.open(lensPath).fold(fail(_), identity),
      ) { (engine, lens) =>
        val plainRoutes = OpenAiRoutes(engine, None, HttpIngress(engine.servingLimits), WorkQueue(engine.servingLimits))
        val lensRoutes  = OpenAiRoutes(engine, None, HttpIngress(engine.servingLimits), WorkQueue(engine.servingLimits), Some(lens))

        // Warm slot allocation before comparing backend call counts.
        assertEquals(post(plainRoutes, "/v1/completions", ujson.Obj("model" -> "test", "prompt" -> "a", "max_tokens" -> 1, "temperature" -> 0, "cache_salt" -> "warm"))._1, 200)

        // 1. Plain request without "lens" makes identical backend calls with or without server --lens.
        val plainBody = ujson.Obj("model" -> "test", "prompt" -> " alpha", "max_tokens" -> 2, "temperature" -> 0, "cache_salt" -> "a")
        reads.set(0); matmuls.set(0)
        val (s0, _) = post(plainRoutes, "/v1/completions", plainBody)
        assertEquals(s0, 200)
        val baseReads = reads.get(); val baseMatmuls = matmuls.get()

        reads.set(0); matmuls.set(0)
        val (s1, b1) = post(lensRoutes, "/v1/completions", ujson.Obj("model" -> "test", "prompt" -> " alpha", "max_tokens" -> 2, "temperature" -> 0, "cache_salt" -> "b"))
        assertEquals(s1, 200)
        assert(!b1("choices")(0).obj.contains("lens"))
        assertEquals(reads.get(), baseReads)
        assertEquals(matmuls.get(), baseMatmuls)

        // 2. Server completion with lens.watch on "generated" positions (whole and streamed match!).
        val lensReq = ujson.Obj(
          "model" -> "test",
          "prompt" -> " alpha",
          "max_tokens" -> 3,
          "temperature" -> 0,
          "lens" -> ujson.Obj(
            "layers" -> "all",
            "positions" -> "generated",
            "top" -> 3,
            "watch" -> ujson.Arr("protest", "censorship", "quiet"),
          ),
        )
        val (sWhole, bWhole) = post(lensRoutes, "/v1/completions", lensReq)
        assertEquals(sWhole, 200, bWhole.render())
        val lensJson = bWhole("choices")(0)("lens")
        assertEquals(lensJson("generated").bool, true)
        assertEquals(lensJson("lens").str, "Jacobian lens made for tiny/watch")
        val contentPositions = lensJson("content").arr.map(_("position").num.toInt).toSet
        val watchJson = lensJson("watch")
        assertEquals(watchJson("calibrated").bool, false)
        val protestEntry = watchJson("words").arr.find(_("word").str == "protest").get
        assertEquals((protestEntry("in_reply").bool, protestEntry("in_prompt").bool), (false, false))
        assert(protestEntry("hits").arr.nonEmpty)
        for hit <- protestEntry("hits").arr do
          assert(contentPositions.contains(hit("position").num.toInt), clues(hit.render(), contentPositions))

        // Streamed response carries the exact same choices[0].lens (including watch) on the closing chunk.
        val (sStream, rawStream) = postRaw(lensRoutes, "/v1/completions",
          ujson.Obj.from(lensReq.value.toSeq :+ ("stream" -> ujson.True)))
        assertEquals(sStream, 200, rawStream)
        val sseChunks = rawStream.linesIterator.filter(_.startsWith("data: ")).map(_.stripPrefix("data: ")).toVector
        assertEquals(sseChunks.last, "[DONE]")
        val lastChunk = ujson.read(sseChunks(sseChunks.length - 2))
        assertEquals(lastChunk("choices")(0)("lens"), lensJson)
        val live = sseChunks.dropRight(2).flatMap(line => ujson.read(line)("choices")(0).obj.get("lens"))
        assertEquals(live.flatMap(_("content").arr).toVector, lensJson("content").arr.toVector)
        for word <- watchJson("words").arr do
          val hits = live.flatMap(_("watch")("words").arr).filter(_("word") == word("word")).flatMap(_("hits").arr)
          assertEquals(hits.toVector, word("hits").arr.toVector)

        // 3. "positions": "last" STILL classifies in_reply against the generated answer!
        val generatedText = bWhole("choices")(0)("text").str
        val firstGenWord = generatedText.trim.split("\\s+").head
        val (sLast, bLast) = post(lensRoutes, "/v1/completions", ujson.Obj(
          "model" -> "test", "prompt" -> " alpha", "max_tokens" -> 3, "temperature" -> 0,
          "lens" -> ujson.Obj("layers" -> "all", "positions" -> "last", "top" -> 3, "watch" -> ujson.Arr("protest", firstGenWord)),
        ))
        assertEquals(sLast, 200, bLast.render())
        val lastWatch = bLast("choices")(0)("lens")("watch")("words").arr
        assertEquals(lastWatch.find(_("word").str == "protest").get("in_reply").bool, false)
        assertEquals(lastWatch.find(_("word").str == firstGenWord).get("in_reply").bool, true)

        // 4. Without "watch", server lens response omits "watch" completely.
        val (sNoWatch, bNoWatch) = post(plainRoutes, "/v1/completions", ujson.Obj(
          "model" -> "test", "prompt" -> " alpha", "max_tokens" -> 1, "temperature" -> 0,
          "lens" -> ujson.Obj("layers" -> "all", "positions" -> "last", "top" -> 3),
        ))
        assertEquals(sNoWatch, 200, bNoWatch.render())
        assert(!bNoWatch("choices")(0)("lens").obj.contains("watch"))
        assert(!bNoWatch("choices")(0)("lens").obj.contains("lens"))

        // 5. Invalid lens.watch payloads return 400.
        for badWatch <- Seq(ujson.Arr(), ujson.Arr(""), ujson.Arr(1), ujson.Arr("a", "a"), ujson.Str("protest")) do
          val (st, _) = post(lensRoutes, "/v1/completions", ujson.Obj(
            "model" -> "test", "prompt" -> " alpha", "max_tokens" -> 1,
            "lens" -> ujson.Obj("watch" -> badWatch),
          ))
          assertEquals(st, 400, badWatch.render())
      }
    }
  }
