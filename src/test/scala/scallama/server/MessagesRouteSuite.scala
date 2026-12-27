package scallama.server

import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.{ConcurrentHashMap, CountDownLatch, Executors, TimeUnit}
import java.util.concurrent.atomic.{AtomicInteger, AtomicLong, AtomicReference}
import scala.jdk.CollectionConverters.*
import scala.concurrent.duration.*
import scala.util.Using
import scallama.{Device, Engine, EngineOptions, ServingLimits, WorkQueue}
import scallama.backend.CpuBackend
import scallama.gguf.GgufFile
import scallama.model.SlidingWindowFixture

class MessagesRouteSuite extends munit.FunSuite:
  override val munitTimeout = 2.minutes

  private def routes(engine: Engine, limits: ServingLimits = null): OpenAiRoutes =
    val used = Option(limits).getOrElse(engine.servingLimits)
    OpenAiRoutes(engine, None, HttpIngress(used), WorkQueue(used))

  private def post(engine: Engine, path: String, body: ujson.Obj, limits: ServingLimits = null): (HttpIngressSuite.Exchange, ByteArrayOutputStream) =
    val out = ByteArrayOutputStream()
    val ex = HttpIngressSuite.Exchange(path, ByteArrayInputStream(body.render().getBytes(UTF_8)), out)
    routes(engine, limits).route(ex)
    (ex, out)

  private def withEngine[A](run: Engine => A): A =
    SlidingWindowFixture.modelFile(42, everywhere = true, assistant = true, constantOutput = true, eos = 16, trained = 64) { file =>
      Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu, contextSize = 64)))(run)
    }

  private def simple(text: String = "hello"): ujson.Obj =
    ujson.Obj("model" -> "test", "max_tokens" -> 4, "temperature" -> 0,
      "messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> text)))

  test("POST /v1/messages answers with a whole message, blocks and usage") {
    withEngine { engine =>
      val (ex, out) = post(engine, "/v1/messages", simple())
      assertEquals(ex.status, 200, out.toString(UTF_8))
      val json = ujson.read(out.toByteArray)
      assertEquals(json("type").str, "message")
      assertEquals(json("role").str, "assistant")
      assertEquals(json("model").str, engine.modelName)
      assertEquals(json("content").arr.toSeq.map(_("type").str), Seq("text"))
      assertEquals(json("content")(0)("text").str, "aaaa")
      assertEquals(json("stop_reason").str, "max_tokens")
      val usage = json("usage")
      assert(usage("input_tokens").num.toInt >= 0)
      assertEquals(usage("cache_creation_input_tokens").num.toInt, 0)
      assertEquals(usage("cache_read_input_tokens").num.toInt, 0)
      assert(usage("output_tokens").num.toInt > 0)
    }
  }

  test("HEAD /api/hello, which Claude Code asks at its start, is a 404 without a body") {
    withEngine { engine =>
      val out = ByteArrayOutputStream()
      val lengths = scala.collection.mutable.Buffer.empty[Long]
      val ex = new HttpIngressSuite.Exchange("/api/hello", ByteArrayInputStream(Array.emptyByteArray), out):
        override def getRequestMethod = "HEAD"
        override def sendResponseHeaders(code: Int, length: Long): Unit =
          lengths += length
          super.sendResponseHeaders(code, length)
      routes(engine).route(ex)
      assertEquals((ex.status, lengths.toSeq, out.size), (404, Seq(-1L), 0))
    }
  }

  test("POST /v1/messages/count_tokens is the prompt length of the same reading") {
    withEngine { engine =>
      val body = simple("What does sums.py do?")
      val (ex, out) = post(engine, "/v1/messages/count_tokens", body)
      assertEquals(ex.status, 200, out.toString(UTF_8))
      val parser = RequestParser(engine.modelName, engine.supportsTools, engine.supportsImages, engine.supportsAudio,
        toolFormat = engine.strictToolFormat, unknown = engine.unknownParts, noVideo = engine.noVideo,
        reasonsBeforeCall = engine.reasonsBeforeCall, thinksUnasked = engine.template.exists(_.thinksUnasked))
      val caps = AgentHistory.Capabilities(engine.supportsImages, engine.config.architecture == scallama.model.Architecture.GptOss)
      val reading = MessagesRequest.parse(body.render().getBytes(UTF_8), parser, caps).fold(error => fail(error.message), identity)
      val expected = engine.promptLength(reading.parsed.request.prompt).fold(error => fail(error.message), identity)
      assertEquals(ujson.read(out.toByteArray)("input_tokens").num.toInt, expected)
    }
  }

  test("a Messages stream encodes its images once and reports the same prompt tokens as a whole answer") {
    import scallama.model.SlidingWindowFixture as Tiny
    Tiny.modelFile(42, family = "gemma3", independent = true, assistant = true, trained = 512, constantOutput = true) { lm =>
      Tiny.gemmaProjector { mm =>
        Using.resource(Engine.load(lm.path.toString, EngineOptions(device = Device.Cpu, projector = Some(mm.path.toString), contextSize = 512))) { engine =>
          val photo = java.util.Base64.getEncoder.encodeToString(scallama.VisionSuite.disc(64, 0x22dd66, 0))
          val image = ujson.Obj("type" -> "image", "source" -> ujson.Obj("type" -> "base64", "media_type" -> "image/png", "data" -> photo))
          val body = ujson.Obj("model" -> "test", "max_tokens" -> 4, "temperature" -> 0,
            "messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> ujson.Arr(image, image))))
          // Two 64x64 images use the whole pixel budget; a second preparation has none left.
          val limits = ServingLimits.resolve(512L << 20, Map.empty).copy(pixels = 2L * 64 * 64)
          val (wholeEx, wholeOut) = post(engine, "/v1/messages", body, limits)
          assertEquals(wholeEx.status, 200, wholeOut.toString(UTF_8))
          val whole = ujson.read(wholeOut.toByteArray)("usage")
          def total(usage: ujson.Value): Int = usage("input_tokens").num.toInt + usage("cache_read_input_tokens").num.toInt
          body("stream") = ujson.True
          val (streamEx, streamOut) = post(engine, "/v1/messages", body, limits)
          assertEquals(streamEx.status, 200, streamOut.toString(UTF_8))
          val events = streamOut.toString(UTF_8).split("\n\n").toSeq.filter(_.startsWith("event: ")).map { block =>
            val lines = block.linesIterator.toSeq
            lines.head.stripPrefix("event: ") -> ujson.read(lines.find(_.startsWith("data: ")).get.stripPrefix("data: "))
          }
          val start = events.find(_._1 == "message_start").get._2("message")("usage")
          val delta = events.find(_._1 == "message_delta").get._2("usage")
          assertEquals(total(start), total(whole))
          assertEquals(total(delta), total(whole))
        }
      }
    }
  }

  test("count_tokens and message_start count the prompt with strict tools on Llama 3") {
    val specials = Seq("<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|end_of_text|>")
    def byteChar(b: Int): String =
      def printable(n: Int) = (n >= 33 && n <= 126) || (n >= 161 && n <= 172) || (n >= 174 && n <= 255)
      if printable(b) then b.toChar.toString else (256 + (0 until 256).filterNot(printable).indexOf(b)).toChar.toString
    val tokens = specials ++ (0 until 256).map(byteChar)
    val types = Seq.fill(specials.length)(3) ++ Seq.fill(256)(1)
    val dim = 4
    val metadata = Seq(
      "general.architecture" -> scallama.MadeUpGguf.Meta.Str("llama"),
      "llama.embedding_length" -> scallama.MadeUpGguf.Meta.Num(dim),
      "llama.attention.head_count" -> scallama.MadeUpGguf.Meta.Num(2),
      "llama.attention.head_count_kv" -> scallama.MadeUpGguf.Meta.Num(1),
      "llama.block_count" -> scallama.MadeUpGguf.Meta.Num(1),
      "llama.context_length" -> scallama.MadeUpGguf.Meta.Num(4096),
      "llama.feed_forward_length" -> scallama.MadeUpGguf.Meta.Num(2 * dim),
      "tokenizer.ggml.model" -> scallama.MadeUpGguf.Meta.Str("gpt2"),
      "tokenizer.ggml.pre" -> scallama.MadeUpGguf.Meta.Str("llama3"),
      "tokenizer.ggml.tokens" -> scallama.MadeUpGguf.Meta.Strings(tokens),
      "tokenizer.ggml.token_type" -> scallama.MadeUpGguf.Meta.Ints(types),
      "tokenizer.ggml.eos_token_id" -> scallama.MadeUpGguf.Meta.Num(4),
      "tokenizer.ggml.bos_token_id" -> scallama.MadeUpGguf.Meta.Num(0),
      "tokenizer.ggml.add_bos_token" -> scallama.MadeUpGguf.Meta.Bool(true),
    )
    val tensors = Seq(
      scallama.MadeUpGguf.Tensor("token_embd.weight", Seq(tokens.length, dim)),
      scallama.MadeUpGguf.Tensor("output.weight", Seq(tokens.length, dim)),
      scallama.MadeUpGguf.Tensor("output_norm.weight", Seq(dim)),
      scallama.MadeUpGguf.Tensor("blk.0.attn_norm.weight", Seq(dim)),
      scallama.MadeUpGguf.Tensor("blk.0.attn_q.weight", Seq(dim, dim)),
      scallama.MadeUpGguf.Tensor("blk.0.attn_k.weight", Seq(2, dim)),
      scallama.MadeUpGguf.Tensor("blk.0.attn_v.weight", Seq(2, dim)),
      scallama.MadeUpGguf.Tensor("blk.0.attn_output.weight", Seq(dim, dim)),
      scallama.MadeUpGguf.Tensor("blk.0.ffn_norm.weight", Seq(dim)),
      scallama.MadeUpGguf.Tensor("blk.0.ffn_gate.weight", Seq(2 * dim, dim)),
      scallama.MadeUpGguf.Tensor("blk.0.ffn_up.weight", Seq(2 * dim, dim)),
      scallama.MadeUpGguf.Tensor("blk.0.ffn_down.weight", Seq(dim, 2 * dim)),
    )
    scallama.MadeUpGguf.withFile(metadata, tensors) { file =>
      Using.resource(new Engine("llama", file, _ => None, None, EngineOptions(device = Device.Cpu, contextSize = 4096))) { engine =>
        assertEquals(engine.strictToolFormat, scallama.StrictToolFormat.LlamaJson)
        val tools = ujson.Arr(ujson.Obj("name" -> "lookup", "description" -> "Find a city", "strict" -> ujson.True,
          "input_schema" -> ujson.Obj("type" -> "object", "properties" -> ujson.Obj("q" -> ujson.Obj("type" -> "string")), "required" -> ujson.Arr("q"))))
        val body = ujson.Obj("model" -> "llama", "max_tokens" -> 4, "temperature" -> 0, "tools" -> tools,
          "messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Find Paris")))
        val (countEx, countOut) = post(engine, "/v1/messages/count_tokens", body)
        assertEquals(countEx.status, 200, countOut.toString(UTF_8))
        val counted = ujson.read(countOut.toByteArray)("input_tokens").num.toInt
        val (wholeEx, wholeOut) = post(engine, "/v1/messages", body)
        assertEquals(wholeEx.status, 200, wholeOut.toString(UTF_8))
        val usage = ujson.read(wholeOut.toByteArray)("usage")
        val total = usage("input_tokens").num.toInt + usage("cache_read_input_tokens").num.toInt
        assertEquals(counted, total)
        body("stream") = ujson.True
        val (streamEx, streamOut) = post(engine, "/v1/messages", body)
        assertEquals(streamEx.status, 200, streamOut.toString(UTF_8))
        val start = streamOut.toString(UTF_8).split("\n\n").iterator.map(_.linesIterator.toSeq)
          .find(_.headOption.exists(_.startsWith("event: message_start"))).get
        val startJson = ujson.read(start.find(_.startsWith("data: ")).get.stripPrefix("data: "))
        assertEquals(startJson("message")("usage")("input_tokens").num.toInt, total)
      }
    }
  }

  test("a wrong method on the Messages route is invalid_request_error") {
    withEngine { engine =>
      val out = ByteArrayOutputStream()
      val ex = new HttpIngressSuite.Exchange("/v1/messages", ByteArrayInputStream(Array.emptyByteArray), out):
        override def getRequestMethod = "GET"
      routes(engine).route(ex)
      assertEquals(ex.status, 405)
      val json = ujson.read(out.toByteArray)
      assertEquals(json("type").str, "error")
      assertEquals(json("error")("type").str, "invalid_request_error")
    }
  }

  test("a prompt over the prompt limit is the Messages error form with the two numbers") {
    withEngine { engine =>
      val limits = engine.servingLimits.copy(promptUnits = 4)
      val (ex, out) = post(engine, "/v1/messages", simple("hello"), limits)
      assertEquals(ex.status, 400, out.toString(UTF_8))
      val json = ujson.read(out.toByteArray)
      assertEquals(json("type").str, "error")
      assertEquals(json("error")("type").str, "invalid_request_error")
      val message = json("error")("message").str
      assert(message.matches("""prompt is too long: \d+ tokens > 4 maximum"""), message)
    }
  }

  test("a prompt over the context is the Messages error form") {
    withEngine { engine =>
      val body = simple("hello " * 200)
      val (ex, out) = post(engine, "/v1/messages", body)
      assertEquals(ex.status, 400, out.toString(UTF_8))
      val json = ujson.read(out.toByteArray)
      assertEquals(json("type").str, "error")
      assertEquals(json("error")("type").str, "invalid_request_error")
      val message = json("error")("message").str
      assert(message.matches("""prompt is too long: \d+ tokens > 64 maximum"""), message)
    }
  }

  test("a bad request uses the Messages error form") {
    withEngine { engine =>
      val body = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "hi")), "max_tokens" -> 0)
      val (ex, out) = post(engine, "/v1/messages", body)
      assertEquals(ex.status, 400)
      val json = ujson.read(out.toByteArray)
      assertEquals((json("type").str, json("error")("type").str), ("error", "invalid_request_error"))
    }
  }

  test("POST /v1/messages with stream sends the Messages event order and no [DONE]") {
    withEngine { engine =>
      val body = simple()
      body("stream") = ujson.True
      val (ex, out) = post(engine, "/v1/messages", body)
      assertEquals(ex.status, 200, out.toString(UTF_8))
      val text = out.toString(UTF_8)
      assert(!text.contains("[DONE]"))
      val events = text.split("\n\n").toSeq.filter(_.startsWith("event: ")).map { block =>
        val lines = block.linesIterator.toSeq
        lines.head.stripPrefix("event: ") -> ujson.read(lines.find(_.startsWith("data: ")).get.stripPrefix("data: "))
      }
      // Text that waits for a slow reader is joined, so a host under load sends fewer deltas.
      val kinds = events.map(_._1)
      assertEquals(kinds.distinct, Seq("message_start", "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"))
      assertEquals(kinds.filterNot(_ == "content_block_delta").length, 5)
      assertEquals(kinds.lastIndexOf("content_block_delta") + 1, kinds.indexOf("content_block_stop"))
      assertEquals(events.collect { case ("content_block_delta", data) => data("delta")("text").str }.mkString, "aaaa")
      val delta = events.find(_._1 == "message_delta").get._2
      assertEquals(delta("delta")("stop_reason").str, "max_tokens")
      assertEquals(events.find(_._1 == "message_start").get._2("message")("usage")("input_tokens").num.toInt,
        events.find(_._1 == "message_delta").get._2("usage")("input_tokens").num.toInt)
    }
  }

  test("a stream over the prompt limit keeps its 400 error form") {
    withEngine { engine =>
      val limits = engine.servingLimits.copy(promptUnits = 4)
      val body = simple("hello")
      body("stream") = ujson.True
      val (ex, out) = post(engine, "/v1/messages", body, limits)
      assertEquals(ex.status, 400, out.toString(UTF_8))
      val json = ujson.read(out.toByteArray)
      assertEquals((json("type").str, json("error")("type").str), ("error", "invalid_request_error"))
      assert(json("error")("message").str.matches("""prompt is too long: \d+ tokens > 4 maximum"""))
    }
  }

  test("a silent Messages stream sends ping through the keep-alive hook") {
    val release = CountDownLatch(1)
    val pulse = AtomicReference(Option.empty[Runnable])
    SlidingWindowFixture.modelFile(71, everywhere = true, trained = 64, assistant = true, constantOutput = true, eos = 16) { file =>
      val cpu = new CpuBackend():
        override def passed(sequences: Int, rows: Int, nanos: Long): Unit = require(release.await(20, TimeUnit.SECONDS))
      Using.resource(new Engine("long", GgufFile.open(file.path), _ => None, None,
          EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 2, prefixSharing = Some(false)), Some(() => cpu))) { engine =>
        val limits = engine.servingLimits
        val ingress = HttpIngress(limits, pulse = (_, beat) => { pulse.set(Some(beat)); () => () })
        val routes = OpenAiRoutes(engine, None, ingress, WorkQueue(limits))
        Using.resource(Executors.newVirtualThreadPerTaskExecutor()) { pool =>
          val out = ByteArrayOutputStream()
          val body = ujson.Obj("model" -> "test", "max_tokens" -> 4, "temperature" -> 0, "stream" -> true,
            "messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "hi")))
          val ex = HttpIngressSuite.Exchange("/v1/messages", ByteArrayInputStream(body.render().getBytes(UTF_8)), out)
          val handled = pool.submit((() => routes.route(ex)): Runnable)
          def eventually(what: String)(holds: => Boolean): Unit =
            val end = System.nanoTime() + TimeUnit.SECONDS.toNanos(10)
            while !holds && System.nanoTime() < end do Thread.sleep(1)
            assert(holds, what)
          try
            eventually("headers")(ex.status == 200)
            eventually("pulse")(pulse.get().isDefined)
            val beat = pulse.get().get
            val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10)
            while !out.toString(UTF_8).contains("event: ping") && System.nanoTime() < deadline do
              beat.run()
              Thread.sleep(10)
            assert(out.toString(UTF_8).contains("event: ping"), out.toString(UTF_8))
          finally
            release.countDown()
            handled.get(10, TimeUnit.SECONDS): Unit
          val text = out.toString(UTF_8)
          assert(text.contains("event: message_start"))
          assert(!text.contains("[DONE]"))
        }
      }
    }
  }

  test("a Messages stream that runs out of time ends with the protocol's error event") {
    val now = AtomicLong()
    val pending = ConcurrentHashMap[Runnable, Long]()
    val second = TimeUnit.SECONDS.toNanos(1)
    // The passes move the clock. A stream write is allowed a second, so a longer alarm is one of the work.
    def alarm(delay: Long, fire: Runnable): () => Unit =
      if delay == 0 then fire.run() else if delay > second then pending.put(fire, now.get() + delay): Unit
      () => { pending.remove(fire); () }
    val passes = AtomicInteger()
    val cpu = new CpuBackend():
      override def passed(sequences: Int, rows: Int, nanos: Long): Unit =
        val at = now.addAndGet(second * (if passes.incrementAndGet() == 3 then 7 else 4))
        pending.asScala.toVector.filter(_._2 <= at).foreach { (fire, _) => pending.remove(fire); fire.run() }
    SlidingWindowFixture.modelFile(71, everywhere = true, trained = 64, assistant = true, constantOutput = true, eos = 16) { file =>
      Using.resource(new Engine("long", GgufFile.open(file.path), _ => None, None,
          EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 2), Some(() => cpu))) { engine =>
        val limits = engine.servingLimits.copy(workSeconds = 7, streamWriteSeconds = 1)
        val out = ByteArrayOutputStream()
        val body = simple()
        body("stream") = ujson.True
        body("max_tokens") = 12
        val ex = HttpIngressSuite.Exchange("/v1/messages", ByteArrayInputStream(body.render().getBytes(UTF_8)), out)
        Console.withErr(ByteArrayOutputStream()) {
          OpenAiRoutes(engine, None, HttpIngress(limits, alarm, clock = now.get), WorkQueue(limits)).route(ex)
        }
        assertEquals(ex.status, 200)
        val last = out.toString(UTF_8).split("\n\n").last.linesIterator.toSeq
        assertEquals(last.head, "event: error")
        val error = ujson.read(last(1).stripPrefix("data: "))
        assertEquals((error("type").str, error("error")("type").str), ("error", "timeout_error"))
      }
    }
  }

  test("a Messages stream that runs out of time on its first pass starts with message_start") {
    val now = AtomicLong()
    val pending = ConcurrentHashMap[Runnable, Long]()
    // The time runs out behind the headers. Before them the answer is a plain 504, which is right too.
    val begun = CountDownLatch(1)
    @volatile var asked = false
    val second = TimeUnit.SECONDS.toNanos(1)
    def alarm(delay: Long, fire: Runnable): () => Unit =
      if delay == 0 then fire.run() else if delay > second then pending.put(fire, now.get() + delay): Unit
      () => { pending.remove(fire); () }
    val cpu = new CpuBackend():
      override def passed(sequences: Int, rows: Int, nanos: Long): Unit =
        if asked then begun.await(10, TimeUnit.SECONDS): Unit
        val at = now.addAndGet(second * 7)
        pending.asScala.toVector.filter(_._2 <= at).foreach { (fire, _) => pending.remove(fire); fire.run() }
    SlidingWindowFixture.modelFile(71, everywhere = true, trained = 64, assistant = true, constantOutput = true, eos = 16) { file =>
      Using.resource(new Engine("long", GgufFile.open(file.path), _ => None, None,
          EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 2), Some(() => cpu))) { engine =>
        val limits = engine.servingLimits.copy(workSeconds = 7, streamWriteSeconds = 1)
        val out = ByteArrayOutputStream()
        val body = simple()
        body("stream") = ujson.True
        body("max_tokens") = 12
        val ex = new HttpIngressSuite.Exchange("/v1/messages", ByteArrayInputStream(body.render().getBytes(UTF_8)), out):
          override def sendResponseHeaders(code: Int, length: Long): Unit =
            super.sendResponseHeaders(code, length)
            begun.countDown()
        asked = true
        Console.withErr(ByteArrayOutputStream()) {
          OpenAiRoutes(engine, None, HttpIngress(limits, alarm, clock = now.get), WorkQueue(limits)).route(ex)
        }
        assertEquals(ex.status, 200)
        val events = out.toString(UTF_8).split("\n\n").toSeq.filter(_.nonEmpty).map(_.linesIterator.next())
        assertEquals(events.head, "event: message_start")
        assertEquals(events.last, "event: error")
      }
    }
  }
