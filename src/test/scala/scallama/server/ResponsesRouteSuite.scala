package scallama.server

import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.{ConcurrentHashMap, CountDownLatch, Executors, TimeUnit}
import java.util.concurrent.atomic.{AtomicInteger, AtomicLong, AtomicReference}
import scala.concurrent.duration.*
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scallama.{Device, Engine, EngineOptions, ServingLimits, WorkQueue}
import scallama.backend.CpuBackend
import scallama.gguf.GgufFile
import scallama.model.SlidingWindowFixture

class ResponsesRouteSuite extends munit.FunSuite:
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
    ujson.Obj("model" -> "test", "max_output_tokens" -> 4, "temperature" -> 0,
      "input" -> ujson.Arr(ujson.Obj("type" -> "message", "role" -> "user", "content" -> text)))

  private def events(text: String): Seq[CodexStream.Event] =
    text.split("\n\n").toSeq.filter(_.startsWith("event: ")).map { block =>
      val lines = block.linesIterator.toSeq
      CodexStream.Event(lines.head.stripPrefix("event: "), ujson.read(lines.find(_.startsWith("data: ")).get.stripPrefix("data: ")))
    }

  test("POST /v1/responses answers with a whole response, items and usage") {
    withEngine { engine =>
      val (ex, out) = post(engine, "/v1/responses", simple())
      assertEquals(ex.status, 200, out.toString(UTF_8))
      val json = ujson.read(out.toByteArray)
      assertEquals(json("object").str, "response")
      assertEquals(json("model").str, engine.modelName)
      assertEquals(json("store").bool, false)
      assertEquals(json("status").str, "incomplete")
      assertEquals(json("incomplete_details")("reason").str, "max_output_tokens")
      assertEquals(json("output").arr.toSeq.map(_("type").str), Seq("message"))
      assertEquals(json("output")(0)("content")(0)("text").str, "aaaa")
      val usage = json("usage")
      assert(usage("input_tokens").num.toInt >= 0)
      assertEquals(usage("input_tokens_details")("cached_tokens").num.toInt, 0)
      assert(usage("output_tokens").num.toInt > 0)
    }
  }

  test("POST /v1/responses with stream sends the Responses event order and no [DONE]") {
    withEngine { engine =>
      val body = simple()
      body("stream") = ujson.True
      val (ex, out) = post(engine, "/v1/responses", body)
      assertEquals(ex.status, 200, out.toString(UTF_8))
      val text = out.toString(UTF_8)
      assert(!text.contains("[DONE]"))
      val all = events(text)
      CodexStream.check(all)
      assertEquals(all.head.name, "response.created")
      assertEquals(all.last.name, "response.incomplete")
      assert(all.exists(_.name == "response.output_item.added"))
      assert(all.exists(_.name == "response.output_text.delta"))
    }
  }

  test("a Responses stream prepares its images once and reports the same input tokens as a whole answer") {
    import scallama.model.SlidingWindowFixture as Tiny
    Tiny.modelFile(42, family = "gemma3", independent = true, assistant = true, trained = 512, constantOutput = true) { lm =>
      Tiny.gemmaProjector { mm =>
        Using.resource(Engine.load(lm.path.toString, EngineOptions(device = Device.Cpu, projector = Some(mm.path.toString), contextSize = 512))) { engine =>
          val photo = java.util.Base64.getEncoder.encodeToString(scallama.VisionSuite.disc(64, 0x22dd66, 0))
          val image = ujson.Obj("type" -> "input_image", "image_url" -> s"data:image/png;base64,$photo")
          val body = ujson.Obj("model" -> "test", "max_output_tokens" -> 4, "temperature" -> 0,
            "input" -> ujson.Arr(ujson.Obj("type" -> "message", "role" -> "user", "content" -> ujson.Arr(image, image))))
          // Two 64x64 images use the whole pixel budget; a second preparation has none left.
          val limits = ServingLimits.resolve(512L << 20, Map.empty).copy(pixels = 2L * 64 * 64)
          val (whole, wholeOut) = post(engine, "/v1/responses", body, limits)
          assertEquals(whole.status, 200, wholeOut.toString(UTF_8))
          body("stream") = ujson.True
          val (stream, streamOut) = post(engine, "/v1/responses", body, limits)
          assertEquals(stream.status, 200, streamOut.toString(UTF_8))
          val done = streamOut.toString(UTF_8).linesIterator.filter(_.startsWith("data: ")).map(l => ujson.read(l.stripPrefix("data: "))).toSeq.last
          assertEquals(done("response")("usage")("input_tokens"), ujson.read(wholeOut.toByteArray)("usage")("input_tokens"))
        }
      }
    }
  }

  test("a prompt over the prompt limit is the Responses error form with the two numbers") {
    withEngine { engine =>
      val limits = engine.servingLimits.copy(promptUnits = 4)
      val (ex, out) = post(engine, "/v1/responses", simple("hello"), limits)
      assertEquals(ex.status, 400, out.toString(UTF_8))
      val json = ujson.read(out.toByteArray)
      assertEquals(json("error")("type").str, "invalid_request_error")
      assertEquals(json("error")("code").str, "context_length_exceeded")
      assert(json("error")("message").str.contains("maximum 4"))
    }
  }

  test("a stream over the prompt limit keeps its 400 error form") {
    withEngine { engine =>
      val limits = engine.servingLimits.copy(promptUnits = 4)
      val body = simple("hello")
      body("stream") = ujson.True
      val (ex, out) = post(engine, "/v1/responses", body, limits)
      assertEquals(ex.status, 400, out.toString(UTF_8))
      val json = ujson.read(out.toByteArray)
      assertEquals((json("error")("type").str, json("error")("code").str), ("invalid_request_error", "context_length_exceeded"))
    }
  }

  test("a bad request uses the Responses error form") {
    withEngine { engine =>
      val body = ujson.Obj("input" -> "hi", "max_output_tokens" -> 0)
      val (ex, out) = post(engine, "/v1/responses", body)
      assertEquals(ex.status, 400)
      val json = ujson.read(out.toByteArray)
      assertEquals(json("error")("type").str, "invalid_request_error")
      assertEquals(json("error")("code").str, "invalid_request")
    }
  }

  test("x-should-retry is sent to the Messages route alone, not to Responses") {
    val ingress = HttpIngress(ServingLimits.resolve(64L << 20, Map.empty))
    def header(path: String): Option[String] =
      val ex = HttpIngressSuite.Exchange(path, ByteArrayInputStream(Array.emptyByteArray), ByteArrayOutputStream())
      ingress.refuse(ex, Refusal(500, "tool_call_missing", "no call"))
      Option(ex.headers.getFirst("x-should-retry"))
    assertEquals(header("/v1/responses"), None)
    assertEquals(header("/v1/messages"), Some("false"))
  }

  test("a Responses stream that runs out of time ends with response.failed and the next sequence number") {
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
        body("max_output_tokens") = 12
        val ex = HttpIngressSuite.Exchange("/v1/responses", ByteArrayInputStream(body.render().getBytes(UTF_8)), out)
        Console.withErr(ByteArrayOutputStream()) {
          OpenAiRoutes(engine, None, HttpIngress(limits, alarm, clock = now.get), WorkQueue(limits)).route(ex)
        }
        assertEquals(ex.status, 200)
        val blocks = out.toString(UTF_8).split("\n\n").toSeq.filter(_.nonEmpty)
        val last = blocks.last.linesIterator.toSeq
        assertEquals(last.head, "event: response.failed")
        val all = blocks.map { block =>
          val lines = block.linesIterator.toSeq
          CodexStream.Event(lines.head.stripPrefix("event: "), ujson.read(lines.find(_.startsWith("data: ")).get.stripPrefix("data: ")))
        }
        val event = all.last.data
        assertEquals(event("type").str, "response.failed")
        assertEquals(event("sequence_number").num.toInt, all.length - 1)
        assertEquals(event("response")("status").str, "failed")
        assertEquals(event("response")("error")("code").str, "request_timeout")
        CodexStream.check(all)
      }
    }
  }

  test("a silent Responses stream sends response.in_progress through the keep-alive hook") {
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
          val body = ujson.Obj("model" -> "test", "max_output_tokens" -> 4, "temperature" -> 0, "stream" -> true,
            "input" -> ujson.Arr(ujson.Obj("type" -> "message", "role" -> "user", "content" -> "hi")))
          val ex = HttpIngressSuite.Exchange("/v1/responses", ByteArrayInputStream(body.render().getBytes(UTF_8)), out)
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
            while !out.toString(UTF_8).contains("event: response.in_progress") && System.nanoTime() < deadline do
              beat.run()
              Thread.sleep(10)
            assert(out.toString(UTF_8).contains("event: response.in_progress"), out.toString(UTF_8))
          finally
            release.countDown()
            handled.get(10, TimeUnit.SECONDS): Unit
          val text = out.toString(UTF_8)
          assert(text.contains("event: response.created"))
          assert(!text.contains("[DONE]"))
        }
      }
    }
  }
