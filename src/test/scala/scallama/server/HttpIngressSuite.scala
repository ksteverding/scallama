package scallama.server

import scallama.assertWaited
import scallama.withValue
import com.sun.net.httpserver.{Headers, HttpContext, HttpExchange, HttpPrincipal}
import java.io.{ByteArrayInputStream, ByteArrayOutputStream, InputStream, OutputStream}
import java.net.{InetSocketAddress, URI}
import java.nio.ByteBuffer
import java.nio.channels.{Channels, Pipe}
import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.{ConcurrentHashMap, CountDownLatch, Executors, TimeUnit}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger, AtomicLong, AtomicReference}
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scallama.{Device, Engine, EngineOptions, ServingLimits, TinyEncoderFixture, WorkQueue}
import scallama.backend.CpuBackend
import scallama.gguf.GgufFile
import scallama.model.SlidingWindowFixture

private[server] object HttpIngressSuite extends munit.Assertions:
  class Exchange(path: String, input: InputStream, output: OutputStream) extends HttpExchange:
    val closed = new AtomicBoolean()
    val requestHeaders = new Headers()
    val headers = new Headers()
    var status = -1
    def close(): Unit = closed.set(true)
    def getRequestURI = URI.create(path)
    def getRequestMethod = "POST"
    def getRequestHeaders = requestHeaders
    def getResponseHeaders = headers
    def getRequestBody = input
    def getResponseBody = output
    def getRemoteAddress = new InetSocketAddress("127.0.0.1", 2)
    def getLocalAddress = new InetSocketAddress("127.0.0.1", 1)
    def getResponseCode = status
    def sendResponseHeaders(code: Int, length: Long): Unit = status = code
    def getProtocol = "HTTP/1.1"
    private def unused: Nothing = throw new UnsupportedOperationException("outside the embedding exchange")
    def getHttpContext: HttpContext = unused
    def getAttribute(name: String): Object = unused
    def setAttribute(name: String, value: Object): Unit = unused
    def setStreams(in: InputStream, out: OutputStream): Unit = unused
    def getPrincipal: HttpPrincipal = unused

  def routes(engine: Engine): OpenAiRoutes = routes(engine, engine.servingLimits)

  private def routes(engine: Engine, limits: ServingLimits): OpenAiRoutes =
    OpenAiRoutes(engine, None, HttpIngress(limits), WorkQueue(limits))

  private def exchange(path: String, body: ujson.Obj): (Exchange, ByteArrayOutputStream) =
    val out = ByteArrayOutputStream()
    val ex = Exchange(path, ByteArrayInputStream(body.render().getBytes(UTF_8)), out)
    (ex, out)

  def post(engine: Engine, path: String, body: ujson.Obj): (Exchange, ByteArrayOutputStream) =
    post(engine, path, body, engine.servingLimits)

  def post(engine: Engine, path: String, body: ujson.Obj, limits: ServingLimits): (Exchange, ByteArrayOutputStream) =
    val (ex, out) = exchange(path, body)
    routes(engine, limits).route(ex)
    (ex, out)

  def withEngine[A](run: Engine => A): A =
    SlidingWindowFixture.modelFile(42, everywhere = true, assistant = true, constantOutput = true, eos = 16, trained = 64) { file =>
      Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu, contextSize = 64)))(run)
    }

  def timedOutStream(path: String, body: ujson.Obj): (Exchange, ByteArrayOutputStream) =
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
        val (ex, out) = exchange(path, body)
        Console.withErr(ByteArrayOutputStream()) {
          OpenAiRoutes(engine, None, HttpIngress(limits, alarm, clock = now.get), WorkQueue(limits)).route(ex)
        }
        (ex, out)
      }
    }

  def silentStream(path: String, body: ujson.Obj)(during: (Runnable, ByteArrayOutputStream) => Unit): String =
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
          val (ex, out) = exchange(path, body)
          val handled = pool.submit((() => routes.route(ex)): Runnable)
          def eventually(what: String)(holds: => Boolean): Unit =
            val end = System.nanoTime() + TimeUnit.SECONDS.toNanos(10)
            while !holds && System.nanoTime() < end do Thread.sleep(1)
            assert(holds, what)
          try
            eventually("headers")(ex.status == 200)
            eventually("pulse")(pulse.get().isDefined)
            during(pulse.get().get, out)
          finally
            release.countDown()
            handled.get(10, TimeUnit.SECONDS): Unit
          out.toString(UTF_8)
        }
      }
    }

class HttpIngressSuite extends munit.FunSuite with TinyEncoderFixture:
  import HttpIngressSuite.Exchange

  for upload <- List(true, false) do
    test(if upload then "sixteen stalled uploads share the listener limit" else "expiry releases sixteen stalled embedding writers") {
      fixture() { path => Using.Manager { use =>
        val engine = use(Engine.load(path.toString, EngineOptions(device = Device.Cpu)))
        val alarms = ConcurrentHashMap.newKeySet[Runnable]()
        val limits = engine.servingLimits.copy(postPermits = 16, bodyBytes = 1024, preparationBytes = 16 * 2048)
        val ingress = HttpIngress(limits, (_, expire) => {
          alarms.add(expire)
          () => { alarms.remove(expire); () }
        })
        val routes = OpenAiRoutes(engine, None, ingress, WorkQueue(limits))
        val count = limits.postPermits
        val entered = new CountDownLatch(count)
        val payload = ujson.Obj("model" -> engine.modelName, "input" -> "bolt").render().getBytes(UTF_8)
        def body = new ByteArrayInputStream(payload)
        val pool = use(Executors.newVirtualThreadPerTaskExecutor())
        val stalled = Vector.tabulate(count) { i =>
          val api = EmbeddingEndpoint.values(i % 2)
          val pipe = Pipe.open()
          val read = use(pipe.source())
          val write = use(pipe.sink())
          val input = if upload then Channels.newInputStream(read) else body
          val output = if upload then new ByteArrayOutputStream() else
            write.configureBlocking(false)
            val fill = ByteBuffer.allocate(4096)
            while write.write(fill) > 0 do { fill.clear(): Unit }
            write.configureBlocking(true)
            Channels.newOutputStream(write)
          // The peer holds the other end open. No bytes arrive or drain until expiry.
          val paths = Vector("/v1/chat/completions", "/v1/completions", "/v1/audio/speech", "/v1/systemone", "/api/embed", "/v1/embeddings")
          val ex = new Exchange(if upload then paths(i % paths.size) else api.path, input, output):
            override def getRequestBody =
              if upload then entered.countDown()
              super.getRequestBody
            override def getResponseBody =
              if !upload then entered.countDown()
              super.getResponseBody
          ex.requestHeaders.set("Transfer-Encoding", "chunked")
          val done = pool.submit((() => routes.route(ex)): Runnable)
          (ex, done, if upload then read else write)
        }
        def healthy(api: EmbeddingEndpoint, code: Int): Unit =
          val out = new ByteArrayOutputStream()
          val ex = new Exchange(api.path, body, out)
          routes.route(ex)
          assertEquals(ex.status, code)
          val json = ujson.read(out.toByteArray)
          if code == 200 then assertEquals(json(if api == EmbeddingEndpoint.OpenAI then "data" else "embeddings").arr.size, 1)
          else
            assertEquals(ex.headers.getFirst("Retry-After"), "1")
            if api == EmbeddingEndpoint.Ollama then
              assert(json("error").str.nonEmpty)
              assertEquals(json("code").str, "server_busy")
            else assertEquals(json("error")("code").str, "server_busy")
        try
          assertWaited(entered.await(10, TimeUnit.SECONDS))
          assertEquals(alarms.size(), if upload then count else 2 * count)
          EmbeddingEndpoint.values.foreach(healthy(_, 503))
          val health = new Exchange("/health", body, new ByteArrayOutputStream()):
            override def getRequestMethod = "GET"
          routes.route(health)
          assertEquals(health.status, 200)
          alarms.asScala.toVector.foreach(_.run())
          stalled.foreach { (ex, done, channel) =>
            done.get(5, TimeUnit.SECONDS)
            assert(ex.closed.get() && !channel.isOpen)
          }
          assert(alarms.isEmpty)
          val data = ByteArrayInputStream(new Array[Byte](4096))
          val large = new Exchange("/v1/completions", data, new ByteArrayOutputStream())
          large.requestHeaders.set("Transfer-Encoding", "chunked")
          routes.route(large)
          assertEquals(large.status, 413)
          assertEquals(data.available(), 4096 - limits.bodyBytes - 1)
          EmbeddingEndpoint.values.foreach(healthy(_, 200))
        finally alarms.asScala.toVector.foreach(_.run())
      }.get }
    }

  test("the model list and the card of one model give the context a request has") {
    scallama.model.SlidingWindowFixture.modelFile(63, everywhere = true, assistant = true) { file =>
      fixture() { path => Using.Manager { use =>
        val engine = use(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu, contextSize = 48)))
        val encoder = use(Engine.load(path.toString, EngineOptions(device = Device.Cpu)))
        val routes = OpenAiRoutes(engine, Some(encoder), HttpIngress(engine.servingLimits), engine.workQueue)
        def get(path: String): (Int, ujson.Value) =
          val out = ByteArrayOutputStream()
          val ex = new Exchange(path, ByteArrayInputStream(Array.emptyByteArray), out):
            override def getRequestMethod = "GET"
          routes.route(ex)
          (ex.status, ujson.read(out.toByteArray))
        val (status, listed) = get("/v1/models")
        assertEquals(status, 200)
        assertEquals(listed("data").arr.map(card => (card("id").str, card("context_length").num.toInt, card("meta")("n_ctx").num.toInt)).toSeq,
          Seq(engine, encoder).map(e => (e.modelName, e.slotContext, e.slotContext)))
        assertEquals(engine.slotContext, 48)
        // Where omp and others look on their own.
        assertEquals(get("/models"), (200, listed))
        assertEquals(listed("data").arr.map(_("architecture")).toSeq, Seq("text", "embeddings").map(gives =>
          ujson.Obj("input_modalities" -> ujson.Arr("text"), "output_modalities" -> ujson.Arr(gives))))
        for (model, i) <- Seq(engine, encoder).zipWithIndex; name <- Seq(model.modelName, model.modelName.stripSuffix(":latest") + ":latest") do
          assertEquals(get("/v1/models/" + java.net.URLEncoder.encode(name, UTF_8)), (200, listed("data")(i)))
        val (missing, error) = get("/v1/models/absent")
        assertEquals((missing, error("error")("code").str), (404, "model_not_found"))
      }.get }
    }
  }

  test("the card of a model with eyes says that it takes images") {
    import scallama.model.SlidingWindowFixture as Tiny
    Tiny.modelFile(42, family = "gemma3", independent = true, assistant = true, trained = 512, constantOutput = true) { lm =>
      Tiny.gemmaProjector { mm =>
        Using.resource(Engine.load(lm.path.toString, EngineOptions(device = Device.Cpu, projector = Some(mm.path.toString), contextSize = 512))) { engine =>
          val out = ByteArrayOutputStream()
          val ex = new Exchange("/models", ByteArrayInputStream(Array.emptyByteArray), out):
            override def getRequestMethod = "GET"
          OpenAiRoutes(engine, None, HttpIngress(engine.servingLimits), engine.workQueue).route(ex)
          assert(ujson.read(out.toByteArray)("data")(0)("architecture")("input_modalities").arr.contains(ujson.Str("image")), out.toString(UTF_8))
        }
      }
    }
  }

  test("six GETs at once are answered, as many as a client sends that is looking for its server") {
    fixture() { path => Using.Manager { use =>
      val engine = use(Engine.load(path.toString, EngineOptions(device = Device.Cpu)))
      val routes = OpenAiRoutes(engine, None, HttpIngress(engine.servingLimits), engine.workQueue)
      val pool = use(Executors.newVirtualThreadPerTaskExecutor())
      val together = new java.util.concurrent.CyclicBarrier(6)
      val asked = Vector.fill(6) {
        val ex = new Exchange("/models", ByteArrayInputStream(Array.emptyByteArray), ByteArrayOutputStream()):
          override def getRequestMethod = "GET"
          // None is done before all have begun their answer.
          override def getResponseBody = { together.await(10, TimeUnit.SECONDS): Unit; super.getResponseBody }
        ex -> pool.submit((() => routes.route(ex)): Runnable)
      }
      asked.foreach(_._2.get(20, TimeUnit.SECONDS))
      assertEquals(asked.map(_._1.status), Vector.fill(6)(200))
    }.get }
  }

  test("a stream queued behind a decoder heap failure receives HTTP 503 before its first event") {
    scallama.model.SlidingWindowFixture.modelFile(63, everywhere = true, assistant = true, constantOutput = true) { file =>
      Using.Manager { use =>
        val engine = use(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu, contextSize = 64)))
        val routes = OpenAiRoutes(engine, None, HttpIngress(engine.servingLimits), engine.workQueue)
        val pool = use(Executors.newVirtualThreadPerTaskExecutor())
        val began = new CountDownLatch(1)
        val queued = new CountDownLatch(1)
        val reply = new java.util.concurrent.CompletableFuture[Either[scallama.Rejection, Unit]]()
        val command = scallama.Command.BetweenPasses(() => {
          began.countDown()
          require(queued.await(10, TimeUnit.SECONDS))
          throw OutOfMemoryError("Java heap space")
        }, reply)
        pool.submit((() => { engine.submit(command, reply); () }): Runnable)
        assertWaited(began.await(10, TimeUnit.SECONDS))
        engine.submitHook.set { case "after" => queued.countDown(); case _ => () }
        val input = ByteArrayInputStream("""{"prompt":"bbbb","stream":true,"max_tokens":10}""".getBytes(UTF_8))
        val output = ByteArrayOutputStream()
        val ex = new Exchange("/v1/completions", input, output)
        routes.route(ex)
        assertEquals(ex.status, 503)
        assertEquals(ujson.read(output.toByteArray)("error")("code").str, "out_of_memory")
      }.get
    }
  }

  test("a stream refused when the engine closes after admission receives HTTP 503") {
    scallama.model.SlidingWindowFixture.modelFile(63, everywhere = true, assistant = true, constantOutput = true) { file =>
      Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu, contextSize = 64))) { engine =>
        val routes = OpenAiRoutes(engine, None, HttpIngress(engine.servingLimits), engine.workQueue)
        val input = ByteArrayInputStream("""{"prompt":"bbbb","stream":true,"max_tokens":1}""".getBytes(UTF_8))
        val out = ByteArrayOutputStream()
        val ex = new Exchange("/v1/completions", input, out):
          override def getRequestBody =
            // The ingress has already checked readiness when it starts reading the body.
            engine.close()
            super.getRequestBody
        routes.route(ex)
        assertEquals(ex.status, 503, out.toString(UTF_8))
        assertEquals(ujson.read(out.toByteArray)("error")("code").str, "engine_closed")
      }
    }
  }

  test("a capacity_exhausted refusal carries Retry-After") {
    val limits = scallama.ServingLimits.resolve(64L << 20, Map.empty).copy(retrySeconds = 7)
    val ingress = HttpIngress(limits)
    val out = ByteArrayOutputStream()
    val ex = new Exchange("/v1/chat/completions", ByteArrayInputStream(Array.emptyByteArray), out)
    ingress.refuse(ex, HttpError.of(scallama.Rejection.NoCapacity("no room for another sequence slot")))
    assertEquals(ex.status, 503)
    assertEquals(ex.headers.getFirst("Retry-After"), "7")
    assertEquals(ujson.read(out.toByteArray)("error")("code").str, "capacity_exhausted")
  }

  for secondary <- Seq(false, true) do test(s"headers alone refuse an oversized or unavailable upload (secondary=$secondary)") {
    fixture() { path =>
      Using.Manager { use =>
        def load() = use(Engine.load(path.toString, EngineOptions(device = Device.Cpu)))
        val engine = load()
        val encoder = Option.when(secondary)(load())
        val limits = engine.servingLimits.copy(bodyBytes = 128)
        val routes = OpenAiRoutes(engine, encoder, HttpIngress(limits), WorkQueue(limits))
        val input = new InputStream:
          def read(): Int = fail("the handler read an unadmitted body")
        def check(status: Int, code: String): Unit =
          val out = ByteArrayOutputStream()
          val ex = new Exchange("/v1/completions", input, out)
          ex.requestHeaders.set("Content-Length", "129")
          ex.requestHeaders.set("Expect", "100-continue")
          routes.route(ex)
          assertEquals(ex.status, status)
          assertEquals(ujson.read(out.toByteArray)("error")("code").str, code)
        check(413, "request_too_large")
        val failing = encoder.getOrElse(engine)
        failing.failWorker(OutOfMemoryError("injected"))
        assert(failing.awaitWorker(5000))
        assertEquals(failing.state, scallama.EngineState.Failed)
        assertEquals(engine.state.ready, secondary)
        check(503, "engine_unavailable")
        for (path, code) <- Seq("/health" -> 503, "/v1/models" -> 503, "/stats" -> 200, "/metrics" -> 200) do
          val ex = new Exchange(path, input, ByteArrayOutputStream()):
            override def getRequestMethod = "GET"
          routes.route(ex)
          assertEquals(ex.status, code, path)
      }.get
    }
  }

  test("a text request fits beside held preparation while a media request gets busy and then succeeds") {
    import scallama.model.SlidingWindowFixture as Tiny
    val size = 1400
    val picture = new java.awt.image.BufferedImage(size, size, java.awt.image.BufferedImage.TYPE_INT_RGB)
    val random = new scala.util.Random(42)
    picture.setRGB(0, 0, size, size, Array.fill(size * size)(random.nextInt()), 0, size)
    val jpeg = ByteArrayOutputStream()
    assert(javax.imageio.ImageIO.write(picture, "jpeg", jpeg))
    assert(jpeg.size() >= (1 << 20))
    val encoded = java.util.Base64.getEncoder.encodeToString(jpeg.toByteArray)
    val part = ujson.Obj("type" -> "image_url", "image_url" -> ("data:image/jpeg;base64," + encoded))
    Tiny.modelFile(42, family = "gemma3", independent = true, assistant = true, trained = 512, constantOutput = true) { lm =>
      Tiny.gemmaProjector { mm =>
        Using.resource(Engine.load(lm.path.toString, EngineOptions(device = Device.Cpu, projector = Some(mm.path.toString), contextSize = 512))) { engine =>
          val limits = scallama.ServingLimits.resolve(512L << 20, Map.empty)
          val ingress = HttpIngress(limits)
          val routes = OpenAiRoutes(engine, None, ingress, WorkQueue(limits))
          def post(content: ujson.Value, stream: Boolean = false) =
            val body = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> content)), "max_tokens" -> 1, "stream" -> stream).render().getBytes(UTF_8)
            val out = ByteArrayOutputStream()
            val ex = new Exchange("/v1/chat/completions", ByteArrayInputStream(body), out)
            ex.requestHeaders.set("Content-Length", body.length.toString)
            routes.route(ex)
            (ex, out)
          val held = ingress.memory.preparation()
          val largest = limits.preparationBytes - (64L << 10)
          assert(held.reserve(largest + 1)(_ => HttpError.of(scallama.Rejection.Busy)).isLeft)
          assert(held.reserve(largest)(_ => HttpError.of(scallama.Rejection.Busy)).isRight)
          try
            assertEquals(post(ujson.Str("hi"))._1.status, 200)
            for stream <- Seq(false, true) do
              val (ex, out) = post(ujson.Arr(part), stream)
              assertEquals(ex.status, 503, out.toString)
              assertEquals(ex.headers.getFirst("Retry-After"), "1")
              assertEquals(ujson.read(out.toByteArray)("error")("code").str, "server_busy")
          finally held.release()
          val (ex, out) = post(ujson.Arr(part))
          assertEquals(ex.status, 200, out.toString)
        }
      }
    }
  }

  private def withClip(run: (Engine, Array[Byte]) => Unit): Unit =
    import scallama.model.SlidingWindowFixture as Tiny
    import scallama.video.Ffmpeg
    import java.nio.file.Files
    assume(Ffmpeg.available)
    val clip = Files.createTempFile("watch", ".mp4")
    try
      assertEquals(new ProcessBuilder(Ffmpeg.program("ffmpeg"), "-y", "-loglevel", "error", "-f", "lavfi",
        "-i", "color=blue:size=16x16:rate=4", "-t", "1", clip.toString).inheritIO().start().waitFor(), 0)
      Tiny.modelFile(42, family = "gemma3", independent = true, assistant = true, trained = 2048, constantOutput = true) { lm =>
        Tiny.gemmaProjector { mm =>
          Using.resource(Engine.load(lm.path.toString, EngineOptions(device = Device.Cpu, projector = Some(mm.path.toString), contextSize = 2048))) { engine =>
            run(engine, Files.readAllBytes(clip))
          }
        }
      }
    finally Files.deleteIfExists(clip): Unit

  test("cold and warm video parts requests finish at the visit limit") {
    withClip { (engine, video) =>
      val data = java.util.Base64.getEncoder.encodeToString(video)
      val limits = engine.servingLimits.copy(videoParts = 1)
      def request(question: String) =
        s"""{"video_parts":true,"messages":[{"role":"user","content":[{"type":"text","text":"$question"},{"type":"input_video","input_video":{"data":"$data"}}]}]}"""
      def looked(text: String, pixels: Long = 2000000L): Seq[Int] =
        val routes = OpenAiRoutes(engine, None, HttpIngress(limits.copy(pixels = pixels)), WorkQueue(limits))
        val out = ByteArrayOutputStream()
        val ex = new Exchange("/v1/chat/completions", ByteArrayInputStream(text.getBytes(UTF_8)), out)
        routes.route(ex)
        assertEquals(ex.status, 200, out.toString)
        val body = ujson.read(out.toByteArray)
        assertEquals(body("video_notes").arr.size, 1)
        body("video_looked").arr.toSeq.map(_("part").num.toInt)
      val followUp = request("What colour do you see at 0:00?")
      assertEquals(looked(request("What is at 0:00?")), Seq.empty[Int])
      assertEquals(looked(followUp), Seq(1))
      assertEquals(looked("\n  " + followUp), Seq(1))
      assertEquals(looked(followUp, pixels = 32L), Seq.empty[Int])
    }
  }

  for (what, waits) <- Seq("a note and its revisit share one queue allowance" -> true,
      "the time spent on the notes of a watched video is not taken from its queue allowance" -> false) do test(what) {
    withClip { (engine, video) =>
      val limits = engine.servingLimits
      val clock = new java.util.concurrent.atomic.AtomicLong()
      val step = TimeUnit.SECONDS.toNanos(limits.queueSeconds) * 2 / 3
      // The alarm is armed while the command waits, before the model can take it.
      val queue = WorkQueue(limits, clock.get, (_, _) => { if waits then clock.addAndGet(step): Unit; () => () })
      val answer = WorkQueue.listener.withValue(queue) {
        engine.watch(video, "What is at 0:00?")((_, _) => if !waits then clock.addAndGet(3 * step): Unit)
      }
      assertEquals(answer.left.toOption, Option.when(waits)(scallama.Rejection.QueueTimeout))
    }
  }

  test("the decision route reports deep state, instructions and criteria before model work") {
    fixture() { path =>
      Using.resource(Engine.load(path.toString, EngineOptions(device = Device.Cpu))) { engine =>
        val limits = engine.servingLimits.copy(jsonDepth = 5)
        val routes = OpenAiRoutes(engine, None, HttpIngress(limits), WorkQueue(limits))
        val nested = "[" * 16 + "0" + "]" * 16
        for field <- Seq("state", "instructions", "criteria") do
          val body = if field == "state" then s"""{"state":$nested}""" else s"""{"questions":{"q":{"$field":$nested}}}"""
          val out = ByteArrayOutputStream()
          val ex = new Exchange("/v1/systemone", ByteArrayInputStream(body.getBytes(UTF_8)), out)
          routes.route(ex)
          assertEquals(ex.status, 400)
          val message = ujson.read(out.toByteArray)("error")("message").str
          assert(message.contains(field) && message.contains("depth of 5"), message)
      }
    }
  }

  test("the POST permit covers timed cleanup of a refused unread upload") {
    val limits = scallama.ServingLimits.resolve(1L << 30, Map.empty).copy(postPermits = 1, bodyBytes = 1, preparationBytes = 2)
    val alarms = ConcurrentHashMap.newKeySet[Runnable]()
    val ingress = HttpIngress(limits, (_, expire) => {
      alarms.add(expire)
      () => { alarms.remove(expire); () }
    })
    val closing = CountDownLatch(1)
    val release = CountDownLatch(1)
    val unread = new InputStream:
      def read(): Int = fail("the refused request body was read")
    val wire = ByteArrayOutputStream()
    val held = new Exchange("/v1/completions", unread, java.io.BufferedOutputStream(wire)):
      override def close(): Unit =
        closing.countDown()
        try require(release.await(10, TimeUnit.SECONDS))
        catch case _: InterruptedException => ()
        finally super.close()
    held.requestHeaders.set("Content-Length", "2")
    def handle(ex: Exchange): Unit = ingress.handle(ex, Some("POST"), true)(_ => ingress.respond(ex, 200, ujson.Obj()))
    Using.resource(Executors.newVirtualThreadPerTaskExecutor()) { threads =>
      val done = threads.submit((() => handle(held)): Runnable)
      try
        assertWaited(closing.await(10, TimeUnit.SECONDS))
        assertEquals(held.status, 413)
        assert(wire.toString(UTF_8).contains("request_too_large"), "refusal still buffered during input drain")
        val busy = new Exchange("/v1/completions", unread, ByteArrayOutputStream())
        handle(busy)
        assertEquals(busy.status, 503)
        assertEquals(busy.headers.getFirst("Retry-After"), "1")
        assertEquals(alarms.size(), 1)
        alarms.asScala.toVector.foreach(_.run())
        done.get(5, TimeUnit.SECONDS)
        assert(held.closed.get() && alarms.isEmpty)
        val fresh = new Exchange("/v1/completions", ByteArrayInputStream(Array.emptyByteArray), ByteArrayOutputStream())
        handle(fresh)
        assertEquals(fresh.status, 200)
      finally release.countDown()
    }
  }

  test("cleanup starts even when its alarm fires before the close task") {
    val limits = scallama.ServingLimits.resolve().copy(bodyBytes = 1)
    val calls = new java.util.concurrent.atomic.AtomicInteger()
    val ingress = HttpIngress(limits, (_, fire) => {
      if calls.incrementAndGet() == 2 then fire.run()
      () => ()
    })
    val ex = new Exchange("/v1/completions", InputStream.nullInputStream(), ByteArrayOutputStream())
    ex.requestHeaders.set("Content-Length", "2")
    ingress.handle(ex, Some("POST"), true)(_ => fail("oversized upload admitted"))
    assert(ex.closed.get())
  }

  test("a TCP client receives the complete refusal before sending its body") {
    val limits = scallama.ServingLimits.resolve().copy(postPermits = 1, bodyBytes = 1)
    val ingress = HttpIngress(limits)
    val server = try com.sun.net.httpserver.HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
      catch case e: java.net.SocketException if e.getMessage == "Operation not permitted" =>
        assume(false, "sandbox prohibits TCP listeners")
        throw e
    val executor = Executors.newVirtualThreadPerTaskExecutor()
    server.setExecutor(executor)
    server.createContext("/", ex => ingress.handle(ex, Some("POST"), true)(_ => ingress.respond(ex, 200, ujson.Obj())))
    server.start()
    try
      def request(length: Int)(check: java.io.BufferedReader => Unit): Unit =
        Using.resource(java.net.Socket("127.0.0.1", server.getAddress.getPort)) { socket =>
          socket.setSoTimeout(3000)
          socket.getOutputStream.write(s"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: $length\r\n\r\n".getBytes(UTF_8))
          check(java.io.BufferedReader(java.io.InputStreamReader(socket.getInputStream, UTF_8)))
          socket.setSoLinger(true, 0)
        }
      request(2) { reader =>
        assert(reader.readLine().contains("413"))
        val headers = Iterator.continually(reader.readLine()).takeWhile(_.nonEmpty).toVector
        val length = headers.find(_.toLowerCase.startsWith("content-length:")).get.split(":")(1).trim.toInt
        assert(Iterator.fill(length)(reader.read().toChar).mkString.contains("request_too_large"))
        request(1) { waiting =>
          assert(waiting.readLine().contains("503"))
          assert(Iterator.continually(waiting.readLine()).takeWhile(_.nonEmpty).exists(_.equalsIgnoreCase("retry-after: 1")))
        }
      }
      val until = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
      def recovered(): Boolean =
        val ok = AtomicBoolean()
        request(0)(in => ok.set(in.readLine().contains("200")))
        ok.get()
      assert(Iterator.continually(recovered()).takeWhile(_ => System.nanoTime() < until).contains(true))
    finally
      server.stop(0)
      executor.close()
  }

  test("preparation scratch is free before generation waits or a refused request writes") {
    import scallama.model.SlidingWindowFixture as Tiny
    Tiny.modelFile(42, everywhere = true, assistant = true) { file =>
      Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu))) { engine =>
        val limits = engine.servingLimits.copy(postPermits = 1, preparationBytes = 65536)
        val ingress = HttpIngress(limits)
        val routes = OpenAiRoutes(engine, None, ingress, WorkQueue(limits))
        def available(): Boolean =
          val other = ingress.memory.preparation()
          try other.reserve(65536)(_ => HttpError.of(scallama.Rejection.Busy)).isRight
          finally other.release()
        val atSubmission = AtomicBoolean()
        engine.submitHook.set { case "before" => atSubmission.set(available()); case _ => () }
        for (body, code) <- Seq("""{"prompt":"a","max_tokens":1}""" -> 200, "invalid" -> 400) do
          val atWrite = AtomicBoolean()
          val ex = new Exchange("/v1/completions", ByteArrayInputStream(body.getBytes(UTF_8)), ByteArrayOutputStream()):
            override def getResponseBody =
              atWrite.set(available())
              super.getResponseBody
          routes.route(ex)
          assertEquals(ex.status, code)
          if code == 200 then assert(atSubmission.get(), "scratch held on entering the model queue")
          assert(atWrite.get(), "scratch held during response write")
      }
    }
  }
