package scallama.server

import scallama.assertWaited
import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.{CompletableFuture, CountDownLatch, Executors, LinkedBlockingQueue, TimeUnit, TimeoutException}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicLong, AtomicReference}
import scala.util.Using
import scallama.{Command, DecoderRecovery, Embedding, Rejection, ServingLimits, WorkQueue, WorkScope}
import scallama.backend.CpuBackend
import scallama.cuda.CudaError

class ExchangeDeadlineSuite extends munit.FunSuite:
  private val limits = ServingLimits.resolve(64L << 20, Map.empty).copy(workSeconds = 7, queueSeconds = 60)
  private def exchange(out: ByteArrayOutputStream) =
    HttpIngressSuite.Exchange("/v1/completions", ByteArrayInputStream(Array.emptyByteArray), out)

  test("a deadline check that overlaps a completed pass sees the renewed work time") {
    val now = AtomicLong()
    val pause = AtomicBoolean()
    val checking = CountDownLatch(1)
    val resume = CountDownLatch(1)
    val second = TimeUnit.SECONDS.toNanos(1)
    val scope = WorkScope(7 * second, () => {
      if pause.getAndSet(false) then
        checking.countDown()
        require(resume.await(10, TimeUnit.SECONDS))
      now.get()
    })
    Using.resource(Executors.newVirtualThreadPerTaskExecutor()) { threads =>
      pause.set(true)
      val handler = threads.submit(() => scope.reason)
      try
        assertWaited(checking.await(5, TimeUnit.SECONDS))
        now.set(6 * second)
        scope.progressed()
        now.set(7 * second)
      finally resume.countDown()
      assertEquals(handler.get(5, TimeUnit.SECONDS), None)
      assertEquals(scope.remaining, 6 * second)
    }
  }

  test("a single work alarm interrupts preparation and an uncommitted exchange receives 504") {
    val workAlarm = AtomicReference[Runnable]()
    val preparing = CountDownLatch(1)
    val release = CountDownLatch(1)
    val ingress = HttpIngress(limits, (delay, fire) => {
      if delay > 0 && delay <= TimeUnit.SECONDS.toNanos(7) then workAlarm.set(fire)
      () => ()
    })
    val body = ByteArrayOutputStream()
    val ex = exchange(body)
    Using.resource(Executors.newVirtualThreadPerTaskExecutor()) { pool =>
      val handling = pool.submit((() => ingress.handle(ex, Some("POST"), true) { _ =>
        preparing.countDown()
        release.await()
        fail("expired work resumed")
      }): Runnable)
      try
        assertWaited(preparing.await(5, TimeUnit.SECONDS))
        Option(workAlarm.get()).getOrElse(fail("missing post-upload deadline")).run()
        handling.get(5, TimeUnit.SECONDS)
        assertEquals(ex.status, 504)
        assertEquals(ujson.read(body.toString(UTF_8))("error")("code").str, "request_timeout")
      finally release.countDown()
    }
  }

  test("an expired replay exchange finishes while another caller is opening the processor") {
    val opening = new CountDownLatch(1)
    val release = new CountDownLatch(1)
    val replaying = new CountDownLatch(1)
    val alarm = new AtomicReference[Runnable]()
    val ingress = HttpIngress(limits, (delay, fire) => {
      if delay > 0 && delay <= TimeUnit.SECONDS.toNanos(7) then alarm.set(fire)
      () => ()
    })
    val out = new ByteArrayOutputStream()
    val ex = HttpIngressSuite.Exchange("/v1/embeddings", ByteArrayInputStream(Array.emptyByteArray), out)
    Using.resources(CpuBackend(), Executors.newVirtualThreadPerTaskExecutor()) { (device, pool) =>
      val recovery = DecoderRecovery(device, () => {
        opening.countDown()
        require(release.await(15, TimeUnit.SECONDS))
        throw IllegalArgumentException("injected processor load failure")
      })
      recovery.observe(CudaError("injected", terminal = true))
      val tokens = Seq(Array(1))
      val first = pool.submit((() => {
        recovery.embeddings(tokens, () => false)(Left(Rejection.Closed)): Unit
      }): Runnable)
      try
        assertWaited(opening.await(5, TimeUnit.SECONDS))
        val second = pool.submit((() => ingress.handle(ex, Some("POST"), true) { _ =>
          val scope = WorkScope.current.get
          recovery.embeddings(tokens, () => {
            val cancelled = scope.cancelled
            replaying.countDown()
            cancelled
          })(Left(Rejection.Closed)): Unit
          WorkScope.check()
        }): Runnable)
        assertWaited(replaying.await(5, TimeUnit.SECONDS))
        Option(alarm.get()).getOrElse(fail("missing exchange work alarm")).run()
        try second.get(5, TimeUnit.SECONDS)
        catch case _: TimeoutException => fail("the expired exchange is still waiting for the processor load")
        assertEquals(ex.status, 504)
        assert(ex.closed.get())
      finally
        release.countDown()
        first.get(5, TimeUnit.SECONDS)
        recovery.close()
    }
  }

  test("every command including watcher and retry gets at most the remaining exchange time") {
    val delay = AtomicLong()
    val clock = AtomicLong()
    val queue = WorkQueue(limits, clock.get, (n, _) => { delay.set(n); () => () })
    val inbox = LinkedBlockingQueue[Command]()
    val ingress = HttpIngress(limits, clock = clock.get)
    val waits = Vector.newBuilder[Long]
    ingress.handle(exchange(ByteArrayOutputStream()), Some("POST"), true) { _ =>
      def submit(): Unit =
        clock.addAndGet(TimeUnit.SECONDS.toNanos(1))
        val reply = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
        val entry = queue.offer(inbox, Command.Encode(Seq(Array(1)), reply)).get
        waits += delay.get()
        entry.abandon(Rejection.Closed)
      submit()
      queue.duringWatch { submit(); submit() }
    }
    val observed = waits.result()
    assertEquals(observed, Vector(6L, 5L, 4L).map(TimeUnit.SECONDS.toNanos))
  }

  test("expiry inside the status write never attempts a second set of headers") {
    val clock = AtomicLong()
    val calls = AtomicLong()
    val ingress = HttpIngress(limits, clock = clock.get)
    val ex = new HttpIngressSuite.Exchange("/v1/completions", ByteArrayInputStream(Array.emptyByteArray), ByteArrayOutputStream()):
      override def sendResponseHeaders(status: Int, length: Long): Unit =
        calls.incrementAndGet()
        clock.set(TimeUnit.SECONDS.toNanos(7))
        scallama.WorkScope.check()
        super.sendResponseHeaders(status, length)
    ingress.handle(ex, Some("POST"), true)(_ => ingress.respond(ex, 200, ujson.Obj()))
    assertEquals(calls.get(), 1L)
    assert(ex.closed.get())
  }

  test("full queue refuses and expired work never starts") {
    import java.util.concurrent.atomic.AtomicInteger
    import java.util.concurrent.ConcurrentHashMap
    import scala.jdk.CollectionConverters.*
    import HttpIngressSuite.Exchange
    import scallama.{Device, Engine, EngineOptions}
    import scallama.backend.CpuBackend
    import scallama.gguf.GgufFile
    import scallama.model.SlidingWindowFixture
    SlidingWindowFixture.modelFile(71, everywhere = true, assistant = true, constantOutput = true, eos = 16) { file =>
      val firstPass = CountDownLatch(1)
      val toWaiting = CountDownLatch(1)
      val secondPass = CountDownLatch(1)
      val finish = CountDownLatch(1)
      val passes = AtomicInteger()
      val cpu = new CpuBackend():
        override def passed(sequences: Int, rows: Int, nanos: Long): Unit = passes.incrementAndGet() match
          case 1 => firstPass.countDown(); require(toWaiting.await(10, TimeUnit.SECONDS))
          case 2 => secondPass.countDown(); require(finish.await(10, TimeUnit.SECONDS))
          case _ => ()
      Using.resources(new Engine("queue", GgufFile.open(file.path), _ => None, None,
          EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 1), Some(() => cpu)),
          Executors.newVirtualThreadPerTaskExecutor()) { (engine, threads) =>
        val limits = engine.servingLimits.copy(queuedCommands = 1, queueSeconds = 10, postPermits = 16, bodyBytes = 1024, preparationBytes = 16 * 2048)
        val clock = AtomicLong()
        val alarms = ConcurrentHashMap.newKeySet[Runnable]()
        val queue = WorkQueue(limits, clock.get, (_, expire) => {
          alarms.add(expire)
          () => { alarms.remove(expire); () }
        })
        val routes = OpenAiRoutes(engine, None, HttpIngress(limits), queue)
        def post(prompt: String, stream: Boolean = false) =
          val request = ujson.Obj("prompt" -> prompt, "stream" -> stream, "max_tokens" -> 4, "temperature" -> 0)
          val out = ByteArrayOutputStream()
          val ex = new Exchange("/v1/completions", ByteArrayInputStream(request.render().getBytes(UTF_8)), out)
          routes.route(ex)
          (ex, ujson.read(out.toByteArray))
        def refused(response: (Exchange, ujson.Value), code: String): Unit =
          assertEquals(response._1.status, 503)
          assertEquals(response._1.headers.getFirst("Retry-After"), "1")
          assertEquals(response._2("error")("code").str, code)
        val active = threads.submit(() => post("aaaa"))
        try
          assertWaited(firstPass.await(10, TimeUnit.SECONDS))
          def submitted(prompt: String) =
            val offered = CountDownLatch(1)
            engine.submitHook.set { case "after" => offered.countDown(); case _ => () }
            val queued = threads.submit(() => post(prompt, stream = true))
            assertWaited(offered.await(10, TimeUnit.SECONDS))
            queued
          val waiting = submitted("bbbb")
          assertEquals(engine.queued, 1)
          refused(post("cccc", stream = true), "server_busy")
          toWaiting.countDown()
          assertWaited(secondPass.await(10, TimeUnit.SECONDS))
          assertEquals(engine.queued, 0, "the worker moved the reservation to waiting")
          refused(post("dddd"), "server_busy")
          clock.addAndGet(TimeUnit.SECONDS.toNanos(limits.queueSeconds))
          alarms.asScala.toVector.foreach(_.run())
          refused(waiting.get(5, TimeUnit.SECONDS), "queue_timeout")
          assert(alarms.isEmpty)
          val expired = submitted("eeee")
          // The timer is delayed. Activation itself must still enforce the deadline.
          clock.addAndGet(TimeUnit.SECONDS.toNanos(limits.queueSeconds))
          finish.countDown()
          assertEquals(active.get(10, TimeUnit.SECONDS)._1.status, 200)
          // As many passes as the active request took (fewer than its tokens where prompt lookup
          // drafts its repeated output), and none for the expired one.
          val ran = passes.get()
          refused(expired.get(10, TimeUnit.SECONDS), "queue_timeout")
          assertEquals(passes.get(), ran, "only the active request ran")
          assertEquals(post("ffff")._1.status, 200)
        finally
          toWaiting.countDown()
          finish.countDown()
      }
    }
  }

  test("whole and stream writes consume remaining work and reporting shares a short grace with close") {
    val clock = AtomicLong()
    val delays = scala.collection.mutable.ArrayBuffer.empty[Long]
    val second = TimeUnit.SECONDS.toNanos(1)
    def serve(expire: Boolean): Unit =
      delays.clear()
      clock.set(0)
      val ingress = HttpIngress(limits, (delay, _) => { delays += delay; () => () }, clock = clock.get)
      val ex = exchange(ByteArrayOutputStream())
      ingress.handle(ex, Some("POST"), true) { _ =>
        clock.set(6 * second)
        ingress.streamWrite(())
        clock.set(if expire then 7 * second else 6 * second)
        ingress.respond(ex, 200, ujson.Obj())
      }
      assertEquals(ex.status, if expire then 504 else 200)
      assertEquals(delays(2), second)
      if expire then assert(delays.takeRight(2).forall(d => d > 0 && d <= second / 4), delays.toString)
      else assertEquals(delays(3), second)
    serve(false)
    serve(true)
  }

  test("a long lettered decision observes cancellation before its next model pass") {
    import scallama.{EmbeddingCancellation, decision}
    import scallama.backend.CpuBackend
    import scallama.model.{SlidingWindowFixture, Transformer}
    SlidingWindowFixture.modelFile(13, everywhere = true) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = 2, longPasses = Some(false))
      val session = model.newSession(64)
      val ask = decision.Ask(Array.fill(24)(1), decision.ScoreSource.Labels(Seq(Seq(1, 2))), 0)
      intercept[java.util.concurrent.CancellationException] {
        EmbeddingCancellation.during(() => session.position >= 2)(decision.Ask.scores(session, Seq(ask)))
      }
      assertEquals(session.position, 2)
    }
  }

  test("FFmpeg observes remaining work without an interrupt from the work alarm") {
    val limit = TimeUnit.MILLISECONDS.toNanos(40)
    val scope = scallama.WorkScope(limit, System.nanoTime)
    val elapsed = AtomicLong()
    intercept[scallama.WorkScope.Stopped] {
      scope.run {
        val start = System.nanoTime()
        try scallama.video.Ffmpeg.run(Seq("sleep", "2"), java.time.Duration.ofSeconds(5))(in => { in.readAllBytes(); Right(()) }): Unit
        finally elapsed.set(System.nanoTime() - start)
      }
    }
    assert(elapsed.get() > 0 && elapsed.get() < TimeUnit.SECONDS.toNanos(1))
  }

  for expire <- List(true, false) do test(s"the SSE writer reports expiry between transfers or writes the entire terminal sequence (expire=$expire)") {
    import scallama.{Device, Engine, EngineOptions}
    import scallama.model.SlidingWindowFixture
    SlidingWindowFixture.modelFile(12, everywhere = true, assistant = true, constantOutput = true, eos = 16) { file =>
      Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu))) { engine =>
        val clock = AtomicLong()
        val writes = scala.collection.mutable.ArrayBuffer.empty[String]
        val out = new ByteArrayOutputStream:
          override def write(data: Array[Byte], off: Int, size: Int): Unit =
            writes += String(data, off, size, UTF_8)
            if expire then clock.set(TimeUnit.SECONDS.toNanos(7))
            super.write(data, off, size)
        val routes = OpenAiRoutes(engine, None, HttpIngress(limits, clock = clock.get), WorkQueue(limits))
        val body = """{"prompt":"b","temperature":0,"stream":true,"stream_options":{"include_usage":true},"max_tokens":2}"""
        val ex = HttpIngressSuite.Exchange("/v1/completions", ByteArrayInputStream(body.getBytes(UTF_8)), out)
        routes.route(ex)
        assertEquals(ex.status, 200)
        if expire then
          assertEquals(writes.count(_.contains("request_timeout")), 1)
          assert(!writes.exists(_.contains("[DONE]")))
        else
          val terminal = writes.last.split("\n\n").toVector.map(_.stripPrefix("data: "))
          assertEquals(terminal.last, "[DONE]")
          assertEquals(terminal.size, 3)
          assertEquals(ujson.read(terminal.head)("choices")(0)("finish_reason").str, "length")
          assertEquals(ujson.read(terminal(1))("usage")("completion_tokens").num, 2d)
      }
    }
  }

  test("a timeout during the terminal transfer leaves a cut prefix and never appends an error") {
    val clock = AtomicLong()
    val writes = AtomicLong()
    val out = new ByteArrayOutputStream:
      override def write(data: Array[Byte], off: Int, size: Int): Unit =
        writes.incrementAndGet()
        val text = String(data, off, size, UTF_8)
        if text.contains("[DONE]") then
          super.write(data, off, text.indexOf("data: [DONE]"))
          clock.set(TimeUnit.SECONDS.toNanos(7))
          scallama.WorkScope.check()
        else super.write(data, off, size)
    val ingress = HttpIngress(limits, clock = clock.get)
    val ex = exchange(out)
    ingress.handle(ex, Some("POST"), true) { _ =>
      val events = ingress.events(ex)
      events("first")
      events.end(Seq("finish", "[DONE]"))
    }
    assertEquals(writes.get(), 2L)
    assertEquals(out.toString(UTF_8), "data: first\n\ndata: finish\n\n")
  }

  for sse <- Seq(false, true) do test(s"timeout reporting spends the same grace interval as close (SSE=$sse)") {
    val clock = AtomicLong()
    val deadline = TimeUnit.SECONDS.toNanos(7)
    val delays = scala.collection.mutable.ArrayBuffer.empty[Long]
    val ingress = HttpIngress(limits, (delay, _) => { delays += delay; () => () }, clock = clock.get)
    val out = new ByteArrayOutputStream:
      override def write(data: Array[Byte], off: Int, size: Int): Unit =
        if String(data, off, size, UTF_8).contains("request_timeout") then clock.addAndGet(TimeUnit.MILLISECONDS.toNanos(200)): Unit
        super.write(data, off, size)
    val ex = exchange(out)
    ingress.handle(ex, Some("POST"), true) { _ =>
      if sse then ingress.events(ex)("first")
      clock.set(deadline)
      scallama.WorkScope.check()
    }
    assertEquals(ex.status, if sse then 200 else 504)
    assertEquals(delays.takeRight(2).toList, List(250L, 50L).map(TimeUnit.MILLISECONDS.toNanos))
    assertEquals("request_timeout".r.findAllIn(out.toString(UTF_8)).length, 1)
  }

  test("a pass renews work from the time it finished even if its worker is descheduled") {
    val second = TimeUnit.SECONDS.toNanos(1)
    val now = AtomicLong()
    // The pass ends at six seconds. Its worker resumes after the old deadline.
    val scope = WorkScope(7 * second, () => now.getAndUpdate(t => if t == 6 * second then 8 * second else t))
    now.set(6 * second)
    scope.progressed()
    assertEquals(scope.remaining, 5 * second)
    now.set(13 * second)
    assertEquals(scope.reason, Some(scallama.CancelReason.WorkTimeout))
  }
