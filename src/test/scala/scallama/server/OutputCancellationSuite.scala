package scallama.server

import scallama.assertWaited
import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.{ConcurrentHashMap, CountDownLatch, Executors, TimeUnit}
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scallama.{Device, Engine, EngineOptions, TinyEncoderFixture, WorkQueue}
import scallama.model.SlidingWindowFixture

class OutputCancellationSuite extends munit.FunSuite with TinyEncoderFixture:
  test("cancelled embedding readback retains its vector budget until retirement") {
    import java.util.concurrent.atomic.{AtomicBoolean, AtomicReference}
    import scallama.backend.CpuBackend
    import scallama.gguf.GgufFile

    fixture() { path =>
      val armed = AtomicBoolean()
      val reading = CountDownLatch(1)
      val release = CountDownLatch(1)
      val cpu = new CpuBackend():
        override def read(src: Buf, offset: Int, dst: Array[Float]): Unit =
          if armed.compareAndSet(true, false) then
            reading.countDown()
            require(release.await(10, TimeUnit.SECONDS))
          super.read(src, offset, dst)
      Using.resources(new Engine("encoder", GgufFile.open(path), _ => None, None,
          EngineOptions(device = Device.Cpu), Some(() => cpu)), Executors.newVirtualThreadPerTaskExecutor()) { (engine, pool) =>
        val limits = engine.servingLimits.copy(responseBytes = 64L << 10)
        val poll = AtomicReference[Runnable]()
        val ingress = HttpIngress(limits, peers = EmbeddingPeers((_, _) => Some(() => true)), poll = (_, check) => {
          poll.set(check)
          () => ()
        })
        val routes = OpenAiRoutes(engine, None, ingress, WorkQueue(limits))
        val body = """{"input":"bolt"}""".getBytes(UTF_8)
        val ex = HttpIngressSuite.Exchange("/v1/embeddings", ByteArrayInputStream(body), ByteArrayOutputStream())
        def available(bytes: Long) = ingress.memory.during(_.reserve(bytes)(_ => HttpError.invalid("budget held")).isRight)
        armed.set(true)
        val done = pool.submit((() => routes.route(ex)): Runnable)
        val duringReadback = try
          assertWaited(reading.await(5, TimeUnit.SECONDS))
          poll.get().run()
          done.get(3, TimeUnit.SECONDS)
          assert(ex.closed.get() && ex.status < 0)
          val vectorBytes = 4L * engine.config.dim
          available(limits.responseBytes - vectorBytes + 1)
        finally release.countDown()
        // A later encode completing on the same worker is a retirement barrier.
        assert(engine.embed("bolt").isRight)
        assertEquals((duringReadback, available(limits.responseBytes)), (false, true))
      }
    }
  }

  for overflow <- List(true, false) do
    test(if overflow then "an occupied ring aborts the blocked writer and returns both claims" else "the stream transfer alarm aborts a blocked writer") {
      SlidingWindowFixture.modelFile(42, everywhere = true, assistant = true, constantOutput = true, eos = 16) { file =>
        Using.resources(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu, parallel = 1)),
            Executors.newVirtualThreadPerTaskExecutor()) { (engine, pool) =>
          val limits = engine.servingLimits.copy(postPermits = 1, handoverEntries = if overflow then 1 else 64, handoverBytes = if overflow then 160L else engine.servingLimits.handoverBytes, streamWriteSeconds = 3)
          val transfers = ConcurrentHashMap.newKeySet[Runnable]()
          val ingress = HttpIngress(limits, (nanos, fire) => {
            if nanos == TimeUnit.SECONDS.toNanos(3) then transfers.add(fire): Unit
            () => { transfers.remove(fire); () }
          })
          val routes = OpenAiRoutes(engine, None, ingress, WorkQueue(limits))
          val entered = CountDownLatch(1)
          val release = CountDownLatch(1)
          def post(n: Int, stream: Boolean, out: ByteArrayOutputStream) =
            val body = s"""{"prompt":"a","stream":$stream,"temperature":0,"max_tokens":$n}""".getBytes(UTF_8)
            val ex = HttpIngressSuite.Exchange("/v1/completions", ByteArrayInputStream(body), out)
            routes.route(ex)
            ex
          val stalled = new ByteArrayOutputStream:
            override def write(data: Array[Byte], off: Int, len: Int): Unit =
              entered.countDown()
              require(release.await(15, TimeUnit.SECONDS))
              super.write(data, off, len)
          try
            val log = ByteArrayOutputStream()
            val result = pool.submit(() => Console.withErr(log)(post(if overflow then 48 else 2, true, stalled)))
            if !overflow then
              assertWaited(entered.await(5, TimeUnit.SECONDS))
              assertEquals(transfers.size(), 1)
              transfers.asScala.foreach(_.run())
            assertWaited(result.get(3, TimeUnit.SECONDS).closed.get())
            val cancellations = log.toString(UTF_8).linesIterator.filter(_.startsWith("response cancelled request_id=")).toVector
            assertEquals(cancellations.size, 1)
            assert(cancellations.head.endsWith(if overflow then "reason=output_backlog" else "reason=write_timeout"))
            assert(!stalled.toString(UTF_8).contains("[DONE]"))
            val healthy = ByteArrayOutputStream()
            assertEquals(post(2, false, healthy).status, 200)
            assert(ujson.read(healthy.toByteArray)("choices")(0)("text").str.nonEmpty)
            ingress.memory.during(r => assert(r.reserve(limits.responseBytes)(_ => HttpError.invalid("claim leaked")).isRight))
          finally release.countDown()
        }
      }
    }

  for stream <- List(true, false) do test(s"peer loss returns the HTTP permit and holds producer claims until retirement (stream=$stream)") {
    import java.util.concurrent.atomic.{AtomicBoolean, AtomicReference}
    import scallama.backend.CpuBackend
    import scallama.gguf.GgufFile
    SlidingWindowFixture.modelFile(12, everywhere = true, assistant = true, constantOutput = true, eos = 16) { file =>
      val entered = CountDownLatch(1)
      val finish = CountDownLatch(1)
      val cpu = new CpuBackend():
        override def passed(sequences: Int, rows: Int, nanos: Long): Unit =
          entered.countDown()
          require(finish.await(10, TimeUnit.SECONDS))
      Using.resources(new Engine("peer", GgufFile.open(file.path), _ => None, None,
          EngineOptions(device = Device.Cpu), Some(() => cpu)), Executors.newVirtualThreadPerTaskExecutor()) { (engine, pool) =>
        val limits = engine.servingLimits.copy(postPermits = 1)
        val gone = AtomicBoolean()
        val observer = AtomicReference[Runnable]()
        val ingress = HttpIngress(limits, peers = EmbeddingPeers((_, _) => Some(gone.get)), poll = (delay, check) => {
          assertEquals(delay, TimeUnit.MILLISECONDS.toNanos(limits.peerPollMillis))
          observer.set(check)
          () => ()
        })
        val routes = OpenAiRoutes(engine, None, ingress, WorkQueue(limits))
        val bytes = s"""{"prompt":"a","max_tokens":48,"temperature":0,"stream":$stream}""".getBytes(UTF_8)
        def exchange() = HttpIngressSuite.Exchange("/v1/completions", ByteArrayInputStream(bytes), ByteArrayOutputStream())
        val ex = exchange()
        val done = pool.submit((() => routes.route(ex)): Runnable)
        try
          assertWaited(entered.await(5, TimeUnit.SECONDS))
          // A stream has sent its status by its first pass, a whole answer has not.
          val begun = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
          while stream && ex.status < 0 && System.nanoTime() < begun do Thread.onSpinWait()
          gone.set(true)
          observer.get().run()
          done.get(3, TimeUnit.SECONDS)
          assert(ex.closed.get())
          assertEquals(ex.status, if stream then 200 else -1)
          val permit = exchange()
          ingress.handle(permit, Some("POST"), true)(_ => ingress.respond(permit, 200, ujson.Obj()))
          assertEquals(permit.status, 200)
          val pinned = if stream then limits.handoverBytes + 4096 else 4096L
          ingress.memory.during(r => assert(r.reserve(limits.responseBytes - pinned + 1)(_ => HttpError.invalid("held")).isLeft))
        finally finish.countDown()
        gone.set(false)
        val healthy = exchange()
        routes.route(healthy)
        assertEquals(healthy.status, 200)
        ingress.memory.during(r => assert(r.reserve(limits.responseBytes)(_ => HttpError.invalid("leaked")).isRight))
      }
    }
  }

  test("a writer IOException is terminal and a retired alarm cannot cancel another transfer") {
    val limits = scallama.ServingLimits.resolve(64L << 20, Map.empty).copy(streamWriteSeconds = 3)
    val last = new java.util.concurrent.atomic.AtomicReference[Runnable]()
    val ingress = HttpIngress(limits, (delay, fire) => {
      if delay == TimeUnit.SECONDS.toNanos(3) then last.set(fire)
      () => ()
    })
    val ex = HttpIngressSuite.Exchange("/v1/completions", ByteArrayInputStream(Array.emptyByteArray), ByteArrayOutputStream())
    val writes = new java.util.concurrent.atomic.AtomicInteger()
    ingress.handle(ex, Some("POST"), true) { _ =>
      ingress.streamWrite { writes.incrementAndGet(); () }
      val retired = last.get()
      ingress.streamWrite { retired.run(); writes.incrementAndGet(); () }
      ingress.streamWrite { writes.incrementAndGet(); throw java.io.IOException("peer reset") }
      fail("writer used after failure")
    }
    assertEquals(writes.get(), 3)
    assert(ex.closed.get())
  }

  test("the stream writes of one exchange share one write alarm, and its re-arm chain ends a later blocked write with write_timeout") {
    import java.util.concurrent.atomic.AtomicInteger
    val limits = scallama.ServingLimits.resolve(64L << 20, Map.empty).copy(streamWriteSeconds = 3)
    // Arming a timer for each write cost more than the write. The alarm of the first
    // write stays armed and, when it fires, re-arms for the write then in flight.
    val armed = AtomicInteger()
    val pending = ConcurrentHashMap.newKeySet[Runnable]()
    val ingress = HttpIngress(limits, (delay, fire) => {
      if delay > 0 && delay <= TimeUnit.SECONDS.toNanos(3) then
        armed.incrementAndGet()
        pending.add(fire): Unit
      () => { pending.remove(fire); () }
    })
    val ex = HttpIngressSuite.Exchange("/v1/completions", ByteArrayInputStream(Array.emptyByteArray), ByteArrayOutputStream())
    val blocked = CountDownLatch(1)
    val quick = AtomicInteger(-1)
    val outlived = java.util.concurrent.atomic.AtomicBoolean()
    val log = ByteArrayOutputStream()
    Using.resource(Executors.newVirtualThreadPerTaskExecutor()) { pool =>
      val writer = pool.submit((() => Console.withErr(log)(ingress.handle(ex, Some("POST"), true) { _ =>
        val before = armed.get()
        (1 to 50).foreach(_ => ingress.streamWrite(()))
        quick.set(armed.get() - before)
        ingress.streamWrite {
          blocked.countDown()
          Thread.sleep(TimeUnit.SECONDS.toMillis(20))
        }
        outlived.set(true)
      })): Runnable)
      assertWaited(blocked.await(5, TimeUnit.SECONDS))
      val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
      while !writer.isDone && System.nanoTime() < deadline do
        pending.asScala.toVector.foreach { fire => pending.remove(fire); fire.run() }
        Thread.sleep(10)
      writer.get(1, TimeUnit.SECONDS)
    }
    assertEquals(quick.get(), 1)
    assert(!outlived.get() && ex.closed.get())
    assert(log.toString(UTF_8).contains("reason=write_timeout"), log.toString(UTF_8))
  }

  for stalled <- Seq(false, true) do
    test(s"progress during a stream write moves the work deadline but keeps the write limit (stalled=$stalled)") {
      import java.util.concurrent.CompletableFuture
      import java.util.concurrent.atomic.AtomicLong
      import scallama.{ServingLimits, WorkScope}
      val second = TimeUnit.SECONDS.toNanos(1)
      val now = AtomicLong()
      val alarms = ConcurrentHashMap[Runnable, Long]()
      val limits = ServingLimits.resolve(64L << 20, Map.empty).copy(workSeconds = 7, streamWriteSeconds = 4)
      val ingress = HttpIngress(limits, (delay, fire) => {
        alarms.put(fire, now.get() + delay)
        () => { alarms.remove(fire); () }
      }, clock = now.get)
      def advance(to: Long): Unit =
        now.set(to * second)
        alarms.asScala.toVector.foreach { (fire, due) =>
          if due <= now.get() && alarms.remove(fire, due) then fire.run()
        }
      val entered = CompletableFuture[WorkScope]()
      val resume = CountDownLatch(1)
      val out = new ByteArrayOutputStream:
        override def write(bytes: Array[Byte]): Unit =
          entered.complete(WorkScope.current.get)
          require(resume.await(5, TimeUnit.SECONDS))
          super.write(bytes)
      val ex = HttpIngressSuite.Exchange("/v1/completions", ByteArrayInputStream(Array.emptyByteArray), out)
      val log = ByteArrayOutputStream()
      Using.resource(Executors.newVirtualThreadPerTaskExecutor()) { pool =>
        val writer = pool.submit((() => Console.withErr(log)(ingress.handle(ex, Some("POST"), true) { _ =>
          now.set(5 * second)
          ingress.events(ex)("token")
        })): Runnable)
        try
          val scope = entered.get(5, TimeUnit.SECONDS)
          advance(6)
          scope.progressed()
          // The pass moved the work deadline from 7 to 13. The write is due at 9.
          advance(7)
          if stalled then advance(9) else resume.countDown()
          writer.get(5, TimeUnit.SECONDS)
        finally resume.countDown()
      }
      assert(ex.closed.get())
      assertEquals(out.toString(UTF_8), if stalled then "" else "data: token\n\n")
      assertEquals(log.toString(UTF_8).contains("reason=write_timeout"), stalled, log.toString(UTF_8))
    }

  test("peer loss removes a waiting whole command and returns the only queue lease") {
    import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
    import java.util.concurrent.atomic.AtomicReference
    import scallama.{Command, Embedding, QueueSubmission, Rejection, ServingLimits}
    val limits = ServingLimits.resolve(64L << 20, Map.empty).copy(queuedCommands = 1)
    val observer = AtomicReference[Runnable]()
    val ingress = HttpIngress(limits, peers = EmbeddingPeers((_, _) => Some(() => true)), poll = (_, check) => {
      observer.set(check)
      () => ()
    })
    val inbox = LinkedBlockingQueue[Command]()
    val queue = WorkQueue(limits)
    val submit = QueueSubmission(inbox, queue)
    val offered = CountDownLatch(1)
    val reply = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
    val ex = HttpIngressSuite.Exchange("/v1/embeddings", ByteArrayInputStream(Array.emptyByteArray), ByteArrayOutputStream())
    Using.resource(Executors.newVirtualThreadPerTaskExecutor()) { pool =>
      val handle = pool.submit((() => ingress.handle(ex, Some("POST"), true) { _ =>
        submit(Command.Encode(Seq(Array(1)), reply), reply, None, stage => if stage == "after" then offered.countDown()): Unit
      }): Runnable)
      try
        assertWaited(offered.await(5, TimeUnit.SECONDS))
        assertEquals(inbox.size(), 1)
        observer.get().run()
        handle.get(5, TimeUnit.SECONDS)
        assert(ex.closed.get() && reply.isCancelled && inbox.isEmpty)
        val next = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
        val entry = queue.offer(inbox, Command.Encode(Seq(Array(2)), next)).get
        entry.abandon(Rejection.Closed)
      finally reply.cancel(false): Unit
    }
  }

  test("a delayed write alarm still reports the earlier write timeout") {
    import java.util.concurrent.atomic.{AtomicLong, AtomicReference}
    val second = TimeUnit.SECONDS.toNanos(1)
    val now = AtomicLong()
    val writeAlarm = AtomicReference[Runnable]()
    val limits = scallama.ServingLimits.resolve(64L << 20, Map.empty).copy(workSeconds = 7, streamWriteSeconds = 4)
    val ingress = HttpIngress(limits, (delay, fire) => {
      if delay == 4 * second then writeAlarm.set(fire)
      () => ()
    }, clock = now.get)
    val ex = HttpIngressSuite.Exchange("/v1/completions", ByteArrayInputStream(Array.emptyByteArray), ByteArrayOutputStream())
    val entered = CountDownLatch(1)
    val log = ByteArrayOutputStream()
    Using.resource(Executors.newVirtualThreadPerTaskExecutor()) { pool =>
      val writer = pool.submit((() => Console.withErr(log)(ingress.handle(ex, Some("POST"), true) { _ =>
        ingress.streamWrite {
          entered.countDown()
          Thread.sleep(10000)
        }
      })): Runnable)
      assertWaited(entered.await(5, TimeUnit.SECONDS))
      now.set(8 * second)
      writeAlarm.get().run()
      writer.get(5, TimeUnit.SECONDS)
    }
    assert(log.toString(UTF_8).contains("reason=write_timeout"), log.toString(UTF_8))
  }
