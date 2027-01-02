package scallama

import scallama.Fixtures.ok
import scallama.backend.{Backend, CpuBackend, StartProgress}
import scallama.cuda.CudaError
import scallama.gguf.GgufFile
import scallama.model.SlidingWindowFixture
import scallama.sampling.SamplingParams
import scallama.server.OpenAiServer
import scallama.tokenizer.{Media, Message, Role}
import scallama.video.Ffmpeg
import java.lang.reflect.{InvocationTargetException, Proxy}
import java.net.URI
import java.net.http.{HttpClient, HttpRequest, HttpResponse}
import java.nio.file.{Files, StandardCopyOption}
import java.util.concurrent.{CompletableFuture, CountDownLatch, FutureTask, Semaphore, TimeUnit}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger, AtomicReference}
import scala.concurrent.{Await, Future}
import scala.concurrent.ExecutionContext.Implicits.global
import scala.concurrent.duration.Duration
import scala.util.Using

/** A worker that cannot go on is said so before it is torn down: the listener still answers,
  * and every caller that was waiting gets an answer.
  */
class EngineFailureSuite extends munit.FunSuite with TinyEncoderFixture:
  private def backendOn(cpu: CpuBackend, device: Int, inPass: () => Unit = () => ()): Backend =
    Proxy.newProxyInstance(classOf[Backend].getClassLoader, Array(classOf[Backend]), (_, method, args) =>
      def delegate = try method.invoke(cpu, Option(args).getOrElse(Array.empty[AnyRef])*) catch case e: InvocationTargetException => throw e.getCause
      method.getName match
        case "cudaOrdinal" => Some(device)
        case "passed"      => inPass(); delegate
        case _             => delegate
    ).asInstanceOf[Backend]

  private def engineAt(file: GgufFile, backend: Backend): Engine =
    new Engine("failure", file, _ => None, None, EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 1), Some(() => backend))

  private def between(engine: Engine)(work: => Unit): Unit =
    val reply = CompletableFuture[Either[Rejection, Unit]]()
    engine.submit(Command.BetweenPasses(() => work, reply), reply).ok

  private def fork[A](work: => A): (Thread, FutureTask[A]) =
    val result = new FutureTask[A](() => work)
    (Thread.ofPlatform().daemon(true).start(result), result)

  private def awaitCondition(message: String)(ready: => Boolean): Unit =
    val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
    while !ready && System.nanoTime() < deadline do Thread.sleep(1)
    assert(ready, message)

  private val callbackRequest = CompletionRequest(Prompt.Raw("aaaa"), SamplingParams.Greedy, maxTokens = 8, pastEnd = true)

  test("decoder replay cannot serve embeddings from a replaced checkpoint") {
    SlidingWindowFixture.modelFile(81, family = "qwen3", everywhere = true, pooling = Some(3)) { original =>
      SlidingWindowFixture.modelFile(82, family = "qwen3", everywhere = true, pooling = Some(3)) { other =>
        val input = "ab"
        val options = EngineOptions(device = Device.Cpu, contextSize = 64)
        val replacementVector = Using.resource(Engine.load(other.path.toString, options))(_.embed(input).toOption.get.vector.toList)
        val staged = Files.createTempFile(original.path.getParent, "scallama-replacement", ".gguf")
        try
          Files.copy(other.path, staged, StandardCopyOption.REPLACE_EXISTING): Unit
          Using.resource(engineAt(GgufFile.open(original.path), CpuBackend())) { engine =>
            val expected = engine.embed(input).toOption.get.vector.toList
            assertNotEquals(expected, replacementVector)
            Files.move(staged, original.path, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING): Unit
            engine.failWorker(CudaError("injected", terminal = true))
            assert(engine.awaitWorker(5000))
            engine.embed(input) match
              case Right(embedding) => assertEquals(embedding.vector.toList, expected)
              case Left(_: Rejection.DeviceFailed) => ()
              case Left(other) => fail(s"unexpected replay refusal: $other")
          }
        finally Files.deleteIfExists(staged): Unit
      }
    }
  }

  test("a rejected decision checkpoint leaves no engine worker") {
    SlidingWindowFixture.modelFile(83, decision = true, everywhere = true, assistant = true) { file =>
      val owner = new AtomicReference[Thread]()
      val preparing = new StartProgress:
        def started(step: StartProgress.Step, total: Option[Long]): Unit =
          if step == StartProgress.Step.Weights then owner.set(Thread.currentThread())
        def advanced(step: StartProgress.Step, by: Long): Unit = ()
        def finished(step: StartProgress.Step): Unit = ()
      try
        intercept[IllegalArgumentException] {
          val options = EngineOptions(device = Device.Cpu, contextSize = 64, preparing = preparing)
          Using.resource(Engine.load(file.path.toString, options))(_ => ())
        }
        Option(owner.get()).foreach { worker =>
          worker.join(5000)
          assert(!worker.isAlive, "the constructor rejected the checkpoint but left its worker running")
        }
      finally Option(owner.get()).filter(_.isAlive).foreach { worker =>
        worker.interrupt()
        worker.join(5000)
      }
    }
  }

  test("closing after activation cannot answer while the text callback is running") {
    SlidingWindowFixture.modelFile(84, everywhere = true, assistant = true, constantOutput = true) { file =>
      Using.resource(engineAt(GgufFile.open(file.path), CpuBackend())) { engine =>
        val inCallback = new CountDownLatch(1)
        val releaseCallback = new CountDownLatch(1)
        val recheck = new CountDownLatch(1)
        engine.submitHook.set {
          case "after" => require(recheck.await(10, TimeUnit.SECONDS))
          case _       => ()
        }
        val (caller, answer) = fork {
          engine.complete(callbackRequest) { _ =>
            inCallback.countDown()
            require(releaseCallback.await(10, TimeUnit.SECONDS))
          }
        }
        try
          assertWaited(inCallback.await(5, TimeUnit.SECONDS))
          val (_, closing) = fork(engine.close())
          awaitCondition("close did not withdraw readiness")(engine.state == EngineState.Closed)
          recheck.countDown()
          // The hook waits with a timeout. An untimed wait here is the caller awaiting its reply.
          awaitCondition("the caller did not get past the post-offer check")(answer.isDone || caller.getState == Thread.State.WAITING)
          assert(!answer.isDone, "close answered the caller while the worker still owned its callback")
          releaseCallback.countDown()
          answer.get(5, TimeUnit.SECONDS): Unit
          closing.get(5, TimeUnit.SECONDS)
        finally
          recheck.countDown()
          releaseCallback.countDown()
      }
    }
  }

  test("closing from a text callback releases the checkpoint after the worker exits") {
    SlidingWindowFixture.modelFile(85, everywhere = true, assistant = true, constantOutput = true) { file =>
      Using.resource(engineAt(file, CpuBackend())) { engine =>
        val mapping = file.tensor("token_embd.weight").data.scope()
        val closedFromCallback = new AtomicBoolean()
        engine.complete(callbackRequest) { _ =>
          if closedFromCallback.compareAndSet(false, true) then engine.close()
        }
        assert(closedFromCallback.get(), "generation did not call back")
        assert(engine.awaitWorker(5000))
        assert(!mapping.isAlive, "the callback was the sole closer but the checkpoint is still mapped")
      }
    }
  }

  test("a continuous queue of worker queries leaves turns for generation") {
    SlidingWindowFixture.modelFile(89, everywhere = true, assistant = true, constantOutput = true) { file =>
      val calls = 4
      val reads = AtomicInteger()
      val prefill = AtomicBoolean(true)
      val atDecode = AtomicInteger(-1)
      val ready = Semaphore(0)
      val offered = Semaphore(0)
      // Start the chain in prefill. Each query waits until its successor is in the inbox.
      def another(): Unit =
        ready.release()
        require(offered.tryAcquire(5, TimeUnit.SECONDS))
      val backend = new CpuBackend():
        override def passed(sequences: Int, rows: Int, nanos: Long): Unit =
          if prefill.getAndSet(false) then another()
          else atDecode.compareAndSet(-1, reads.get()): Unit
      Using.resource(engineAt(file, backend)) { engine =>
        val (_, answer) = fork(engine.complete(callbackRequest)())
        val queries = Vector.fill(calls) {
          assertWaited(ready.tryAcquire(5, TimeUnit.SECONDS))
          engine.submitHook.set { case "after" => offered.release(); case _ => () }
          fork(between(engine) {
            if reads.incrementAndGet() < calls then another()
          })._2
        }
        queries.foreach(_.get(5, TimeUnit.SECONDS))
        assertWaited(answer.get(5, TimeUnit.SECONDS).isRight)
        assertEquals(reads.get(), calls)
        assert(atDecode.get() > 0 && atDecode.get() < calls, s"queries before first decode: ${atDecode.get()}")
      }
    }
  }

  test("two text callbacks can close each other's engines and release both checkpoints") {
    SlidingWindowFixture.modelFile(90, everywhere = true, assistant = true, constantOutput = true) { file =>
      val engines = Vector.fill(2) {
        val model = GgufFile.open(file.path)
        (engineAt(model, CpuBackend()), model.tensor("token_embd.weight").data.scope())
      }
      val entered = CountDownLatch(2)
      val closed = CountDownLatch(2)
      val answers = engines.zip(engines.reverse).map { case ((engine, _), (other, _)) =>
        val first = AtomicBoolean(true)
        fork {
          engine.complete(callbackRequest) { _ =>
            if first.getAndSet(false) then
              entered.countDown()
              require(entered.await(5, TimeUnit.SECONDS))
              other.close()
              closed.countDown()
          }
        }._2
      }
      // An extra close on the test thread would itself join a deadlocked worker.
      assertWaited(entered.await(5, TimeUnit.SECONDS))
      assertWaited(closed.await(5, TimeUnit.SECONDS), "both callbacks entered but close did not return")
      answers.foreach(_.get(5, TimeUnit.SECONDS))
      engines.foreach { (engine, mapping) =>
        assert(engine.awaitWorker(5000))
        assertEquals(engine.state, EngineState.Closed)
        assert(!mapping.isAlive)
      }
    }
  }

  test("two callbacks querying each other's engines cannot wait for each other") {
    SlidingWindowFixture.modelFile(91, everywhere = true, assistant = true, constantOutput = true) { file =>
      Using.resources(engineAt(file, CpuBackend()), engineAt(GgufFile.open(file.path), CpuBackend())) { (a, b) =>
        val entered = CountDownLatch(2)
        val workers = new java.util.concurrent.ConcurrentLinkedQueue[Thread]()
        val refused = AtomicInteger()
        def query(engine: Engine, other: Engine) = fork {
          val first = AtomicBoolean(true)
          engine.complete(callbackRequest) { _ =>
            if first.getAndSet(false) then
              workers.add(Thread.currentThread())
              entered.countDown()
              require(entered.await(5, TimeUnit.SECONDS))
              try between(other)(())
              catch case _: IllegalStateException => refused.incrementAndGet(): Unit
          }
        }._2
        val answers = Seq(query(a, b), query(b, a))
        try
          assertWaited(entered.await(5, TimeUnit.SECONDS))
          answers.foreach(answer => assertWaited(answer.get(5, TimeUnit.SECONDS).isRight))
          assertEquals(refused.get(), 1)
        finally if answers.exists(!_.isDone) then workers.forEach(_.interrupt())
      }
    }
  }

  test("an interrupted caller withdraws work queued behind a callback") {
    SlidingWindowFixture.modelFile(86, everywhere = true, assistant = true, constantOutput = true) { file =>
      val ran = new AtomicBoolean()
      Using.resource(engineAt(GgufFile.open(file.path), CpuBackend())) { engine =>
        val inCallback = new CountDownLatch(1)
        val releaseCallback = new CountDownLatch(1)
        val (_, generating) = fork {
          engine.complete(callbackRequest) { _ =>
            inCallback.countDown()
            require(releaseCallback.await(10, TimeUnit.SECONDS))
          }
        }
        try
          assertWaited(inCallback.await(5, TimeUnit.SECONDS))
          val offered = new CountDownLatch(1)
          engine.submitHook.set { case "after" => offered.countDown(); case _ => () }
          val (caller, attempt) = fork {
            try
              between(engine)(ran.set(true))
              false
            catch case _: InterruptedException => true
          }
          assertWaited(offered.await(5, TimeUnit.SECONDS))
          caller.interrupt()
          assertWaited(attempt.get(5, TimeUnit.SECONDS), "the caller did not receive its interrupt")
          releaseCallback.countDown()
          generating.get(5, TimeUnit.SECONDS): Unit
          // A later query establishes that the queue has moved past the interrupted command.
          between(engine)(())
          assert(!ran.get(), "the worker ran a command for a caller that had already left")
        finally releaseCallback.countDown()
      }
    }
  }

  test("video prompt preparation fits the context admitted for the slot") {
    assume(Ffmpeg.available, "needs ffmpeg and ffprobe with the fd protocol")
    val clip = Files.createTempFile("scallama-video-context", ".mp4")
    try
      val ffmpeg = new ProcessBuilder(Ffmpeg.program("ffmpeg"), "-y", "-loglevel", "error", "-f", "lavfi", "-i",
        "color=blue:size=16x16:rate=4:duration=250", "-c:v", "mpeg4", clip.toString).inheritIO().start()
      assertEquals(ffmpeg.waitFor(), 0)
      val prompt = Prompt.Chat(Seq(Message(Role.User, s"${Message.MediaMark}a", media = Seq(Media.Video(Files.readAllBytes(clip))))))
      SlidingWindowFixture.modelFile(88, family = "gemma3", independent = true, assistant = true, trained = 16384) { model =>
        SlidingWindowFixture.gemmaProjector { projector =>
          val options = EngineOptions(device = Device.Cpu, contextAsFits = true, projector = Some(projector.path.toString))
          Using.resource(Engine.load(model.path.toString, options)) { engine =>
            assert(engine.slotContext < engine.contextSize, "the fixture must have a reduced slot context")
            val rows = engine.promptLength(prompt)
            assert(rows.exists(_ < engine.slotContext), s"prepared prompt $rows, slot context ${engine.slotContext}")
          }
        }
      }
    finally Files.deleteIfExists(clip): Unit
  }

  test("interrupting a closer during join still releases the checkpoint") {
    SlidingWindowFixture.modelFile(87, everywhere = true, assistant = true, constantOutput = true) { file =>
      Using.resource(engineAt(file, CpuBackend())) { engine =>
        val mapping = file.tensor("token_embd.weight").data.scope()
        val inCallback = new CountDownLatch(1)
        val releaseCallback = new CountDownLatch(1)
        val (_, generating) = fork {
          engine.complete(callbackRequest) { _ =>
            inCallback.countDown()
            require(releaseCallback.await(10, TimeUnit.SECONDS))
          }
        }
        try
          assertWaited(inCallback.await(5, TimeUnit.SECONDS))
          val (closer, closing) = fork {
            try engine.close()
            catch case _: InterruptedException => ()
          }
          awaitCondition("the closer did not wait for the active worker")(closer.getState == Thread.State.WAITING)
          closer.interrupt()
          awaitCondition("the closer did not receive the interrupt")(!closer.isInterrupted || closing.isDone)
          assert(mapping.isAlive, "the worker still owns the checkpoint during its callback")
          releaseCallback.countDown()
          closing.get(5, TimeUnit.SECONDS)
          generating.get(5, TimeUnit.SECONDS): Unit
          assert(engine.awaitWorker(5000))
          assert(!mapping.isAlive, "the closer's interrupt stranded the checkpoint mapping")
        finally releaseCallback.countDown()
      }
    }
  }

  test("a sticky fault wakes an idle worker into Failed") {
    SlidingWindowFixture.modelFile(60, everywhere = true, assistant = true, constantOutput = true) { file =>
      val device = 160
      Using.resource(GgufFile.open(file.path)) { gguf =>
        Using.resource(engineAt(gguf, backendOn(CpuBackend(), device))) { engine =>
          try
            assertEquals(engine.state, EngineState.Ready)
            engine.failDevice(CudaError("injected", terminal = true))
            assert(engine.awaitWorker(30000), "the worker did not stop")
            assertEquals(engine.state, EngineState.Failed)
            assertEquals(engine.queued, 0)
          finally CudaError.forget(device)
        }
      }
    }
  }

  test("a terminal CUDA error from a command is fatal") {
    SlidingWindowFixture.modelFile(61, everywhere = true, assistant = true, constantOutput = true) { file =>
      Using.resource(GgufFile.open(file.path)) { gguf =>
        Using.resource(engineAt(gguf, CpuBackend())) { engine =>
          engine.failWorker(CudaError("injected", terminal = true))
          assert(engine.awaitWorker(5000), "the worker continued after a terminal fault")
          assertEquals(engine.state, EngineState.Failed)
        }
      }
    }
  }

  test("a sticky fault recorded during a pass resolves its caller") {
    SlidingWindowFixture.modelFile(62, everywhere = true, assistant = true, constantOutput = true) { file =>
      val device = 162
      val inPass = new CountDownLatch(1)
      val release = new CountDownLatch(1)
      val backend = backendOn(CpuBackend(), device, () => { inPass.countDown(); release.await(30, TimeUnit.SECONDS): Unit })
      Using.resource(GgufFile.open(file.path)) { gguf =>
        Using.resource(engineAt(gguf, backend)) { engine =>
          try
            val answer = Future(engine.complete(CompletionRequest(Prompt.Raw("aaaa"), SamplingParams.Greedy, maxTokens = 100, pastEnd = true))())
            assertWaited(inPass.await(30, TimeUnit.SECONDS), "the engine did not enter a pass")
            engine.failDevice(CudaError("injected", terminal = true))
            release.countDown()
            assert(engine.awaitWorker(30000), "the worker did not stop")
            assertEquals(Await.result(answer, Duration(30, "s")), Left(Rejection.Closed))
            assertEquals(engine.state, EngineState.Failed)
          finally CudaError.forget(device)
        }
      }
    }
  }

  for drainFirst <- Seq(false, true) do
    val answering = if drainFirst then "the final inbox drain" else "the post-enqueue check"
    test(s"a submit paused before enqueue gets the heap refusal from $answering") {
      SlidingWindowFixture.modelFile(63, everywhere = true, assistant = true, constantOutput = true) { file =>
        Using.resource(GgufFile.open(file.path)) { gguf =>
          Using.resource(engineAt(gguf, CpuBackend())) { engine =>
            val atCheck = new CountDownLatch(1)
            val go = new CountDownLatch(1)
            val enqueued = new CountDownLatch(1)
            val recheck = new CountDownLatch(1)
            val inTeardown = new CountDownLatch(1)
            val releaseTeardown = new CountDownLatch(1)
            engine.submitHook.set {
              case "before" => atCheck.countDown(); require(go.await(30, TimeUnit.SECONDS))
              case "after"  => enqueued.countDown(); require(recheck.await(30, TimeUnit.SECONDS))
            }
            engine.beforeTeardown.set(() => { inTeardown.countDown(); require(releaseTeardown.await(30, TimeUnit.SECONDS)) })
            try
              val paused = Future(engine.complete(CompletionRequest(Prompt.Raw("aaaa"), SamplingParams.Greedy, maxTokens = 10, pastEnd = true))())
              assertWaited(atCheck.await(30, TimeUnit.SECONDS))
              val oom = OutOfMemoryError("Java heap space")
              engine.failWorker(oom)
              assertWaited(inTeardown.await(30, TimeUnit.SECONDS))
              assertEquals(engine.state, EngineState.Failed)
              go.countDown()
              assertWaited(enqueued.await(30, TimeUnit.SECONDS))
              if drainFirst then
                releaseTeardown.countDown()
                assert(engine.awaitWorker(30000))
              recheck.countDown()
              assertEquals(Await.result(paused, Duration(10, "s")), Left(Rejection.OutOfMemory(Messages.outOfMemory(oom, Runtime.getRuntime.maxMemory))))
              assertEquals(engine.queued, 0)
            finally
              go.countDown()
              recheck.countDown()
              releaseTeardown.countDown()
          }
        }
      }
    }

  test("a CPU decode heap failure gives the active and queued callers memory guidance and stops the worker") {
    SlidingWindowFixture.modelFile(64, everywhere = true, assistant = true, constantOutput = true) { file =>
      val began = new CountDownLatch(1)
      val release = new CountDownLatch(1)
      val oom = OutOfMemoryError("Java heap space")
      val backend = new CpuBackend():
        override def passed(seqs: Int, rows: Int, nanos: Long): Unit =
          if rows == 1 then
            began.countDown()
            require(release.await(30, TimeUnit.SECONDS))
            throw oom
      Using.resource(GgufFile.open(file.path)) { gguf =>
        Using.resource(engineAt(gguf, backend)) { engine =>
          val request = CompletionRequest(Prompt.Raw("aaaa"), SamplingParams.Greedy, maxTokens = 100, pastEnd = true)
          val active = Future(engine.complete(request)())
          try
            assertWaited(began.await(30, TimeUnit.SECONDS), "the engine did not enter decode")
            val queued = new CountDownLatch(1)
            engine.submitHook.set { case "after" => queued.countDown(); case _ => () }
            val waiting = Future(engine.complete(request.copy(prompt = Prompt.Raw("bbbb")))())
            assertWaited(queued.await(30, TimeUnit.SECONDS), "the second request was not queued")
            release.countDown()
            for caller <- Seq(active, waiting) do
              val refusal = Await.result(caller, Duration(30, "s")).swap.toOption.get
              assertEquals(refusal.code, "out_of_memory")
              assertEquals(refusal.message, Messages.outOfMemory(oom, Runtime.getRuntime.maxMemory))
              assertEquals(scallama.server.HttpError.of(refusal).status, 503)
              assertEquals(engine.state, EngineState.Failed)
            assert(engine.awaitWorker(30000))
          finally release.countDown()
        }
      }
    }
  }

  test("a VM error from a reply is rethrown as a normal error") {
    val reply = new CompletableFuture[Either[Rejection, Unit]]()
    reply.completeExceptionally(new OutOfMemoryError("injected"))
    val error = intercept[RuntimeException](Futures.await(reply))
    assert(error.getMessage.toLowerCase.contains("worker"), error.getMessage)
  }

  test("a wait that ran out looks at the deadline again, which progress may have moved") {
    // By this clock no time passes, as if each look found progress just made.
    val scope = WorkScope(TimeUnit.MILLISECONDS.toNanos(20), () => 0L)
    val reply = new CompletableFuture[String]()
    reply.completeOnTimeout("late", 200, TimeUnit.MILLISECONDS): Unit
    val answer = AtomicReference("")
    scope.run(answer.set(Futures.await(reply)))
    assertEquals(answer.get, "late")
  }

  test("a stopped encoder makes the listener unavailable too") {
    fixture() { encoderPath =>
      SlidingWindowFixture.modelFile(54, everywhere = true, assistant = true, constantOutput = true) { file =>
        Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu, contextSize = 64))) { text =>
          Using.resource(Engine.load(encoderPath.toString, EngineOptions(device = Device.Cpu, contextSize = 8))) { encoder =>
            Using.resource(OpenAiServer(text, new java.net.InetSocketAddress("127.0.0.1", 0), Some(encoder))) { server =>
              server.start()
              val client = HttpClient.newHttpClient()
              def get(path: String): HttpResponse[String] =
                client.send(HttpRequest.newBuilder(URI.create(s"http://127.0.0.1:${server.address.getPort}$path")).build(), HttpResponse.BodyHandlers.ofString())
              assertEquals(get("/health").statusCode, 200)
              encoder.failWorker(new OutOfMemoryError("injected"))
              // The next request is behind the injected failure: it is answered by the teardown.
              assertEquals(Await.result(Future(encoder.embed("a text")), Duration(30, "s")), Left(Rejection.Closed))
              assertEquals(encoder.state, EngineState.Failed)
              assertEquals(get("/health").statusCode, 503)
              val models = get("/v1/models")
              assertEquals(models.statusCode, 503)
              assertEquals(ujson.read(models.body)("error")("code").str, "engine_unavailable")
              val rejected = client.send(HttpRequest.newBuilder(URI.create(s"http://127.0.0.1:${server.address.getPort}/v1/embeddings"))
                .POST(HttpRequest.BodyPublishers.ofString("not json")).build(), HttpResponse.BodyHandlers.ofString())
              assertEquals(rejected.statusCode, 503)
              assertEquals(get("/stats").statusCode, 200)
            }
          }
        }
      }
    }
  }

  test("a dead engine turns health and models unavailable and resolves every reply") {
    SlidingWindowFixture.modelFile(53, everywhere = true, assistant = true, constantOutput = true) { file =>
      Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 1))) { engine =>
        Using.resource(OpenAiServer(engine, new java.net.InetSocketAddress("127.0.0.1", 0))) { server =>
          server.start()
          val began   = new CountDownLatch(1)
          val release = new CountDownLatch(1)
          val request = CompletionRequest(Prompt.Raw("aaaa"), SamplingParams.Greedy, maxTokens = 1000, pastEnd = true)
          val active  = Future(engine.complete(request) { _ =>
            began.countDown()
            release.await(30, TimeUnit.SECONDS): Unit
          })
          assertWaited(began.await(30, TimeUnit.SECONDS), "the engine did not begin the request")
          // One request waits in the queue while the first holds the engine in its callback.
          val enqueued = new CountDownLatch(1)
          engine.submitHook.set { case "after" => enqueued.countDown(); case _ => () }
          val queued = Future(engine.complete(request.copy(prompt = Prompt.Raw("bbbb")))())
          assertWaited(enqueued.await(30, TimeUnit.SECONDS), "the second request was not queued")
          val oom = OutOfMemoryError("Java heap space")
          engine.failWorker(oom)
          release.countDown()
          val rejection = Left(Rejection.OutOfMemory(Messages.outOfMemory(oom, Runtime.getRuntime.maxMemory)))
          assertEquals(Await.result(active, Duration(30, "s")), rejection)
          assertEquals(Await.result(queued, Duration(30, "s")), rejection)
          assertEquals(engine.state, EngineState.Failed)

          val client = HttpClient.newHttpClient()
          def get(path: String): HttpResponse[String] =
            client.send(HttpRequest.newBuilder(URI.create(s"http://127.0.0.1:${server.address.getPort}$path")).build(), HttpResponse.BodyHandlers.ofString())
          def post(path: String, body: String): HttpResponse[String] =
            client.send(HttpRequest.newBuilder(URI.create(s"http://127.0.0.1:${server.address.getPort}$path"))
              .POST(HttpRequest.BodyPublishers.ofString(body)).build(), HttpResponse.BodyHandlers.ofString())

          val health = get("/health")
          assertEquals(health.statusCode, 503)
          assertEquals(ujson.read(health.body)("status").str, "unavailable")
          val models = get("/v1/models")
          assertEquals(models.statusCode, 503)
          assertEquals(ujson.read(models.body)("error")("code").str, "engine_unavailable")
          // The body is not read: this is not the 400 that invalid JSON would give.
          val rejected = post("/v1/chat/completions", "not json")
          assertEquals(rejected.statusCode, 503)
          assertEquals(ujson.read(rejected.body)("error")("code").str, "engine_unavailable")
          // Diagnosis stays available.
          assertEquals(get("/stats").statusCode, 200)
          assertEquals(get("/metrics").statusCode, 200)
        }
      }
    }
  }

  test("a preparation callback can close the engine that is waiting for the load") {
    SlidingWindowFixture.modelFile(92, everywhere = true, assistant = true, constantOutput = true) { file =>
      val a = engineAt(GgufFile.open(file.path), CpuBackend())
      val preparing = new StartProgress:
        def started(step: StartProgress.Step, total: Option[Long]): Unit =
          if step == StartProgress.Step.Weights then a.close()
        def advanced(step: StartProgress.Step, by: Long): Unit = ()
        def finished(step: StartProgress.Step): Unit = ()
      val first = AtomicBoolean(true)
      val (_, answer) = fork {
        a.complete(callbackRequest) { _ =>
          if first.getAndSet(false) then
            val options = EngineOptions(device = Device.Cpu, contextSize = 64, preparing = preparing)
            Using.resource(Engine.load(file.path.toString, options))(b => assert(b.state.ready))
        }
      }
      answer.get(5, TimeUnit.SECONDS): Unit
      assertEquals(a.state, EngineState.Closed)
      assert(a.awaitWorker(5000))
    }
  }

  test("a completed query no longer blocks a call in the other direction") {
    SlidingWindowFixture.modelFile(93, everywhere = true, assistant = true, constantOutput = true) { file =>
      Using.resources(engineAt(file, CpuBackend()), engineAt(GgufFile.open(file.path), CpuBackend())) { (a, b) =>
        val paused = CountDownLatch(1)
        val resume = CountDownLatch(1)
        // Keep A inside submit after B has answered it. B can now submit to A safely.
        b.submitHook.set {
          case "after" => paused.countDown(); require(resume.await(5, TimeUnit.SECONDS))
          case _ => ()
        }
        val first = AtomicBoolean(true)
        val (_, answer) = fork {
          a.complete(callbackRequest) { _ =>
            if first.getAndSet(false) then between(b)(())
          }
        }
        try
          assertWaited(paused.await(5, TimeUnit.SECONDS))
          b.submitHook.set(_ => ())
          a.submitHook.set { case "after" => resume.countDown(); case _ => () }
          between(b)(between(a)(()))
          assertWaited(answer.get(5, TimeUnit.SECONDS).isRight)
        finally resume.countDown()
      }
    }
  }

  test("a worker that dies without an answer fails the start with what ended it") {
    val lifecycle = EngineLifecycle(new java.util.concurrent.LinkedBlockingQueue[Command](), () => throw OutOfMemoryError("no heap left"))
    val (_, started) = fork(lifecycle.start(CompletableFuture[Unit]())(identity))
    val ended = intercept[java.util.concurrent.ExecutionException](started.get(20, TimeUnit.SECONDS))
    assertEquals(ended.getCause.getMessage, "no heap left")
  }

  test("an interrupted load still counts as a wait while the new worker shuts down") {
    SlidingWindowFixture.modelFile(94, everywhere = true, assistant = true, constantOutput = true) { file =>
      val engine = engineAt(GgufFile.open(file.path), CpuBackend())
      val shutdown = CountDownLatch(1)
      val (_, answer) = fork {
        engine.complete(callbackRequest) { _ =>
          val loader = Thread.currentThread()
          val inbox = new java.util.concurrent.LinkedBlockingQueue[Command]()
          val child = EngineLifecycle(inbox, () => {
            loader.interrupt()
            require(inbox.poll(5, TimeUnit.SECONDS) == Command.Shutdown)
            shutdown.countDown()
            engine.close()
          })
          try child.start(CompletableFuture[Unit]())(identity)
          catch case _: InterruptedException => ()
        }
      }
      assertWaited(shutdown.await(5, TimeUnit.SECONDS))
      answer.get(5, TimeUnit.SECONDS): Unit
      assert(engine.awaitWorker(5000))
      assertEquals(engine.state, EngineState.Closed)
    }
  }
