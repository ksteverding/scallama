package scallama

import scallama.backend.HeapMemory
import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import scala.util.Using
import scallama.backend.CpuBackend
import scallama.gguf.GgufFile
import scallama.model.{ModelConfig, Architecture}
import scallama.server.EmbeddingEndpoint

class EmbeddingBudgetSuite extends munit.FunSuite with TinyEncoderFixture:
  test("a caller lost during final readback receives no vector while its packed neighbour succeeds") {
    val queue = LinkedBlockingQueue[Command]()
    val gone = new java.util.concurrent.atomic.AtomicBoolean(false)
    val first = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
    val second = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
    queue.add(Command.Encode(Seq(Array(1)), first, disconnected = gone.get))
    queue.add(Command.Encode(Seq(Array(2)), second))
    queue.add(Command.Shutdown)
    EncoderWorker.run(queue, 2, texts => {
      gone.set(true)
      Right(texts.map(id => Embedding(Array(id.head.toFloat), 1)))
    })
    assert(first.isCancelled)
    assertEquals(second.join().toOption.get.head.vector.head, 2f)
  }

  test("native truncation still bounds the item count before embedding") {
    fixture() { path => Using.resource(Engine.load(path.toString, EngineOptions(device = Device.Cpu))) { engine =>
      val body = ujson.Obj("model" -> engine.modelName, "input" -> Seq.fill(2049)("bolt " * 9), "truncate" -> true)
      val answer = EmbeddingEndpoint.Ollama.answer(engine, ujson.write(body).getBytes(UTF_8))
      assert(answer.left.exists(_.message.contains("2048")))
      assertEquals(answer.left.toOption.get.message, "an embedding batch accepts at most 2048 inputs")
      val open = EmbeddingEndpoint.OpenAI.answer(engine, ujson.write(body).getBytes(UTF_8))
      assertEquals(open.left.toOption.get.message, "an input batch must contain between 1 and 2048 inputs")
    }}
  }

  test("an embedding flood cannot fill the control queue or delay shutdown") {
    val inbox = LinkedBlockingQueue[Command]()
    val queue = WorkQueue(ServingLimits.resolve(64L << 20, Map.empty).copy(queuedCommands = 2))
    def work = Command.Encode(Seq(Array(1)), CompletableFuture())
    def offer(command: Command) = queue.offer(inbox, command)
    assert(offer(work).nonEmpty)
    assert(offer(work).nonEmpty)
    val first = inbox.remove() // moves to scheduler waiting, still charged
    assert(offer(work).isEmpty)
    assert(offer(Command.Shutdown).nonEmpty)
    assert(first.activate())
    assert(offer(work).nonEmpty)
    Iterator.continually(Option(inbox.poll())).takeWhile(_.isDefined).flatten.foreach(_.abandon(Rejection.Closed))
  }

  test("whole-text residuals, projected states and BERT fallback activations must fit the host budget") {
    fixture() { path => Using.resource(GgufFile.open(path)) { file =>
      val bert = ModelConfig.fromGguf(file)
      val gemma = bert.copy(architecture = Architecture.GemmaEmbedding2, projected = Some(16), perLayerInput = Some(4))
      for config <- Seq(bert, gemma) do
        def workspace(rows: Int, room: Long) =
          EmbeddingLimits.forModel(config).check(rows, HeapMemory(() => 2 * room, () => ()))
        assert(workspace(4, 1L << 20).isRight)
        assert(workspace(4096, 4L * 4096 * config.dim).left.exists(_.message.contains("host")))
    }}
  }

  test("the host budget covers every simultaneous block of encoder attention scores") {
    fixture() { path => Using.resource(GgufFile.open(path)) { file =>
      val bert = ModelConfig.fromGguf(file)
      val jobs = 2 * java.util.concurrent.ForkJoinPool.getCommonPoolParallelism
      val rows = 16 * jobs
      val scores = 8L * rows * rows
      val heap = HeapMemory(() => 2 * scores, () => ())
      val admission = EmbeddingLimits.forModel(bert).check(rows, heap)
      assert(admission.left.exists(_.message.contains("host")), admission)
    }}
  }

  test("embedding admission reclaims enough room for the outputs and the largest sentence together") {
    var room = 80L
    var collections = 0
    val heap = HeapMemory(() => 2 * room, () => { collections += 1; room = 100 }, () => 0L)
    def workspace(rows: Int) = EmbeddingLimits.Workspace(10).check(rows, outputs = 20, heap = heap)
    assert(workspace(6).isRight)
    assertEquals(collections, 0)
    assert(workspace(8).isRight)
    assertEquals(collections, 1)
    assert(workspace(9).left.exists(_.message.contains("80 bytes")))
    assertEquals(collections, 1)
  }

  test("a host refusal reports the budget left after outputs and scratch") {
    val heap = HeapMemory(() => 200L, () => ())
    val work = EmbeddingLimits.Workspace(10, rows => rows * 5L)
    assert(work.check(5, heap, outputs = 20).isRight)
    val refusal = work.check(6, heap, outputs = 20)
    assert(refusal.left.exists(_.message.contains("50 bytes")), refusal)
  }

  test("a CUDA encoder refuses unsupported norm and projection bias types before optional preparation") {
    for tensor <- Seq("token_embd_norm.weight", "blk.0.attn_output_norm.bias", "blk.0.ffn_up.bias") do fixture() { path =>
      TinyEncoder.write(path, half = Some(tensor))
      val backend = new CpuBackend():
        override def cudaOrdinal = Some(-123456789)
      val error = intercept[IllegalArgumentException] {
        Using.resource(new Engine("encoder", GgufFile.open(path), _ => None, None,
          EngineOptions(contextSize = 8), Some(() => backend)))(_ => ())
      }
      assert(error.getMessage.contains(tensor) && error.getMessage.contains("F32"))
    }
  }

  test("both completion parsers validate a supplied model only when a secondary encoder is loaded") {
    for chat <- Seq(false, true); dual <- Seq(false, true) do
      val parser = new server.RequestParser("decoder", false, false, false, checkModel = dual)
      val body = if chat then ujson.Obj("messages" -> Seq(ujson.Obj("role" -> "user", "content" -> "hi"))) else ujson.Obj("prompt" -> "hi")
      for model <- Seq(None, Some("decoder:latest"), Some("encoder")) do
        model.foreach(m => body("model") = m)
        val result = parser.parse(ujson.write(body).getBytes(UTF_8), chat)
        if dual && model.contains("encoder") then assert(result.left.exists(_.status == 404))
        else assert(result.isRight)
  }

  test("a native batch counts the framed rows that survive truncation and stops before the worker") {
    fixture(context = 150) { path =>
      val armed = new java.util.concurrent.atomic.AtomicBoolean()
      val backend = new CpuBackend():
        override def write(dst: Buf, src: Array[Float], elems: Int): Unit =
          require(!armed.get(), "oversized batch reached the worker")
          super.write(dst, src, elems)
      Using.resource(new Engine("short", GgufFile.open(path), _ => None, None, EngineOptions(contextSize = 150), Some(() => backend))) { engine =>
        armed.set(true)
        val body = ujson.Obj("model" -> "short", "input" -> Seq.fill(2001)("bolt " * 160), "truncate" -> true)
        val response = EmbeddingEndpoint.Ollama.answer(engine, ujson.write(body).getBytes(UTF_8))
        assert(response.left.exists(e => e.status == 400 && e.message.contains("300150")))
      }
    }
  }

  test("a runtime heap failure closes the encoder before the request is released") {
    fixture() { path =>
      val once = new java.util.concurrent.atomic.AtomicBoolean()
      val backend = new CpuBackend():
        override def write(dst: Buf, src: Array[Float], elems: Int): Unit =
          if once.compareAndSet(true, false) then throw new OutOfMemoryError("host allocation race")
          super.write(dst, src, elems)
      Using.resource(new Engine("encoder", GgufFile.open(path), _ => None, None, EngineOptions(), Some(() => backend))) { engine =>
        once.set(true)
        val response = EmbeddingEndpoint.OpenAI.answer(engine, """{"input":"bolt"}""".getBytes(UTF_8))
        assertEquals(engine.state, EngineState.Failed)
        assert(response.left.exists(_.status == 503))
        assert(engine.embed("bolt").isLeft)
      }
    }
  }

  test("serving refuses a new embedding while the model thread and its queue are saturated") {
    import java.util.concurrent.{CountDownLatch, Executors, TimeUnit}
    fixture() { path =>
      val armed = new java.util.concurrent.atomic.AtomicBoolean()
      val entered = new CountDownLatch(1)
      val release = new CountDownLatch(1)
      val backend = new CpuBackend():
        override def write(dst: Buf, src: Array[Float], elems: Int): Unit =
          if armed.get() then
            entered.countDown()
            require(release.await(10, TimeUnit.SECONDS))
          super.write(dst, src, elems)
      Using.resources(new Engine("encoder", GgufFile.open(path), _ => None, None, EngineOptions(), Some(() => backend)),
          Executors.newVirtualThreadPerTaskExecutor()) { (engine, threads) =>
        armed.set(true)
        val bytes = """{"input":"bolt"}""".getBytes(UTF_8)
        def request() = CompletableFuture.supplyAsync(() => EmbeddingEndpoint.OpenAI.answer(engine, bytes), threads)
        val running = request()
        try
          require(entered.await(5, TimeUnit.SECONDS))
          val calls = Vector.fill(engine.servingLimits.queuedCommands + 1)(request())
          val first = CompletableFuture.anyOf(calls*).get(3, TimeUnit.SECONDS)
          assert(calls.filter(_.isDone).exists(_.join().left.exists(e => e.status == 503 && e.code == "server_busy")), first)
        finally release.countDown()
        assertWaited(running.get(5, TimeUnit.SECONDS).isRight)
      }
    }
  }

  test("an uncontended singleton observes the caller at framing, pre-pack and final delivery") {
    fixture() { path => Using.resource(Engine.load(path.toString, EngineOptions(device = Device.Cpu))) { engine =>
      val polls = new java.util.concurrent.atomic.AtomicInteger()
      val bytes = ujson.write(ujson.Obj("model" -> engine.modelName, "input" -> "bolt")).getBytes(UTF_8)
      assert(EmbeddingEndpoint.Ollama.answer(engine, bytes, gone = () => { polls.incrementAndGet(); false }).isRight)
      // At framing, before packing and at delivery at least; a source checked before it is encoded asks again.
      assert(polls.get() >= 3, polls.get())
    }}
  }

  test("both routes refuse a response before framing when the free heap cannot hold it") {
    fixture() { path => Using.resource(Engine.load(path.toString, EngineOptions(device = Device.Cpu, contextSize = 8))) { engine =>
      val budget = new server.ServingBudget(ServingHeap(HeapMemory(() => 2L << 20, () => ())))
      val body = ujson.Obj("model" -> engine.modelName, "truncate" -> false, "input" -> Seq.fill(1500)("bolt " * 12))
      val bytes = ujson.write(body).getBytes(UTF_8)
      for route <- EmbeddingEndpoint.values do
        val error = budget.during(route.answer(engine, bytes, None, () => false, _)).left.toOption.get
        assertEquals((error.status, error.code), (413, "response_too_large"))
        assert(error.message.contains("inputs fit at width 4"))
    }}
  }
