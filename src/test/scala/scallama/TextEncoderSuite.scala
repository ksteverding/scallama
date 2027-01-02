package scallama

import scallama.backend.HeapMemory
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.Files
import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import scala.concurrent.duration.*
import scala.util.Using
import scallama.backend.{CpuBackend, EncoderLayout, KvLayout, MemoryUse, StartProgress, Span}
import scallama.gguf.GgufFile
import scallama.model.{Architecture, ModelConfig, ModelStore, Pooling, TextEncoder}
import scallama.server.EmbeddingEndpoint
import scallama.tokenizer.Tokenizer

class TextEncoderSuite extends CardSuite with EncoderChecks with TinyEncoderFixture:
  override val cardLimit = 10.minutes

  test("with stable batching the first embeddings of a short text on the card are the same to the bit") {
    assume(Fixtures.hasCuda, "requires CUDA")
    assume(ModelStore.resolve("all-minilm").isRight, "requires all-minilm")
    Using.resource(Engine.load("all-minilm", EngineOptions(device = Device.Cuda, stableBatching = true))) { engine =>
      // More requests than the route trials of a length take, which then vary the products.
      val vectors = (0 until 64).map(_ => engine.embed("A short text to embed.").fold(r => fail(r.toString), _.vector.toSeq))
      assertEquals(vectors.distinct.size, 1)
      val short = "go"
      val alone = engine.embed(short).fold(r => fail(r.toString), _.vector)
      val packed = engine.embedAll(Seq(short, "go " * 140, short)).fold(r => fail(r.toString), identity)
      for result <- Seq(packed.head, packed.last) do
        assertEquals(alone.indices.find(i => alone(i) != result.vector(i)), None)
      assertEquals(engine.stableBatchingUnmet, Seq.empty[String])
    }
  }

  test("GGUF WordPiece framing, longest match, whole-word UNK, accents, punctuation and ideographs") {
    for (lower, strip, id) <- Seq((true, true, 5), (false, true, 13), (false, false, 11), (true, false, 12)) do
      fixture(lower = lower, strip = strip) { path => Using.resource(GgufFile.open(path)) { file =>
        val tok = Tokenizer.fromGguf(file)
        assertEquals(tok.encode("BÓLT").toSeq, Seq(id))
        assertEquals(tok.encode("bolts!舟 boltxyz bo").toSeq, Seq(5, 8, 9, 10, 1, 6))
        assertEquals(tok.encode("s").toSeq, Seq(1))
        assertEquals(tok.encode("[MASK]").toSeq, Seq(4))
        assertEquals(EmbeddingRequests.tokens(tok, Seq("[MASK]"), 8, 8, truncate = false).toOption.get.head.toList, List(2, 4, 3))
        assertEquals((tok.bos, tok.closing), (Some(2), Some(3)))
        val config = ModelConfig.fromGguf(file)
        assertEquals((config.architecture, config.causal, config.pooling, config.layerNormEps), (Architecture.Bert, false, Some(Pooling.Mean), 1e-5f))
      }}
  }

  test("a BERT encoder with an explicit separator and an unused EOS sentinel loads and embeds") {
    val path = Files.createTempFile("scallama-bert-sentinel", ".gguf")
    try
      for sentinel <- Seq(99, -1) do
        // TinyEncoder writes unsigned 32-bit metadata, so -1 represents UINT32_MAX.
        TinyEncoder.write(path, eos = sentinel)
        Using.resource(Engine.load(path.toString, EngineOptions(device = Device.Cpu))) { engine =>
          assertEquals(engine.tokenizer.closing, Some(3))
          assert(engine.tokenizer.endTokens.isEmpty)
          assert(engine.embed("bolt").isRight, "the encoder could not embed a text")
        }
    finally Files.delete(path)
  }

  test("a BERT encoder whose unknown or closing token is outside its vocabulary is refused by its key") {
    def refused(unknown: Int, separator: Int, key: String): Unit =
      val path = Files.createTempFile("scallama-bert-special", ".gguf")
      try
        TinyEncoder.write(path, unknown = unknown, separator = separator)
        val error = intercept[IllegalArgumentException](Engine.load(path.toString, EngineOptions(device = Device.Cpu)))
        assert(error.getMessage.contains(key), error.getMessage)
      finally Files.delete(path)
    refused(99, 3, "tokenizer.ggml.unknown_token_id")
    refused(1, 99, "tokenizer.ggml.seperator_token_id")
  }

  test("one packed pass, no cache, post-norm arithmetic and both pooling rules") {
    for pool <- Seq(1, 2) do fixture(pool = pool) { path =>
      Using.resource(GgufFile.open(path)) { file =>
        val seen = scala.collection.mutable.ArrayBuffer.empty[Seq[Span]]
        val backend = new CpuBackend():
          override def kvCache(layout: KvLayout): KvCache = fail("requested a KV cache")
          override def encoderAttention(q: Buf, k: Buf, v: Buf, spans: Seq[Span], heads: Int, headDim: Int, scale: Float, out: Buf): Unit =
            seen += spans
            super.encoderAttention(q, k, v, spans, heads, headDim, scale, out)
        Using.resource(backend) { cpu =>
          var room = 0L
          val heap = HeapMemory(() => 2 * room, () => room = 1L << 20)
          val encoder = TextEncoder(cpu, file, ModelConfig.fromGguf(file), heap)
          val ids = Seq(Array(2, 5, 3), Array(2, 6, 7, 9, 3))
          val actual = encoder.embed(ids, 8)
          assertEquals(seen.toSeq, Seq(Seq(Span(0, 3, 0, causal = false), Span(3, 5, 0, causal = false))))
          actual.zip(ids).foreach { (v, tokens) =>
            val expected = TinyEncoder.expected(tokens.toVector, first = pool == 2)
            v.vector.zip(expected).foreach((a, b) => assertEqualsDouble(a, b, 2e-6))
            assertEquals(v.tokens, tokens.length)
          }
          val alone = encoder.embed(Seq(ids(1)), 8).head.vector
          assertEquals(alone.toSeq, actual(1).vector.toSeq)
        }
      }
    }
  }

  test("a long tiny text takes the split pooling path on the card and agrees with the processor") {
    assume(Fixtures.hasCuda, "requires CUDA")
    fixture(context = 200) { path =>
      val text = "bolt " * 150
      Using.resources(
        Engine.load(path.toString, EngineOptions(device = Device.Cpu, contextSize = 200)),
        Engine.load(path.toString, EngineOptions(device = Device.Cuda, contextSize = 200))) { (cpu, card) =>
        assert(card.backendName.startsWith("cuda:"), card.backendName)
        val expected = cpu.embed(text).fold(reason => fail(reason.message), _.vector.toSeq.map(_.toDouble))
        val actual = card.embed(text).fold(reason => fail(reason.message), _.vector.toSeq.map(_.toDouble))
        val squared = actual.iterator.map(value => value * value).sum
        assertEqualsDouble(squared, 1.0, 1e-5)
        val cosine = expected.lazyZip(actual).map(_ * _).sum / math.sqrt(expected.iterator.map(v => v * v).sum * squared)
        assert(cosine >= 0.999, s"processor/card cosine $cosine")
        assertEquals(card.encoderCpuFallbacks, 0L)
      }
    }
  }

  test("request-sized scratch splits at a sentence boundary, recovers allocation races and preserves order") {
    fixture() { path => Using.resource(GgufFile.open(path)) { file =>
      val config = ModelConfig.fromGguf(file)
      val bytes = EncoderLayout(16, 2, config.dim, config.ffnDim, false).bytes
      val texts = Vector.tabulate(5)(i => Array(2, 5 + i, 9, 6, 7, 8, 6, 3))
      for pressure <- Seq(false, true) do
        val seen = scala.collection.mutable.ArrayBuffer.empty[Int]
        val backend = new CpuBackend():
          override def deviceMemory = Some(MemoryUse(2 * bytes, 4L << 30))
          override def encoderAttention(q: Buf, k: Buf, v: Buf, spans: Seq[Span], heads: Int, width: Int, scale: Float, out: Buf): Unit =
            seen += spans.size
            if pressure && (spans.size > 1 || seen.size == 2) then
              throw cuda.CudaError("synthetic allocation race", outOfMemory = true)
            super.encoderAttention(q, k, v, spans, heads, width, scale, out)
        Using.resource(backend) { b =>
          val encoder = TextEncoder(b, file, config)
          val actual = encoder.embed(texts, 8)
          assertEquals(encoder.cpuFallbacks, if pressure then 1L else 0L)
          assertEquals(seen.toVector, if pressure then Vector(2, 1, 1, 2, 1, 1, 1) else Vector(2, 2, 1))
          assertEquals(actual.map(_.tokens), Seq.fill(5)(8))
          actual.zip(texts).foreach { (got, ids) =>
            got.vector.lazyZip(TinyEncoder.expected(ids.toVector, first = false)).foreach((a, b) => assertEqualsDouble(a, b, 2e-6))
          }
        }
    }}
  }

  test("a stable pass holds one text, however much room there is for more") {
    fixture() { path => Using.resource(GgufFile.open(path)) { file =>
      val texts = Vector.tabulate(3)(i => Array(2, 5 + i))
      for (stable, passes) <- Seq(false -> Vector(3), true -> Vector(1, 1, 1)) do
        val seen = scala.collection.mutable.ArrayBuffer.empty[Int]
        val backend = new CpuBackend():
          override def encoderAttention(q: Buf, k: Buf, v: Buf, spans: Seq[Span], heads: Int, width: Int, scale: Float, out: Buf): Unit =
            seen += spans.size
            super.encoderAttention(q, k, v, spans, heads, width, scale, out)
        Using.resource(backend)(b => TextEncoder(b, file, ModelConfig.fromGguf(file)).embed(texts, 8, stable): Unit)
        assertEquals(seen.toVector, passes, s"stable $stable")
    }}
  }

  test("ready requests share the worker up to parallelism and an aside remains a FIFO barrier") {
    val queue = LinkedBlockingQueue[Command]()
    def send(ids: Int*) =
      val reply = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
      queue.add(Command.Encode(ids.map(i => Array(i)), reply))
      reply
    val (first, second, third) = (send(1, 2), send(3), send(4))
    val seen = scala.collection.mutable.ArrayBuffer.empty[Seq[Int]]
    queue.add(Command.BetweenPasses(() => seen += Nil, CompletableFuture()))
    val fourth = send(5, 6)
    queue.add(Command.Shutdown)
    EncoderWorker.run(queue, 2, texts => {
      seen += texts.map(_.head)
      Right(texts.map(t => Embedding(Array(t.head.toFloat), 1)))
    })
    assertEquals(seen.toVector, Vector(Seq(1, 2, 3), Seq(4), Nil, Seq(5, 6)))
    assertEquals(Seq(first, second, third, fourth).map(_.join().toOption.get.map(_.vector.head.toInt)),
      Seq(Seq(1, 2), Seq(3), Seq(4), Seq(5, 6)))
  }

  test("cancelled callers never enter a packed pass and input failure stays with its owner") {
    val queue = LinkedBlockingQueue[Command]()
    def send(id: Int) =
      val reply = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
      queue.add(Command.Encode(Seq(Array(id)), reply))
      reply
    val gone = send(0)
    gone.cancel(false)
    val (bad, good) = (send(1), send(2))
    queue.add(Command.Shutdown)
    val seen = scala.collection.mutable.ArrayBuffer.empty[Int]
    EncoderWorker.run(queue, 3, texts => {
      seen ++= texts.map(_.head)
      require(!texts.exists(_.head == 1), "bad input")
      Right(texts.map(t => Embedding(Array(t.head.toFloat), 1)))
    })
    assert(!seen.contains(0))
    assert(bad.isCompletedExceptionally)
    assertEquals(good.join().toOption.get.head.vector.toSeq, Seq(2f))
  }

  test("optional encoder preparation may fail after weights fit without failing the load") {
    fixture() { path =>
      val failOnce = new java.util.concurrent.atomic.AtomicBoolean(true)
      val backend = new CpuBackend():
        override def write(dst: Buf, src: Array[Float], elems: Int): Unit =
          if failOnce.getAndSet(false) then throw IllegalStateException("synthetic optional preparation failure")
          super.write(dst, src, elems)
      Using.resource(new Engine(path.toString, GgufFile.open(path), _ => None, None, EngineOptions(), Some(() => backend))) { engine =>
        assert(engine.embed("bolt").isRight)
      }
    }
  }

  test("a calibration shortage still publishes the loaded encoder and a spent warm-up budget admits zero layers") {
    fixture() { path =>
      val trials = new java.util.concurrent.atomic.AtomicBoolean()
      val submitted = new java.util.concurrent.atomic.AtomicLong()
      val report = new StartProgress:
        def started(step: StartProgress.Step, total: Option[Long]): Unit =
          if step == StartProgress.Step.Trials then
            trials.set(true)
            throw cuda.CudaError("trial allocation failed", outOfMemory = true)
        def advanced(step: StartProgress.Step, by: Long): Unit = if step == StartProgress.Step.EncoderWarmup then submitted.addAndGet(by): Unit
        def finished(step: StartProgress.Step): Unit = ()
      Using.resource(Engine.load(path.toString, EngineOptions(device = Device.Cpu, preparing = report))) { engine =>
        assert(trials.get())
        assert(engine.embed("bolt").isRight)
      }
      submitted.set(0)
      Using.resources(GgufFile.open(path), CpuBackend()) { (file, backend) =>
        val clock = Iterator(0L, 250_000_000L)
        TextEncoder(backend, file, ModelConfig.fromGguf(file)).warmup(Array(2, 5, 3), report, () => clock.next())
        assertEquals(submitted.get(), 0L)
      }
    }
  }

  test("OpenAI accepts single and batched token IDs verbatim and encodes little-endian float32") {
    fixture() { path => Using.resource(Engine.load(path.toString, EngineOptions(device = Device.Cpu, contextSize = 8))) { engine =>
      def ask(body: ujson.Obj) = EmbeddingEndpoint.OpenAI.answer(engine, ujson.write(body).getBytes(UTF_8))
      val ids = ujson.Arr(2, 5, 3)
      val one = ask(ujson.Obj("input" -> ids)).toOption.get
      assertEquals(one("usage")("prompt_tokens").num, 3.0)
      val expected = engine.embed("bolt").toOption.get.vector
      assertEquals(one("data")(0)("embedding").arr.map(_.num).toList, expected.map(_.toDouble).toList)
      val two = ask(ujson.Obj("input" -> ujson.Arr(ids, ujson.Arr(5)), "encoding_format" -> "base64")).toOption.get
      assertEquals(two("usage")("total_tokens").num, 4.0)
      val bytes = java.util.Base64.getDecoder.decode(two("data")(0)("embedding").str)
      val floats = java.nio.ByteBuffer.wrap(bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
      assertEquals(Vector.fill(floats.remaining)(floats.get()), expected.toVector)
      for invalid <- Seq(ujson.Arr(-1), ujson.Arr(999), ujson.Arr(1.5), ujson.Arr(ids, ujson.Arr()), ujson.Arr(5, "bolt")) do
        assertEquals(ask(ujson.Obj("input" -> invalid)).left.toOption.get.status, 400)
    }}
  }

  test("a flat sequence of 2049 token IDs is one input and 2049 texts exceed the batch limit") {
    fixture(context = 2049) { path => Using.resource(Engine.load(path.toString, EngineOptions(device = Device.Cpu, contextSize = 2049))) { engine =>
      def ask(input: ujson.Arr) = EmbeddingEndpoint.OpenAI.answer(engine, ujson.write(ujson.Obj("input" -> input)).getBytes(UTF_8))
      val ids = ujson.Arr.from(Seq.fill(2049)(ujson.Num(5)))
      val flat = ask(ids).fold(reason => fail(reason.message), identity)
      val nested = ask(ujson.Arr(ids)).fold(reason => fail(reason.message), identity)
      assertEquals(flat, nested)
      assertEquals(flat("usage")("total_tokens").num, 2049.0)
      assertEquals(ask(ujson.Arr.from(Seq.fill(2049)(ujson.Str("bolt")))).left.toOption.get.status, 400)
    }}
  }

  test("embedding routes validate dimensions, model, format and protocol-specific empty input") {
    fixture() { path => Using.resource(Engine.load(path.toString, EngineOptions(device = Device.Cpu))) { engine =>
      for api <- EmbeddingEndpoint.values do
        def ask(body: ujson.Obj) = api.answer(engine, ujson.write(body).getBytes(UTF_8))
        for width <- Seq(0.0, 2.0, 2.5, 2000.0) do
          assertEquals(ask(ujson.Obj("model" -> path.toString, "input" -> "bolt", "dimensions" -> width)).left.toOption.get.status, 400)
        assertEquals(ask(ujson.Obj("model" -> "missing", "input" -> "bolt")).left.toOption.get.status, 404)
      for body <- Seq(ujson.Obj("input" -> ""), ujson.Obj("input" -> ujson.Arr()), ujson.Obj("input" -> ujson.Arr("bolt", "")), ujson.Obj("input" -> "bolt", "encoding_format" -> "byte")) do
        assertEquals(EmbeddingEndpoint.OpenAI.answer(engine, ujson.write(body).getBytes(UTF_8)).left.toOption.get.status, 400)
    }}
  }

  test("WordPiece sets an ideograph of CJK extension E apart, from its first code point U+2B820 on") {
    fixture() { path => Using.resource(GgufFile.open(path)) { file =>
      val tok = Tokenizer.fromGguf(file)
      assertEquals(tok.encode("bolt舟s").toList, List(5, 10, 1))
      assertEquals(tok.encode("bolt\uD86E\uDC20s").toList, List(5, 1, 1))
    }}
  }

  test("WordPiece strips U+001C inside a word before finding continuations") {
    fixture() { path => Using.resource(GgufFile.open(path)) { file =>
      val tok = Tokenizer.fromGguf(file)
      assertEquals(tok.encode("bolt\u001cs").toList, tok.encode("bolts").toList)
    }}
  }

  test("interrupting a caller or losing its HTTP peer stops the next split pass") {
    for disconnect <- Seq(false, true) do fixture() { path =>
      val entered = new java.util.concurrent.CountDownLatch(1)
      val resume = new java.util.concurrent.CountDownLatch(1)
      val abandoned = new java.util.concurrent.atomic.AtomicBoolean()
      val serving = new java.util.concurrent.atomic.AtomicBoolean()
      val passes = new java.util.concurrent.atomic.AtomicInteger()
      val backend = new CpuBackend():
        override def deviceMemory = Some(MemoryUse(1, 4096))
        override def encoderAttention(q: Buf, k: Buf, v: Buf, spans: Seq[Span], heads: Int, width: Int, scale: Float, out: Buf): Unit =
          if serving.get() then
            passes.incrementAndGet()
            entered.countDown()
            require(resume.await(10, java.util.concurrent.TimeUnit.SECONDS), "test did not release the in-flight pass")
          super.encoderAttention(q, k, v, spans, heads, width, scale, out)
      Using.resource(new Engine(path.toString, GgufFile.open(path), _ => None, None, EngineOptions(), Some(() => backend))) { engine =>
        serving.set(true)
        val stopped = new CompletableFuture[Boolean]
        val caller = Thread.startVirtualThread(() => {
          try
            if disconnect then
              val body = ujson.write(ujson.Obj("input" -> Seq.fill(8)("bolt"))).getBytes(UTF_8)
              EmbeddingEndpoint.OpenAI.answer(engine, body, gone = abandoned.get)
            else engine.embedAll(Seq.fill(8)("bolt"))
            stopped.complete(false): Unit
          catch case _: InterruptedException | _: java.util.concurrent.CancellationException => stopped.complete(true): Unit
        })
        try
          assertWaited(entered.await(10, java.util.concurrent.TimeUnit.SECONDS))
          if disconnect then abandoned.set(true)
          else
            caller.interrupt()
            assertWaited(stopped.get(10, java.util.concurrent.TimeUnit.SECONDS))
        finally resume.countDown()
        assertWaited(stopped.get(10, java.util.concurrent.TimeUnit.SECONDS))
        assert(engine.embed("bolt").isRight)
        assertEquals(passes.get(), 2)
      }
    }
  }

  test("a worker opened during fallback cannot inherit its first client's cancellation signal") {
    val copied = new CompletableFuture[Boolean]
    EmbeddingCancellation.during(() => true) {
      Thread.startVirtualThread(() => {
        try
          EmbeddingCancellation.check()
          copied.complete(false): Unit
        catch case _: java.util.concurrent.CancellationException => copied.complete(true): Unit
      })
    }
    assertWaited(!copied.get(5, java.util.concurrent.TimeUnit.SECONDS))
  }

  test("a sticky driver fault switches current and future requests to the processor once") {
    fixture() { path =>
      val armed = new java.util.concurrent.atomic.AtomicBoolean()
      val calls = new java.util.concurrent.atomic.AtomicInteger()
      val closed = new java.util.concurrent.atomic.AtomicInteger()
      val error = cuda.CudaError.driver("cuMemcpyDtoH", "CUDA_ERROR_ILLEGAL_ADDRESS", 700)
      val backend = new CpuBackend():
        override val name = "cuda:simulated"
        override def close(): Unit =
          closed.incrementAndGet()
          super.close()
          throw cuda.CudaError("driver refused a free on the retired context")
        override def encoderAttention(q: Buf, k: Buf, v: Buf, spans: Seq[Span], heads: Int, width: Int, scale: Float, out: Buf): Unit =
          if armed.get() then
            calls.incrementAndGet()
            throw error
          super.encoderAttention(q, k, v, spans, heads, width, scale, out)
      Using.resource(new Engine(path.toString, GgufFile.open(path), _ => None, None, EngineOptions(), Some(() => backend))) { engine =>
        val expected = engine.embed("bolt").toOption.get.vector.toList
        armed.set(true)
        for _ <- 1 to 2 do assertEquals(engine.embed("bolt").toOption.get.vector.toList, expected)
        assertEquals(calls.get(), 1)
        assertEquals(closed.get(), 1, "retire the backend before returning the replay")
        assertEquals(engine.encoderCpuFallbacks, 2L)
        assertEquals(engine.backendName, "cpu")
        assert(engine.encoderDeviceError.exists(_.contains("ILLEGAL_ADDRESS")))
        assert(!cuda.CudaError.driver("cuMemAlloc", "OUT_OF_MEMORY", 2).terminal)
        assert(!cuda.CudaError.driver("cuLaunchKernel", "LAUNCH_OUT_OF_RESOURCES", 701).terminal)
      }
      assertEquals(closed.get(), 1)
    }
  }

  test("a retired encoder reports both failures when the processor cannot fit its weights") {
    fixture() { path => Using.resources(GgufFile.open(path), CpuBackend()) { (file, backend) =>
      val attempts = new java.util.concurrent.atomic.AtomicInteger()
      val unavailable = new java.util.concurrent.atomic.AtomicInteger()
      val service = EncoderService(TextEncoder(backend, file, ModelConfig.fromGguf(file)), () => {
        attempts.incrementAndGet()
        throw EmbeddingLimits.Exceeded(Rejection.Budget("processor weights exceed the heap"))
      }, 8, () => (), () => unavailable.incrementAndGet(): Unit)
      val fault = cuda.CudaError.driver("cuMemcpyDtoH", "CUDA_ERROR_ILLEGAL_ADDRESS", 700)
      service.retire(fault)
      service.retire(fault)
      assertEquals(attempts.get(), 1)
      assertEquals(unavailable.get(), 1)
      assertEquals(service.name, "unavailable")
      assert(service.deviceFault.exists(s => s.contains("ILLEGAL_ADDRESS") && s.contains("exceed the heap")))
      val result = service.embed(Seq(Array(2, 5, 3)))
      val rejection = Rejection.DeviceFailed(service.deviceFault.get)
      assertEquals(result, Left(rejection))
      val queue = LinkedBlockingQueue[Command]()
      val replies = Seq.fill(2)(CompletableFuture[Either[Rejection, Seq[Embedding]]]())
      replies.foreach(r => queue.add(Command.Encode(Seq(Array(2, 5, 3)), r)))
      queue.add(Command.Shutdown)
      EncoderWorker.run(queue, 2, service.embed)
      for reply <- replies do
        val error = reply.join().left.toOption.map(scallama.server.HttpError.of).get
        assertEquals((error.status, error.code), (503, "device_unavailable"))
        assertEquals(error.message, rejection.message)
    }}
  }

  test("a terminal readback on a transformer embedding checkpoint also retires its device") {
    model.SlidingWindowFixture.modelFile(55, family = "qwen3", everywhere = true, pooling = Some(3)) { file =>
      val armed = new java.util.concurrent.atomic.AtomicBoolean()
      val calls = new java.util.concurrent.atomic.AtomicInteger()
      val backend = new CpuBackend():
        override def read(src: Buf, offset: Int, dst: Array[Float]): Unit =
          if armed.get() then
            calls.incrementAndGet()
            throw cuda.CudaError.driver("cuMemcpyDtoH", "CUDA_ERROR_ILLEGAL_ADDRESS", 700)
          super.read(src, offset, dst)
      val options = EngineOptions(device = Device.Cpu, contextSize = 16)
      Using.resource(new Engine("qwen3-embedding", GgufFile.open(file.path), _ => None, None, options, Some(() => backend))) { engine =>
        val expected = engine.embed("ab").toOption.get.vector.toList
        armed.set(true)
        for _ <- 1 to 2 do assertEquals(engine.embed("ab").toOption.get.vector.toList, expected)
        assertEquals(calls.get(), 1)
        assertEquals(engine.encoderCpuFallbacks, 2L)
        assert(engine.encoderDeviceError.exists(_.contains("ILLEGAL_ADDRESS")))
        assert(engine.nextTokenLogProbs(Prompt.Raw("a"), 1).left.exists(_.code == "device_unavailable"))
      }
    }
  }

  test("invalid unigram metadata is rejected before opening a backend") {
    val path = Files.createTempFile("bad-encoder-tokenizer", ".gguf")
    try
      TinyEncoder.write(path, tokenizerModel = "t5")
      Using.resource(GgufFile.open(path)) { file =>
        val opened = new java.util.concurrent.atomic.AtomicBoolean()
        val error = intercept[Exception](new Engine("broken", file, _ => None, None, EngineOptions(), Some(() => {
          opened.set(true)
          CpuBackend()
        })))
        assert(error.getMessage.contains("scores"))
        assert(!opened.get())
      }
    finally Files.delete(path)
  }

  for name <- Seq("all-minilm", "mxbai-embed-large", "nomic-embed-text") do test(s"$name matches bundled-runner IDs across the control and whitespace classes") {
    val path = ModelStore.resolve(name).toOption
    assume(path.isDefined)
    Using.resource(GgufFile.open(path.get)) { file =>
      val tok = Tokenizer.fromGguf(file)
      val separators = ((9 to 13) ++ Seq(32, 0x85, 0xa0, 0x1680) ++ (0x2000 to 0x200a) ++ Seq(0x2028, 0x2029, 0x202f, 0x205f, 0x3000)).toSet
      for cp <- 0 to Character.MAX_CODE_POINT if separators(cp) || Character.isISOControl(cp) || Character.getType(cp) == Character.FORMAT do
        val ids = tok.encode("go" + Character.toString(cp) + "go")
        assertEquals(ids.toList, List(2175, if separators(cp) then 2175 else 3995), f"U+$cp%04X")
    }
  }

  test("default placement selects the visible card or the processor and accepts concurrent batches") {
    fixture() { path => Using.resource(Engine.load(path.toString, EngineOptions(device = Device.Auto, parallel = 3))) { engine =>
      assertEquals(engine.backendName.startsWith("cuda:"), cuda.CudaDevices.present)
      val words = Vector("bolt", "bo", "舟")
      val start = java.util.concurrent.CountDownLatch(1)
      val futures = words.map(w => CompletableFuture.supplyAsync(() => {
        start.await()
        engine.embedAll(Seq(w, "", w)).toOption.get.map(_.vector.toVector)
      }))
      start.countDown()
      futures.zip(words).foreach { (f, w) =>
        val one = engine.embed(w).toOption.get.vector.toVector
        val expected = Seq(one, engine.embed("").toOption.get.vector.toVector, one)
        val actual = f.get(30, java.util.concurrent.TimeUnit.SECONDS)
        assertEquals(actual.size, expected.size)
        expected.lazyZip(actual).foreach((a, b) => sameEmbedding(a.map(_.toDouble), b.map(_.toDouble), engine.backendName.startsWith("cuda:"), w))
      }
    }}
  }

  test("a fatal pass failure releases the encoder caller before the worker exits") {
    val queue = LinkedBlockingQueue[Command]()
    val reply = CompletableFuture[Either[Rejection, Unit]]()
    val failure = OutOfMemoryError("synthetic encoder allocation")
    queue.add(Command.BetweenPasses(() => throw failure, reply))
    queue.add(Command.Shutdown)
    try
      EncoderWorker.run(queue, 1, _ => fail("unexpected embedding request"))
      fail("worker continued after a fatal allocation failure")
    catch case error: OutOfMemoryError => assert(error eq failure)
    assert(reply.isCompletedExceptionally)
    assert(intercept[java.util.concurrent.CompletionException](reply.join()).getCause eq failure)
  }

  test("native truncation keeps SEP and counts real rows, OpenAI rejects overflow") {
    fixture() { path => Using.resource(Engine.load(path.toString, EngineOptions(device = Device.Cpu, contextSize = 6))) { engine =>
      def ask(api: EmbeddingEndpoint, body: ujson.Value) = api.answer(engine, ujson.write(body).getBytes(UTF_8))
      def native(body: ujson.Obj) =
        body("model") = path.toString
        ask(EmbeddingEndpoint.Ollama, body)
      val fits = "bolt " * 4
      val over = fits + "舟"
      val atLimit = engine.embed(fits).toOption.get
      assertEquals(atLimit.tokens, 6)
      val clipped = native(ujson.Obj("input" -> Seq(over, ""))).toOption.get
      assertEquals(clipped("prompt_eval_count").num, 8.0)
      assertEquals(clipped("embeddings")(0).arr.toSeq.map(_.num), atLimit.vector.toSeq.map(_.toDouble))
      assertEquals(native(ujson.Obj("input" -> Seq(over), "truncate" -> false)).left.toOption.get.status, 400)
      assertEquals(ask(EmbeddingEndpoint.OpenAI, ujson.Obj("input" -> over)).left.toOption.get.code, "context_length_exceeded")
      assertEquals(native(ujson.Obj("input" -> "")).toOption.get("embeddings").arr.size, 0)
      assertEquals(native(ujson.Obj("input" -> ujson.Arr("bolt", 1))).left.toOption.get.status, 400)
      assertEquals(native(ujson.Obj("input" -> "bolt", "truncate" -> "false")).left.toOption.get.status, 400)
      assertEquals(ask(EmbeddingEndpoint.OpenAI, ujson.Obj("input" -> ujson.Arr())).left.toOption.get.status, 400)
      assertEquals(ask(EmbeddingEndpoint.Ollama, ujson.Obj("model" -> "another", "input" -> fits)).left.toOption.get.status, 404)
      assert(engine.complete(CompletionRequest(Prompt.Raw("bolt")))().isLeft)
    }}
  }

  test("a whole text larger than a decoder batch reaches the final learned position") {
    fixture(context = 1031) { path => Using.resource(Engine.load(path.toString, EngineOptions(device = Device.Cpu, contextAsFits = true))) { engine =>
      val atLimit = "bolt " * 1029
      val result = engine.embed(atLimit).toOption.get
      assertEquals(result.tokens, 1031)
      assertEquals(engine.embed(atLimit + "舟"), Left(Rejection.ContextOverflow(1032, 1031)))
      assertEquals(engine.embedAll(Seq(atLimit + "舟"), truncate = true).toOption.get.head.vector.toList, result.vector.toList)
    }}
  }

  test("the decoder embedding path serves the same ordered batch on both routes") {
    val name = "qwen3-embedding:0.6b"
    assume(ModelStore.resolve(name).isRight, s"$name is absent from the local Ollama store")
    Using.resource(Engine.load(name, EngineOptions(device = Device.Cpu, contextSize = 16))) { engine =>
      val input = Seq("A folded sail.", "A boat.")
      val body = ujson.write(ujson.Obj("model" -> name, "input" -> input)).getBytes(UTF_8)
      val native = EmbeddingEndpoint.Ollama.answer(engine, body).toOption.get
      val openai = EmbeddingEndpoint.OpenAI.answer(engine, body).toOption.get
      val alone = engine.embed(input.head).toOption.get
      assertEquals(native("embeddings")(0).arr.map(_.num).toSeq, alone.vector.toSeq.map(_.toDouble))
      assertEquals(native("prompt_eval_count").num.toInt, alone.tokens + engine.embed(input.last).toOption.get.tokens)
      assertEquals(openai("usage")("total_tokens"), native("prompt_eval_count"))
      assertEquals(openai("data").arr.map(_("embedding")), native("embeddings").arr)
    }
  }

  test("OpenAI refuses the aggregate token count before either input form enters the worker") {
    fixture(context = 150) { path =>
      val armed = new java.util.concurrent.atomic.AtomicBoolean()
      val backend = new CpuBackend():
        override def write(dst: Buf, src: Array[Float], elems: Int): Unit =
          require(!armed.get(), "oversized request reached the worker")
          super.write(dst, src, elems)
      Using.resource(new Engine(path.toString, GgufFile.open(path), _ => None, None,
          EngineOptions(contextSize = 150), Some(() => backend))) { engine =>
        armed.set(true)
        for row <- Seq(ujson.Arr.from(Seq.fill(150)(ujson.Num(5))), ujson.Str("bolt " * 148)) do
          val body = ujson.Obj("input" -> ujson.Arr.from(Seq.fill(2001)(row)))
          val error = EmbeddingEndpoint.OpenAI.answer(engine, ujson.write(body).getBytes(UTF_8)).left.toOption.get
          assertEquals(error.status, 400)
          assert(error.message.contains("300000") && error.message.contains("300150"))
      }
    }
  }

  test("a BERT output projection that has no implementation is named at load") {
    fixture() { path =>
      TinyEncoder.write(path, output = Some(2))
      Using.resource(GgufFile.open(path)) { file =>
        assert(intercept[IllegalArgumentException](ModelConfig.fromGguf(file)).getMessage.contains("bert.embedding_length_out"))
      }
    }
  }

  test("successful individual retries report the original packed failure") {
    val queue = LinkedBlockingQueue[Command]()
    val cells = Seq(1, 2).map { id =>
      val reply = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
      queue.add(Command.Encode(Seq(Array(id)), reply))
      reply
    }
    queue.add(Command.Shutdown)
    val log = new java.io.ByteArrayOutputStream()
    Console.withErr(log) {
      EncoderWorker.run(queue, 2, texts => {
        require(texts.size == 1, "packed launch failed at layer 7")
        Right(texts.map(t => Embedding(Array(t.head.toFloat), 1)))
      })
    }
    assertEquals(cells.map(_.join().toOption.get.head.vector.head), Seq(1f, 2f))
    assert(log.toString.contains("packed launch failed at layer 7"))
  }

  test("Qwen3 Embedding accepts reduced dimensions with the official GGUF basename") {
    val labels = Seq("general.architecture" -> "qwen3", "general.basename" -> "Qwen3-Embedding",
      "general.name" -> "Qwen3 Embedding 8B")
    val settings = Seq("embedding_length" -> 4096, "attention.head_count" -> 32, "block_count" -> 1,
      "feed_forward_length" -> 4096, "context_length" -> 32, "pooling_type" -> 3)
    val tensors = Seq("token_embd.weight" -> Seq(1, 4096), "blk.0.attn_norm.weight" -> Seq(4096))
    model.SlidingWindowFixture.tensorFile(1, tensors, labels.size + settings.size) { (bytes, string) =>
      labels.foreach { (key, value) =>
        string(key)
        bytes.putInt(8)
        string(value)
      }
      settings.foreach { (key, value) =>
        string(s"qwen3.$key")
        bytes.putInt(5).putInt(value): Unit
      }
    } { file =>
      val dimensions = EmbeddingDimensions.from(file, ModelConfig.fromGguf(file))
      assertEquals(dimensions.select(Some(256)), Right(256))
    }
  }

  test("Nomic v1.5 shortens the uncentered prefix as Ollama does") {
    val path = ModelStore.resolve("nomic-embed-text").toOption
    assume(path.isDefined)
    Using.resource(GgufFile.open(path.get)) { file =>
      val dimensions = EmbeddingDimensions.from(file, ModelConfig.fromGguf(file))
      val full = Array.fill(768)(4f)
      full(0) = 3f
      val prefix = dimensions(full, 128)
      val norm = math.sqrt(9.0 + 127 * 16)
      assertEqualsDouble(prefix.head, 3 / norm, 1e-6)
      assertEqualsDouble(prefix.last, 4 / norm, 1e-6)
    }
  }
