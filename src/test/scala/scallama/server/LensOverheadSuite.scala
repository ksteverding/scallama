package scallama.server

import scallama.assertWaited
import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.{CompletableFuture, CountDownLatch, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger
import scala.collection.mutable.ArrayBuffer
import scala.util.Using
import scallama.{CompletionRequest, Device, Engine, EngineOptions, Prompt, ResponseMemory, Top, WorkQueue}
import scallama.backend.{CpuBackend, DeltaShape, KvLayout, StreamMixer, StreamSize}
import scallama.gguf.{GgufFile, TensorInfo}
import scallama.model.{LensAsk, LensLayers, LensPositions, ModelConfig, Qwen4File, SlidingWindowFixture}
import scallama.sampling.SamplingParams

/** Proves that requests without `"lens"` perform identical backend calls and hold no extra
  * memory, that oversized server lens requests fail before any backend work, and that active
  * decoding requests wait for at most one lens reading between decode steps when lens requests
  * arrive concurrently.
  */
class LensOverheadSuite extends munit.FunSuite:
  private final case class Counts(
      allocs: Int,
      allocBytes: Long,
      kvAllocs: Int,
      reads: List[Int],
      writes: List[Int],
      copies: Int,
      matmuls: Int,
      normalizedMatmuls: Int,
      rmsNorms: Int,
      mixes: List[Int],
      deltaNets: Int,
      outputRows: List[Int],
      topRows: List[Int],
  )

  private object Counts:
    val Empty: Counts = Counts(0, 0L, 0, Nil, Nil, 0, 0, 0, 0, Nil, 0, Nil, Nil)

  private final class Counting(dim: Int) extends CpuBackend:
    private val readsBuf      = ArrayBuffer.empty[Int]
    private val writesBuf     = ArrayBuffer.empty[Int]
    private val mixesBuf      = ArrayBuffer.empty[Int]
    private val outputRowsBuf = ArrayBuffer.empty[Int]
    private val topRowsBuf    = ArrayBuffer.empty[Int]
    private val eventsBuf     = ArrayBuffer.empty[String]
    private var outputWeight: Option[Weight] = None
    private var allocCount      = 0
    private var allocBytesTotal = 0L
    private var kvAllocCount    = 0
    private var copyCount       = 0
    private var matmulCount     = 0
    private var normMatmulCount = 0
    private var rmsNormCount    = 0
    private var deltaCount      = 0

    def reset(): Unit = synchronized {
      readsBuf.clear(); writesBuf.clear(); mixesBuf.clear(); outputRowsBuf.clear(); topRowsBuf.clear(); eventsBuf.clear()
      allocCount = 0; allocBytesTotal = 0L; kvAllocCount = 0
      copyCount = 0; matmulCount = 0; normMatmulCount = 0; rmsNormCount = 0; deltaCount = 0
    }

    def snapshot(): Counts = synchronized {
      Counts(allocCount, allocBytesTotal, kvAllocCount, readsBuf.toList, writesBuf.toList, copyCount,
        matmulCount, normMatmulCount, rmsNormCount, mixesBuf.toList, deltaCount, outputRowsBuf.toList, topRowsBuf.toList)
    }

    def events(): Vector[String] = synchronized(eventsBuf.toVector)

    override def alloc(elems: Int): Buf = synchronized {
      allocCount += 1
      allocBytesTotal += elems.toLong * java.lang.Float.BYTES
      super.alloc(elems)
    }
    override def kvCache(layout: KvLayout): KvCache = synchronized {
      kvAllocCount += 1
      super.kvCache(layout)
    }
    override def read(src: Buf, offset: Int, dst: Array[Float]): Unit = synchronized {
      readsBuf += dst.length
      if dst.length == dim then eventsBuf += "lens-read"
      super.read(src, offset, dst)
    }
    override def write(dst: Buf, src: Array[Float], elems: Int): Unit = synchronized {
      writesBuf += elems
      super.write(dst, src, elems)
    }
    override def copy(src: Buf, srcOffset: Int, dst: Buf, dstOffset: Int, elems: Int): Unit = synchronized {
      copyCount += 1
      super.copy(src, srcOffset, dst, dstOffset, elems)
    }
    override def weight(tensor: TensorInfo): Weight = synchronized {
      val w = super.weight(tensor)
      if tensor.name == "output.weight" || (outputWeight.isEmpty && tensor.name == "token_embd.weight") then outputWeight = Some(w)
      w
    }
    override def matmul(x: Buf, n: Int)(products: (Weight, Buf)*): Unit = synchronized {
      matmulCount += 1
      if products.exists(p => outputWeight.exists(_ eq p._1)) then outputRowsBuf += n
      super.matmul(x, n)(products*)
    }
    override def top(logits: Buf, rows: Int, width: Int, k: Int): IndexedSeq[Top] = synchronized {
      topRowsBuf += rows
      eventsBuf += "decode-top"
      super.top(logits, rows, width, k)
    }
    override def normalizedMatmul(x: Buf, gain: Weight, n: Int, d: Int, eps: Float, normalized: Buf)(products: (Weight, Buf)*): Unit = synchronized {
      normMatmulCount += 1
      super.normalizedMatmul(x, gain, n, d, eps, normalized)(products*)
    }
    override def rmsNorm(x: Buf, gain: Weight, n: Int, d: Int, eps: Float, out: Buf, first: Int): Unit = synchronized {
      rmsNormCount += 1
      super.rmsNorm(x, gain, n, d, eps, out, first)
    }
    override def mixStreams(state: Buf, n: Int, size: StreamSize, eps: Float, mixer: StreamMixer[Weight], mixed: Buf, into: Buf): Unit = synchronized {
      mixesBuf += n
      super.mixStreams(state, n, size, eps, mixer, mixed, into)
    }
    override def deltaNet(mixed: Buf, gate: Buf, beta: Buf, alpha: Buf, runs: Seq[Continued], slot: Int, weights: DeltaWeights, shape: DeltaShape, eps: Float, out: Buf): Unit = synchronized {
      deltaCount += 1
      super.deltaNet(mixed, gate, beta, alpha, runs, slot, weights, shape, eps, out)
    }

  private def withEngine[A](file: GgufFile, context: Int = 128, parallel: Int = 1)(run: (Counting, Engine, OpenAiRoutes) => A): A =
    val cfg = ModelConfig.fromGguf(file)
    val counting = Counting(cfg.dim)
    val options = EngineOptions(device = Device.Cpu, contextSize = context, parallel = parallel)
    val gguf = GgufFile.open(file.path)
    Using.resource(new Engine("test", gguf, _ => None, None, options, makeBackend = Some(() => counting))) { engine =>
      val routes = OpenAiRoutes(engine, None, HttpIngress(engine.servingLimits), WorkQueue(engine.servingLimits))
      run(counting, engine, routes)
    }

  private def postRaw(routes: OpenAiRoutes, path: String, body: ujson.Obj): (Int, String) =
    val bytes = body.render().getBytes(UTF_8)
    val out   = ByteArrayOutputStream()
    val ex    = new HttpIngressSuite.Exchange(path, ByteArrayInputStream(bytes), out)
    routes.route(ex)
    (ex.status, new String(out.toByteArray, UTF_8))

  test("requests without lens make identical backend calls and hold no extra memory on chat and text routes") {
    Qwen4File { file =>
      // What the engine does for the same request without the server.
      def directCounts(prompt: Prompt, maxTokens: Int): (Counts, Long) =
        withEngine(file) { (counting, engine, _) =>
          // Warm slot allocation once with a different salt so only request work is counted.
          assert(engine.complete(CompletionRequest(Prompt.Raw("a"), SamplingParams.Greedy, maxTokens = 1, cacheSalt = "warm"))().isRight)
          counting.reset()
          var reserved = 0L
          val mem = ResponseMemory { bytes => reserved = reserved.max(bytes); true }
          val result = ScopedValue.where(ResponseMemory.scope, mem).call { () =>
            engine.complete(CompletionRequest(prompt, SamplingParams.Greedy, maxTokens = maxTokens, cacheSalt = "direct"))()
          }.fold(e => fail(e.message), identity)
          assertEquals(result.lens, None)
          (counting.snapshot(), reserved)
        }

      val chatPrompt = Prompt.Chat(Seq(scallama.tokenizer.Message(scallama.tokenizer.Role.User, "rainy")), thinking = false, reasoningEffort = Some(scallama.tokenizer.ReasoningEffort.Medium))
      val rawPrompt  = Prompt.Raw("rainy")
      val (expectedChat, _) = directCounts(chatPrompt, 3)
      val (expectedRaw, _)  = directCounts(rawPrompt, 3)

      val cfg = ModelConfig.fromGguf(file)
      assertEquals(expectedChat.allocs, 0)
      assertEquals(expectedChat.allocBytes, 0L)
      assertEquals(expectedChat.kvAllocs, 0)
      assert(expectedChat.outputRows.nonEmpty && expectedChat.outputRows.forall(_ == 1), expectedChat.outputRows)
      assertEquals(expectedChat.topRows, expectedChat.outputRows)
      assertEquals(expectedChat.reads.count(_ == cfg.dim), 0)
      assertEquals(expectedRaw.outputRows, List(1, 1, 1))
      assertEquals(expectedRaw.topRows, List(1, 1, 1))
      assertEquals(expectedRaw.reads.count(_ == cfg.dim), 0)

      // Route requests without lens (whole and streamed, chat and completions) match direct counts identically,
      // both before and after a lens request has run on the same server.
      withEngine(file) { (counting, engine, routes) =>
        assert(engine.complete(CompletionRequest(Prompt.Raw("a"), SamplingParams.Greedy, maxTokens = 1, cacheSalt = "warm"))().isRight)

        def checkPlain(label: String, path: String, body: ujson.Obj, expected: Counts): Unit =
          counting.reset()
          val (status, raw) = postRaw(routes, path, body)
          assertEquals(status, 200, clues(label, raw))
          assertEquals(counting.snapshot(), expected, label)

        def chatBody(stream: Boolean, salt: String) = ujson.Obj(
          "model" -> "test",
          "messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "rainy")),
          "max_tokens" -> 3,
          "temperature" -> 0,
          "think" -> false,
          "stream" -> stream,
          "cache_salt" -> salt,
        )
        def textBody(stream: Boolean, salt: String) = ujson.Obj(
          "model" -> "test",
          "prompt" -> "rainy",
          "max_tokens" -> 3,
          "temperature" -> 0,
          "stream" -> stream,
          "cache_salt" -> salt,
        )

        checkPlain("chat-whole-before", "/v1/chat/completions", chatBody(false, "s1"), expectedChat)
        checkPlain("chat-stream-before", "/v1/chat/completions", chatBody(true, "s2"), expectedChat)
        checkPlain("text-whole-before", "/v1/completions", textBody(false, "s3"), expectedRaw)
        checkPlain("text-stream-before", "/v1/completions", textBody(true, "s4"), expectedRaw)

        // Now run a lens request on the same server and confirm it DOES perform dim-sized reads and projections.
        counting.reset()
        val (lensStatus, lensRaw) = postRaw(routes, "/v1/completions", ujson.Obj(
          "model" -> "test", "prompt" -> "rainy", "max_tokens" -> 2, "temperature" -> 0, "cache_salt" -> "s5",
          "lens" -> ujson.Obj("layers" -> "all", "positions" -> "last", "top" -> 3),
        ))
        assertEquals(lensStatus, 200, lensRaw)
        val duringLens = counting.snapshot()
        assertEquals(duringLens.reads.count(_ == engine.config.dim), engine.config.layers)
        assert(duringLens.outputRows.size > 2)

        // Subsequent non-lens requests pay zero overhead and leave zero extra backend allocations.
        checkPlain("chat-whole-after", "/v1/chat/completions", chatBody(false, "s6"), expectedChat)
        checkPlain("text-stream-after", "/v1/completions", textBody(true, "s7"), expectedRaw)

        val streamed = textBody(true, "live")
        streamed("lens") = ujson.Obj("positions" -> "generated", "top" -> 2)
        counting.reset()
        val (status, raw) = postRaw(routes, "/v1/completions", streamed)
        assertEquals(status, 200, raw)
        val live = counting.snapshot()
        assertEquals(live.deltaNets, expectedRaw.deltaNets)
        assertEquals(live.outputRows, List.fill(engine.config.layers * 3)(1))
        assertEquals(live.reads.count(_ == cfg.dim), 3 * (cfg.layers - 1))
        checkPlain("text-stream-after-live", "/v1/completions", textBody(true, "after"), expectedRaw)

        // Host response memory: a tight budget that fits the plain response passes without lens
        // and refuses the same request with lens.
        val tight = engine.servingLimits.copy(responseBytes = 8 * 1024L)
        val tightRoutes = OpenAiRoutes(engine, None, HttpIngress(tight), WorkQueue(tight))
        val (okPlain, plainOut) = postRaw(tightRoutes, "/v1/completions", textBody(false, "s8"))
        assertEquals(okPlain, 200, plainOut)
        val (tooBigLens, lensOut) = postRaw(tightRoutes, "/v1/completions", ujson.Obj(
          "model" -> "test", "prompt" -> "rainy", "max_tokens" -> 3, "temperature" -> 0, "cache_salt" -> "s9",
          "lens" -> ujson.Obj("layers" -> "all", "positions" -> "all", "top" -> 5),
        ))
        assertEquals(tooBigLens, 413, lensOut)
      }
    }
  }

  test("a stream projects each intermediate layer once per token and shares the last layer") {
    SlidingWindowFixture.modelFile(43, everywhere = true, assistant = true, trained = 128, constantOutput = true, eos = 16, fullLayers = 48) { file =>
      withEngine(file) { (counting, _, routes) =>
        for (layers, count) <- Seq("all" -> 48, "every:4" -> 13) do
          counting.reset()
          val (status, raw) = postRaw(routes, "/v1/completions", ujson.Obj("prompt" -> "hi", "max_tokens" -> 3,
            "stream" -> true, "temperature" -> 0, "lens" -> ujson.Obj("positions" -> "generated", "layers" -> layers, "top" -> 1)))
          assertEquals(status, 200, raw)
          assert(raw.contains("[DONE]"), raw)
          assertEquals(counting.snapshot().outputRows, List.fill(count * 3)(1))
      }
    }
  }

  test("a generated stream that would read 257 layers is refused before the first pass") {
    SlidingWindowFixture.modelFile(43, everywhere = true, assistant = true, trained = 128, eos = 16, fullLayers = 257) { file =>
      withEngine(file) { (counting, _, routes) =>
        counting.reset()
        val (status, raw) = postRaw(routes, "/v1/completions", ujson.Obj("prompt" -> "hi", "stream" -> true, "max_tokens" -> 1,
          "lens" -> ujson.Obj("positions" -> "generated", "layers" -> "all")))
        assertEquals(status, 400, raw)
        assert(raw.contains("257 layers") && raw.contains("256"), raw)
        assertEquals(counting.snapshot(), Counts.Empty)
      }
    }
  }

  test("an oversized server lens request fails before any backend work") {
    SlidingWindowFixture.modelFile(43, everywhere = true, assistant = true, vocabulary = 26, trained = 512) { file =>
      withEngine(file, context = 512) { (counting, _, routes) =>
        val longPrompt = "a" * 240
        counting.reset()
        for (path, stream) <- Seq(("/v1/completions", false), ("/v1/completions", true), ("/v1/chat/completions", false), ("/v1/chat/completions", true)) do
          val body =
            if path == "/v1/completions" then ujson.Obj(
              "model" -> "test", "prompt" -> longPrompt, "max_tokens" -> 2, "stream" -> stream,
              "lens" -> ujson.Obj("layers" -> "all", "positions" -> "all", "top" -> 20),
            )
            else ujson.Obj(
              "model" -> "test", "messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> longPrompt)),
              "max_tokens" -> 2, "stream" -> stream,
              "lens" -> ujson.Obj("layers" -> "all", "positions" -> "all", "top" -> 20),
            )
          val (status, raw) = postRaw(routes, path, body)
          assertEquals(status, 400, clues(path, stream, raw))
          assertEquals(counting.snapshot(), Counts.Empty, clues(path, stream))
      }
    }
  }

  test("a lens behind an answer evaluates the text again only from the first position it reads") {
    SlidingWindowFixture.modelFile(43, everywhere = true, assistant = true, vocabulary = 26, trained = 128) { file =>
      withEngine(file) { (counting, engine, _) =>
        // The device looks up the rows of a prompt of more than `Transformer.MaxLogitRows` tokens itself.
        val prompt = Prompt.Raw("a" * 30)
        assert(engine.complete(CompletionRequest(prompt, SamplingParams.Greedy, maxTokens = 4))().isRight)
        /** The most rows that went to the device at once. */
        def widest(positions: LensPositions): Int =
          counting.reset()
          assert(engine.lens(prompt, LensAsk(positions = positions)).isRight)
          counting.snapshot().writes.max / engine.config.dim
        assertEquals(widest(LensPositions.Last), 1)
        assertEquals(widest(LensPositions.Latest(10)), 10)
        assertEquals(widest(LensPositions.All), 30)
      }
    }
  }

  test("concurrent active decode waits for at most one queued lens reading between decode steps") {
    Qwen4File { file =>
      withEngine(file, context = 128, parallel = 2) { (counting, engine, _) =>
        // Warm both slots so no slot allocation happens during the timing window.
        val warm = CompletionRequest(Prompt.Raw("a"), SamplingParams.Greedy, maxTokens = 1)
        assert(engine.complete(warm.copy(cacheSalt = "w1"))().isRight)
        assert(engine.complete(warm.copy(cacheSalt = "w2"))().isRight)
        counting.reset()

        val lensFutures = ArrayBuffer.empty[CompletableFuture[Either[scallama.Rejection, scallama.model.LensReading]]]
        val submitted = CountDownLatch(1)
        val tokensSeen = AtomicInteger(0)

        val generation = engine.complete(CompletionRequest(Prompt.Raw("rainy"), SamplingParams.Greedy, maxTokens = 8, cacheSalt = "gen")) { _ =>
          // On the first delivered token (inside settle() at the start of decode step 2),
          // queue 3 lens commands concurrently while this generation is still active.
          if tokensSeen.incrementAndGet() == 1 then
            for _ <- 0 until 3 do
              lensFutures += CompletableFuture.supplyAsync(() =>
                engine.lens(Prompt.Raw("rainy"), LensAsk(Some(LensLayers(0, 0)), LensPositions.Last, top = 2))
              )
            val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10)
            while engine.queued < 3 && System.nanoTime() < deadline do Thread.onSpinWait()
            submitted.countDown()
        }
        assert(generation.isRight, generation)
        assertWaited(submitted.await(10, TimeUnit.SECONDS), "lens batch was not queued during generation")
        for f <- lensFutures do
          val res = f.get(10, TimeUnit.SECONDS)
          assert(res.isRight, res)

        // Inspect the exact backend event order recorded on the engine thread:
        // Every lens request read 1 layer x 1 position (1 "lens-read" event).
        // With Scheduler yielding to step() after one Command.Lens while active.nonEmpty,
        // two lens passes never run back-to-back while generation is still decoding.
        val timeline = counting.events()
        val lensIndices = timeline.zipWithIndex.collect { case ("lens-read", i) => i }
        assertEquals(lensIndices.size, 3, timeline)
        val firstDecode = timeline.indexOf("decode-top")
        val lastDecode  = timeline.lastIndexOf("decode-top")
        assert(firstDecode >= 0 && lastDecode > firstDecode, timeline)
        for pair <- lensIndices.sliding(2) if pair.size == 2 do
          val (a, b) = (pair(0), pair(1))
          if a < lastDecode && b < lastDecode then
            val decodesBetween = timeline.slice(a + 1, b).count(_ == "decode-top")
            assert(decodesBetween >= 1, clues(timeline, a, b))
      }
    }
  }
