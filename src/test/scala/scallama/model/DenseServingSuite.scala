package scallama.model

import java.util.concurrent.{CompletableFuture, TimeUnit, TimeoutException}
import scala.util.Using
import scallama.*
import scallama.Fixtures.ok
import scallama.backend.CpuBackend
import scallama.cuda.CudaError
import scallama.gguf.GgufFile
import scallama.sampling.SamplingParams
import scallama.tokenizer.{Media, Message, Role}

class DenseServingSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.DurationInt(45).minutes

  /** What the split serving test waits for its requests in all, short of the suite's limit
    * by the time the engine takes to load and to close.
    */
  private val TestTime = scala.concurrent.duration.DurationInt(35).minutes

  for automatic <- Seq(false, true) do
    test(s"load verifies a smaller context before publishing or refusing it (automatic=$automatic)") {
      SlidingWindowFixture.modelFile(7, trained = 64, everywhere = true, assistant = true) { file =>
        val attempts = scala.collection.mutable.ArrayBuffer.empty[Int]
        val placement = DensePlacement(2, CpuBackend(), None, "split", hostRoom = _ => true, acquire = (n, _) => {
          attempts += n
          if n > 32 then throw CudaError("simulated workspace shortage", outOfMemory = true)
        })
        def open() = new CpuBackend():
          override private[scallama] def splitting = true
          override private[scallama] def densePlacement(f: GgufFile) = Some(placement)
        val options = EngineOptions(contextSize = 64, contextAsFits = automatic, parallel = 2)
        def load() = Engine("target", file, _ => None, None, options, Some(() => open()))
        if automatic then Using.resource(load())(e => assertEquals(e.slotContext, 32))
        else
          val error = intercept[CudaError](load())
          assert(error.outOfMemory)
        assertEquals(attempts.toList, if automatic then List(64, 32) else List(64))
      }
    }

  test("installed split serves the long prefill and simultaneous full slots on CUDA") {
    val ref = sys.env.get("SCALLAMA_TEST_DENSE_MODEL")
    assume(ref.nonEmpty, "set SCALLAMA_TEST_DENSE_MODEL to the model on the test card")
    val auto = sys.env.get("SCALLAMA_TEST_DENSE_AUTO").contains("1")
    // Every wait ends before the suite's limit, so that the engine is closed with the test and
    // does not go on reading beside the next suite (llama3.3:70b on an RTX 4090 ran past 45 min).
    val deadline = System.nanoTime() + TestTime.toNanos
    def within[A](what: String)(work: CompletableFuture[A]): A =
      try work.get((deadline - System.nanoTime()).max(0L), TimeUnit.NANOSECONDS)
      catch case _: TimeoutException => fail(s"$what did not end within ${TestTime.toMinutes} min; the engine is closed")
    Using.Manager { use =>
      val encoder = sys.env.get("SCALLAMA_TEST_DENSE_ENCODER").map(name => use(Engine.load(name, EngineOptions(device = Device.Cuda))))
      val pages = ref.contains("llama3.3:70b")
      val options = EngineOptions(device = Device.Cuda, contextSize = 8192, contextAsFits = auto, parallel = 2,
        prefixSharing = Option.when(pages)(true), kvCacheType = if pages then scallama.backend.KvCacheType.Q8 else scallama.backend.KvCacheType.Auto)
      val engine = use(Engine.load(ref.get, options))
      if pages then assert(engine.prefixSharing, engine.prefixSharingUnmet.mkString(", "))
      val context = engine.slotContext
      assert(engine.backendName.startsWith("cuda:"))
      if !auto then assertEquals(context, 8192)
      println(engine.denseSaid.getOrElse(fail("the installed test model must split on this card")))
      def request(word: String, length: Int) =
        val extra = engine.promptLength(Prompt.Raw(word * 10)).ok - 10
        val prompt = Prompt.Raw(word * (length - extra))
        assertEquals(engine.promptLength(prompt).ok, length)
        CompletionRequest(prompt, SamplingParams.Greedy, 1, pastEnd = true)
      if ref.contains("gemma3:27b") then
        assert(engine.supportsImages, "the first-image test requires the packaged projector")
        val picture = new java.awt.image.BufferedImage(896, 896, java.awt.image.BufferedImage.TYPE_INT_RGB)
        val paint = picture.createGraphics()
        try
          paint.setColor(java.awt.Color.RED)
          paint.fillRect(0, 0, 896, 896)
        finally paint.dispose()
        val bytes = new java.io.ByteArrayOutputStream
        javax.imageio.ImageIO.write(picture, "png", bytes)
        val prompt = Prompt.Chat(Seq(Message(Role.User,
          Message.MediaMark + "What color is the image? Answer in one word.", media = Seq(Media.Image(bytes.toByteArray)))))
        val start = System.nanoTime()
        val answer = engine.complete(CompletionRequest(prompt, SamplingParams.Greedy, 12))().ok
        println(f"First Gemma 3 image completion: ${(System.nanoTime() - start) / 1e9}%.2f s")
        assert(answer.text.toLowerCase.contains("red"), answer.text)
      if ref.contains("gemma2:27b") && !auto then
        val words = java.nio.file.Files.readString(java.nio.file.Path.of("tools/measure/prompts/long.txt")).trim.split("\\s+").drop(8)
        val sections = (0 until 14).map { i =>
          val start = i * 400 % 2800
          s"Section ${i + 1}.\n${words.slice(start, start + 400).mkString(" ")}\n"
        }
        val question = (Seq("The passcode for this exercise is 7412-kestrel. Keep it in mind.\n") ++ sections :+
          "Question: what was the passcode given at the very beginning, and what is the number of the last section? Answer in one line.").mkString("\n")
        val answer = engine.complete(CompletionRequest(Prompt.Chat(Seq(Message(Role.User, question))), SamplingParams.Greedy, 40, logProbs = Some(5)))().ok
        assertEquals(answer.promptTokens, 5748)
        assert(answer.text.contains("7412-kestrel") && answer.text.contains("14"), answer.text)
      val long = 5748.min(context - 1)
      val started = System.nanoTime()
      assertEquals(within("the long prompt")(CompletableFuture.supplyAsync(() => engine.complete(request(" x", long))().ok)).completionTokens, 1)
      // Two full slots where the split reads them in half the time left at the long prompt's
      // speed; otherwise as long as it reads two of in that time, said in the log.
      val rate = long * 1e9 / (System.nanoTime() - started)
      val length = context.min((rate * (deadline - System.nanoTime()) / 1e9 / 4).toInt)
      if length < context then println(f"The two slots take $length of $context tokens: the split read $rate%.1f tokens/s")
      val jobs = Seq(" y", " z").map(word => CompletableFuture.supplyAsync(() => engine.complete(request(word, length))().ok))
      encoder.foreach { e =>
        assert(e.backendName.startsWith("cuda:"))
        val _ = e.embed("A second worker on the same device.").ok
        assertEquals(e.encoderCpuFallbacks, 0L)
      }
      jobs.foreach(job => assertEquals(within("the two slots")(job).promptTokens, length))
    }.get
  }

  test("an automatic retry halves the served context and retains the failed layer boundary") {
    SlidingWindowFixture.modelFile(7, trained = 128, everywhere = true, assistant = true) { file =>
      val attempts = scala.collection.mutable.ArrayBuffer.empty[Int]
      def open() = new CpuBackend():
        override private[scallama] def splitting = true
        override private[scallama] def densePlacement(f: GgufFile) = Some(DensePlacement(2, CpuBackend(), None, "split",
          context = if attempts.isEmpty then 51 else 128, hostRoom = _ => true, acquire = (n, _) => {
            attempts += n
            if attempts.size == 1 then throw CudaError("allocation", outOfMemory = true)
          }))
      val options = EngineOptions(contextAsFits = true, parallel = 1)
      Using.resource(Engine("target", file, _ => None, None, options, Some(() => open()))) { e =>
        assertEquals(e.slotContext, 25)
        assertEquals(attempts.toList, List(51, 25))
      }
    }
  }

  test("paged tuning refuses a split before the first trial") {
    SlidingWindowFixture.modelFile(7, trained = 64, everywhere = true, assistant = true) { file =>
      val placement = DensePlacement(1, CpuBackend(), None, "split", hostRoom = _ => true)
      val gpu = new CpuBackend():
        override private[scallama] def splitting = true
        override private[scallama] def densePlacement(f: GgufFile) = Some(placement)
      val options = EngineOptions(contextSize = 64, parallel = 2, prefixSharing = Some(true))
      Using.resource(Engine("target", file, _ => None, None, options, Some(() => gpu))) { engine =>
        val error = intercept[IllegalArgumentException](engine.tunePaged(64, _ => fail("started paged trial")))
        assert(error.getMessage.contains("dense split"), error.getMessage)
      }
    }
  }

  test("all slots are released when startup fails after the scheduler is built") {
    SlidingWindowFixture.modelFile(7, trained = 64, everywhere = true, assistant = true) { file =>
      val releases = new java.util.concurrent.atomic.AtomicInteger
      val error = IllegalStateException("expert prefetch")
      val gpu = new CpuBackend():
        override private[scallama] def densePlacement(f: GgufFile) =
          Some(DensePlacement(2, CpuBackend(), None, "split", hostRoom = _ => true))
        override def prefetchAtLoad(bytes: Long) = throw error
        override def releaseKv(cache: KvCache): Unit =
          releases.incrementAndGet()
          throw IllegalStateException("release slot")
      val options = EngineOptions(contextSize = 64, parallel = 3, prefixSharing = Some(false))
      val failure = intercept[IllegalStateException](Engine("target", file, _ => None, None, options, Some(() => gpu)))
      assert(failure eq error)
      assertEquals(releases.get(), 3)
      assert(failure.getSuppressed.nonEmpty)
    }
  }

  test("a resident decoder opens one slot with the ordinary growing KV reservation") {
    val first = SessionCache.First
    SlidingWindowFixture.modelFile(7, trained = first + 32, everywhere = true, assistant = true) { file =>
      val capacities = scala.collection.mutable.ArrayBuffer.empty[Int]
      val backend = new CpuBackend():
        override def kvCache(layout: scallama.backend.KvLayout): KvCache =
          capacities += layout.positions
          super.kvCache(layout)
      val options = EngineOptions(contextSize = first + 32, parallel = 3, prefixSharing = Some(false))
      Using.resource(Engine("resident", file, _ => None, None, options, Some(() => backend))) { e =>
        assertEquals(e.slotContext, first + 32)
        assertEquals(e.denseSaid, None)
        assertEquals(capacities.toList, List(first))
      }
    }
  }

  test("the owner observes a serving admission violation even if a request recovered") {
    SlidingWindowFixture.modelFile(7, trained = 64, everywhere = true, assistant = true) { file =>
      val fault = IllegalStateException("allocation after readiness")
      val gpu = new CpuBackend():
        override private[scallama] def admissionFailure = Some(fault)
      val engine = Engine("target", file, _ => None, None, EngineOptions(contextSize = 64), Some(() => gpu))
      assert(intercept[IllegalStateException](engine.close()) eq fault)
    }
  }

  test("a later slot construction failure releases every earlier slot and preserves cleanup errors") {
    SlidingWindowFixture.modelFile(7, trained = 64, everywhere = true, assistant = true) { file =>
      val fault = IllegalStateException("third slot")
      val freed = new java.util.concurrent.atomic.AtomicInteger
      val created = new java.util.concurrent.atomic.AtomicInteger
      val gpu = new CpuBackend():
        override private[scallama] def densePlacement(f: GgufFile) =
          Some(DensePlacement(2, CpuBackend(), None, "split", hostRoom = _ => true))
        override def kvCache(layout: scallama.backend.KvLayout): KvCache =
          if created.incrementAndGet() == 3 then throw fault
          super.kvCache(layout)
        override def releaseKv(cache: KvCache): Unit =
          freed.incrementAndGet()
          throw IllegalStateException("slot cleanup")
      val options = EngineOptions(contextSize = 64, parallel = 3, prefixSharing = Some(false))
      val error = intercept[IllegalStateException](Engine("target", file, _ => None, None, options, Some(() => gpu)))
      assert(error eq fault)
      assertEquals(freed.get(), 2)
      assertEquals(error.getSuppressed.head.getSuppressed.length, 1)
    }
  }
