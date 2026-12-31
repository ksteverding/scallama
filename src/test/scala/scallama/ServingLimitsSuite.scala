package scallama

import scallama.backend.HeapMemory

class ServingLimitsSuite extends munit.FunSuite:
  test("the host and overridden POST count size dependent limits") {
    val mib = 1L << 20
    val limits = ServingLimits.resolve(64 * mib, Map.empty)
    assertEquals(limits.postPermits, 8)
    assertEquals(limits.bodyBytes, (2 * mib).toInt)
    assertEquals(limits.queuedCommands, 8)
    assertEquals(limits.responseBytes, 32 * mib)
    assertEquals(limits.preparationBytes, 32 * mib)
    val generous = ServingLimits.resolve(1024 * mib, Map("SCALLAMA_SERVE_WORK_SECONDS" -> "700"))
    assertEquals(generous.postPermits, 64)
    assertEquals(generous.queuedCommands, generous.postPermits)
    assertEquals(generous.queueSeconds, 700)
    val smaller = ServingLimits.resolve(64 * mib, Map("SCALLAMA_SERVE_POST_PERMITS" -> "2"))
    assertEquals(smaller.preparationBytes, limits.preparationBytes)
    assertEquals(smaller.bodyBytes, (8 * mib).toInt)
    assertEquals(smaller.queuedCommands, 2)
    assertEquals(smaller.transferSeconds(32769), 62L)
  }

  test("a rendered prompt may fill the served context, within the preparation budget") {
    val heap = 4L << 30
    assertEquals(ServingLimits.resolve(heap, Map.empty, 0, 0).promptUnits, 256 << 10)
    assertEquals(ServingLimits.resolve(heap, Map.empty, 0, 4096).promptUnits, 256 << 10)
    assertEquals(ServingLimits.resolve(heap, Map.empty, 0, 131072).promptUnits, 1 << 20)
    // A small heap still bounds it, and the variable still overrides it.
    assertEquals(ServingLimits.resolve(64L << 20, Map.empty, 0, 131072).promptUnits, ((64 << 20) / 2 / 64))
    assertEquals(ServingLimits.resolve(heap, Map("SCALLAMA_SERVE_PROMPT_UNITS" -> "1000"), 0, 131072).promptUnits, 1000)
  }

  test("a concurrent listener leaves up to 64 KiB for another preparation") {
    val kib = 1L << 10
    for pool <- Seq(64L, 256L, 512L, 32768L).map(_ * kib) do
      val limits = ServingLimits.resolve(128L << 20, Map("SCALLAMA_SERVE_PREPARATION_BYTES" -> pool.toString))
      assertEquals(limits.requestPreparation, pool - (pool / 8).min(64 * kib))
      assertEquals(limits.copy(postPermits = 1).requestPreparation, pool)
  }

  test("each serving override is validated and reported") {
    val base = ServingLimits.resolve(1L << 30, Map.empty)
    val fixed = Set("getPermits", "retrySeconds", "transferStartSeconds", "transferBytesPerSecond", "peerPollMillis", "handoverEntries")
    for name <- base.productElementNames.filterNot(fixed) do
      val key = "SCALLAMA_SERVE_" + "[A-Z]".r.replaceAllIn(name, m => "_" + m.matched).toUpperCase(java.util.Locale.ROOT)
      def resolve(value: String) = ServingLimits.resolve(1L << 30, Map(key -> value))
      val configured = base.productElement(base.productElementNames.toList.indexOf(name)).toString
      assert(resolve(configured).report.split(" ").contains(s"$name=$configured"), key)
      for invalid <- Seq("0", "-1", "a", "9223372036854775808") do
        assert(intercept[IllegalArgumentException](resolve(invalid)).getMessage.contains(key))
    intercept[IllegalArgumentException](ServingLimits.resolve(64L << 20, Map("SCALLAMA_SERVE_JSON_DEPTH" -> "65")))
    intercept[IllegalArgumentException](ServingLimits.resolve(64L << 20, Map("SCALLAMA_SERVE_BODY_BYTES" -> Int.MaxValue.toString)))
  }

  test("listener limits use headroom after collection and short requests share its cooldown") {
    var room = 64L << 20
    var collections = 0
    val heap = HeapMemory(() => 2 * room, () => { collections += 1; room = 3L << 30 }, () => 0L)
    val limits = ServingLimits.resolve(heap, Map.empty)
    assertEquals(limits.bodyBytes, 12 << 20)
    assertEquals(collections, 1)
    room = 10
    assertEquals(heap.available(_ >= 20), 10L)
    assertEquals(collections, 1)
  }

  test("dense snapshots and serving startup and claims share one collection deadline") {
    var now = 0L
    var collections = 0
    val reader = HeapMemory(() => 20L, () => collections += 1, () => now)
    def dense = reader.snapshot(100).freeFor(_ >= 30)
    assertEquals(dense, 20L)
    assertEquals(reader.afterCollection, 10L)
    assert(!reader.fits(_ >= 15))
    assertEquals(collections, 1)
    now += 1000000000L
    assert(!reader.fits(_ >= 15))
    assertEquals(dense, 20L)
    assertEquals(collections, 2)
  }

  test("a growing claim retries against held bytes and short requests collect at most once a second") {
    var room = 40L
    var now = -1L
    var collections = 0
    val heap = HeapMemory(() => 2 * room, () => { collections += 1; room = 100 }, () => now)
    val budget = server.ServingBudget(ServingHeap(heap), responseLimit = 70)
    val post = budget.preparation()
    def reserve(claim: server.ServingBudget#Reservation, bytes: Long) =
      claim.reserve(bytes)(room => server.HttpError(413, "response_too_large", room.toString))
    try
      assert(reserve(post, 40).isRight)
      budget.during { response =>
        assert(reserve(response, 71).isLeft)
        assertEquals(collections, 0)
        assert(reserve(response, 60).isRight)
        assertEquals(collections, 1)
        now += 999999999
        room = 90
        assertEquals(reserve(response, 61).left.toOption.get.message, "50")
        assertEquals(heap.available(_ >= 100), 90L)
        assertEquals(collections, 1)
        now += 1
        assertEquals(reserve(response, 61).left.toOption.get.message, "60")
        assertEquals(collections, 2)
        now += 1000000000
        room = 0
        assert(reserve(response, 60).isRight)
        assert(reserve(response, 1).isRight)
        assertEquals(collections, 2)
      }
    finally post.release()
  }

  test("preparation and embedding claims share live headroom through release") {
    val budget = server.ServingBudget(ServingHeap(HeapMemory(() => 200L, () => ())), responseLimit = 70)
    val post = budget.preparation()
    assert(post.reserve(60)(_ => server.HttpError.of(Rejection.Busy)).isRight)
    try budget.during { response =>
      def reserve(n: Long) = response.reserve(n)(room => server.HttpError(413, "response_too_large", room.toString))
      assertEquals(reserve(41).left.toOption.get.message, "40")
      assert(reserve(40).isRight)
      assert(budget.preparation().reserve(1)(_ => server.HttpError.of(Rejection.Busy)).isLeft)
    }
    finally post.release()
    budget.during { response =>
      assert(response.reserve(71)(room => server.HttpError(413, "response_too_large", room.toString)).left.exists(_.message == "70"))
    }
  }

  test("expiry detaches the input and returns one reservation in either queue") {
    import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
    import java.util.concurrent.atomic.AtomicReference
    for dequeued <- Seq(false, true) do
      val limits = ServingLimits.resolve(64L << 20, Map.empty).copy(queuedCommands = 1)
      val alarm = AtomicReference[Runnable]()
      val inbox = LinkedBlockingQueue[Command]()
      val queue = WorkQueue(limits, () => 0L, (_, expire) => { alarm.set(expire); () => () })
      val reply = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
      val input = Command.Encode(Seq(Array(1, 2)), reply)
      val entry = queue.offer(inbox, input).get
      if dequeued then assertEquals(inbox.remove(), entry)
      assert(entry.pending.contains(input))
      assert(queue.offer(inbox, input).isEmpty)
      alarm.get().run()
      assertEquals(reply.getNow(Right(Nil)), Left(Rejection.QueueTimeout))
      assert(inbox.isEmpty && entry.pending.isEmpty && !entry.activate())
      alarm.get().run()
      assert(queue.offer(inbox, input).isDefined)
      assert(queue.offer(inbox, input).isEmpty, "repeated expiry cannot return a second permit")
  }

  test("a queue expiry is armed only after its lease is in the inbox, and its timeout is what the caller sees") {
    import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
    val limits = ServingLimits.resolve(64L << 20, Map.empty).copy(queuedCommands = 2, queueSeconds = 1)
    val inbox = LinkedBlockingQueue[Command]()
    val queued = scala.collection.mutable.ArrayBuffer.empty[Int]
    val queue = WorkQueue(limits, () => 0L, (_, expire) => { queued += inbox.size; expire.run(); () => () })
    val submit = QueueSubmission(inbox, queue)
    val reply = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
    val result = submit(Command.Encode(Seq(Array(1)), reply), reply, None, _ => ())
    assertEquals(queued.toList, List(1))
    assertEquals(result, Left(Rejection.QueueTimeout))
    assertEquals(result, reply.getNow(null))
    assert(inbox.isEmpty)
  }

  test("an expired entry that the scheduler still holds does not keep the input in memory") {
    import java.lang.ref.{Reference, WeakReference}
    import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
    import java.util.concurrent.atomic.AtomicReference
    val alarm = AtomicReference[Runnable]()
    val inbox = LinkedBlockingQueue[Command]()
    val queue = WorkQueue(ServingLimits.resolve(64L << 20, Map.empty), () => 0L, (_, expire) => { alarm.set(expire); () => () })
    def offered(): WeakReference[Array[Int]] =
      val tokens = Array(1, 2)
      assert(queue.offer(inbox, Command.Encode(Seq(tokens), CompletableFuture())).nonEmpty)
      new WeakReference(tokens)
    val input = offered()
    val entry = inbox.remove()
    System.gc()
    assert(!input.refersTo(null), "a waiting entry lost its input")
    alarm.get().run()
    System.gc()
    assert(input.refersTo(null), "the expired entry still holds its input")
    Reference.reachabilityFence(entry)
  }

  test("the rendered chat, raw and decision prompts are checked before encoding") {
    import scallama.decision.{Decider, DecisionRequest}
    import scallama.model.{DecisionHead, DecisionKind, SlidingWindowFixture}
    import scallama.tokenizer.{ChatTemplate, Message, Role, Tokenizer}
    SlidingWindowFixture.modelFile(73, everywhere = true, assistant = true) { file =>
      val tokenizer = Tokenizer.fromGguf(file)
      val encoder = PromptEncoder("test", tokenizer, Some(ChatTemplate.Qwen3), None, None, false, 0)
      val chat = Prompt.Chat(Seq(Message(Role.User, "x")))
      val ask = DecisionRequest.parse(ujson.read("""{"state":"x","questions":{"q":{"type":"noul","instructions":"?"}}}""")).toOption.get
      Preparation.during(ServingLimits.resolve(64L << 20, Map.empty).copy(promptUnits = 2), 0) {
        assert(encoder.encode(Prompt.Raw("xy")).isRight)
        assert(encoder.encode(Prompt.Raw("xyz")).left.exists(r => r.code == "context_length_exceeded" && r.message.contains("3 UTF-16")))
        assert(encoder.encode(chat).left.exists(r => r.code == "context_length_exceeded" && r.message.contains("rendered prompt")))
        val clef = Decider(DecisionHead(DecisionKind.Clef, Map.empty), tokenizer)
        assert(clef.ask(ask, ask.questions.head).left.exists(r => r.code == "context_length_exceeded" && r.message.contains("rendered prompt")))
      }
    }
  }

  test("decision attachment decoding stops after the first refusal") {
    val body = ujson.read("""{"state":1,"questions":{"q":{"type":"noul"}},"files":["invalid","data:test;base64,AAAA"]}""")
    Preparation.during(ServingLimits.resolve(64L << 20, Map.empty), 0) {
      val claim = Preparation.current.get
      val before = claim.available
      assert(decision.DecisionRequest.parse(body).isLeft)
      assertEquals(claim.available, before)
    }
  }

  test("unusable serving overrides name the setting at startup") {
    val heap = 512L << 20
    for (field, value) <- Seq("BODY_BYTES" -> 1L, "PREPARATION_BYTES" -> 1L, "PREPARATION_BYTES" -> (heap + 1),
      "JSON_DEPTH" -> 1L, "RESPONSE_BYTES" -> 1L, "POST_PERMITS" -> Int.MaxValue.toLong, "QUEUED_COMMANDS" -> Int.MaxValue.toLong,
      "QUEUE_SECONDS" -> Int.MaxValue.toLong) do
      val name = "SCALLAMA_SERVE_" + field
      assert(intercept[IllegalArgumentException](ServingLimits.resolve(heap, Map(name -> value.toString))).getMessage.contains(name))
  }

  test("Clef charges one joint prompt and shares its tokens across questions") {
    import scallama.decision.{Decider, DecisionRequest, Seen}
    import scallama.model.{DecisionHead, DecisionKind, SlidingWindowFixture}
    SlidingWindowFixture.modelFile(73, everywhere = true, assistant = true) { file =>
      val clef = Decider(DecisionHead(DecisionKind.Clef, Map.empty), tokenizer.Tokenizer.fromGguf(file))
      val request = DecisionRequest.parse(ujson.read("""{"state":"x","questions":{"a":{"type":"noul","instructions":"yes"},"b":{"type":"noul","instructions":"no"}}}""")).toOption.get
      Preparation.during(ServingLimits.resolve(64L << 20, Map.empty), 0) {
        val room = Preparation.current.get
        val before = room.available
        val first = clef.ask(request, request.questions.head).toOption.get
        val once = before - room.available
        val asks = clef.batch(request, Seen.Nothing).map(_.toOption.get).toVector
        assertEquals(asks.size, 2)
        assertEquals(before - room.available, once * 2)
        assert(asks.head.tokens eq asks.last.tokens)
        assertEquals(asks.head.tokens.toSeq, first.tokens.toSeq)
        assertNotEquals(asks.head.reading, asks.last.reading)
      }
    }
  }

  test("CLI decision files enforce the depth limit before model loading") {
    val path = java.nio.file.Files.createTempFile("decision-depth", ".json")
    try
      java.nio.file.Files.writeString(path, """{"state":""" + "[" * 64 + "0" + "]" * 64 + ""","questions":{"q":{"type":"noul"}}}""")
      val process = Fixtures.testJvm("scallama.Main", "decide", "--request", path.toString, "--model", "missing-depth-test-model").start()
      val message = String(process.getInputStream.readAllBytes())
      assertNotEquals(process.waitFor(), 0)
      assert(message.contains("state") && message.contains("depth of 64"), message)
    finally java.nio.file.Files.delete(path)
  }

  test("the startup media policy is the one used by every decoder") {
    val limits = ServingLimits.resolve(4L << 30, Map("SCALLAMA_SERVE_PIXELS" -> "75000000", "SCALLAMA_SERVE_SAMPLES" -> "70000000",
      "SCALLAMA_SERVE_VIDEO_PARTS" -> "300"))
    Preparation.during(limits, 0) {
      assert(MediaLimits.current eq limits)
      assertEquals(MediaLimits.ImagePixels, 75000000L)
      assertEquals(Preparation.soundLimit(MediaLimits.AudioSamples), 70000000L)
      assertEquals(Preparation.current.get.partsLeft, 300)
      assertEquals(MediaLimits.VideoFrameBytes, limits.frameBytes)
      for field <- Seq("pixels=75000000", "samples=70000000", "videoParts=300", "frameBytes=536870912",
        "imageSourcePixels=128000000", "audioSourceVisits=536870912", "videoSourcePixels=32000000000") do
        assert(limits.report.split(" ").contains(field), field)
    }
  }

  test("retired watcher scratch is free for another command while source work stays spent") {
    val limits = ServingLimits.resolve(64L << 20, Map.empty)
    val held = scala.collection.mutable.ArrayBuffer.empty[Long]
    Preparation.during(limits, 200, n => { held += n; true }) {
      val request = Preparation.current.get
      request.temporary {
        assert(request.charge(1000, picture = 10).isRight)
        assert(request.part().isRight)
        assert(request.work(Preparation.Work.Image, limits.imageSourcePixels).isRight)
      }
      assertEquals(held.toSeq, Seq(1200L, 0L))
      assertEquals(request.available, limits.requestPreparation - 200)
      assertEquals(request.pixelRoom, limits.pixels - 10)
      assertEquals(request.partsLeft, limits.videoParts - 1)
      assert(request.work(Preparation.Work.Image, 1).isLeft)
    }
  }

  test("slot selection and start use the same joint decision input") {
    import scallama.decision.{Ask, ScoreSource}
    import scallama.model.Input
    val tokens = Array.tabulate(8192)(identity)
    val asks = Vector.tabulate(128)(i => Ask(tokens, ScoreSource.Joint(Nil, Nil, Seq(i)), 0))
    val command = Command.Decide(asks, Nil, new java.util.concurrent.CompletableFuture())
    assert(command.inputs eq Input.tokens(tokens))
    assert(command.inputs eq command.inputs)
  }

  test("watcher selection terminates when every group picks all its candidates") {
    val calls = new java.util.concurrent.atomic.AtomicInteger()
    val selected = Watching.select(0 until 12, room = 2, _ => 1) { group =>
      assert(calls.incrementAndGet() <= 12, "selection submitted the same work again")
      Right(group.take(3))
    }
    assert(selected.exists(parts => parts.nonEmpty && parts.distinct == parts && parts.size <= 3))
  }

  test("watcher selection caps the total number of model questions") {
    val calls = new java.util.concurrent.atomic.AtomicInteger()
    val result = Watching.select(0 until 32, room = 2, _ => 1) { group =>
      assert(calls.incrementAndGet() <= 16, "selection exceeded sixteen model questions")
      Right(group.take(1))
    }
    assertEquals(calls.get(), 16)
    assert(result.left.exists(_.message.contains("16 model questions")))
  }
