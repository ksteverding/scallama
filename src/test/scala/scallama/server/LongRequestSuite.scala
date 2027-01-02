package scallama.server

import scallama.assertWaited
import java.io.{ByteArrayInputStream, ByteArrayOutputStream, IOException}
import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.{CompletableFuture, ConcurrentHashMap, CountDownLatch, Executors, LinkedBlockingQueue, TimeUnit}
import java.util.concurrent.atomic.{AtomicInteger, AtomicLong, AtomicReference}
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scallama.*
import scallama.backend.{CpuBackend, GrownKv, KvLayout, MemoryUse}
import scallama.gguf.GgufFile
import scallama.model.{SessionCache, SlidingWindowFixture, Transformer}

/** Requests that take longer than the work time: they end when they are stuck, not when they
  * are old, and a stream shows its client that it is alive while there is nothing to send.
  */
class LongRequestSuite extends CardSuite:
  private def seconds(n: Long): Long = TimeUnit.SECONDS.toNanos(n)

  /** A clock that the model's passes move, and the work alarms that come due on it. */
  private final class Hours(work: Int):
    val now = AtomicLong()
    private val pending = ConcurrentHashMap[Runnable, Long]()
    /** A stream write is allowed a second here, so a longer alarm is not one of a write. */
    def alarm(delay: Long, fire: Runnable): () => Unit =
      if delay == 0 then fire.run()
      else if delay > seconds(1) && delay <= seconds(work) then pending.put(fire, now.get() + delay): Unit
      () => { pending.remove(fire); () }
    def pass(n: Long): Unit =
      val at = now.addAndGet(seconds(n))
      pending.asScala.toVector.filter(_._2 <= at).foreach { (fire, _) => pending.remove(fire); fire.run() }

  private def engine[A](pass: () => Unit = () => (), context: Int = 64, grows: Boolean = true)(run: Engine => A): A =
    SlidingWindowFixture.modelFile(71, everywhere = true, trained = context, assistant = true, constantOutput = true, eos = 16) { file =>
      val cpu = new CpuBackend():
        override def passed(sequences: Int, rows: Int, nanos: Long): Unit = pass()
        override def grownKv(cache: KvCache, wanted: Seq[KvLayout], rows: Int): GrownKv[KvCache] =
          if grows then super.grownKv(cache, wanted, rows) else GrownKv(cache, None)
        // A cache that cannot grow is one for which there is no memory.
        override def deviceMemory: Option[MemoryUse] = Option.unless(grows)(MemoryUse(0L, 1L << 30))
      Using.resource(new Engine("long", GgufFile.open(file.path), _ => None, None,
        EngineOptions(device = Device.Cpu, contextSize = context, parallel = 2, prefixSharing = Option.when(!grows)(false)), Some(() => cpu)))(run)
    }

  private def request(stream: Boolean, prompt: String = "aaaa", tokens: Int = 12, out: ByteArrayOutputStream = ByteArrayOutputStream()) =
    val body = ujson.Obj("prompt" -> prompt, "stream" -> stream, "max_tokens" -> tokens, "temperature" -> 0)
    HttpIngressSuite.Exchange("/v1/completions", ByteArrayInputStream(body.render().getBytes(UTF_8)), out)

  private def asked(out: ByteArrayOutputStream) =
    val body = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "hi")), "stream" -> true, "max_tokens" -> 4, "temperature" -> 0)
    HttpIngressSuite.Exchange("/v1/chat/completions", ByteArrayInputStream(body.render().getBytes(UTF_8)), out)

  private def eventually(what: String)(holds: => Boolean): Unit =
    val end = System.nanoTime() + seconds(10)
    while !holds && System.nanoTime() < end do Thread.sleep(1)
    assert(holds, what)

  for stream <- Seq(true, false); stuck <- Seq(false, true) do
    test(s"a request ${if stuck then "whose pass is stuck ends" else "that makes progress outlives its work time"} (stream=$stream)") {
      val hours = Hours(work = 7)
      val passes = AtomicInteger()
      // Four seconds a pass stay within the seven, and seven are the limit.
      engine(() => hours.pass(if stuck && passes.incrementAndGet() == 3 then 7 else 4)) { engine =>
        val limits = engine.servingLimits.copy(workSeconds = 7, streamWriteSeconds = 1)
        val out = ByteArrayOutputStream()
        val ex = request(stream, out = out)
        Console.withErr(ByteArrayOutputStream()) {
          OpenAiRoutes(engine, None, HttpIngress(limits, hours.alarm, clock = hours.now.get), WorkQueue(limits)).route(ex)
        }
        val answer = out.toString(UTF_8)
        assert(hours.now.get() > seconds(14), hours.now.toString)
        // The clock here runs ahead of the handler: a stream can be stuck before its headers have gone out.
        val statuses = if !stuck then Set(200) else if stream then Set(200, 504) else Set(504)
        assert(statuses(ex.status), s"${ex.status}: $answer")
        assertEquals(answer.contains("request_timeout"), stuck, answer)
        if stream then assertEquals(answer.contains("data: [DONE]"), !stuck, answer)
        else if !stuck then assertEquals(ujson.read(answer)("usage")("completion_tokens").num, 12d)
      }
    }

  /** A stream whose first pass waits for `release`, with the pulse of its exchange in hand. */
  private def silent(out: ByteArrayOutputStream, alarm: ServingTimer.Alarm = ServingTimer.schedule, chat: Boolean = false)(
      during: (HttpIngressSuite.Exchange, () => Unit, () => Unit) => Unit): String =
    val release = CountDownLatch(1)
    val pulse = AtomicReference(Option.empty[Runnable])
    val log = ByteArrayOutputStream()
    engine(() => require(release.await(20, TimeUnit.SECONDS))) { engine =>
      val limits = engine.servingLimits
      val ingress = HttpIngress(limits, alarm, pulse = (_, beat) => { pulse.set(Some(beat)); () => pulse.set(None) })
      val routes = OpenAiRoutes(engine, None, ingress, WorkQueue(limits))
      Using.resource(Executors.newVirtualThreadPerTaskExecutor()) { pool =>
        val ex = if chat then asked(out) else request(stream = true, out = out)
        val handled = pool.submit((() => Console.withErr(log)(routes.route(ex))): Runnable)
        def finished(): Unit = handled.get(10, TimeUnit.SECONDS): Unit
        try
          eventually("the headers did not go out before the prompt was read")(ex.status == 200)
          eventually("no pulse")(pulse.get().isDefined)
          during(ex, () => pulse.get().foreach(_.run()), () => { release.countDown(); finished() })
          finished()
          assert(ex.closed.get() && pulse.get().isEmpty, "the pulse outlived its exchange")
        finally release.countDown()
        // The slot is free for the next request.
        val next = request(stream = false)
        routes.route(next)
        assertEquals(next.status, 200)
      }
    }
    log.toString(UTF_8)

  test("a stream sends its headers before its prompt is read and a comment for every silence") {
    val out = ByteArrayOutputStream()
    val log = silent(out) { (_, beat, finish) =>
      def comments = ": keep-alive\n\n".r.findAllIn(out.toString(UTF_8)).length
      assertEquals(out.size(), 0)
      beat()
      for n <- 1 to 3 do
        beat()
        // A pulse that came before the last write was counted as done is lost to it: the real ones go on, so these do.
        var again = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(200)
        eventually(s"comment $n is missing") {
          if comments != n && System.nanoTime() > again then
            beat()
            again = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(200)
          comments == n
        }
        beat()
      finish()
      val events = out.toString(UTF_8).split("\n\n").toVector.dropWhile(_ == ": keep-alive")
      assert(events.forall(_.startsWith("data: ")), events.toString)
      assertEquals(events.last, "data: [DONE]")
    }
    assertEquals(log, "")
  }

  test("a silent chat stream sends empty deltas, which count for a client that skips comments") {
    val out = ByteArrayOutputStream()
    val log = silent(out, chat = true) { (_, beat, finish) =>
      def deltas = out.toString(UTF_8).split("\n\n").toVector.filter(_.startsWith("data: {")).map(line => ujson.read(line.drop(6))("choices")(0)("delta"))
      beat()
      for n <- 1 to 3 do
        beat()
        eventually(s"sign of life $n is missing")(deltas.length == n + 1)
        beat()
      finish()
      assert(!out.toString(UTF_8).contains(": keep-alive"))
      // The role comes once and first.
      assertEquals(deltas.map(_.obj.contains("role")), true +: Vector.fill(deltas.length - 1)(false))
      assertEquals(deltas.slice(1, 4), Vector.fill(3)(ujson.Obj()))
      assert(out.toString(UTF_8).endsWith("data: [DONE]\n\n"))
    }
    assertEquals(log, "")
  }

  test("a client that is gone or has stopped reading while a stream is silent ends the request") {
    val gone = new ByteArrayOutputStream:
      override def write(data: Array[Byte]): Unit =
        if String(data, UTF_8).startsWith(":") then throw IOException("peer reset") else super.write(data)
    assert(silent(gone)((_, beat, _) => { beat(); beat() }).contains("reason=write_failed"))

    val writing = CountDownLatch(1)
    val full = new ByteArrayOutputStream:
      override def write(data: Array[Byte]): Unit =
        writing.countDown()
        Thread.sleep(20000)
    val alarms = ConcurrentHashMap[Runnable, Long]()
    val log = silent(full, (delay, fire) => { alarms.put(fire, delay); () => { alarms.remove(fire); () } }) { (_, beat, _) =>
      beat()
      beat()
      assertWaited(writing.await(5, TimeUnit.SECONDS))
      alarms.asScala.toVector.filter(_._2 <= seconds(10)).foreach(_._1.run())
    }
    assert(log.contains("reason=write_timeout"), log)
  }

  test("a stream refused for its length or for memory keeps its own status") {
    // The second prompt fits its context, and the memory there is ends in the middle of it.
    for (context, tokens, status, code) <- Seq(
        (64, 100, 400, "context_length_exceeded"),
        (SessionCache.First + 256, SessionCache.First + 100, 503, "capacity_exhausted")) do
      val passes = AtomicInteger()
      engine(() => passes.incrementAndGet(): Unit, context, grows = false) { engine =>
        val out = ByteArrayOutputStream()
        val prompt = "a" * (1000 * tokens / engine.promptLength(Prompt.Raw("a" * 1000)).getOrElse(fail("no prompt")))
        assert(engine.promptLength(Prompt.Raw(prompt)).exists(n => n > tokens - 50 && n < tokens + 50))
        val ex = request(stream = true, prompt, out = out)
        OpenAiRoutes(engine, None, HttpIngress(engine.servingLimits), engine.workQueue).route(ex)
        assertEquals(ex.status, status, out.toString(UTF_8))
        assertEquals(ujson.read(out.toByteArray)("error")("code").str, code)
        assertEquals(passes.get() > 0, context > tokens, passes.toString)
      }
  }

  test("a stream already open reports a refusal before the first token as a capacity error") {
    val release = CountDownLatch(1)
    val first = SessionCache.First
    engine(() => require(release.await(20, TimeUnit.SECONDS)), first + 256, grows = false) { engine =>
      val out = ByteArrayOutputStream()
      val prompt = "a" * first
      assertEquals(engine.promptLength(Prompt.Raw(prompt)).toOption, Some(first))
      val ex = request(stream = true, prompt, out = out)
      val routes = OpenAiRoutes(engine, None, HttpIngress(engine.servingLimits), engine.workQueue)
      Using.resource(Executors.newVirtualThreadPerTaskExecutor()) { pool =>
        val handled = pool.submit((() => routes.route(ex)): Runnable)
        try eventually("the prompt fit but the stream did not open")(ex.status == 200)
        finally release.countDown()
        handled.get(10, TimeUnit.SECONDS): Unit
        val response = out.toString(UTF_8)
        assert(response.contains("capacity_exhausted"), response)
        assert(!response.contains("[DONE]"), response)
      }
    }
  }

  test("a prompt over the prompt limit answers context_length_exceeded on both completion routes") {
    engine() { engine =>
      val limits = engine.servingLimits.copy(promptUnits = 4)
      val routes = OpenAiRoutes(engine, None, HttpIngress(limits), WorkQueue(limits))
      for (path, body, stream) <- Seq(
        ("/v1/completions", ujson.Obj("prompt" -> "hello", "temperature" -> 0), false),
        ("/v1/completions", ujson.Obj("prompt" -> "hello", "stream" -> true, "temperature" -> 0), true),
        ("/v1/chat/completions", ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "hello")), "temperature" -> 0), false),
        ("/v1/chat/completions", ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "hello")), "stream" -> true, "temperature" -> 0), true),
      ) do
        val out = ByteArrayOutputStream()
        val ex = HttpIngressSuite.Exchange(path, ByteArrayInputStream(body.render().getBytes(UTF_8)), out)
        routes.route(ex)
        assertEquals(ex.status, 400, out.toString(UTF_8))
        assertEquals(ujson.read(out.toByteArray)("error")("code").str, "context_length_exceeded")
    }
  }

  test("on the card a streamed answer runs past the work time, and an effort decides whether it reasons") {
    assume(Fixtures.hasCuda && Fixtures.quantized.isDefined, "needs a CUDA device and the small model")
    Using.resources(Engine.load(Fixtures.quantized.get.path.toString, EngineOptions(contextSize = 4096)), Executors.newVirtualThreadPerTaskExecutor()) { (engine, threads) =>
      val limits = engine.servingLimits.copy(workSeconds = 1)
      val http = OpenAiServer.listener(java.net.InetSocketAddress("127.0.0.1", 0))
      http.setExecutor(threads)
      http.createContext("/", OpenAiRoutes(engine, None, HttpIngress(limits), WorkQueue(limits)).route(_))
      http.start()
      try
        def deltas(effort: String, tokens: Int): Seq[ujson.Value] =
          // Log probabilities keep the engine from drafting the numbers, so that the answer takes its time.
          val body = ujson.Obj("stream" -> true, "temperature" -> 0, "logprobs" -> true, "max_tokens" -> tokens, "reasoning_effort" -> effort,
            "messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Write the numbers from 1 to 5000, one on each line. Leave none out.")))
          val request = java.net.http.HttpRequest.newBuilder(java.net.URI.create(s"http://127.0.0.1:${http.getAddress.getPort}/v1/chat/completions"))
            .POST(java.net.http.HttpRequest.BodyPublishers.ofString(body.render())).build()
          val lines = Using.resource(java.net.http.HttpClient.newHttpClient())(_.send(request, java.net.http.HttpResponse.BodyHandlers.ofString()))
            .body.linesIterator.filter(_.startsWith("data: ")).map(_.drop(6)).toVector
          assertEquals(lines.last, "[DONE]", lines.takeRight(2).toString)
          lines.init.map(ujson.read(_)("choices")(0)("delta"))
        val start = System.nanoTime()
        val direct = deltas("none", 2500)
        val took = System.nanoTime() - start
        assert(took > seconds(2), s"the answer took ${took / 1000000} ms for ${direct.size} pieces, too short to pass the limit")
        assert(direct.exists(_.obj.contains("content")) && !direct.exists(_.obj.contains("reasoning_content")))
        assert(deltas("minimal", 40).exists(_.obj.contains("reasoning_content")))
      finally http.stop(0)
    }
  }

  test("the passes of an embedding batch are progress of its request") {
    val now = AtomicLong()
    val inbox = LinkedBlockingQueue[Command]()
    val limits = ServingLimits.resolve(64L << 20, Map.empty)
    val scope = WorkScope(seconds(7), now.get)
    val reply = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
    scope.run {
      now.set(seconds(6)) // spent on preparation and in the queue
      val batch = Command.Encode(Seq(Array(1)), reply, disconnected = () => scope.cancelled)
      WorkQueue(limits, () => 0L, (_, _) => () => ()).offer(inbox, batch): Unit
    }
    inbox.put(Command.Shutdown)
    EncoderWorker.run(inbox, 1, _ => {
      for _ <- 1 to 3 do
        now.addAndGet(seconds(5))
        EmbeddingCancellation.check()
      Right(Seq(Embedding(Array(1f), 1)))
    })
    assertEquals(reply.getNow(Left(Rejection.Closed)).map(_.size), Right(1))
    assertEquals(scope.reason, None)
  }

  test("the questions of a decision are progress of its request") {
    SlidingWindowFixture.modelFile(13, everywhere = true) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = 2, longPasses = Some(false))
      // Every look at the clock takes a second.
      val now = AtomicLong()
      val scope = WorkScope(seconds(30), () => now.addAndGet(seconds(1)))
      val inbox = LinkedBlockingQueue[Command]()
      val reply = CompletableFuture[Either[Rejection, Seq[Seq[Double]]]]()
      val asks = Seq.fill(20)(decision.Ask(Array.fill(6)(1), decision.ScoreSource.Labels(Seq(Seq(1, 2))), 0))
      scope.run(inbox.put(Command.Decide(asks, Nil, reply)))
      reply.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
      Scheduler(model, None, None, None, None, EngineOptions(device = Device.Cpu, contextSize = 64), false, Metrics(), Set.empty, inbox).run()
      assertEquals(reply.join().map(_.size), Right(20))
      assert(now.get() > seconds(60), now.toString)
    }
  }
