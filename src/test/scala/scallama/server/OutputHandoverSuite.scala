package scallama.server

import scallama.assertWaited
import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.{CountDownLatch, Executors, TimeUnit}
import scala.util.Using
import scala.util.control.NonFatal
import scallama.{Device, Engine, EngineOptions, WorkQueue}
import scallama.model.SlidingWindowFixture

class OutputHandoverSuite extends munit.FunSuite:
  test("a flush over the byte limit is split only where it carries no probability, and a reader gets what was published") {
    import java.util.concurrent.CompletableFuture
    import scallama.{CancelReason, OutputHandover, ResponsePart, TokenLogProb, WorkScope}
    import scallama.tokenizer.SampledText

    /** What a reader takes after `part` was offered to an empty ring of 48 KiB, and whether the offer was refused. */
    def offered(part: ResponsePart): (Boolean, String, Vector[Int]) =
      val ring = OutputHandover(8, 48L << 10, () => ())
      val refused = try { ring.offer(part); false } catch case WorkScope.Stopped(CancelReason.OutputBacklog) => true
      val text = new StringBuilder
      var records = Vector.empty[Int]
      ring.reading {
        case part: ResponsePart.Text =>
          records ++= part.probabilities.map(_.token)
          text ++= part.batch.text
        case _ => fail("unexpected audio")
      }(OutputHandover.await(CompletableFuture.completedFuture(())))
      (refused, text.result(), records)

    val last = TokenLogProb(1, "b", "b".getBytes(UTF_8), -0.5, Nil)
    val long = "a" * 32768
    // With its probability a text is one piece: over the limit nothing of it is published.
    assertEquals(offered(ResponsePart.Text(SampledText(long + last.text), Seq(last))), (true, "", Vector.empty[Int]))
    // Without one it is halved until a piece fits: the first half is out before the ring is full.
    assertEquals(offered(ResponsePart.Text(SampledText(long), Nil)), (true, "a" * 16384, Vector.empty[Int]))
    // Under the limit a text goes out whole, and its probability with it.
    val short = "a" * 20000
    assertEquals(offered(ResponsePart.Text(SampledText(short), Nil)), (false, short, Vector.empty[Int]))
    assertEquals(offered(ResponsePart.Text(SampledText(short + last.text), Seq(last))), (false, short + last.text, Vector(last.token)))
  }

  test("a longer stop near miss scales without copying every suffix") {
    import com.sun.management.ThreadMXBean
    import java.lang.management.ManagementFactory
    import scallama.StopFilter

    val allocations = ManagementFactory.getPlatformMXBean(classOf[ThreadMXBean])
    // Count only the matcher on one platform thread, independent of GC and CPU load.
    def allocated(size: Int): Long =
      val prefix = "a" * size
      val filter = StopFilter(Seq(prefix + "b"))
      assertEquals(filter.feed(prefix).text, "")
      val before = allocations.getCurrentThreadAllocatedBytes
      val passed = filter.feed("c")
      val bytes = allocations.getCurrentThreadAllocatedBytes - before
      assertEquals(passed, StopFilter.Passed(prefix + "c", stopped = false))
      bytes
    Using.resource(Executors.newSingleThreadExecutor()) { worker =>
      val (small, large) = worker.submit(() => {
        require(allocations.isThreadAllocatedMemoryEnabled)
        allocated(128)
        (allocated(512), allocated(2048))
      }).get()
      // Four times the input allows eight times the allocation, including JVM noise.
      assert(large <= 8 * small + 8192, s"512 characters allocated $small bytes, 2048 allocated $large")
    }
  }

  test("overlapping stops give the same answer at every token boundary") {
    import scallama.StopFilter

    for pieces <- Seq(Seq("abc"), Seq("a", "bc"), Seq("ab", "c"), Seq("a", "b", "c")) do
      val filter = StopFilter(Seq("abc", "b"))
      val answer = new StringBuilder
      val stopped = pieces.exists { piece =>
        val passed = filter.feed(piece)
        answer ++= passed.text
        passed.stopped
      }
      assertEquals((answer.result(), stopped), ("a", true), pieces)
  }

  test("flushing after a matched stop emits no more text") {
    import scallama.StopFilter

    val stopped = StopFilter(Seq("END"))
    assertEquals(stopped.feed("okENDtail"), StopFilter.Passed("ok", stopped = true))
    assertEquals(stopped.flush(), "")

    val unfinished = StopFilter(Seq("END"))
    assertEquals(unfinished.feed("okEN"), StopFilter.Passed("ok", stopped = false))
    assertEquals(unfinished.flush(), "EN")
  }

  test("a latched stream writer leaves the only slot available to the next request") {
    SlidingWindowFixture.modelFile(42, everywhere = true, assistant = true, constantOutput = true, eos = 16) { file =>
      Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu, parallel = 1))) { engine =>
        val limits = engine.servingLimits.copy(postPermits = 2)
        val routes = OpenAiRoutes(engine, None, HttpIngress(limits), WorkQueue(limits))
        val writing = CountDownLatch(1)
        val release = CountDownLatch(1)
        val slow = new ByteArrayOutputStream:
          override def write(data: Array[Byte], off: Int, len: Int): Unit =
            writing.countDown()
            require(release.await(20, TimeUnit.SECONDS))
            super.write(data, off, len)
        def stream(out: ByteArrayOutputStream): Unit =
          val body = """{"prompt":"a","temperature":0,"max_tokens":2,"stream":true}""".getBytes(UTF_8)
          routes.route(HttpIngressSuite.Exchange("/v1/completions", ByteArrayInputStream(body), out))
        Using.resource(Executors.newVirtualThreadPerTaskExecutor()) { threads =>
          val first = threads.submit((() => stream(slow)): Runnable)
          try
            assertWaited(writing.await(10, TimeUnit.SECONDS))
            val fast = ByteArrayOutputStream()
            threads.submit((() => stream(fast)): Runnable).get(3, TimeUnit.SECONDS)
            assert(fast.toString(UTF_8).contains("[DONE]"))
          finally release.countDown()
          first.get(5, TimeUnit.SECONDS)
          assert(slow.toString(UTF_8).contains("[DONE]"))
        }
      }
    }
  }

  test("a drained part publishes its cell and bytes together before the next part is offered") {
    import java.util.concurrent.CompletableFuture
    import scallama.{OutputHandover, ResponsePart}
    import scallama.tokenizer.SampledText
    val seen = new StringBuilder
    var next = true
    var offerNext: () => Unit = () => ()
    val ring = OutputHandover(1, 1L << 20, () => fail("unexpected output backlog"), () => offerNext())
    ring.offer(ResponsePart.Text(SampledText("a"), Nil))
    offerNext = () =>
      if next then
        next = false
        ring.offer(ResponsePart.Text(SampledText("b"), Nil))
    val result = ring.reading {
      case part: ResponsePart.Text => seen ++= part.batch.text
      case _ => fail("unexpected audio")
    }(OutputHandover.await(CompletableFuture.completedFuture("done")))
    assertEquals(result, "done")
    assertEquals(seen.result(), "ab")
  }

  test("the in-flight cell counts against both bounds and terminal completion needs no cell") {
    import java.util.concurrent.CompletableFuture
    import scallama.{OutputHandover, ResponsePart, TokenLogProb}
    import scallama.tokenizer.SampledText
    val text = ResponsePart.Text(SampledText("λ"), Seq(TokenLogProb(3, "λ", Array(3), -1, Nil)))
    val sound = ResponsePart.Sound(Array(0.5f))
    for (entries, bytes) <- List((2, Long.MaxValue), (4, text.bytes + sound.bytes)) do
      val full = new java.util.concurrent.atomic.AtomicInteger()
      val ring = OutputHandover(entries, bytes, () => { full.incrementAndGet(); () })
      val seen = Vector.newBuilder[ResponsePart]
      ring.offer(text)
      ring.offer(sound)
      val result = ring.reading { part =>
        seen += part
        if part eq text then intercept[java.io.IOException](ring.offer(sound)): Unit
      }(OutputHandover.await(CompletableFuture.completedFuture("last")))
      assertEquals(result, "last")
      assertEquals(seen.result(), Vector(text, sound))
      assertEquals(full.get(), 1)
      ring.offer(sound)
  }

  test("closing a stream races its final publication and rejects every subsequent offer") {
    import java.util.concurrent.{CompletableFuture, CyclicBarrier}
    import scallama.{OutputHandover, ResponsePart, ServingLimits}
    val ingress = HttpIngress(ServingLimits.resolve(64L << 20, Map.empty))
    val part = ResponsePart.Sound(Array(0.5f))
    Using.resource(Executors.newVirtualThreadPerTaskExecutor()) { pool =>
      for _ <- 0 until 100 do
        val gate = CyclicBarrier(2)
        val closed = CountDownLatch(1)
        val handoff = CompletableFuture[OutputHandover]()
        val producer = pool.submit(() => {
          val ring = handoff.get(3, TimeUnit.SECONDS)
          gate.await(3, TimeUnit.SECONDS)
          scala.util.Try(ring.offer(part)): Unit
          assertWaited(closed.await(3, TimeUnit.SECONDS))
          intercept[java.io.IOException](ring.offer(part))
          intercept[java.io.IOException](ring.reading(_ => fail("closed cell delivered"))(OutputHandover.await(CompletableFuture.completedFuture(()))))
        })
        val ex = HttpIngressSuite.Exchange("/", ByteArrayInputStream(Array.emptyByteArray), ByteArrayOutputStream())
        ingress.handle(ex, Some("POST"), true)(_ => ingress.streaming(ex) { ring =>
          handoff.complete(ring)
          gate.await(3, TimeUnit.SECONDS): Unit
        })
        closed.countDown()
        producer.get(3, TimeUnit.SECONDS)
    }
  }

  test("the default backlog preserves ten seconds of ordinary tokens at 1.6 ms per token") {
    import java.util.concurrent.CompletableFuture
    import scallama.{OutputHandover, ResponsePart, ServingLimits}
    import scallama.tokenizer.SampledText
    val limits = ServingLimits.resolve(64L << 20, Map.empty)
    val ring = OutputHandover(limits.handoverEntries, limits.handoverBytes, () => fail("lost output during the write allowance"))
    val word = " word"
    val count = 6250
    for _ <- 0 until count do ring.offer(ResponsePart.Text(SampledText(word), Nil))
    val seen = new StringBuilder
    ring.reading {
      case part: ResponsePart.Text => seen ++= part.batch.text
      case _ => fail("unexpected audio")
    }(OutputHandover.await(CompletableFuture.completedFuture(())))
    assertEquals(seen.result(), word * count)
  }

  test("a blocked transfer resumes after a three-second phone pause and expires at the write limit if it stays blocked") {
    import java.util.concurrent.CompletableFuture
    import scallama.{OutputHandover, ResponsePart, ServingLimits}
    import scallama.tokenizer.SampledText
    val limits = ServingLimits.resolve(64L << 20, Map.empty)
    val word = " word"
    Using.resource(Executors.newVirtualThreadPerTaskExecutor()) { pool =>
      for resumes <- Seq(true, false) do
        val entered = CountDownLatch(1)
        val resume = CountDownLatch(1)
        val ingress = HttpIngress(limits)
        val start = System.nanoTime()
        val seen = new StringBuilder
        val ex = HttpIngressSuite.Exchange("/", ByteArrayInputStream(Array.emptyByteArray), ByteArrayOutputStream())
        val trace = ByteArrayOutputStream()
        val producer = CompletableFuture[Unit]()
        Console.withErr(trace)(ingress.handle(ex, Some("POST"), true) { _ => ingress.streaming(ex) { ring =>
          val first = ResponsePart.Text(SampledText(word), Nil)
          val work = pool.submit((() => {
            try
              ring.offer(first)
              require(entered.await(3, TimeUnit.SECONDS))
              // A burst is at least as demanding as paced offers while the writer is blocked.
              val seconds = if resumes then 3 else limits.streamWriteSeconds
              for _ <- 1 until 625 * seconds do ring.offer(ResponsePart.Text(SampledText(word), Nil))
              if resumes then Thread.sleep(3000)
              producer.complete(()): Unit
            catch case NonFatal(e) => producer.completeExceptionally(e): Unit
            finally if resumes || producer.isCompletedExceptionally then resume.countDown()
          }): Runnable)
          try ring.reading {
            case part: ResponsePart.Text => ingress.streamWrite {
              val batch = part.batch
              entered.countDown()
              require(resume.await(12, TimeUnit.SECONDS))
              seen ++= batch.text
            }
            case _ => fail("unexpected audio")
          }(OutputHandover.await(producer))
          finally work.get(12, TimeUnit.SECONDS): Unit
        }})
        if resumes then
          assertEquals(seen.result(), word * 1875)
          assert(!trace.toString(UTF_8).contains("response cancelled"))
        else
          assert(System.nanoTime() - start >= TimeUnit.SECONDS.toNanos(limits.streamWriteSeconds))
          assert(trace.toString(UTF_8).contains("reason=write_timeout"), trace.toString(UTF_8))
    }
  }

  test("a stream writer waits for its next batch without a timer of its own") {
    import java.util.concurrent.CompletableFuture
    import java.util.concurrent.atomic.AtomicInteger
    import scallama.{OutputHandover, ResponsePart, ServingLimits}
    import scallama.tokenizer.SampledText
    // A timed wait arms and cancels a scheduler timer for every batch, which woke a
    // second thread twice a token. The exchange's one deadline alarm wakes the writer.
    val ingress = HttpIngress(ServingLimits.resolve(64L << 20, Map.empty))
    val ex = HttpIngressSuite.Exchange("/v1/completions", ByteArrayInputStream(Array.emptyByteArray), ByteArrayOutputStream())
    val reply = CompletableFuture[Unit]()
    val started = CompletableFuture[(Thread, OutputHandover)]()
    val taken = AtomicInteger()
    Using.resource(Executors.newVirtualThreadPerTaskExecutor()) { pool =>
      val writer = pool.submit((() => ingress.handle(ex, Some("POST"), true) { _ =>
        ingress.streaming(ex) { ring =>
          started.complete((Thread.currentThread(), ring))
          ring.reading(_ => taken.incrementAndGet(): Unit)(OutputHandover.await(reply))
        }
      }): Runnable)
      val (thread, ring) = started.get(5, TimeUnit.SECONDS)
      val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
      def idle(): Thread.State =
        Iterator.continually(thread.getState).find { state =>
          state == Thread.State.WAITING || state == Thread.State.TIMED_WAITING || System.nanoTime() > deadline
        }.get
      try
        for batch <- 1 to 3 do
          assertEquals(idle(), Thread.State.WAITING, s"before batch $batch")
          ring.offer(ResponsePart.Text(SampledText("a"), Nil))
          while taken.get() < batch && System.nanoTime() < deadline do Thread.onSpinWait()
          assertEquals(taken.get(), batch)
      finally reply.complete(()): Unit
      writer.get(5, TimeUnit.SECONDS)
    }
  }

  test("the work alarm wakes a stream writer parked between batches and the stream reports the timeout") {
    import java.util.concurrent.CompletableFuture
    import java.util.concurrent.atomic.AtomicReference
    import scallama.{OutputHandover, ServingLimits}
    // The writer parks with no timer of its own: at the deadline only the work alarm's
    // interrupt wakes it. No clock moves here, so no check at the top of the loop sees it.
    val limits = ServingLimits.resolve(64L << 20, Map.empty).copy(workSeconds = 7, streamWriteSeconds = 3)
    val work = AtomicReference[Runnable]()
    val ingress = HttpIngress(limits, (delay, fire) => {
      if delay > TimeUnit.SECONDS.toNanos(6) && delay <= TimeUnit.SECONDS.toNanos(7) then work.compareAndSet(null, fire): Unit
      () => ()
    })
    val out = ByteArrayOutputStream()
    val ex = HttpIngressSuite.Exchange("/v1/completions", ByteArrayInputStream(Array.emptyByteArray), out)
    val reply = CompletableFuture[Unit]()
    val started = CompletableFuture[Thread]()
    Using.resource(Executors.newVirtualThreadPerTaskExecutor()) { pool =>
      val writer = pool.submit((() => Console.withErr(ByteArrayOutputStream())(ingress.handle(ex, Some("POST"), true) { _ =>
        ingress.streaming(ex) { ring =>
          ingress.events(ex)("first")
          started.complete(Thread.currentThread())
          ring.reading(_ => ())(OutputHandover.await(reply))
        }
      })): Runnable)
      try
        val thread = started.get(5, TimeUnit.SECONDS)
        val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
        while thread.getState != Thread.State.WAITING && System.nanoTime() < deadline do Thread.onSpinWait()
        assertEquals(thread.getState, Thread.State.WAITING)
        Option(work.get()).getOrElse(fail("missing work alarm")).run()
        writer.get(5, TimeUnit.SECONDS)
      finally reply.complete(()): Unit
    }
    val events = out.toString(UTF_8)
    assert(events.startsWith("data: first\n\n"), events)
    assertEquals("request_timeout".r.findAllIn(events).length, 1)
    assert(!events.contains("[DONE]") && ex.closed.get())
  }
