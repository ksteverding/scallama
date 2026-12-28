package scallama

import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue, TimeUnit}
import java.util.concurrent.atomic.AtomicLong
import scala.collection.mutable
import scala.util.Using
import scallama.backend.{CpuBackend, KvLayout}
import scallama.cuda.CudaError
import scallama.model.{Input, Reading, SlidingWindowFixture, SourceId, Transformer}
import scallama.vision.{Image, ImageEncoder, PreparedImage}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer

class SchedulerAdmissionSuite extends munit.FunSuite:
  private val options = EngineOptions(device = Device.Cpu, contextSize = 64)
  private val second = TimeUnit.SECONDS.toNanos(1)

  private def job(tokenizer: Tokenizer, metrics: Metrics, id: Int, tokens: Int): Job =
    val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, tokens, pastEnd = true)
    Job(request, Encoded(Input.tokens(Array(id)), Nil), _ => (), metrics, tokenizer)

  for reason <- Seq(Rejection.QueueTimeout, Rejection.RequestTimeout, Rejection.Closed) do
    test(s"a lease lost during slot allocation gives the slot straight to the next request ($reason)") {
      SlidingWindowFixture.modelFile(66, everywhere = true, assistant = true) { file =>
        val now = AtomicLong()
        val scope = WorkScope(if reason == Rejection.RequestTimeout then second else 2 * second, now.get)
        val events = mutable.ArrayBuffer.empty[String]
        val cpu = new CpuBackend():
          override def kvCache(layout: KvLayout): KvCache =
            events += "allocate"
            if events.size == 2 then
              if reason == Rejection.Closed then scope.stop(CancelReason.PeerGone) else now.set(second)
            super.kvCache(layout)
          override def passed(sequences: Int, rows: Int, nanos: Long): Unit = events += s"pass-$sequences"
        Using.resource(cpu) { backend =>
          val tokenizer = Tokenizer.fromGguf(file)
          val model = Transformer(backend, file, maxBatch = 4)
          val metrics = Metrics()
          val inbox = LinkedBlockingQueue[Command]()
          val limits = ServingLimits.resolve(64L << 20, Map.empty).copy(queuedCommands = 1, queueSeconds = 1)
          val queue = WorkQueue(limits, now.get, (_, _) => () => ())
          val first = job(tokenizer, metrics, 1, 3)
          val next = job(tokenizer, metrics, 3, 1)
          val rejected = CompletableFuture[Either[Rejection, CompletionResult]]()
          inbox.put(Command.Generate(first))
          scope.run {
            val waiting = job(tokenizer, metrics, 2, 1)
            waiting.result.thenAccept { result =>
              events += "reply"
              rejected.complete(result): Unit
            }: Unit
            ResponseMemory.withClaim(() => () => { events += "release"; () }) {
              assert(queue.offer(inbox, Command.Generate(waiting)).nonEmpty)
            }
          }
          inbox.put(Command.Generate(next))
          CompletableFuture.allOf(first.result, next.result).orTimeout(10, TimeUnit.SECONDS)
            .whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
          def retire(done: Job): Unit =
            events += (if done eq first then "first" else if done eq next then "next" else "lost")
          Scheduler(model, None, None, None, None, options.copy(parallel = 2), false, metrics, Set.empty, inbox,
            retirement = retire).run()
          assertEquals(events.toList, List("allocate", "allocate", "release", "reply", "pass-2", "next", "pass-1", "pass-1", "first"))
          assertEquals(rejected.join(), Left(reason))
          assertEquals(next.result.join().map(_.completionTokens), Right(1))
          assertEquals(first.result.join().map(_.completionTokens), Right(3))
        }
      }
    }

  test("when the alarm takes the lease during allocation the next request gets the permit and the slot") {
    SlidingWindowFixture.modelFile(66, everywhere = true, assistant = true) { file =>
      val now = AtomicLong()
      val alarms = mutable.Queue.empty[Runnable]
      val limits = ServingLimits.resolve(64L << 20, Map.empty).copy(queuedCommands = 1, queueSeconds = 1)
      val queue = WorkQueue(limits, now.get, (_, expire) => { alarms.enqueue(expire); () => () })
      val inbox = LinkedBlockingQueue[Command]()
      val events = mutable.ArrayBuffer.empty[String]
      val tokenizer = Tokenizer.fromGguf(file)
      val metrics = Metrics()
      val first = job(tokenizer, metrics, 1, 3)
      val waiting = job(tokenizer, metrics, 2, 1)
      val next = job(tokenizer, metrics, 3, 1)
      inbox.put(Command.Generate(first))
      waiting.result.thenRun(() => { events += "reply"; () }): Unit
      assert(queue.offer(inbox, Command.Generate(waiting)).nonEmpty)
      assert(queue.offer(inbox, Command.Generate(next)).isEmpty)
      val cpu = new CpuBackend():
        override def kvCache(layout: KvLayout): KvCache =
          events += "allocate"
          if events.size == 2 then
            now.set(second)
            alarms.dequeue().run()
            events += "alarm returned"
            if queue.offer(inbox, Command.Generate(next)).isEmpty then next.reject(Rejection.Busy)
          super.kvCache(layout)
        override def passed(sequences: Int, rows: Int, nanos: Long): Unit = events += s"pass-$sequences"
      Using.resource(cpu) { backend =>
        val model = Transformer(backend, file, maxBatch = 4)
        CompletableFuture.allOf(first.result, next.result).orTimeout(10, TimeUnit.SECONDS)
          .whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        def retire(done: Job): Unit =
          events += (if done eq first then "first" else if done eq next then "next" else "lost")
        Scheduler(model, None, None, None, None, options.copy(parallel = 2), false, metrics, Set.empty, inbox,
          retirement = retire).run()
        assertEquals(waiting.result.get(1, TimeUnit.SECONDS), Left(Rejection.QueueTimeout))
        assertEquals(next.result.get(1, TimeUnit.SECONDS).map(_.completionTokens), Right(1))
        assertEquals(first.result.get(1, TimeUnit.SECONDS).map(_.completionTokens), Right(3))
        assertEquals(events.toList, List("allocate", "allocate", "reply", "alarm returned", "pass-1", "pass-2", "next", "pass-1", "first"))
      }
    }
  }

  test("a timeout retires the job in the same turn and leaves the waiting request ahead of a new arrival") {
    SlidingWindowFixture.modelFile(66, everywhere = true, assistant = true) { file =>
      val now = AtomicLong()
      val inbox = LinkedBlockingQueue[Command]()
      val events = mutable.ArrayBuffer.empty[String]
      val cpu = new CpuBackend():
        override def passed(sequences: Int, rows: Int, nanos: Long): Unit =
          if now.compareAndSet(0L, second) then
            inbox.put(Command.Aside(() => { events += "next turn"; () }, CompletableFuture(), changesTuning = false))
      Using.resource(cpu) { backend =>
        val tokenizer = Tokenizer.fromGguf(file)
        val model = Transformer(backend, file, maxBatch = 4)
        val metrics = Metrics()
        val submitted = CompletableFuture[Job]()
        WorkScope(second, now.get).run {
          submitted.complete(job(tokenizer, metrics, 1, 2)): Unit
        }
        val expired = submitted.join()
        ResponseMemory.withClaim(() => () => { events += "release"; () })(expired.holdOutput())
        val waiting = job(tokenizer, metrics, 2, 1)
        val arriving = job(tokenizer, metrics, 3, 1)
        val cancelled = expired.result.handle { (_, error) =>
          events += "cancel"
          error
        }
        inbox.put(Command.Generate(expired))
        inbox.put(Command.Generate(waiting))
        CompletableFuture.allOf(waiting.result, arriving.result).orTimeout(10, TimeUnit.SECONDS)
          .whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        def retire(done: Job): Unit =
          if done eq expired then
            events += "retire"
            inbox.put(Command.Generate(arriving))
          else events += (if done eq waiting then "waiting" else "arriving")
        Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox, retirement = retire).run()
        assertEquals(events.toList, List("cancel", "retire", "release", "next turn", "waiting", "arriving"))
        assert(expired.result.isCancelled)
        assertEquals(cancelled.join(), WorkScope.Cancelled(CancelReason.WorkTimeout))
        assertEquals(expired.completionTokens, 0)
        assertEquals(waiting.result.join().map(_.completionTokens), Right(1))
        assertEquals(arriving.result.join().map(_.completionTokens), Right(1))
      }
    }
  }

  test("a fatal error on the second image settles waiting, active, starting and newly arrived requests in order") {
    SlidingWindowFixture.modelFile(43, everywhere = true, assistant = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val tokenizer = Tokenizer.fromGguf(file)
        val model = Transformer(cpu, file, maxBatch = 4)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val events = mutable.ArrayBuffer.empty[String]
        val active = job(tokenizer, metrics, 1, 2)
        val waiting = job(tokenizer, metrics, 2, 1)
        val arriving = job(tokenizer, metrics, 3, 1)
        val sources = Seq(1, 2).map { id =>
          val picture = PreparedImage(Image(1, 1, Array[Byte](0, 0, 0)), 1, 1, s"image-$id")
          SourceId(id, Reading.InOrder) -> Prepared.Picture(picture, 0)
        }
        val prompt = Encoded(sources.map((id, _) => Input.row(id, 0)).toArray, sources)
        val starting = Job(active.request, prompt, _ => (), metrics, tokenizer)
        val failure = CudaError("second image", terminal = true)
        val eyes: ImageEncoder = _ =>
          events += "image"
          if events.size == 2 then
            inbox.put(Command.Generate(arriving))
            throw failure
          new Array[Float](model.config.inputWidth)
        val jobs = Seq("active" -> active, "starting" -> starting, "waiting" -> waiting, "arriving" -> arriving)
        jobs.foreach { (name, request) =>
          request.result.thenRun(() => { events += name; () }): Unit
        }
        jobs.take(3).foreach((_, request) => inbox.put(Command.Generate(request)))
        CompletableFuture.allOf(jobs.map(_._2.result)*).orTimeout(10, TimeUnit.SECONDS)
          .whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        val scheduler = Scheduler(model, None, Some(eyes), None, None, options.copy(parallel = 2), false, metrics, Set.empty, inbox,
          onFatal = (_, _) => { events += "fatal"; () })
        assert(intercept[CudaError](scheduler.run()) eq failure)
        assertEquals(events.toList, List("image", "image", "fatal", "waiting", "active", "starting", "arriving"))
        jobs.foreach((_, request) => assertEquals(request.result.join(), Left(Rejection.Closed)))
        assertEquals(metrics.passes.sum(), 0L)
      }
    }
  }

  test("fatal cleanup after a scoped answer replaces its deferred success and releases the claim once") {
    SlidingWindowFixture.modelFile(69, everywhere = true, assistant = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val tokenizer = Tokenizer.fromGguf(file)
        val model = Transformer(cpu, file, maxBatch = 4)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val events = mutable.ArrayBuffer.empty[String]
        val waiting = job(tokenizer, metrics, 2, 1)
        WorkScope(second, () => 0L).run {
          val done = job(tokenizer, metrics, 1, 1)
          ResponseMemory.withClaim(() => () => { events += "release"; () })(done.holdOutput())
          done.result.thenRun(() => { events += "done"; () }): Unit
          waiting.result.thenRun(() => { events += "waiting"; () }): Unit
          inbox.put(Command.Generate(done))
          inbox.put(Command.Generate(waiting))
          CompletableFuture.allOf(done.result, waiting.result).orTimeout(10, TimeUnit.SECONDS)
            .whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
          val failure = CudaError("retirement", terminal = true)
          def retire(current: Job): Unit =
            if (current eq done) && current.ended && !current.result.isDone then events += "deferred"
            throw failure
          val scheduler = Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox,
            retirement = retire, onFatal = (_, _) => { events += "fatal"; () })
          assert(intercept[CudaError](scheduler.run()) eq failure)
          assertEquals(events.toList, List("deferred", "fatal", "waiting", "release", "done"))
          assertEquals(done.completionTokens, 1)
          assertEquals(done.result.join(), Left(Rejection.Closed))
          assertEquals(waiting.result.join(), Left(Rejection.Closed))
        }
      }
    }
  }
