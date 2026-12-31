package scallama

import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue, TimeUnit}
import java.util.concurrent.atomic.AtomicBoolean
import scala.util.Using
import scallama.backend.CpuBackend
import scallama.model.{Input, Pooling, SlidingWindowFixture, Transformer}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer

class OutputRetirementSuite extends munit.FunSuite:
  test("an HTTP result can start its retry only after its slot has been released") {
    SlidingWindowFixture.modelFile(51, everywhere = true, assistant = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 4)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val checked = AtomicBoolean()
        WorkScope(TimeUnit.SECONDS.toNanos(10), System.nanoTime).run {
          val job = Job(CompletionRequest(Prompt.Raw("b"), SamplingParams.Greedy, maxTokens = 1),
            Encoded(Input.tokens(Array(1)), Nil), _ => (), metrics, Tokenizer.fromGguf(file))
          job.result.whenComplete((_, _) => inbox.add(Command.Shutdown): Unit): Unit
          inbox.add(Command.Generate(job))
          Scheduler(model, None, None, None, None, EngineOptions(device = Device.Cpu, contextSize = 64), false,
            metrics, Set.empty, inbox, retirement = j => checked.set(!j.result.isDone)).run()
          assert(checked.get(), "result was observable during slot cleanup")
          assert(job.result.join().isRight)
        }
      }
    }
  }

  test("a job that ends without an answer gives its response claim back before the caller sees the refusal") {
    val endings = Seq[(String, Job => Unit)](
      "abandoned" -> (_.abandon(Rejection.Closed)),
      "rejected" -> (_.reject(Rejection.Busy)),
      "too large" -> (_.fail(ResponseMemory.Exceeded())),
      "failed" -> (_.fail(IllegalStateException("no pass"))))
    SlidingWindowFixture.modelFile(51, everywhere = true, assistant = true) { file =>
      val tokenizer = Tokenizer.fromGguf(file)
      endings.foreach { (name, end) =>
        val held = AtomicBoolean()
        val heldAtEnd = AtomicBoolean(true)
        val job = Job(CompletionRequest(Prompt.Raw("b"), SamplingParams.Greedy, maxTokens = 1),
          Encoded(Input.tokens(Array(1)), Nil), _ => (), Metrics(), tokenizer)
        ResponseMemory.withClaim(() => { held.set(true); () => held.set(false) })(job.holdOutput())
        assert(held.get(), name)
        job.result.whenComplete((_, _) => heldAtEnd.set(held.get())): Unit
        end(job)
        assert(job.result.isDone, name)
        assert(!heldAtEnd.get(), s"$name: the claim was still held when the result was published")
      }
    }
  }

  test("a decoder embedding gives its response claim back before the caller sees its result or refusal") {
    SlidingWindowFixture.modelFile(55, family = "qwen3", everywhere = true, pooling = Some(3)) { file =>
      for (tokens, answered) <- Seq((Array(1, 2), true), (Array.empty[Int], false)) do
        Using.resource(CpuBackend()) { cpu =>
          val model = Transformer(cpu, file, maxBatch = 4)
          val inbox = LinkedBlockingQueue[Command]()
          val queue = WorkQueue(ServingLimits.resolve(64L << 20, Map.empty))
          val reply = CompletableFuture[Either[Rejection, Embedding]]()
          val held = AtomicBoolean()
          val heldAtEnd = AtomicBoolean(true)
          assert(ResponseMemory.withClaim(() => { held.set(true); () => held.set(false) }) {
            queue.offer(inbox, Command.Embed(Input.tokens(tokens), Pooling.Mean, reply))
          }.nonEmpty)
          assert(held.get())
          reply.whenComplete((_, _) => heldAtEnd.set(held.get())): Unit
          reply.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
          Scheduler(model, None, None, None, None, EngineOptions(device = Device.Cpu, contextSize = 64), false,
            Metrics(), Set.empty, inbox).run()
          assertEquals(reply.join().isRight, answered)
          assert(!heldAtEnd.get(), s"answered=$answered: the claim was still held when the result was published")
          assert(!held.get())
        }
    }
  }

  test("a decoder embedding cancelled during its pass keeps its response claim until the pass has stopped") {
    SlidingWindowFixture.modelFile(55, family = "qwen3", everywhere = true, pooling = Some(3)) { file =>
      val reply = CompletableFuture[Either[Rejection, Embedding]]()
      val held = AtomicBoolean()
      val heldInPass = AtomicBoolean()
      val cpu = new CpuBackend():
        override def read(src: Buf, offset: Int, dst: Array[Float]): Unit =
          super.read(src, offset, dst)
          if reply.cancel(false) then
            intercept[java.util.concurrent.CancellationException](EmbeddingCancellation.check()): Unit
            heldInPass.set(held.get())
      Using.resource(cpu) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 4)
        val inbox = LinkedBlockingQueue[Command]()
        val queue = WorkQueue(ServingLimits.resolve(64L << 20, Map.empty))
        assert(ResponseMemory.withClaim(() => { held.set(true); () => held.set(false) }) {
          queue.offer(inbox, Command.Embed(Input.tokens(Array(1, 2)), Pooling.Mean, reply))
        }.nonEmpty)
        reply.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        Scheduler(model, None, None, None, None, EngineOptions(device = Device.Cpu, contextSize = 64), false,
          Metrics(), Set.empty, inbox).run()
        assert(reply.isCancelled && heldInPass.get(), "the claim went back while the pass was still computing")
        assert(!held.get())
      }
    }
  }

  test("a whole-text encoder gives its response claim back before the caller sees its result") {
    val inbox = LinkedBlockingQueue[Command]()
    val queue = WorkQueue(ServingLimits.resolve(64L << 20, Map.empty))
    val reply = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
    val held = AtomicBoolean()
    val heldAtEnd = AtomicBoolean(true)
    assert(ResponseMemory.withClaim(() => { held.set(true); () => held.set(false) }) {
      queue.offer(inbox, Command.Encode(Seq(Array(1, 2)), reply))
    }.nonEmpty)
    assert(held.get())
    reply.whenComplete((_, _) => heldAtEnd.set(held.get())): Unit
    reply.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
    EncoderWorker.run(inbox, 2, texts => Right(texts.map(t => Embedding(Array(t.head.toFloat), 1))))
    assert(reply.join().isRight)
    assert(!heldAtEnd.get(), "the claim was still held when the encoder result was published")
    assert(!held.get())
  }

  test("a failed packed encoder pass gives each claim back before its own retry is published") {
    val inbox = LinkedBlockingQueue[Command]()
    val queue = WorkQueue(ServingLimits.resolve(64L << 20, Map.empty))
    val first = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
    val second = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
    val heldFirst = AtomicBoolean()
    val heldSecond = AtomicBoolean()
    val firstHeldAtAnswer = AtomicBoolean(true)
    val secondHeldAtFirstAnswer = AtomicBoolean(false)
    def hold[A](held: AtomicBoolean)(work: => A): A = ResponseMemory.withClaim(() => { held.set(true); () => held.set(false) })(work)
    assert(hold(heldFirst)(queue.offer(inbox, Command.Encode(Seq(Array(1)), first))).nonEmpty)
    assert(hold(heldSecond)(queue.offer(inbox, Command.Encode(Seq(Array(2)), second))).nonEmpty)
    first.whenComplete { (_, _) =>
      firstHeldAtAnswer.set(heldFirst.get())
      secondHeldAtFirstAnswer.set(heldSecond.get())
    }: Unit
    second.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
    val log = new java.io.ByteArrayOutputStream()
    Console.withErr(log) {
      EncoderWorker.run(inbox, 2, texts => {
        if texts.size > 1 then throw IllegalStateException("packed pass failed")
        Right(texts.map(t => Embedding(Array(t.head.toFloat), 1)))
      })
    }
    assert(first.join().isRight && second.join().isRight)
    assert(!firstHeldAtAnswer.get(), "the first claim was still held when its retry was published")
    assert(secondHeldAtFirstAnswer.get(), "the second claim went back before its retry was answered")
    assert(!heldFirst.get() && !heldSecond.get())
  }

  test("a packed encoder refusal gives each claim back before its caller sees the refusal") {
    for retry <- Seq(false, true) do
      val inbox = LinkedBlockingQueue[Command]()
      val queue = WorkQueue(ServingLimits.resolve(64L << 20, Map.empty))
      val reason = if retry then Rejection.Budget("no room") else Rejection.DeviceFailed("no encoder")
      val observed = Vector(1, 2).map { token =>
        val held = AtomicBoolean()
        val reply = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
        assert(ResponseMemory.withClaim(() => { held.set(true); () => held.set(false) }) {
          queue.offer(inbox, Command.Encode(Seq(Array(token)), reply))
        }.nonEmpty)
        assert(held.get())
        reply.thenApply(answer => (answer, held.get()))
      }
      inbox.put(Command.Shutdown)
      val sizes = Vector.newBuilder[Int]
      Console.withErr(new java.io.ByteArrayOutputStream()) {
        EncoderWorker.run(inbox, 2, texts => {
          sizes += texts.size
          if retry then throw EmbeddingLimits.Exceeded(reason)
          Left(reason)
        })
      }
      assertEquals(sizes.result(), if retry then Vector(2, 1, 1) else Vector(2))
      observed.foreach { result =>
        assert(result.isDone)
        val (answer, held) = result.join()
        assertEquals(answer, Left(reason))
        assert(!held, s"retry=$retry: the claim was still held when the refusal was published")
      }
  }

  test("a failed shared decoder pass gives each claim back before its caller sees the refusal") {
    SlidingWindowFixture.modelFile(51, everywhere = true, assistant = true) { file =>
      val cpu = new CpuBackend():
        override def launchEarly[A](of: Any, sequences: Seq[(KvCache, Int)], meanwhile: () => Unit)(pass: => A): A =
          if sequences.size == 2 then throw scallama.model.ContextOverflow(65, 64)
          super.launchEarly(of, sequences, meanwhile)(pass)
      Using.resource(cpu) { backend =>
        val model = Transformer(backend, file, maxBatch = 4)
        val tokenizer = Tokenizer.fromGguf(file)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val queue = WorkQueue(ServingLimits.resolve(64L << 20, Map.empty))
        val observed = Vector(1, 2).map { token =>
          val held = AtomicBoolean()
          val job = Job(CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 1),
            Encoded(Input.tokens(Array(token)), Nil), _ => (), metrics, tokenizer)
          assert(ResponseMemory.withClaim(() => { held.set(true); () => held.set(false) }) {
            queue.offer(inbox, Command.Generate(job))
          }.nonEmpty)
          assert(held.get())
          job.result.thenApply(answer => (answer, held.get()))
        }
        CompletableFuture.allOf(observed*).orTimeout(5, TimeUnit.SECONDS).whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        Scheduler(model, None, None, None, None, EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 2),
          false, metrics, Set.empty, inbox).run()
        observed.foreach { result =>
          assert(result.isDone)
          val (answer, held) = result.join()
          assertEquals(answer, Left(Rejection.ContextOverflow(65, 64)))
          assert(!held, "the claim was still held when the refusal was published")
        }
      }
    }
  }

  test("a refusal can flush a partial stop string even when the response budget is exhausted") {
    SlidingWindowFixture.modelFile(52, everywhere = true, assistant = true, constantOutput = true, eos = 16) { file =>
      val cpu = new CpuBackend():
        override def launchEarly[A](of: Any, sequences: Seq[(KvCache, Int)], meanwhile: () => Unit)(pass: => A): A =
          if sequences.head._2 == 2 then throw scallama.model.ContextOverflow(65, 64)
          super.launchEarly(of, sequences, meanwhile)(pass)
      Using.resource(cpu) { backend =>
        val model = Transformer(backend, file, maxBatch = 4)
        val tokenizer = Tokenizer.fromGguf(file)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val request = CompletionRequest(Prompt.Raw("bb"), SamplingParams.Greedy, maxTokens = 3, stop = Seq("ab"))
        // The first token is 'a'. Only the failed decode releases it from the stop filter.
        val refusing = ResponseMemory.scope.withValue(ResponseMemory(_ => false)) {
          Job(request, Encoded(Input.tokens(Array(1, 1)), Nil), _ => (), metrics, tokenizer)
        }
        val later = Job(request.copy(maxTokens = 1), Encoded(Input.tokens(Array(2, 2)), Nil), _ => (), metrics, tokenizer)
        inbox.add(Command.Generate(refusing))
        inbox.add(Command.Generate(later))
        later.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        Scheduler(model, None, None, None, None, EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 1),
          false, metrics, Set.empty, inbox).run()
        assertEquals(refusing.completionTokens, 1)
        assertEquals(refusing.result.join(), Left(Rejection.ContextOverflow(65, 64)))
        assert(later.result.join().isRight)
      }
    }
  }

  test("a cancelled encoder request gives back its claim when the packed pass stops, before another request retries") {
    val inbox = LinkedBlockingQueue[Command]()
    val queue = WorkQueue(ServingLimits.resolve(64L << 20, Map.empty))
    val held = AtomicBoolean()
    val live = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
    val gone = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
    assert(queue.offer(inbox, Command.Encode(Seq(Array(1)), live)).nonEmpty)
    assert(ResponseMemory.withClaim(() => { held.set(true); () => held.set(false) }) {
      queue.offer(inbox, Command.Encode(Seq(Array(2)), gone))
    }.nonEmpty)
    inbox.put(Command.Shutdown)
    val seen = Vector.newBuilder[Boolean]
    EncoderWorker.run(inbox, 2, texts => {
      if texts.size == 2 then gone.cancel(false): Unit
      seen += held.get()
      EmbeddingCancellation.check()
      Right(texts.map(t => Embedding(Array(t.head.toFloat), 1)))
    })
    assert(live.join().isRight && gone.isCancelled)
    assertEquals(seen.result(), Vector(true, false))
  }

  test("cancellation during an encoder retry releases the claim before the next retry") {
    val inbox = LinkedBlockingQueue[Command]()
    val queue = WorkQueue(ServingLimits.resolve(64L << 20, Map.empty))
    val held = AtomicBoolean()
    val replies = Vector.fill(3)(CompletableFuture[Either[Rejection, Seq[Embedding]]]())
    val requests = replies.zipWithIndex.map((reply, i) => Command.Encode(Seq(Array(i)), reply))
    requests.init.foreach(c => assert(queue.offer(inbox, c).nonEmpty))
    assert(ResponseMemory.withClaim(() => { held.set(true); () => held.set(false) }) {
      queue.offer(inbox, requests.last)
    }.nonEmpty)
    inbox.put(Command.Shutdown)
    val seen = Vector.newBuilder[Boolean]
    EncoderWorker.run(inbox, 3, texts => {
      if texts.size == 3 then throw IllegalStateException("retry")
      seen += held.get()
      if texts.head.head == 0 then replies.last.cancel(false): Unit
      Right(texts.map(t => Embedding(Array(t.head.toFloat), 1)))
    })
    assert(replies.init.forall(_.join().isRight) && replies.last.isCancelled)
    assertEquals(seen.result(), Vector(true, false))
  }

  test("cancellation during a single encoder readback releases the claim before a sibling retries") {
    val inbox = LinkedBlockingQueue[Command]()
    val queue = WorkQueue(ServingLimits.resolve(64L << 20, Map.empty))
    val held = AtomicBoolean()
    val gone = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
    val live = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
    assert(ResponseMemory.withClaim(() => { held.set(true); () => held.set(false) }) {
      queue.offer(inbox, Command.Encode(Seq(Array(1)), gone))
    }.nonEmpty)
    assert(queue.offer(inbox, Command.Encode(Seq(Array(2)), live)).nonEmpty)
    inbox.put(Command.Shutdown)
    val seen = Vector.newBuilder[Boolean]
    EncoderWorker.run(inbox, 2, texts => {
      if texts.size > 1 then throw IllegalStateException("retry")
      if texts.head.head == 1 then gone.cancel(false): Unit
      seen += held.get()
      Right(texts.map(t => Embedding(Array(t.head.toFloat), 1)))
    })
    assert(live.join().isRight && gone.isCancelled)
    assertEquals(seen.result(), Vector(true, false))
  }
