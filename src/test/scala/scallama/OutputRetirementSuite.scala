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
