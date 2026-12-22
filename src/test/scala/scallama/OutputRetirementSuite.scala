package scallama

import java.util.concurrent.{LinkedBlockingQueue, TimeUnit}
import java.util.concurrent.atomic.AtomicBoolean
import scala.util.Using
import scallama.backend.CpuBackend
import scallama.model.{Input, SlidingWindowFixture, Transformer}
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
