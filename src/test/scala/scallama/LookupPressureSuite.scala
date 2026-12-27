package scallama

import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import scallama.Fixtures.ok
import scallama.backend.{CpuBackend, GrownKv, KvLayout, KvLost}
import scallama.model.{Input, SlidingWindowFixture, Transformer}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import scala.collection.mutable
import scala.util.Using

class LookupPressureSuite extends munit.FunSuite:
  private val first = 8

  /** The first prompt leaves one row free. Only a draft would grow its cache before that
    * row is written. After the pass there is room to grow for the next ordinary token.
    */
  private def serve(lookup: Boolean, loses: Boolean): Unit =
    SlidingWindowFixture.modelFile(94, everywhere = true, assistant = true, constantOutput = true) { file =>
      val growth = mutable.ArrayBuffer.empty[Int]
      val passes = mutable.ArrayBuffer.empty[(Int, Int)]
      val backend = new CpuBackend():
        override def cudaOrdinal = Option.when(loses)(-58)
        override def passed(sequences: Int, rows: Int, nanos: Long): Unit = passes += sequences -> rows
        override def grownKv(cache: KvCache, wanted: Seq[KvLayout], rows: Int): GrownKv[KvCache] =
          growth += rows
          if rows != first - 1 then super.grownKv(cache, wanted, rows)
          else if loses then
            // As when growth goes through host memory and even the old size cannot be restored.
            releaseKv(cache)
            throw KvLost("lost the cache while growing it for a draft", IllegalStateException("no room"))
          else GrownKv(cache, None)
      Using.resource(backend) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 16)
        val tokenizer = Tokenizer.fromGguf(file)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        def ask(n: Int): Job =
          val request = CompletionRequest(Prompt.Raw("a" * n), SamplingParams.Greedy, 2, pastEnd = true)
          Job(request, Encoded(Input.tokens(Array.fill(n)(0)), Nil), _ => (), metrics, tokenizer)
        val requester = ask(first - 1)
        val peer = ask(4)
        val jobs = Seq(requester, peer)
        jobs.foreach(job => inbox.put(Command.Generate(job)))
        CompletableFuture.allOf(requester.result, peer.result).whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        val options = EngineOptions(device = if loses then Device.Cuda else Device.Cpu, contextSize = SlidingWindowFixture.context, parallel = 2)
        Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox,
          lookup = lookup, lookupRequests = PromptLookup.FewRequests, firstPositions = Some(first), pool = None).run()

        val failures = jobs.filter(_.result.isCompletedExceptionally).map(_.result.exceptionNow().getMessage)
        assertEquals(failures, Seq.empty[String], s"growth at $growth, passes $passes")
        val answers = jobs.map(_.result.join().ok)
        answers.foreach(answer => assertEquals((answer.text, answer.completionTokens, answer.finish), ("aa", 2, FinishReason.Length)))
        // The neighbour can still check and keep its own draft in the same pass.
        val kept = if lookup then 1 else 0
        assertEquals(answers.map(_.acceptedDraftTokens), Seq(0, kept))
        assertEquals(answers.map(_.draftedTokens), Seq(0, kept))
        assertEquals(passes.toSeq, Seq(2 -> 11, 2 -> (2 + kept)))
        assertEquals(growth.toSeq, if loses then Seq(first) else Seq(first - 1, first))
      }
    }

  test("lookup leaves a cache that growth can lose intact and both requests finish") {
    serve(lookup = false, loses = true)
    serve(lookup = true, loses = true)
  }

  test("an ordinary refusal to grow a cache drops only its own lookup draft") {
    serve(lookup = true, loses = false)
  }
