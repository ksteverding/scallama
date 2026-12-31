package scallama.model

import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue, TimeUnit}
import scala.util.Using
import scallama.*
import scallama.Fixtures.ok
import scallama.backend.{CpuBackend, KvCacheType}
import scallama.sampling.{Sampler, SamplingParams}
import scallama.tokenizer.Tokenizer

class LayerSplitSchedulerParkingSuite extends munit.FunSuite:
  import SlidingWindowFixture.{batch, modelFile, tokens, vocab}

  for format <- Seq(KvCacheType.Native, KvCacheType.Q8); sharing <- Seq(false, true) do
    test(s"$format one slot restores both layer ranges after another prompt overwrites them, sharing=$sharing"):
      val page = ParkedStore.Rows
      val context = 3 * page
      modelFile(43, family = "llama", everywhere = true, trained = context, pooling = Some(0)) { file =>
        Using.Manager { use =>
          val first = use(CpuBackend(format))
          val last = use(CpuBackend(format))
          val split = LayerSplit(file, first, last, cut = 2, batch = batch, context = context)
          val whole = Transformer(use(CpuBackend(format)), file, maxBatch = batch, positions = context)
          val budget = whole.cacheBytes(2 * page)
          val options = EngineOptions(device = Device.Cpu, contextSize = context, parallel = 1, adapting = false,
            kvCacheType = format, parkedBytes = Some(budget))
          val tokenizer = Tokenizer.fromGguf(file)
          val metrics = Metrics()
          val inbox = LinkedBlockingQueue[Command]()
          def ask(ids: Array[Int], count: Int = 1): Job =
            val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = count, pastEnd = true, logProbs = Some(vocab))
            Job(request, Encoded(Input.tokens(ids), Nil), _ => (), metrics, tokenizer)

          // Adding the second page tells the store this conversation has come back.
          // The next prompt replaces every row of both pages before the final request.
          val conversation = tokens(2 * page, 1)
          val other = tokens(2 * page, 9)
          val suffix = tokens(3, 5)
          val resumed = ask(conversation ++ suffix, count = 3)
          val jobs = Seq(ask(conversation.take(page)), ask(conversation), ask(other), resumed)
          jobs.foreach(job => inbox.put(Command.Generate(job)))
          CompletableFuture.allOf(jobs.map(_.result)*).orTimeout(10, TimeUnit.SECONDS)
            .whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
          val scheduler = Scheduler(split, None, None, None, None, options, sharing, metrics, Set.empty, inbox)
          scheduler.run()

          assertEquals(scheduler.parkedIn, Some(Right(budget)))
          val replies = jobs.map(_.result.join().ok)
          assertEquals(replies.map(_.cachedTokens), Seq(0, page, 0, 2 * page))
          assertEquals(metrics.occupancy.parked, ParkedUse(bytes = budget, budget = budget, pages = 2L,
            lookups = 2L, hits = 1L, restored = 2L * page, parked = 2L * page))
          assertEquals(metrics.passRows.sum(), 4L * page + suffix.length + resumed.request.maxTokens - 1)

          val reference = use(whole.newSession(context))
          def scores(inputs: Array[Input]) = Sampler.topLogProbs(reference.eval(inputs), vocab)
          val expected = Iterator.iterate(scores(resumed.prompt.inputs))(row => scores(Array(Input.token(row.head._1))))
            .take(resumed.request.maxTokens).toList
          val actual = replies.last.logProbs
          assertEquals(actual.map(_.token).toList, expected.map(_.head._1))
          assertEquals(actual.map(_.top.map(a => a.token -> a.logProb)).toList, expected)
        }.get
      }
