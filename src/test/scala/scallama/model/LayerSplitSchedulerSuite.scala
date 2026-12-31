package scallama.model

import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue, TimeUnit}
import scala.collection.mutable
import scala.util.Using
import scallama.*
import scallama.Fixtures.ok
import scallama.backend.{CpuBackend, KvCacheType, KvPages, Span}
import scallama.sampling.{Sampler, SamplingParams}
import scallama.tokenizer.Tokenizer

class LayerSplitSchedulerSuite extends munit.FunSuite:
  import SlidingWindowFixture.{batch, context, modelFile, tokens}

  test("cancelling one split stream lets a waiting prompt join the other stream's decode") {
    // Pooling code zero adds the fixture's tokenizer and leaves the decoder unpooled.
    modelFile(13, family = "llama", everywhere = true, pooling = Some(0)) { file =>
      Using.Manager { use =>
        val firstLayerRows = mutable.ArrayBuffer.empty[Int]
        val passes = mutable.ArrayBuffer.empty[(Int, Int)]
        val first = use(new CpuBackend():
          override def kvStore(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf): Unit =
            if layer == 0 then firstLayerRows += span.n: Unit
            super.kvStore(cache, layer, span, k, v))
        val last = use(new CpuBackend():
          override def passed(sequences: Int, rows: Int, nanos: Long): Unit = passes += sequences -> rows: Unit)
        val split = LayerSplit(file, first, last, cut = 2, batch = batch, context = context)
        val tokenizer = Tokenizer.fromGguf(file)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 4, pastEnd = true)
        def prompt(n: Int, seed: Int) = Encoded(Input.tokens(tokens(n, seed)), Nil)
        val sent = mutable.ArrayBuffer.empty[String]
        lazy val cancelled: Job = Job(request, prompt(8, 1), piece => {
          sent += piece.text
          cancelled.result.cancel(false): Unit
        }, metrics, tokenizer)
        val continuing = Job(request, prompt(8, 2), _ => (), metrics, tokenizer)
        val waiting = Job(request.copy(logProbs = Some(2)), prompt(6, 3), _ => (), metrics, tokenizer)
        val jobs = Seq(cancelled, continuing, waiting)
        jobs.foreach(job => inbox.put(Command.Generate(job)))
        CompletableFuture.allOf(jobs.map(_.result)*).orTimeout(10, TimeUnit.SECONDS)
          .whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        val options = EngineOptions(device = Device.Cpu, contextSize = context, parallel = 2)
        Scheduler(split, None, None, None, None, options, sharing = false, metrics, Set.empty, inbox).run()

        // Both prompts, both decode rows, then one decode row with the six new inputs.
        assertEquals(passes.take(3).toList, List(2 -> 16, 2 -> 2, 2 -> 7))
        assertEquals(firstLayerRows.sum.toLong, metrics.passRows.sum())
        val whole = Transformer(use(CpuBackend()), file, maxBatch = batch)
        def greedy(job: Job, count: Int) = Using.resource(whole.newSession(context)) { session =>
          val start = argMax(session.eval(job.prompt.inputs))
          Iterator.iterate(start)(id => argMax(session.eval(Array(Input.token(id))))).take(count).toList
        }
        assert(cancelled.result.isCancelled)
        assertEquals(sent.toList, List(tokenizer.decode(greedy(cancelled, 1))))
        for job <- Seq(continuing, waiting) do
          val reply = job.result.join().ok
          val expected = greedy(job, request.maxTokens)
          assertEquals(reply.finish, FinishReason.Length)
          assertEquals(reply.promptTokens, job.prompt.inputs.length)
          assertEquals(reply.completionTokens, request.maxTokens)
          assertEquals(reply.text, tokenizer.decode(expected))
          if job.request.logProbs.nonEmpty then assertEquals(reply.logProbs.map(_.token).toList, expected)
      }.get
    }
  }

  for format <- Seq(KvCacheType.Native, KvCacheType.Q8) do
    test(s"$format a reader keeps both shared pages when the cancelled writer's slot is reused"):
      val page = KvPages.BlockSize
      val positions = 3 * page
      modelFile(61, family = "llama", everywhere = true, trained = positions, pooling = Some(0)) { file =>
        Using.Manager { use =>
          val metrics = Metrics()
          val tokenizer = Tokenizer.fromGguf(file)
          val vocab = SlidingWindowFixture.vocab
          val prefix = tokens(2 * page, 1)
          val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 4, pastEnd = true,
            logProbs = Some(vocab), cacheSalt = "same")
          def inputs(ids: Array[Int]) = Encoded(Input.tokens(ids), Nil)
          lazy val writer: Job = Job(request, inputs(prefix ++ tokens(4, 7)), _ => {
            writer.result.cancel(false): Unit
          }, metrics, tokenizer)
          val reader = Job(request.copy(maxTokens = 48), inputs(prefix ++ tokens(6, 9)), _ => (), metrics, tokenizer)
          // A different salt forces the third request to write the entire prefix again.
          val replacement = Job(request.copy(cacheSalt = "different"), inputs(prefix.take(page) ++ tokens(page + 1, 3)),
            _ => (), metrics, tokenizer)

          class Owner extends CpuBackend(format):
            val shares = mutable.ArrayBuffer.empty[(KvCache, KvCache, Int)]
            val original = mutable.ArrayBuffer.empty[Int]
            val rewritten = mutable.ArrayBuffer.empty[Int]
            override def shareKvPrefix(from: KvCache, to: KvCache, n: Int): Unit =
              super.shareKvPrefix(from, to, n)
              shares += ((from, to, n))
            override def kvStore(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf): Unit =
              super.kvStore(cache, layer, span, k, v)
              if span.pos0 <= page && page < span.pos0 + span.n then
                for (from, to, lent) <- shares.lastOption if cache eq from do
                  if lent == page then
                    assert(!writer.result.isDone)
                    original += layer
                  else
                    assert(writer.result.isCancelled && !reader.result.isDone)
                    assert(from.paging.get.table(1) ne to.paging.get.table(1))
                    rewritten += layer

          val first = use(Owner())
          val last = use(Owner())
          val whole = Transformer(use(CpuBackend(format)), file, maxBatch = batch, positions = positions)
          val block = file.tensors.valuesIterator.filter(_.name.startsWith("blk.0.")).map(_.data.byteSize()).sum
          val head = file.tensor("output_norm.weight").data.byteSize() + file.tensor("output.weight").data.byteSize()
          val perLayer = block + 2 * whole.cacheBytes(positions) / whole.config.layers
          val budget = LayerBudget(file, batch, positions, slots = 2, sharing = true)
          val split = budget.load(first, last, LayerBudget.Room(2 * perLayer, 0), LayerBudget.Room(3 * perLayer + head, 0)).get.model
          val inbox = LinkedBlockingQueue[Command]()
          val jobs = Seq(writer, reader, replacement)
          jobs.foreach(job => inbox.put(Command.Generate(job)))
          CompletableFuture.allOf(jobs.map(_.result)*).orTimeout(10, TimeUnit.SECONDS)
            .whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
          val options = EngineOptions(device = Device.Cpu, contextSize = positions, parallel = 2, adapting = false, kvCacheType = format)
          Scheduler(split, None, None, None, None, options, sharing = true, metrics, Set.empty, inbox).run()

          assert(writer.result.isCancelled, writer.result)
          assertEquals(first.shares.map(_._3).toList, List(page, 2 * page))
          assertEquals(last.shares.map(_._3).toList, List(page, 2 * page))
          assertEquals(first.original.toList, List(0, 1))
          assertEquals(last.original.toList, List(2, 3, 4))
          assertEquals(first.rewritten.toList, List(0, 1))
          assertEquals(last.rewritten.toList, List(2, 3, 4))
          for (job, cached) <- Seq(reader -> (2 * page), replacement -> 0) do
            val reply = job.result.join().ok
            assertEquals(reply.cachedTokens, cached)
            val reference = use(whole.newSession(positions))
            def scores(row: Array[Input]) = Sampler.topLogProbs(reference.eval(row), vocab)
            val expected = Iterator.iterate(scores(job.prompt.inputs))(row => scores(Array(Input.token(row.head._1))))
              .take(job.request.maxTokens).toList
            assertEquals(reply.logProbs.map(_.token).toList, expected.map(_.head._1))
            assertEquals(reply.logProbs.map(_.top.map(a => a.token -> a.logProb)).toList, expected)
        }.get
      }
