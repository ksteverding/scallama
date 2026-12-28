package scallama.model

import scallama.{CompletionRequest, Device, Encoded, Engine, EngineOptions, FinishReason, Job, Metrics, Prompt, SpeculativeCompletion, Steps}
import scallama.Fixtures.ok
import scallama.backend.{CpuBackend, GrownKv, KvLayout}
import scallama.gguf.GgufFile
import scallama.sampling.{Sampler, SamplingParams}
import scallama.tokenizer.Tokenizer
import scala.collection.mutable
import scala.util.Using

class SpeculativeSamplingSuite extends munit.FunSuite:
  import SlidingWindowFixture.{modelFile, tokens}

  test("a standalone draft keeps the width of repeatable greedy steps in one slot") {
    modelFile(94, everywhere = true, assistant = true, constantOutput = true) { file =>
      val greedy = SamplingParams.Greedy
      val seeded = greedy.copy(seed = Some(7))
      val request = CompletionRequest(Prompt.Raw("bbb"), greedy, maxTokens = 6, pastEnd = true)
      for (independent, stable) <- Seq((false, false), (false, true), (true, false)) do
        val backend = new CpuBackend():
          override private[scallama] def widthIndependent: Boolean = independent
        val options = EngineOptions(device = Device.Cpu, contextSize = 16, draftModel = Some("fixture-draft"),
          draftMinConfidence = 0, stableBatching = stable)
        Using.resource(Engine("fixture", GgufFile.open(file.path), _ => Some(GgufFile.open(file.path)), None, options, Some(() => backend))) { engine =>
          assertEquals(engine.assistantMode, "standalone")
          def drafts(sampling: SamplingParams) = engine.complete(request.copy(sampling = sampling))().ok.draftedTokens
          assertEquals(drafts(greedy) > 0, !stable)
          assertEquals(drafts(seeded) > 0, independent)
          assert(drafts(SamplingParams(seed = Some(7))) > 0)
        }
    }
  }

  test("refused verification growth preserves the ordinary completion") {
    modelFile(94, everywhere = true, assistant = true, constantOutput = true) { file =>
      val limited = new CpuBackend():
        override def grownKv(cache: KvCache, wanted: Seq[KvLayout], rows: Int): GrownKv[KvCache] = GrownKv(cache, None)
      Using.resources(limited, CpuBackend()) { (backend, draftBackend) =>
        val model = Transformer(backend, file)
        val small = Transformer(draftBackend, file)
        val prompt = Encoded(Input.tokens(Array(1, 1, 1)), Nil)
        val context = 8
        val first = prompt.inputs.length + 1
        def slot() = model.newSession(context, paged = false, first = first, cuts = false, pages = false)
        val request = CompletionRequest(Prompt.Raw("bbb"), SamplingParams.Greedy, maxTokens = 2, pastEnd = true)
        val tokenizer = Tokenizer.fromGguf(file)
        def job() = Job(request, prompt, _ => (), Metrics(), tokenizer)
        Using.resources(slot(), slot(), small.newSession(context)) { (plain, target, draft) =>
          val ordinary = job()
          val steps = Steps(Set.empty, mutable.Map.empty, (_, _) => ())
          assert(!steps.advance(ordinary, plain, plain.eval(prompt.inputs)))
          assert(steps.advance(ordinary, plain, plain.eval(ordinary.pending)))
          val expected = ordinary.result.join().ok
          assertEquals((expected.text, expected.finish, expected.completionTokens), ("a", FinishReason.Context, 1))

          val speculative = job()
          val options = EngineOptions(device = Device.Cpu, contextSize = context, draftLength = 2, draftMinConfidence = 0)
          SpeculativeCompletion.run(speculative, target, Left(draft), options, Set.empty, () => false)
          val done = speculative.result.join().ok
          assertEquals((done.text, done.finish, done.completionTokens), (expected.text, expected.finish, expected.completionTokens))
        }
      }
    }
  }

  test("an aliased target and draft are rejected before prompt evaluation") {
    modelFile(94) { file =>
      Using.resource(CpuBackend()) { backend =>
        val model = Transformer(backend, file)
        val prompt = tokens(2, 1)
        Using.resource(model.newSession(prompt.length + 2)) { session =>
          val _ = intercept[IllegalArgumentException] {
            SpeculativeGenerator.tokens(session, session, prompt, Sampler(SamplingParams.Greedy),
              2, Set.empty, 2, 0.0, SpeculativeGenerator.Stats())
          }
          assertEquals(session.position, 0)
        }
      }
    }
  }

  test("a one-slot stop string counts and retains only consumed drafts") {
    modelFile(94, everywhere = true, assistant = true, constantOutput = true) { file =>
      Using.resources(CpuBackend(), CpuBackend()) { (backend, draftBackend) =>
        val model = Transformer(backend, file)
        val small = Transformer(draftBackend, file)
        val prompt = Encoded(Input.tokens(Array(1, 1, 1)), Nil)
        val context = 8
        Using.resources(model.newSession(context), small.newSession(context)) { (target, draft) =>
          val request = CompletionRequest(Prompt.Raw("bbb"), SamplingParams.Greedy, maxTokens = 2, stop = Seq("a"), pastEnd = true)
          val job = Job(request, prompt, _ => (), Metrics(), Tokenizer.fromGguf(file))
          val options = EngineOptions(device = Device.Cpu, contextSize = context, draftLength = 2, draftMinConfidence = 0)
          SpeculativeCompletion.run(job, target, Left(draft), options, Set.empty, () => false)
          val done = job.result.join().ok
          assertEquals((done.text, done.finish, done.completionTokens), ("", FinishReason.Stop, 1))
          assertEquals(done.acceptedDraftTokens, done.completionTokens)
          val consumed = prompt.inputs :+ Input.token(0)
          assert(target.position >= prompt.inputs.length && target.position <= consumed.length)
          assertEquals(target.commonPrefix(consumed), target.position)
        }
      }
    }
  }

  test("a confident position proposes from the whole sampling distribution") {
    // Token 1 has raw probability 0.8. The other two must still reach verification in
    // proportion to their mass after temperature, top-k and nucleus sampling.
    val logits = Array(0f, math.log(8).toFloat, 0f)
    for (temperature, k, nucleus) <- Seq((1f, 0, 1f), (2f, 2, 1f), (2f, 0, 0.75f)) do
      val sampler = Sampler(SamplingParams(temperature, k, nucleus, Some(17)))
      val q       = sampler.distribution(logits)
      val trials  = 4096
      val counts  = Array.fill(logits.length)(0)
      for _ <- 0 until trials do
        val (token, proposed) = SpeculativeGenerator.proposal(logits, sampler, 0.7).getOrElse(fail("dropped a draw"))
        assertEquals(proposed.prob(token), q.prob(token))
        counts(token) += 1
      for i <- logits.indices do assertEqualsDouble(counts(i).toDouble / trials, q.prob(i), 0.03)
  }

  test("greedy and truncated samplers use raw confidence, including the cutoff itself") {
    val logits = Array(0f, 0f)
    for params <- Seq(SamplingParams.Greedy, SamplingParams(topK = 1), SamplingParams(topP = 0.1f)) do
      val sampler = Sampler(params.copy(seed = Some(17)))
      assertEquals(SpeculativeGenerator.proposal(logits, sampler, 0.51), None)
      assertEquals(SpeculativeGenerator.proposal(logits, sampler, 0.5).map(_._1), Some(0))
  }

  test("a draft just short of certainty is refused at a confidence of one") {
    val logits = Array.fill(65537)(-40f)
    logits(0) = 0f
    val sampler = Sampler(SamplingParams.Greedy)
    for row <- Seq(logits, Array(0f, -40f), Array(0f, -1000f)) do
      assertEquals(SpeculativeGenerator.proposal(row, sampler, 1.0), None)
    assertEquals(SpeculativeGenerator.proposal(Array(Float.NegativeInfinity, 0f), sampler, 1.0).map(_._1), Some(1))
  }

  test("an identical draft keeps a sampled runner-up at the last available position") {
    val path = ModelStore.resolve("qwen3:0.6b").toOption
    assume(path.isDefined, "qwen3:0.6b is not available locally")
    Using.resource(GgufFile.open(path.get)) { file =>
      val model  = Transformer(CpuBackend(), file, maxBatch = 8)
      val prompt = Tokenizer.fromGguf(file).encode("January, February, March,")
      val target = model.newSession(prompt.length + 8)
      val logits = target.eval(Input.tokens(prompt))
      val params = SamplingParams(temperature = 0.961845f, topK = 2, topP = 1f, seed = Some(2048))
      val plain  = Sampler(params)
      val q      = plain.distribution(logits)
      val runner = q.tokens(1)
      assert(Sampler.probability(logits, q.tokens.head) > 0.7 && Sampler.probability(logits, runner) < 0.7)
      assertEquals(plain.draw(q), runner)
      assertEquals(plain.draw(q), q.tokens.head) // What a mistaken redraw would return.
      // Bound generation by token limit and target context, then let a shorter
      // proposer supply the first draw while the target finishes the other six.
      for (targetRoom, draftRoom, limit, confidence, drafted) <- Seq((8, 8, 1, 0.7, 1), (1, 8, 7, 0.7, 1),
          (8, 1, 7, 0.7, 1), (8, 8, 1, 1.0, 0)) do
        val main = model.newSession(prompt.length + targetRoom)
        val draft = model.newSession(prompt.length + draftRoom)
        val stats  = SpeculativeGenerator.Stats()
        val tokens = SpeculativeGenerator.tokens(main, draft, prompt, Sampler(params), limit, Set.empty, 7, confidence, stats)
        val result = tokens.toList
        assertEquals(result.length, limit.min(targetRoom))
        assertEquals(result.head, runner)
        assertEquals((stats.drafted, stats.accepted), (drafted, drafted))
    }
  }
