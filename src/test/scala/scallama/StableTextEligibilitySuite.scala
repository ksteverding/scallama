package scallama

import scallama.audio.PreparedAudio
import scallama.backend.KvCacheType
import scallama.model.{Architecture, AttentionShape, DecisionHead, DecisionKind, ExpertShape, Input, ModelConfig, Reading, SourceId}

class StableTextEligibilitySuite extends munit.FunSuite:
  private val layer = AttentionShape(4, 1, ModelConfig.Unlimited, 10000f, false)
  private val dense = ModelConfig(Architecture.Llama, 8, 16, 2, IArray(layer), 16, 128, 1e-5f, 1f, 1f, 1f, None)
  private val stable = EngineOptions(stableBatching = true)

  private def eligible(options: EngineOptions, config: ModelConfig = dense, media: Boolean = false): Boolean =
    options.stableText(config, PrefixSharing.choose(options, config, media).active)

  test("the engine and scheduler select stable text for private dense causal CUDA") {
    for slots <- Seq(1, 2) do assert(eligible(stable.copy(parallel = slots)))
    for options <- Seq(EngineOptions(), stable.copy(device = Device.Cpu), stable.copy(exact = true),
        stable.copy(kvCacheType = KvCacheType.Q8), stable.copy(prefixSharing = Some(true)),
        stable.copy(draftModel = Some("draft")), stable.copy(assistantModel = Some("auto"))) do
      assert(!eligible(options), clues(options))
    for config <- Seq(dense.copy(causal = false), dense.copy(experts = Some(ExpertShape(4, 2, 16))),
        dense.copy(conv = Some(3), recurrent = IArray(true))) do assert(!eligible(stable, config), clues(config))
  }

  test("an engine that stable batching does not cover says why, and one that was not asked says nothing") {
    assertEquals(stable.stableUnmet(dense, false), Seq.empty)
    assertEquals(stable.stableUnmet(dense.copy(experts = Some(ExpertShape(4, 2, 16))), false), Seq("a model with experts"))
    assertEquals(EngineOptions(kvCacheType = KvCacheType.Q8).stableUnmet(dense, false), Seq.empty)
    assertEquals(stable.copy(kvCacheType = KvCacheType.Q8, draftModel = Some("draft")).stableUnmet(dense, false), Seq("a quantized KV cache", "a draft model"))
    assertEquals(stable.copy(assistantModel = Some("auto")).stableUnmet(dense, false), Seq("a decoder requested with --draft"))
    assertEquals(stable.copy(device = Device.Cpu).stableUnmet(dense.copy(experts = Some(ExpertShape(4, 2, 16))), true),
      Seq("the CPU backend", "shared KV pages", "a model with experts"))
  }

  test("parking past-context requests requires active shared pages, even before a slot has cut its history") {
    val options = EngineOptions(prefixSharing = Some(true), pastContext = true)
    assertEquals(options.parkingUnmet(dense, drafting = false, sharing = false), Seq("a text that goes on past its context"))
    assertEquals(options.parkingUnmet(dense, drafting = false, sharing = true), Seq.empty)
    assertEquals(options.copy(pastContext = false).parkingUnmet(dense, drafting = false, sharing = false), Seq.empty)
  }

  test("requested prefix sharing only disqualifies stable text when shared pages are active") {
    val requested = stable.copy(prefixSharing = Some(true))
    assert(PrefixSharing.choose(requested, dense, false).active)
    assert(!eligible(requested))
    for shape <- Seq(layer.copy(window = 16), layer.copy(borrowed = Some(0))) do
      assert(eligible(requested, dense.copy(attention = IArray(shape))))
    assert(eligible(requested, media = true))
  }

  test("shared pages follow the slot count and the requested behaviors only in automatic mode") {
    for
      slots <- Seq(1, 2)
      stable <- Seq(false, true)
      past <- Seq(false, true)
      requested <- Seq(None, Some(true), Some(false))
      format <- KvCacheType.values
    do
      val options = EngineOptions(parallel = slots, stableBatching = stable, pastContext = past, prefixSharing = requested, kvCacheType = format)
      val choice = PrefixSharing.choose(options, dense, false)
      assertEquals(choice.active, requested.getOrElse(slots > 1 && !stable && !past), clues(options))
      assertEquals(choice.unmet.nonEmpty, requested.isEmpty && !choice.active)
  }

  test("a bundled decoder takes precedence only when the engine chooses the pages") {
    val server = EngineOptions(parallel = 4)
    assert(PrefixSharing.choose(server, dense, false, pairs = false).active)
    val paired = PrefixSharing.choose(server, dense, false, pairs = true)
    assertEquals(paired.unmet, Seq("a decoder that came with the model"))
    assert(!paired.active)
    for reason <- Seq("too little free device memory for the decoder", "the engine selected 8-bit KV for the context (--kv-cache native keeps the decoder, with a shorter context)") do
      assertEquals(paired.afterLoad(Some(reason)).unmet, Seq(s"the bundled decoder needed a private cache and was then left out ($reason)"))
    assert(PrefixSharing.choose(server.copy(prefixSharing = Some(true)), dense, false, pairs = true).active)
    assertEquals(PrefixSharing.choose(server.copy(stableBatching = true), dense, false, pairs = true).unmet, Seq("stable batching"))
  }

  test("each model or run blocker prevents both automatic and requested pages") {
    val ordinary = EngineOptions(parallel = 2)
    val media = "a model with image input, sound input or voice output"
    val cases = Seq(
      (ordinary.copy(draftModel = Some("draft")), dense, false, "a draft model"),
      (ordinary.copy(assistantModel = Some("auto")), dense, false, "a decoder requested with --draft"),
      (ordinary, dense, true, media),
      (ordinary, dense.copy(causal = false), false, "noncausal attention"),
      (ordinary, dense.copy(conv = Some(3), recurrent = IArray(true)), false, "recurrent memory"),
      (ordinary, dense.copy(decision = Some(DecisionHead(DecisionKind.Kev, Map.empty))), false, "a decision head"),
      (ordinary, dense.copy(attention = IArray(layer.copy(window = 16))), false, "a finite attention window"),
      (ordinary, dense.copy(attention = IArray(layer.copy(borrowed = Some(0)))), false, "borrowed KV"),
    )
    for (options, config, hasMedia, reason) <- cases; requested <- Seq(None, Some(true), Some(false)) do
      val choice = PrefixSharing.choose(options.copy(prefixSharing = requested), config, hasMedia)
      assert(!choice.active, clues(reason, requested))
      assertEquals(choice.unmet, if requested.contains(false) then Nil else Seq(reason))
    val combined = dense.copy(causal = false, attention = IArray(layer.copy(window = 16), layer.copy(borrowed = Some(0))))
    val reasons = Seq("noncausal attention", "a finite attention window", "borrowed KV", media)
    assertEquals(PrefixSharing.choose(ordinary.copy(prefixSharing = Some(true)), combined, true).unmet, reasons)
    assertEquals(PrefixSharing.choose(ordinary, combined, true).unmet, reasons.take(1))
  }

  test("shared pages report lost full-pass prompt replay only where the ordinary schedule uses it") {
    val asked = EngineOptions(prefixSharing = Some(true), kvCacheType = KvCacheType.Native)
    assertEquals(asked.sharingLeavesOut(dense, sharing = true, cutsKv = true, speculating = false),
      Seq("prompt replay no longer uses full-pass boundaries"))
    for options <- Seq(asked.copy(parallel = 2), asked.copy(device = Device.Cpu), asked.copy(exact = true),
        asked.copy(kvCacheType = KvCacheType.Q8), asked.copy(stableBatching = true)) do
      assertEquals(options.sharingLeavesOut(dense, sharing = true, cutsKv = true, speculating = false), Seq.empty, clues(options))
    assertEquals(asked.sharingLeavesOut(dense, sharing = false, cutsKv = true, speculating = false), Seq.empty)
    assertEquals(asked.sharingLeavesOut(dense, sharing = true, cutsKv = true, speculating = true), Seq.empty)
  }

  test("shared pages report both context outcomes only where the ordinary session could go on") {
    val asked = EngineOptions(device = Device.Cpu, prefixSharing = Some(true), pastContext = true)
    assertEquals(asked.sharingLeavesOut(dense, sharing = true, cutsKv = true, speculating = false),
      Seq("prompts longer than the slot context are rejected, and generation stops at the limit"))
    assertEquals(asked.sharingLeavesOut(dense, sharing = false, cutsKv = true, speculating = false), Seq.empty)
    assertEquals(asked.sharingLeavesOut(dense, sharing = true, cutsKv = false, speculating = false), Seq.empty)
    assertEquals(asked.copy(pastContext = false).sharingLeavesOut(dense, sharing = true, cutsKv = true, speculating = false), Seq.empty)
    val multiAxis = dense.copy(ropeAxes = Some(Array(0, 1, 2)))
    assert(PrefixSharing.choose(asked, multiAxis, false).active)
    assertEquals(asked.sharingLeavesOut(multiAxis, sharing = true, cutsKv = true, speculating = false), Seq.empty)
  }

  test("media, constraints and speech on an eligible engine take the ordinary request schedule") {
    assert(eligible(stable, media = true))
    val tokens = Encoded(Input.tokens(Array(1, 2)), Nil)
    val source = SourceId(1, Reading.InOrder)
    val sound = Prepared.Sound(PreparedAudio(Array(0f), 1, "sample"), 0, 1)
    assert(tokens.ordinaryText(spoken = false, constrained = false))
    assert(!tokens.ordinaryText(spoken = true, constrained = false))
    assert(!tokens.ordinaryText(spoken = false, constrained = true))
    assert(!tokens.copy(sources = Seq(source -> sound)).ordinaryText(spoken = false, constrained = false))
    assert(!Encoded(Array(Input.row(source, 0)), Nil).ordinaryText(spoken = false, constrained = false))
  }

  test("only an unseeded generation step opts into the live singleton profile") {
    import scallama.backend.CpuBackend
    import scallama.model.{SlidingWindowFixture, Transformer}
    import scallama.sampling.SamplingParams
    import scallama.tokenizer.Tokenizer
    import java.util.concurrent.{LinkedBlockingQueue, TimeUnit}
    import java.util.concurrent.atomic.AtomicInteger
    import scala.util.Using

    SlidingWindowFixture.modelFile(51, everywhere = true, assistant = true) { file =>
      for stable <- Seq(false, true); sampling <- Seq(SamplingParams.Greedy, SamplingParams.Greedy.copy(seed = Some(42L)), SamplingParams()) do
        val steps = AtomicInteger()
        val cpu = new CpuBackend():
          override private[scallama] def unseededStep[A](body: => A): A =
            steps.incrementAndGet()
            body
        Using.resource(cpu) { backend =>
          val model = Transformer(backend, file, maxBatch = 4)
          val metrics = Metrics()
          val inbox = LinkedBlockingQueue[Command]()
          val request = CompletionRequest(Prompt.Raw(""), sampling, maxTokens = 6, pastEnd = true)
          val job = Job(request, Encoded(Input.tokens(Array(1)), Nil), _ => (), metrics, Tokenizer.fromGguf(file))
          inbox.put(Command.Generate(job))
          job.result.orTimeout(10, TimeUnit.SECONDS).whenComplete((_, _) => inbox.put(Command.Shutdown))
          val options = EngineOptions(contextSize = 32, parallel = 1, stableBatching = stable, prefixSharing = Some(false))
          Scheduler(model, None, None, None, None, options, false, metrics, Set.empty, inbox).run()
          assert(job.result.join().exists(_.completionTokens == 6))
          assertEquals(steps.get(), if !stable && sampling.seed.isEmpty then 5 else 0)
        }
    }
  }
