package scallama

import scallama.backend.KvCacheType

/** What the engine does about speculative decoding where the user named nothing: decided
  * from what a model says of itself and the options, without a device.
  */
class SpeculationSuite extends munit.FunSuite:
  private val gemma  = SpeculationFacts(paired = true, generates = true, remembers = false, bytes = 7L << 30)
  private val large  = gemma.copy(paired = false)
  private val asked  = EngineOptions(assistantAsComes = true)
  private val server = asked.copy(parallel = 4)

  test("a model that comes with an assistant uses it for one request at a time"):
    assertEquals(Speculation.choose(gemma, asked), Speculation.Assistant)
    assert(Speculation.takesPaired(asked))

  test("a caller who does not ask for the engine's choice has what it had"):
    assertEquals(Speculation.choose(gemma, EngineOptions()), Speculation.Plain)
    assert(!Speculation.takesPaired(EngineOptions()))
    assert(!EngineOptions().assistantAsComes)

  test("several requests together keep a draft model idle, which is worth saying"):
    assertEquals(Speculation.choose(gemma, server), Speculation.AssistantIdle)
    assert(!Speculation.takesPaired(server))

  test("an assistant that drafts for several requests at once is used by a server of several slots"):
    val assistant = gemma.copy(together = true)
    assertEquals(Speculation.choose(assistant, server), Speculation.Assistant)
    assertEquals(Speculation.choose(assistant, asked), Speculation.Assistant)
    assert(Speculation.takesPaired(server, together = true))
    assertEquals(Speculation.choose(assistant, EngineOptions(parallel = 4)), Speculation.Plain)

  test("what speculative decoding does not go with leaves the model alone, in silence"):
    val excluded = Seq(
      asked.copy(exact = true), asked.copy(kvCacheType = KvCacheType.Q8), asked.copy(prefixSharing = Some(true)), asked.copy(stableBatching = true),
      asked.copy(device = Device.Cpu),
    )
    for options <- excluded ++ excluded.map(_.copy(parallel = 4)) do
      assertEquals(Speculation.choose(gemma, options), Speculation.Plain, options)
      assertEquals(Speculation.choose(gemma.copy(together = true), options), Speculation.Plain, options)
      assert(!Speculation.takesPaired(options) && !Speculation.takesPaired(options, together = true), options)

  test("a user who named a draft or an assistant has chosen"):
    for options <- Seq(asked.copy(draftModel = Some("small")), asked.copy(assistantModel = Some("auto")), EngineOptions(assistantModel = Some("auto"))) do
      assertEquals(Speculation.choose(gemma, options), Speculation.Plain)
      assertEquals(Speculation.choose(large, options), Speculation.Plain)
      assert(!Speculation.takesPaired(options))

  test("automatic paired lookup and draft hints resume when shared pages are refused"):
    val requested = asked.copy(prefixSharing = Some(true))
    assert(!Speculation.takesPaired(requested, sharing = true, together = false))
    assert(Speculation.takesPaired(requested, sharing = false, together = false))
    assertEquals(Speculation.choose(gemma, requested, sharing = false), Speculation.Assistant)
    assertEquals(Speculation.choose(gemma, requested.copy(parallel = 2), sharing = false), Speculation.AssistantIdle)
    assertEquals(Speculation.choose(large, requested, sharing = true), Speculation.Plain)
    assertEquals(Speculation.choose(large, requested, sharing = false), Speculation.DraftHint)

  test("a known window permits a native assistant despite a request for pages"):
    model.SlidingWindowFixture.modelFile(42) { file =>
      val config = model.ModelConfig.fromGguf(file)
      val options = server.copy(prefixSharing = Some(true))
      assert(Speculation.takesPaired(options, together = true, config, hasMedia = false))
      assertEquals(Speculation.choose(gemma.copy(together = true), options, config, hasMedia = false), Speculation.Assistant)
      assertEquals(Speculation.choose(gemma, options, config, hasMedia = false), Speculation.AssistantIdle)
    }
    assertEquals(Speculation.choose(gemma, server, sharing = true), Speculation.AssistantIdle)

  test("one or several slots can use a measured win regardless of weight size"):
    assertEquals(Speculation.choose(large, asked), Speculation.DraftHint)
    assertEquals(Speculation.choose(large, asked.copy(exact = true)), Speculation.DraftHint)
    assertEquals(Speculation.choose(large.copy(bytes = 4L << 30), asked), Speculation.DraftHint)

    assertEquals(Speculation.choose(large.copy(bytes = (4L << 30) - 1), asked), Speculation.DraftHint)
    assertEquals(Speculation.choose(large, server), Speculation.DraftHint)

  test("no word where a draft model is excluded or would be noise"):
    assertEquals(Speculation.choose(large, EngineOptions()), Speculation.Plain)
    assertEquals(Speculation.choose(large, asked.copy(device = Device.Cpu)), Speculation.Plain)
    assertEquals(Speculation.choose(large.copy(remembers = true), asked), Speculation.Plain)
    assertEquals(Speculation.choose(large.copy(generates = false), asked), Speculation.Plain)
    assertEquals(Speculation.choose(large, asked.copy(prefixSharing = Some(true))), Speculation.Plain)
    assertEquals(Speculation.choose(large, asked.copy(stableBatching = true)), Speculation.Plain)
    // A model with an assistant of its own is not told of a draft model, whether or not the assistant is used.
    assertEquals(Speculation.choose(gemma, EngineOptions()), Speculation.Plain)

  test("the engine takes an assistant by itself only where the device has room to spare"):
    val assistant = 500L << 20
    assert(Speculation.fits(assistant, Some(4L << 30)))
    assert(Speculation.fits(assistant, Some(2000L << 20)))
    assert(!Speculation.fits(assistant, Some(1999L << 20)))
    assert(!Speculation.fits(assistant, None))

  test("the lines say what is the case and how to change it"):
    assertEquals(
      Messages.banner("gemma4:12b", "CUDA", 131072, asked = false, assisted = true),
      "gemma4:12b on CUDA, context of up to 131072 positions, taken as the conversation grows. The model's own drafter drafts ahead (--draft off does without). /help lists the commands; an empty line or Ctrl-D ends.",
    )
    assert(!Messages.banner("gemma4:12b", "CUDA", 131072, asked = false).contains("assistant"))
    val idle = Messages.assistantIdle("gemma4:12b", 4)
    assert(idle.contains("with 4 slots") && idle.contains("--draft on") && idle.contains("--parallel 1") && !idle.contains("\n"), idle)
    assertEquals(
      Messages.draftHint(Some("--draft qwen3:0.6b"), true, 0.15),
      "In bench, one active request with --draft qwen3:0.6b was 15.0% faster than with prompt lookup enabled. A separate draft needs memory for its weights and a cache per slot. This can shorten the context.",
    )
    assertEquals(
      Messages.draftHint(None, false, -0.2),
      "In bench, one active request with this draft was 20.0% slower than with plain steps. A separate draft needs memory for its weights and a cache per slot. This can shorten the context.",
    )
