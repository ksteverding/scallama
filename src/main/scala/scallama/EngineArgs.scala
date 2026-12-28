package scallama

import scallama.backend.KvCacheType

private object EngineArgs:
  // A single slot suffices for an interactive request or a decoder with a draft.
  inline val DefaultParallel = 1
  // The first device in CUDA's order.
  inline val DefaultGpu = 0
  // By default the assistant may propose any token, regardless of confidence.
  inline val DefaultAssistantConfidence = 0

  /** @param chosen whether the engine chooses the context when none is given; a command that
    *               measures has a fixed one
    */
  def apply(opts: Args, defaultParallel: Int, chosen: Boolean = true, speculating: Boolean = false, decoderParallel: Int = DefaultParallel): EngineOptions =
    // `--assistant off` leaves the assistant a model comes with unused.
    val assistant = Option.when(opts.flag(CliOption.Assistant))(opts.required(CliOption.Assistant)).filter(_ != "off")
    val atContextEnd = opts.get(CliOption.AtContextEnd).map(Messages.goesOn(_).fold(msg => throw UsageError(msg), identity))
    EngineOptions(
      device = opts.get(CliOption.Backend).fold(Device.default)(id => Device.parse(id).fold(msg => throw UsageError(msg), identity)),
      gpu = opts.int(CliOption.Gpu, DefaultGpu, least = 0),
      contextSize = opts.int(CliOption.Context, EngineOptions.DefaultContext, least = 1),
      contextAsFits = !opts.flag(CliOption.Context) && chosen,
      // One request at a time continues past its context; a server ends an answer there unless asked.
      pastContext = atContextEnd.fold(chosen && defaultParallel == 1)(_.goesOn),
      pagesOut = atContextEnd.flatMap(_.pagesOut),
      exact = opts.flag(CliOption.Exact),
      kvCacheType = if opts.flag(CliOption.KvCache) then KvCacheType.parse(opts.required(CliOption.KvCache)).fold(msg => throw UsageError(msg), identity) else KvCacheType.Auto,
      // Off unless asked: it changed what small models answered (research/stable-history-for-cache-reuse.md).
      stableHistory = opts.switch(CliOption.StableHistory).getOrElse(false),
      prefixSharing = opts.switch(CliOption.PrefixSharing),
      stableBatching = opts.flag(CliOption.StableBatching),
      parallel = opts.int(CliOption.Parallel, if opts.flag(CliOption.Draft) || assistant.isDefined then decoderParallel else defaultParallel, least = 1, most = model.Transformer.MaxLogitRows),
      draftModel = Option.when(opts.flag(CliOption.Draft))(opts.required(CliOption.Draft)),
      assistantModel = assistant,
      assistantAsComes = speculating && !opts.flag(CliOption.Assistant) && !opts.flag(CliOption.Draft),
      chooseSplitDraftWidth = !opts.flag(CliOption.DraftLength),
      chooseSplitDraftConfidence = !opts.flag(CliOption.DraftMinConfidence),
      draftLength = opts.int(CliOption.DraftLength, EngineOptions.DefaultDraftLength),
      draftMinConfidence = opts.double(CliOption.DraftMinConfidence, EngineOptions.DefaultDraftConfidence),
      assistantMinConfidence = opts.double(CliOption.DraftMinConfidence, DefaultAssistantConfidence),
      projector = opts.get(CliOption.Projector),
      ngramTable = opts.get(CliOption.NgramTable),
      imageTokens = opts.int(CliOption.ImageTokens, EngineOptions.DefaultImageTokens, least = 1),
    )

  def embedding(opts: Args): EngineOptions =
    val common = apply(opts, defaultParallel = EngineOptions.DefaultServerSlots)
    EngineOptions(device = common.device, gpu = common.gpu, exact = common.exact,
      parallel = common.parallel, contextAsFits = true, stableBatching = common.stableBatching)

  def bench(opts: Args): EngineOptions =
    apply(opts, defaultParallel = EngineOptions.DefaultServerSlots, chosen = false, decoderParallel = EngineOptions.DefaultServerSlots)

  def benchWorkload(opts: Args): Bench.Workload =
    val defaults = Bench.Workload()
    val widths = opts.get(CliOption.Requests).fold(defaults.requests) { list =>
      list.split(",", -1).toVector.map(_.trim.toIntOption.filter(_ > 0).getOrElse(
        throw UsageError(s"--requests needs a comma-separated list of positive counts, got '$list'"))).distinct
    }
    Bench.Workload(opts.int(CliOption.Tokens, defaults.tokens, least = 1), widths, opts.int(CliOption.Runs, defaults.runs, least = 1))
