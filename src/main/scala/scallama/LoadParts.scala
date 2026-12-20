package scallama

import scallama.backend.{Backend, ExpertLoad, HostMemory, KvCacheType, PageAllocation, Preparing}
import scallama.audio.{AudioInput, Lfm3Voice}
import scallama.vision.ImageInput
import scallama.cuda.CudaError
import scallama.gguf.GgufFile
import scallama.model.{Architecture, DeviceNeeds, GemmaAssistantConfig, ModelConfig, ModelStore, NextToken, SourceId, Transformer}
import scallama.tokenizer.Tokenizer
import java.nio.file.Path
import scala.util.{Try, Using}
import scala.util.control.NonFatal

private object LoadParts:
  type Assistant = (GgufFile, GemmaAssistantConfig)

  /** Sequences that room is always left for in a batch next to an image, so that the size an
    * image may have does not change with every small `parallel`.
    */
  private val FewSequences = 8

  def contextSize(config: ModelConfig, modelName: String, options: EngineOptions): Int =
    val wanted =
      if !options.contextAsFits then options.contextSize
      else if config.architecture.textEncoder then ModelStore.encoderContext(modelName).getOrElse(config.trainedContext)
      else config.automaticContext
    val context = wanted.min(config.trainedContext)
    context

  /** Rows of a pass for a model of experts where a card holds it with room to spare. Passes of
    * 2,048 rows read a long prompt about 14 % faster than of 1,024 (Qwen4 and Qwen3-Coder 30B on
    * an RTX 4090; a dense model gains nothing), and keep more: activations, a cache laid out for
    * the larger pass, and scratch that grows to twice as much (1.02 GB for Qwen4).
    */
  val LargerPass: Int = 2 * Transformer.DefaultBatch

  /** Bytes a model of experts needs of the device with passes of `LargerPass` rows: every
    * weight, an encoder's beside it, the activations and logits of a pass, the cache of `slots`
    * sequences at `context` and their recurrent `state`; none for a model without experts. The
    * scratch that grows later is the backend's to add (`Backend.spares`).
    */
  def largerPassNeeds(gguf: GgufFile, encoder: Option[GgufFile], config: ModelConfig, context: Int, slots: Int, rowBytes: Int => Long, state: Long): Option[Long] =
    Option.when(config.experts.nonEmpty && config.causal && !config.architecture.textEncoder) {
      val larger  = DeviceNeeds(gguf, encoder, config, LargerPass, context, rowBytes)
      val blocks  = config.attention.indices.map(i => s"blk.$i.")
      val experts = gguf.tensors.values.filter(t => t.name.contains("_exps") && blocks.exists(t.name.startsWith)).map(DeviceNeeds.expertsOnDevice(gguf)).sum
      larger.weights + experts + larger.scratch + larger.cache(context, slots) + state
    }

  /** `LargerPass` where `backend` holds the model so with room to spare, else the default. */
  def passRows(backend: Backend, gguf: GgufFile, encoder: Option[GgufFile], config: ModelConfig, context: Int, slots: Int, rowBytes: Int => Long): Int =
    val state = backend.recurrentBytes(config.statePlanes(context), slots)
    if largerPassNeeds(gguf, encoder, config, context, slots, rowBytes, state).exists(backend.spares) then LargerPass else Transformer.DefaultBatch

  /** The processor's products of a split's vision tower, which are written against the vector
    * module: a JVM without it is started again with it, before they are made (a first start of
    * gemma3:27b split on an RTX A4000 failed there with `NoClassDefFoundError`).
    */
  def visionProducts(tensors: Iterable[scallama.gguf.TensorInfo], width: Int): scallama.cpu.DenseProducts =
    VectorModule.demand(VectorModule.Place.ProcessorLayers, "this model's vision encoder")
    scallama.cpu.DenseProducts.mapped(tensors, width)

  def withVision(backend: Backend, input: Option[ImageInput])(serve: (=> Option[scallama.vision.ImageEncoder]) => Unit): Unit =
    def build(device: Backend) = input.map(i => component("vision encoder")(i.encoder(device)))
    input match
      case Some(g: scallama.vision.Gemma3Vision) if backend.splitting =>
        val team = visionProducts(g.file.tensors.values, g.width.max(3 * g.patch * g.patch))
        Using.resource(scallama.backend.CpuBackend(products = Some(team))) { cpu =>
          // Allocate buffers and vectors before the decoder samples the live heap for host KV.
          val tower = build(cpu)
          serve(tower)
        }
      case _ => serve(build(backend))

  def vision(file: GgufFile, options: EngineOptions): Option[ImageInput] =
    ImageInput.open(file, Transformer.DefaultBatch - Math.max(options.parallel, FewSequences), Math.min(options.imageTokens, SourceId.MaxRows), options.imageMinTokens)

  /** For a caller with a model reference but no engine, check the same media and layout
    * as a load. Only the one-slot choice matters to the notice for an idle draft.
    */
  def oneSlotPages(ref: String, options: EngineOptions): Boolean =
    options.prefixSharing.contains(true) && ModelStore.resolve(ref).toOption.exists { path =>
      Using.resource(GgufFile.open(path)) { target =>
        def media(file: GgufFile) = vision(file, options).nonEmpty || AudioInput.open(file).nonEmpty || Lfm3Voice.open(file).nonEmpty
        def hasMedia = options.projector.map(Path.of(_)).orElse(ModelStore.projector(ref))
          .fold(media(target))(projector => Using.resource(GgufFile.open(projector))(media))
        PrefixSharing.choose(options, ModelConfig.fromGguf(target), hasMedia).active
      }
    }

  /** Validate the candidate once while both files are open, before choosing the target layout. */
  final class Decoder(draftGguf: Option[GgufFile], gguf: GgufFile, options: EngineOptions, config: ModelConfig):
    // Whether the engine took what drafts by itself: then nothing of it may fail the load.
    val unasked = options.draftModel.isEmpty && options.assistantModel.isEmpty
    // A model that is named drafts on its own, and so does the decoder of a model's package
    // that is an ordinary model (`PairedDecoder.Draft`); a Gemma 4 assistant reads its target.
    private val ordinaryDraft = draftGguf.filter { file =>
      def ordinary = !options.assistantModel.exists(_ != "auto") && !file.get[String]("general.architecture").contains("gemma4-assistant")
      options.draftModel.isDefined || (ordinary && (!unasked || Try(!config.remembers && !ModelConfig.fromGguf(file).remembers).getOrElse(false)))
    }
    require(ordinaryDraft.isEmpty || options.parallel == 1, "a draft model drafts for one sequence at a time; use parallel = 1")
    require(!ordinaryDraft.exists(_.get[String]("general.architecture").contains("gemma4-assistant")),
      "a Gemma 4 native assistant reads the target's states and KV; load it with --assistant")
    private val compatible = ordinaryDraft.map { f => Try {
      // Omit an automatic partner before it can change the target's layout.
      require(config.architecture != Architecture.Flint || options.exact || options.device == Device.Cpu, FlintDraft)
      val small = ModelConfig.fromGguf(f)
      require(small.vocabSize == config.vocabSize && f.get[Int]("tokenizer.ggml.eos_token_id").forall(_ == gguf[Int]("tokenizer.ggml.eos_token_id")),
        "the draft model must use the same vocabulary and EOS as the main model")
      // A draft writes IDs in the target's vocabulary and the target's tokenizer reads them:
      // the draft's own tokenizer arrays are never read, so only the weight geometry and any
      // end-of-text ID it carries are checked. A weights-only file is the same case.
      f
    }}
    val standalone = compatible.flatMap(t => if unasked then t.toOption else Some(t.get))
    // An assistant that was named has to match its target. One the engine took by itself
    // (`EngineOptions.assistantAsComes`) is left out where it does not: the model runs as without.
    private val assistantTried = draftGguf.filter(_ => ordinaryDraft.isEmpty).map(f => f -> Try(GemmaAssistantConfig.fromGguf(f, gguf)))
    val assistant =
      if unasked then assistantTried.flatMap((f, config) => config.toOption.map(f -> _))
      else assistantTried.map((f, config) => f -> config.get)
    val invalid = compatible.flatMap(_.failed.toOption.map(Messages.text)).orElse(assistantTried.flatMap((_, attempt) => attempt.failed.toOption.map(Messages.text)))
    require(standalone.isEmpty || (!config.remembers && !standalone.exists(ModelConfig.fromGguf(_).remembers)), "speculative decoding needs models that can go back to any position; models with a recurrent memory, such as Qwen3.5 and LFM3, cannot")
    def usable: Boolean = standalone.nonEmpty || assistant.nonEmpty

    /** Qwen4 can spend part of the automatic context on the projector,
      * resident experts and a prediction block. Use the same attention
      * measurements as an explicit request for the resulting length.
      * Product trials still precede that allocation. A split decoder
      * needs both trials before it measures a whole pass. Only a shortage
      * during the remaining trials can be helped by unloading a partner.
      */
    def trials(model: Transformer, positions: Int): (Int, Boolean) => Unit =
      def timed[A](work: => A) = options.preparing.during(Preparing.Step.Trials)(work)
      if options.contextAsFits && config.indexer.isDefined && config.pooling.isEmpty && model.placement.isEmpty then
        val attention = timed(model.calibrateProducts(options.parallel, options.measuring))
        (length, automatic) =>
          // Give the trial operands back before the scheduler allocates the first slot.
          try timed(model.backend.passScratch(attention(length)))
          catch case NonFatal(error) if automatic && DenseLoading.shortage(error) => throw WithoutPartner(error)
      else
        def both() = timed(model.calibrate(options.parallel, positions, options.measuring))
        if config.pooling.isDefined then EncoderWorker.optional("product and attention trials")(model.backend.embeddingTrials(both()))
        else both()
        (_, _) => ()

    /** Only an explicit request can load the extra prediction layer or
      * shorten an automatic context to fit both caches beside its weights.
      */
    def prediction(model: Transformer, kv: Engine.CacheBudget, limit: Int, sharing: Boolean)(
        use: Using.Manager): Option[NextToken[model.backend.type]] =
      Option.when(options.assistantModel.contains("auto") && draftGguf.isEmpty && NextToken.present(gguf)) {
        Speculation.layoutBlocker(options, sharing, together = false).foreach(reason => throw IllegalArgumentException(reason))
        val backend = model.backend
        require(backend.deviceMemory.isDefined && !backend.splitting, "Qwen4 prediction needs a resident CUDA target")
        require(backend.kvFormat != KvCacheType.Q8, "Qwen4 prediction needs native KV")
        require(model.maxPass >= 2, "Qwen4 prediction needs room for two rows per pass")
        val shape = NextToken.attention(gguf, config)
        val message = "Qwen4 prediction needs room for resident weights and both caches"

        def allowance(): Long => Boolean =
          if config.experts.isEmpty then backend.spares
          else
            // Both caches below pay for whole pages at the chosen length.
            // Do not also charge padding for the initial target allocation.
            val room = backend.residentKvRoom(kv.reserved, 0, Nil)
            bytes => room.exists(_ >= bytes)

        def cache(bytes: Long) = 2 * backend.allocationBytes(bytes / 2)
        def target(n: Int) = cache(model.cacheBytes(n)) + backend.recurrentBytes(config.statePlanes(n), 1)
        def both(n: Int): Long =
          val head = backend.kvCacheBytes(n, Seq(shape.kvHeads * shape.headDim))
          val index = backend.recurrentBytes(config.indexMemory(n).toSeq.flatMap(_.devicePlanes(1)), 1)
          target(n) + cache(head) + index

        def fit(maximum: Int): Int =
          val room = allowance()
          def fits(n: Int) = room(both(n))
          val n = if options.contextAsFits then Engine.fittingContext(maximum, maximum)(fits) else maximum
          require(fits(n), s"$message ($n positions per slot)")
          n

        val head = component("prediction block")(use(model.predictor(limit, fit)))
        require(allowance()(target(head.context)), s"$message (${head.context} positions per slot)")
        head
      }

    def declined(backend: Backend): Option[String] =
      draftGguf.filter(_ => unasked && usable).flatMap { file =>
        if backend.kvFormat == KvCacheType.Q8 then Some("the engine selected 8-bit KV for the context")
        else Option.unless(Speculation.fits(file.byteSize, backend.deviceMemory.map(_.free)))("too little free device memory for the decoder")
      }

  final case class Draft(session: Transformer#Session, reserved: Long, first: Long, cacheBytes: Int => Long):
    def growth(context: Int): Long = (cacheBytes(context.min(session.contextSize)) - first).max(0L)

  val FlintDraft = "Fast CUDA needs 16-bit inputs for Flint and cannot share kernels with a separate draft. To use --draft on CUDA, select --exact."
  val RoutedDraft = "Cannot place a routed draft on CUDA beside a split target because its expert memory is allocated during requests. Use SCALLAMA_DENSE_DRAFT_DEVICE=cpu."

  def draft(backend: Backend, file: GgufFile, each: Int, batch: Int, register: Transformer#Session => Unit = _ => ()): Draft =
    // The kernels of a card are compiled with the soft cap of the model the backend was opened
    // for: a second model on it has to cap its attention scores alike. Said before it loads.
    val config = ModelConfig.fromGguf(file)
    require(!backend.splitting || config.experts.isEmpty, RoutedDraft)
    val cap = config.attentionSoftCap
    require(backend.capsScoresAt(cap), s"the draft model ${cap.fold("does not soft-cap its attention scores")(c => s"soft-caps its attention scores at $c")} and the main model does otherwise: the two cannot share the kernels of one card")
    val small = Transformer(backend, file, batch, positions = each)
    val session = if backend.splitting then small.newSession(each, paged = false, first = each, cuts = false, pages = false) else small.newSession(each)
    register(session)
    val first = small.cacheBytes(session.reservedPositions)
    val kv = Engine.cacheBudget(session.contextSize, 1, backend.deviceMemory.map(_.free), small.cacheBytes, allocated = first, grows = backend.growsKv)
    backend.reserve(kv.reserved)
    Draft(session, kv.reserved, first, small.cacheBytes)

  /** Room for resident experts after trials, decoder weights and media have loaded. */
  def residentContext(model: Transformer, ordinary: Int, slots: Int, pages: Option[PageAllocation],
      kv: Engine.CacheBudget, draft: Option[Draft], state: Seq[Long]): Int =
    val first = if pages.nonEmpty then 0L else model.cacheBytes(ordinary.min(model.firstPositions))
    val room = model.backend.residentKvRoom(kv.reserved + draft.fold(0L)(_.reserved), first, state)
    // A model whose attention chooses blocks takes by itself a part of the million positions its
    // file names; where all its experts fit, it takes as many as fit beside them. Its indexer
    // keeps more of every sequence the longer the context: the budget holds every slot's state
    // at `ordinary`, and a shorter context gives some of it back.
    val config = model.config
    val limit = if config.experts.nonEmpty then config.trainedContext.max(ordinary) else ordinary
    def growth(n: Int) = draft.fold(0L)(_.growth(n)) + stateGrowth(model, ordinary, n, slots)
    // Without a device there is no room to win for experts: such a model takes all it was trained for.
    val alone = if model.backend.deviceMemory.isEmpty && config.indexer.isEmpty then limit else ordinary
    room.fold(alone)(Engine.residentContext(limit, slots, _, model.cacheBytes, pages, growth, fallback = ordinary))

  /** The cache budget of `parallel` slots of `each` positions where the engine took another context
    * than `ordinary`, whose budget `kv` is; the backend's reservation follows it, and so does that of
    * the later slots' state.
    */
  def rebudget(model: Transformer, kv: Engine.CacheBudget, ordinary: Int, each: Int, parallel: Int, free: Option[Long], pages: Option[PageAllocation]): Engine.CacheBudget =
    if each == ordinary then kv
    else
      val sized = Engine.cacheBudget(each, parallel, free, model.cacheBytes, pages, grows = model.backend.growsKv, first = model.firstPositions)
      val stateChange = stateGrowth(model, ordinary, each, parallel - 1)
      model.backend.reserve(sized.reserved - kv.reserved + stateChange, sized.lending - kv.lending + stateChange)
      sized

  /** Bytes the state of `slots` sequences takes beyond what it takes at a context of `ordinary`. */
  def stateGrowth(model: Transformer, ordinary: Int, context: Int, slots: Int): Long =
    def state(n: Int) = model.backend.recurrentBytes(model.config.statePlanes(n), slots)
    if context == ordinary then 0L else state(context) - state(ordinary)

  def slots(model: Transformer, context: Int, parallel: Int, sharing: Boolean)(create: => model.Session): scala.collection.mutable.ArrayBuffer[model.Session] =
    def allocate() =
      model.placement.foreach(_.acquire(context, sharing))
      val count = if model.placement.isDefined then parallel else 1
      val slots = new scala.collection.mutable.ArrayBuffer[model.Session](count)
      try
        for _ <- 0 until count do
          slots += component(if slots.isEmpty then "first sequence slot" else "sequence slot")(create)
        slots
      catch case e @ (_: OutOfMemoryError | NonFatal(_)) =>
        try IdleHistories.release(slots, () => ())
        catch case cleanup @ (_: OutOfMemoryError | NonFatal(_)) => if cleanup ne e then e.addSuppressed(cleanup)
        throw e
    try allocate()
    catch case NonFatal(error) if DenseLoading.shortage(error) =>
      if !model.trimResidual() then throw error
      // Suppressed errors signal failed cleanup to DenseLoading. Report
      // the first refusal here so a second shortage can move the split.
      Console.err.println(s"Retrying dense slot allocation with ${model.maxPass} residual rows per prompt pass after ${error.getMessage}")
      allocate()

  final case class Standalone(draft: Option[Draft], leftOut: Option[String])

  def standalone(decoder: Decoder, excluded: Option[String], model: Transformer, context: Int, tokenizer: Tokenizer, limit: Int)(register: Transformer#Session => Unit): Standalone =
    decoder.standalone.filter(_ => excluded.isEmpty).fold(Standalone(None, excluded)) { file =>
      val small = partner(decoder.unasked, () => model.placement.foreach(_.draftShortage())) {
        val host = model.placement.flatMap(_.proposer)
        val loaded = component("draft model")(draft(host.getOrElse(model.backend), file, context, model.maxBatch.min(Transformer.DefaultBatch), register))
        model.placement.flatMap(_.draft).foreach(_.measure(loaded.session, tokenizer.bos.getOrElse(0)))
        if host.isEmpty then loaded else loaded.copy(reserved = 0, first = 0, cacheBytes = _ => 0)
      }
      for split <- model.placement; cost <- split.draft do
        split.confirmDraft(cost, model.newSession(context.min(Transformer.MaxLogitRows)))
        if decoder.unasked && cost.threshold(limit).isEmpty then
          throw WithoutPartner(IllegalArgumentException("even full draft acceptance costs more than keeping the target layers resident"))
      Standalone(Some(small), None)
    }

  /** The scheduler already owns the first slot, and the draft has reserved its own growth.
    * The backend needs only the additional KV beyond those allocations and reservations.
    */
  def experts(backend: Backend, target: Engine.CacheBudget, first: Long, draft: Option[Draft], context: Int, automatic: Boolean, predicting: Boolean): Option[ExpertLoad] =
    val more = Math.addExact(target.more - first, draft.fold(0L)(d => d.growth(context) - d.reserved))
    val choice = component("resident experts")(backend.prefetchAtLoad(more))
    choice.foreach {
      case ExpertLoad.NoRoom(reason) if automatic || predicting => throw IllegalArgumentException(reason)
      case ExpertLoad.Fill(_) => ()
      case _ if predicting => throw IllegalArgumentException("the Qwen4 prediction block would displace target experts")
      case _ => ()
    }
    choice

  def placementLine(choice: ExpertLoad, each: Int, context: Int, config: ModelConfig, grow: Boolean, bytes: => Long): String =
    val line = expertLine(choice, each, bytes)
    choice match
      case _ if grow && config.indexer.isEmpty && each < config.trainedContext =>
        s"$line. Use --context ${config.trainedContext} for the full model context."
      case ExpertLoad.Fill(_) if grow && each < context => s"$line. Use --context $context for a longer context."
      case _ => line

  def expertLine(choice: ExpertLoad, context: Int, fileBytes: => Long, hostRam: => Option[Long] = HostMemory.total): String =
    val ram = choice match
      case ExpertLoad.Fill(_) => None
      case _ => hostRam.filter(_ < fileBytes)
    choice.line(context) + ram.fold("")(bytes => f". Host RAM (${bytes / 1e9}%.1f GB) cannot hold the mapped model files (${fileBytes / 1e9}%.1f GB)")

  def component[A](name: String)(build: => A): A =
    try build
    catch case error: CudaError if error.outOfMemory =>
      throw IllegalArgumentException(s"the $name does not fit in GPU memory. ${error.getMessage}", error)

  final class WithoutPartner(cause: Throwable, val boundary: Option[DenseLoading.Boundary] = None) extends RuntimeException(Messages.text(cause), cause)

  /** A partly loaded decoder may own weights in a shared slab or have registered experts.
    * Restart on a fresh backend so none of that state follows the target into service.
    */
  def partner[A](automatic: Boolean, onShortage: () => Unit = () => ())(build: => A): A =
    try build
    catch
      case retry: VectorModule.Requirement if retry.again => throw retry
      case NonFatal(error) =>
        if error.getSuppressed.nonEmpty then throw error
        if DenseLoading.shortage(error) then
          try onShortage()
          catch case reopen: scallama.cuda.DenseBoundary.Reopen => throw reopen.initCause(error)
        if automatic then throw WithoutPartner(error) else throw error
