package scallama

import scallama.backend.{Backend, ExpertLoad, HostMemory, KvCacheType, KvPages, MemoryFault, PageAllocation, Preparing}
import scallama.audio.{AudioInput, Lfm3Voice}
import scallama.vision.ImageInput
import scallama.cuda.CudaError
import scallama.gguf.GgufFile
import scallama.model.{Architecture, Assisting, DenseRequest, DeviceNeeds, GemmaAssistantConfig, ModelConfig, ModelStore, NextToken, PredictionLayer, SessionCache, SourceId, Transformer}
import scallama.tokenizer.Tokenizer
import java.nio.file.Path
import scala.util.{Try, Using}
import scala.util.control.NonFatal

private object LoadParts:
  final case class Assistant(file: GgufFile, config: GemmaAssistantConfig):
    def load(model: Transformer, parallel: Int): Assisting[model.type] =
      component("assistant")(Assisting[model.type](model, file, config, parallel))

  final case class Paired[M <: Transformer & Singleton](assistant: Option[Assisting[M]], context: Int)
  final case class Running(scheduler: Scheduler, experts: Option[String], recovery: DecoderRecovery)

  /** A batch next to an image always leaves room for this many sequences.
    * The largest size an image may have then does not change with every small `parallel`.
    */
  private val FewSequences = 8

  def contextSize(config: ModelConfig, modelName: String, options: EngineOptions): Int =
    val wanted =
      if !options.contextAsFits then options.contextSize
      else if config.architecture.textEncoder then ModelStore.encoderContext(modelName).getOrElse(config.trainedContext)
      else config.automaticContext
    wanted.min(config.trainedContext)

  /** The rows in a pass for a model of experts, where a card holds the model with room to spare.
    * Passes of 2,048 rows read a long prompt 3 to 9 % faster than passes of 1,024 rows
    * (Qwen3 30B and Qwen4 on an RTX 4090; a dense model gains nothing).
    * They keep up to 290 MiB more memory on the card: activations, a cache laid out for the
    * larger pass, and scratch.
    */
  val LargerPass: Int = 2 * Transformer.DefaultBatch

  /** The bytes of all weights of `gguf`, its experts included, of what a pass of `rows` computes in,
    * and of the cache of `slots` sequences at `context`.
    */
  private def whole(gguf: GgufFile, config: ModelConfig, rows: Int, context: Int, slots: Int, rowBytes: Int => Long): Long =
    val needs   = DeviceNeeds(gguf, None, config, rows, context, rowBytes)
    val blocks  = config.attention.indices.map(i => s"blk.$i.")
    val experts = gguf.tensors.values.filter(t => t.name.contains("_exps") && blocks.exists(t.name.startsWith)).map(DeviceNeeds.expertsOnDevice(gguf)).sum
    needs.weights + experts + needs.scratch + needs.cache(context, slots)

  /** The bytes a model of experts still needs on the device with passes of `LargerPass` rows:
    * the model, the cache of `slots` sequences at `context`, their recurrent `state`, and the
    * bytes `drafting` adds for it. The result is None for a model without experts.
    * An encoder is not in it: an encoder that cannot free its memory for the experts is already
    * on the device before this is asked (`Engine.serveDecoder`).
    * The backend adds the scratch that grows later (`Backend.spares`).
    */
  def largerPassNeeds(gguf: GgufFile, config: ModelConfig, context: Int, slots: Int, rowBytes: Int => Long, state: Long, drafting: => Long): Option[Long] =
    Option.when(config.experts.nonEmpty && config.causal && !config.architecture.textEncoder) {
      whole(gguf, config, LargerPass, context, slots, rowBytes) + DeviceNeeds.longPass(config, LargerPass) + state + drafting
    }

  /** `LargerPass` where `backend` has room to spare for a model with passes of `LargerPass` rows, else the default. */
  def passRows(backend: Backend, gguf: GgufFile, config: ModelConfig, context: Int, slots: Int, rowBytes: Int => Long, drafting: => Long): Int =
    val state = stateBytes(backend, config, context, slots)
    if largerPassNeeds(gguf, config, context, slots, rowBytes, state, drafting).exists(backend.spares) then LargerPass else Transformer.DefaultBatch

  /** The processor's products for a split model's vision tower. They are written against the
    * vector module, so a JVM without the module is started again with it before they are made.
    * A first start of gemma3:27b split on an RTX A4000 failed there with `NoClassDefFoundError`.
    */
  def visionProducts(tensors: Iterable[scallama.gguf.TensorInfo], width: Int): scallama.cpu.DenseProducts =
    VectorModule.demand(VectorModule.Place.ProcessorLayers, "this model's vision encoder")
    scallama.cpu.DenseProducts.mapped(tensors, width)

  def withVision(backend: Backend, input: Option[ImageInput])(serve: (=> Option[scallama.vision.ImageEncoder]) => Unit): Unit =
    def build(device: Backend) = input.map(i => component("vision encoder")(i.encoder(device)))
    input match
      case Some(g: scallama.vision.Gemma3Vision) if backend.splitting =>
        val team = visionProducts(g.file.tensors.values, g.width.max(Sizes.rgbSize(g.patch, g.patch)))
        Using.resource(scallama.backend.CpuBackend(products = Some(team))) { cpu =>
          // Allocate buffers and vectors before the decoder measures the live heap for host KV.
          val tower = build(cpu)
          serve(tower)
        }
      case _ => serve(build(backend))

  /** The image input in `file` for the model in `text`, if the model's family supports that kind of image input. */
  def vision(file: GgufFile, text: GgufFile, options: EngineOptions): Option[ImageInput] =
    val kinds = ImageInput.kinds(text.get[String]("general.architecture").getOrElse(""))
    if !ImageInput.kindOf(file).forall(kinds) then None
    else ImageInput.open(file, Transformer.DefaultBatch - Math.max(options.parallel, FewSequences), Math.min(options.imageTokens, SourceId.MaxRows), options.imageMinTokens)

  /** Checks the same media and layout as a load, for a caller that has a model reference but no engine.
    * Only the one-slot choice matters to the notice for an idle draft.
    */
  def oneSlotPages(ref: String, options: EngineOptions): Boolean =
    options.prefixSharing.contains(true) && ModelStore.resolve(ref).toOption.exists { path =>
      Using.resource(GgufFile.open(path)) { target =>
        def media(file: GgufFile) = vision(file, target, options).nonEmpty || AudioInput.open(file).nonEmpty || Lfm3Voice.open(file).nonEmpty
        def hasMedia = options.projector.map(Path.of(_)).orElse(ModelStore.projector(ref))
          .fold(media(target))(projector => Using.resource(GgufFile.open(projector))(media))
        PrefixSharing.choose(options, ModelConfig.fromGguf(target), hasMedia).active
      }
    }

  /** Validate the candidate once while both files are open, before choosing the target layout. */
  final class Decoder(draftGguf: Option[GgufFile], gguf: GgufFile, options: EngineOptions, config: ModelConfig):
    // Whether the engine chose the draft or assistant by itself: then nothing of it may fail the load.
    val unasked = options.draftModel.isEmpty && options.assistantModel.isEmpty
    // A model that is named as the draft model drafts on its own. So does the decoder of a
    // model's package that is an ordinary model (`PairedDecoder.Draft`). A Gemma 4 assistant
    // reads its target.
    private val ordinaryDraft = draftGguf.filter { file =>
      def ordinary = !options.assistantModel.exists(_ != "auto") && !file.get[String]("general.architecture").contains("gemma4-assistant")
      options.draftModel.isDefined || (ordinary && (!unasked || Try(!config.remembers && !ModelConfig.fromGguf(file).remembers).getOrElse(false)))
    }
    require(ordinaryDraft.isEmpty || options.parallel == 1, "a draft model drafts for one sequence at a time; use parallel = 1")
    require(!ordinaryDraft.exists(_.get[String]("general.architecture").contains("gemma4-assistant")),
      "a Gemma 4 native assistant reads the target's states and KV; load it with --assistant")
    private def checkedDraft(f: GgufFile): GgufFile =
      // Omit an automatic partner before it can change the target's layout.
      require(config.architecture != Architecture.Flint || options.exact || options.device == Device.Cpu, FlintDraft)
      val small = ModelConfig.fromGguf(f)
      require(small.vocabSize == config.vocabSize && f.get[Int]("tokenizer.ggml.eos_token_id").forall(_ == gguf[Int]("tokenizer.ggml.eos_token_id")),
        "the draft model must use the same vocabulary and EOS as the main model")
      // A draft writes token IDs in the target's vocabulary, and the target's tokenizer reads
      // them. The draft's own tokenizer arrays are never read, so only the weight geometry and
      // any end-of-text ID it carries are checked. A weights-only file is the same case.
      f

    // Failure to load an automatic partner leaves the target available on its own.
    private def checked[A](attempt: Try[A]): Option[A] = attempt match
      case scala.util.Success(value) => Some(value)
      case scala.util.Failure(_) if unasked => None
      case scala.util.Failure(error) => throw error

    private val compatible = ordinaryDraft.map(f => Try(checkedDraft(f)))
    val standalone = compatible.flatMap(checked)
    private val assistantTried = draftGguf.filter(_ => ordinaryDraft.isEmpty).map { file =>
      Try(Assistant(file, GemmaAssistantConfig.fromGguf(file, gguf)))
    }
    val assistant = assistantTried.flatMap(checked)
    val invalid = compatible.orElse(assistantTried).flatMap(_.failed.toOption.map(Messages.text))
    require(standalone.isEmpty || (!config.remembers && !standalone.exists(ModelConfig.fromGguf(_).remembers)), "speculative decoding needs models that can go back to any position; models with a recurrent memory, such as Qwen3.5 and LFM3, cannot")
    def usable: Boolean = standalone.nonEmpty || assistant.nonEmpty
    private val requested = options.assistantModel.contains("auto") && draftGguf.isEmpty
    /** Whether the prediction layer of a Qwen4 is loaded: only an explicit request loads it. */
    private val predictsQwen4 = requested && NextToken.present(gguf)
    /** Whether a dense Qwen's prediction layer is loaded where there is room (`ahead`). The engine
      * also loads it by itself for a model that writes.
      */
    private def wantsAhead(sharing: Boolean): Boolean = draftGguf.isEmpty && PredictionLayer.present(gguf) &&
      (requested || config.decision.isEmpty && config.pooling.isEmpty && Speculation.takesPaired(options, sharing, together = true))
    /** Whether the card may have to multiply by the matrices of the model's own prediction layer. */
    def predicts(sharing: Boolean): Boolean = predictsQwen4 || wantsAhead(sharing)

    /** The bytes of what drafts next to a model of experts: a draft model with its cache of
      * `context` positions, an assistant (which reads the target's cache), or the prediction
      * layer of a Qwen4 with a cache of its own.
      */
    def bytes(context: Int, rowBytes: Int => Long): Long =
      standalone.map(file => whole(file, ModelConfig.fromGguf(file), Transformer.DefaultBatch, context, 1, rowBytes))
        .orElse(assistant.map(_.file.tensors.values.map(DeviceNeeds.onDevice).sum))
        .orElse(Option.when(predictsQwen4)(NextToken.bytes(gguf, config, context, rowBytes))).getOrElse(0L)

    /** Qwen4 can spend part of the automatic context on the projector, resident experts and a
      * prediction block. The engine uses the same attention measurements as for an explicit
      * request at the resulting length. Product trials still come before that allocation. A
      * split decoder needs both trials before it measures a whole pass. Only a shortage during
      * the remaining trials can be helped by unloading a partner.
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

    /** The extra prediction layer. It may shorten an automatic context so that both caches fit
      * next to its weights.
      */
    def prediction(model: Transformer, targetReserved: Long, limit: Int, sharing: Boolean)(
        use: Using.Manager): Option[NextToken[model.backend.type]] =
      Option.when(predictsQwen4) {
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
            // Both caches below pay for whole pages at the chosen length. The target's index
            // counts there too, so give back its growth reservation along with the KV reservation.
            val room = backend.residentKvRoom(targetReserved, 0, Nil)
            bytes => room.exists(_ >= bytes)

        def cache(bytes: Long) = 2 * backend.allocationBytes(bytes / 2)
        def target(n: Int) = cache(model.cacheBytes(n)) + backend.recurrentBytes(config.statePlanes(n), 1)
        def both(n: Int): Long =
          val head = backend.kvCacheBytes(n, Seq(shape.kvHeads * shape.headDim))
          val index = backend.recurrentBytes(NextToken.index(config, n).toSeq.flatMap(_.devicePlanes(1)), 1)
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

    /** The prediction layer in the file of a dense Qwen. The engine loads it by itself for a
      * model that writes, where the layout allows it and a quarter of the free memory holds it.
      * When it is asked for, it has to load. Sequences grow later into what is free, and where
      * that is not enough, they get the layer's memory too.
      */
    def ahead(model: Transformer, context: Int, sharing: Boolean, alone: Boolean): Ahead[model.type] =
      val backend = model.backend
      if alone || !wantsAhead(sharing) then Ahead(None, None)
      else
        val reason = Speculation.layoutBlocker(options, sharing, together = true)
          .orElse(Option.when(backend.deviceMemory.isEmpty || backend.splitting)("the prediction layer needs the whole model on a CUDA card"))
          .orElse(Option.when(backend.kvFormat == KvCacheType.Q8)(Quantized))
          .orElse(PredictionLayer.bytes(backend, gguf, config, context) match
            case None => Some(PredictionLayer.Unread)
            case Some(bytes) => Option.unless(Speculation.fits(bytes, backend.deviceMemory.map(_.free)))(Short))
        reason match
          case None => Ahead(Some(partner(!requested)(component("prediction layer") {
            val layer = PredictionLayer[model.type](model, context)
            layer.rehearse()
            backend.onKvShortage(layer.giveBack, last = true)
            layer
          })), None)
          case Some(why) => if requested then throw IllegalArgumentException(why) else Ahead(None, reason)

    def drafting(file: Option[GgufFile], layout: PrefixSharing, alone: => PrefixSharing, plain: EngineOptions): DenseRequest.Drafting =
      import DenseRequest.Proposer
      val limit = options.splitDraftWidth
      val native = options.targetNativeKv
      val proposer = file.fold[Proposer](Proposer.CUDA) { _ =>
        Proposer.Compare(reusePlain = layout.active == alone.active &&
          options.stableText(config, layout.active) == plain.stableText(config, alone.active))
      }
      DenseRequest.Drafting(proposer, limit, native)

    /** Reads how much memory is free and reserves the caches of the slots. This comes before the
      * trials and before the other parts are loaded.
      */
    def reserveSlots(model: Transformer, contextSize: Int, limit: Option[Int], sharing: Boolean): Slots =
      Slots(model, contextSize, limit, sharing)

    /** What the slots have reserved. `resize` changes it when the loaded parts have taken their
      * share of memory and the final context is known.
      */
    final class Slots private[Decoder] (model: Transformer, contextSize: Int, limit: Option[Int], sharing: Boolean):
      private val backend = model.backend
      private val parallel = options.parallel
      private val maximum = limit.getOrElse(contextSize)
      private val free = backend.admitting(backend.deviceMemory).map(_.free)
      val pages = Option.when(sharing) {
        val bytes = model.placement.fold(backend.kvCacheBytes(KvPages.BlockSize, config.kvWidths.toIndexedSeq))(_ => model.cacheBytes(KvPages.BlockSize))
        backend.pageAllocation(bytes)
      }
      val pageBytes = model.cacheBytes(KvPages.BlockSize)
      // A cache in one piece can join the pool where nothing else takes memory for a sequence.
      private val whole = !config.wholeText && !config.remembers && !options.pastContext && options.draftModel.isEmpty
      private def pooled(room: Long) = pages match
        case Some(allocation) => SlotPool.within(room, allocation, parallel, maximum)
        case None => SlotPool.whole(room, pageBytes, parallel, maximum)(n => Math.ceilDiv(model.cacheBytes(n), pageBytes))
      private val pool = free.filter(_ => SlotPool.chosen(model.placement.isEmpty && config.experts.isEmpty &&
        parallel > 1 && (sharing || whole))).flatMap(bytes => pooled(SlotFit.room(bytes)))
      val ordinary = if config.wholeText && model.placement.isEmpty then contextSize else
        Engine.slotContext(model.placement.fold(maximum)(p => maximum.min(p.context)), options, free, model.cacheBytes, pages, pool)
      model.placement.foreach(p => DenseLoading.selected(p.count, ordinary))
      private val initial = model.firstPositions
      private val kv = Engine.cacheBudget(ordinary, parallel, free, model.cacheBytes, pages, grows = backend.growsKv, first = initial)
      val state = config.statePlanes(ordinary, ordinary.min(initial))
      private val later = laterState(model, ordinary, parallel, initial)
      def reserved: Long = kv.reserved + later
      backend.reserve(reserved, kv.lending + later)

      // A memory reading can make the encoders release their workspaces. Ask only for a pool.
      def beforeParts: Option[Long] = pool.flatMap(_ => backend.admitting(backend.deviceMemory)).map(_.free)
      def shared(before: Option[Long]): Option[SlotPool] =
        val parts = before.flatMap(n => backend.admitting(backend.deviceMemory).map(n - _.free)).getOrElse(0L)
        pool.map(first => free.flatMap(bytes => pooled(SlotFit.room(bytes, parts))).getOrElse(first))

      def withExperts(draft: Option[Draft]): Int =
        if options.contextAsFits then residentContext(model, ordinary, parallel, pages, kv, draft, state, resident = predicts(sharing))
        else ordinary

      def resize(each: Int, draft: Option[Draft]): Reservation =
        val atEach = Reservation(ordinary, initial, kv).resize(model, parallel, free, pages)(each, initial)
        val first = slotFirst(model, atEach.kv, draft, each, sharing, initial)
        atEach.resize(model, parallel, free, pages)(each, first)

    def propose(model: Transformer, leftOut: Option[String], context: Int, tokenizer: Tokenizer)(use: Using.Manager): Standalone =
      val excluded = leftOut.orElse(invalid)
        .orElse(Option.when(model.placement.nonEmpty && unasked && assistant.nonEmpty)("the native assistant needs the target KV on the card"))
        .orElse(declined(model.backend))
      if leftOut.isEmpty && unasked && standalone.isDefined && model.placement.nonEmpty then
        excluded.foreach(why => throw WithoutPartner(IllegalArgumentException(why)))
      loadDraft(excluded, model, context, tokenizer)(use)

    private def loadDraft(excluded: Option[String], model: Transformer, context: Int, tokenizer: Tokenizer)(use: Using.Manager): Standalone =
      val limit = options.splitDraftWidth
      def register(session: Transformer#Session): Unit = use((() => session.release()): AutoCloseable): Unit
      standalone.filter(_ => excluded.isEmpty).fold(Standalone(None, excluded)) { file =>
        val small = partner(unasked, () => model.placement.foreach(_.draftShortage())) {
          val host = model.placement.flatMap(_.proposer)
          val loaded = component("draft model")(draft(host.getOrElse(model.backend), file, context, model.maxBatch.min(Transformer.DefaultBatch), register))
          model.placement.flatMap(_.draft).foreach(_.measure(loaded.session, tokenizer.bos.getOrElse(0)))
          if host.isEmpty then loaded else loaded.copy(reserved = 0, first = 0, cacheBytes = _ => 0)
        }
        for split <- model.placement; cost <- split.draft do
          split.confirmDraft(cost, model.newSession(context.min(Transformer.MaxLogitRows)))
          if unasked && cost.threshold(limit).isEmpty then
            throw WithoutPartner(IllegalArgumentException("even full draft acceptance costs more than keeping the target layers resident"))
        Standalone(Some(small), None)
      }

    def declined(backend: Backend): Option[String] =
      draftGguf.filter(_ => unasked && usable).flatMap { file =>
        if backend.kvFormat == KvCacheType.Q8 then Some(Quantized)
        else Option.unless(Speculation.fits(file.byteSize, backend.deviceMemory.map(_.free)))(Short)
      }

  private val Quantized = "the engine selected 8-bit KV for the context"
  private val Short     = "too little free device memory for the decoder"

  /** A prediction layer that was loaded, or why the engine left it out. */
  final case class Ahead[M <: Transformer & Singleton](layer: Option[PredictionLayer[M]], leftOut: Option[String])

  final case class Draft(session: Transformer#Session, reserved: Long, first: Long, cacheBytes: Int => Long):
    def growth(context: Int): Long = (cacheBytes(context.min(session.contextSize)) - first).max(0L)

  val FlintDraft = "Fast CUDA needs 16-bit inputs for Flint and cannot share kernels with a separate draft. To use --draft on CUDA, select --exact."
  val RoutedDraft = "Cannot place a routed draft on CUDA beside a split target because its expert memory is allocated during requests. Use SCALLAMA_DENSE_DRAFT_DEVICE=cpu."

  def draft(backend: Backend, file: GgufFile, each: Int, batch: Int, register: Transformer#Session => Unit = _ => ()): Draft =
    // The kernels of a card are compiled with the soft cap of the model the backend was opened
    // for. A second model on the card has to cap its attention scores in the same way. This is
    // checked before the draft loads.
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

  /** Bytes the first sequence's cache begins with. Shared pages reserve every sequence whole (`Engine.cacheBudget`). */
  private def firstCache(model: Transformer, context: Int, pages: Option[PageAllocation]): Long =
    if pages.nonEmpty then 0L else model.cacheBytes(context.min(model.firstPositions))

  /** Loads an image encoder while the first sequence, which comes after it, counts as reserved.
    * The encoder stays on the device only where that sequence and every expert fit next to it.
    */
  def beforeFirst[A](model: Transformer, context: Int, pages: Option[PageAllocation], state: Seq[Long])(encoder: => A): A =
    val first = firstCache(model, context, pages) + model.backend.recurrentBytes(state, 1)
    model.backend.reserve(first)
    try encoder finally model.backend.reserve(-first)

  /** Room for resident experts after trials, decoder weights and media have loaded. */
  def residentContext(model: Transformer, ordinary: Int, slots: Int, pages: Option[PageAllocation],
      kv: Engine.CacheBudget, draft: Option[Draft], state: Seq[Long], resident: Boolean = false): Int =
    val first = firstCache(model, ordinary, pages)
    val room = model.backend.residentKvRoom(kv.reserved + draft.fold(0L)(_.reserved), first, state)
    // A model whose attention chooses blocks takes by itself a part of the million positions
    // named in its file. Where all its experts fit, it takes as many positions as fit next to
    // them. Its indexer keeps more of every sequence the longer the context: the budget holds
    // every slot's state at `ordinary`, and a shorter context gives some of it back.
    val config = model.config
    val limit = if config.experts.nonEmpty then config.trainedContext.max(ordinary) else ordinary
    def growth(n: Int) = draft.fold(0L)(_.growth(n)) + stateGrowth(model, ordinary, n, slots)
    // Without a device, no room can be won for experts: such a model takes all the context it was trained for.
    val alone = if model.backend.deviceMemory.isEmpty && config.indexer.isEmpty then limit else ordinary
    // With a partial pool, a longer context costs experts nothing until it is used (`ExpertLending`).
    // So every slot may have what all slots can have at once, and none is refused later for
    // memory. The longer passes that fetch experts take their rows first (`experts`).
    // The first estimate counts KV alone. Marks or a separate index can leave less for it.
    val least = if config.nemo.isDefined || config.lightning.isDefined then ordinary.min(SessionCache.First) else ordinary
    lazy val lent = model.backend.lentKvRoom(kv.reserved + draft.fold(0L)(_.reserved), first, state).map(_ - model.longerPassBytes)
      .map(Engine.residentContext(limit, slots, _, model.cacheBytes, pages, growth, fallback = least).max(least))
    def shared = lent.getOrElse(alone)
    // Experts that all fit free their memory like those of a partial pool where the backend
    // lends, so they shorten no context either. A card of 24 GB took 11,072 positions for
    // qwen3:30b where one of 16 GB took 32,896. Only what needs every expert where it is
    // (`resident`: a prediction block) has the context that leaves them there.
    val whole = room.map(Engine.residentContext(limit, slots, _, model.cacheBytes, pages, growth, fallback = shared))
    whole.fold(shared)(fitting => if resident then fitting else lent.fold(fitting)(fitting.max))

  /** A change in context or initial slot size changes the cache and the later slots' state together. */
  final case class Reservation(context: Int, first: Int, kv: Engine.CacheBudget):
    def resize(model: Transformer, parallel: Int, free: Option[Long], pages: Option[PageAllocation])(
        each: Int, newFirst: Int): Reservation =
      if each == context && newFirst == first then this
      else
        val sized = Engine.cacheBudget(each, parallel, free, model.cacheBytes, pages, grows = model.backend.growsKv, first = newFirst)
        val stateChange = laterState(model, each, parallel, newFirst) - laterState(model, context, parallel, first)
        model.backend.reserve(sized.reserved - kv.reserved + stateChange, sized.lending - kv.lending + stateChange)
        Reservation(each, newFirst, sized)

  /** The first cache size for the initial slot before experts are placed. It is small where
    * experts will borrow unused conversation memory, and `initial` elsewhere.
    */
  def slotFirst(model: Transformer, target: Engine.CacheBudget, draft: Option[Draft], context: Int, sharing: Boolean, initial: Int): Int =
    if sharing || model.placement.isDefined then initial
    else
      val slotState = model.backend.recurrentBytes(model.config.statePlanes(context, context.min(initial)), 1)
      val more = Math.addExact(target.more + slotState, draft.fold(0L)(d => d.growth(context) - d.reserved))
      if model.backend.expertsBorrow || (!model.backend.holdsExperts(more) && model.backend.canLendExperts(more)) then SessionCache.Small else initial

  private def stateBytes(backend: Backend, config: ModelConfig, context: Int, slots: Int): Long =
    backend.recurrentBytes(config.statePlanes(context), slots) + NemoMemory.reserve(backend, config, context, slots)

  /** Bytes the state of `slots` sequences takes beyond what it takes at a context of `ordinary`. */
  def stateGrowth(model: Transformer, ordinary: Int, context: Int, slots: Int): Long =
    def state(n: Int) = stateBytes(model.backend, model.config, n, slots)
    if context == ordinary then 0L else state(context) - state(ordinary)

  /** How many bytes the state of `slots` sequences takes at a context of `context`, beyond what
    * the first slot has of that state from the start.
    */
  def laterState(model: Transformer, context: Int, slots: Int, first: Int): Long =
    stateBytes(model.backend, model.config, context, slots) -
      model.backend.recurrentBytes(model.config.statePlanes(context, context.min(first)), 1)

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
      // Suppressed errors signal failed cleanup to DenseLoading. Report the first refusal here,
      // so that a second shortage can move the split.
      Console.err.println(s"Retrying dense slot allocation with ${model.maxPass} residual rows per prompt pass after ${error.getMessage}")
      allocate()

  final case class Standalone(draft: Option[Draft], leftOut: Option[String])

  enum ExpertPolicy:
    case Flexible, RequireRoom, Resident

  /** The scheduler already owns the first slot, and the draft has reserved its own growth.
    * The backend needs only the additional KV beyond those allocations and reservations.
    * Where not every expert fits next to them, the model takes its longer passes first.
    */
  def experts(model: Transformer, target: Reservation, first: Long, draft: Option[Draft], policy: ExpertPolicy): Option[ExpertLoad] =
    val more = Math.addExact(target.kv.more - first, draft.fold(0L)(d => d.growth(target.context) - d.reserved))
    val choice = component("resident experts") {
      if !model.backend.holdsExperts(more) then model.lengthenPasses()
      model.backend.prefetchAtLoad(more)
    }
    choice.foreach {
      case ExpertLoad.NoRoom(reason) if policy != ExpertPolicy.Flexible => throw IllegalArgumentException(reason)
      case ExpertLoad.Fill(_) => ()
      case _ if policy == ExpertPolicy.Resident => throw IllegalArgumentException("the Qwen4 prediction block would displace target experts")
      case _ => ()
    }
    choice

  def placementLine(choice: ExpertLoad, each: Int, context: Int, config: ModelConfig, grow: Boolean, bytes: => Long): String =
    // Both families report available host RAM before loading the weights.
    val line = if config.nemo.isDefined || config.lightning.isDefined then choice.line(each) else expertLine(choice, each, bytes)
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
    catch case error: CudaError if MemoryFault.allocationFailed(error) =>
      throw IllegalArgumentException(s"the $name does not fit in GPU memory. ${error.getMessage}", error)

  final class WithoutPartner(cause: Throwable, val boundary: Option[DenseLoading.Boundary] = None) extends RuntimeException(Messages.text(cause), cause)

  /** A partly loaded decoder may own weights in a shared slab or have registered experts.
    * Restart on a fresh backend so that none of that state follows the target into service.
    */
  def partner[A](automatic: Boolean, onShortage: () => Unit = () => ())(build: => A): A =
    try build
    catch
      case retry: VectorModule.Requirement if retry.again => throw retry
      case NonFatal(error) =>
        if !MemoryFault.canRecover(error) then throw error
        if DenseLoading.shortage(error) then
          try onShortage()
          catch case reopen: scallama.cuda.DenseBoundary.Reopen => throw reopen.initCause(error)
        if automatic then throw WithoutPartner(error) else throw error
