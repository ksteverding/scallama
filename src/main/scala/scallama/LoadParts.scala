package scallama

import scallama.backend.{Backend, CpuBackend, KvCacheType, KvPages, MemoryFault, StartProgress}
import scallama.audio.{AudioInput, Lfm3Voice}
import scallama.cpu.DenseProducts
import scallama.vision.{Gemma3Vision, ImageEncoder, ImageInput}
import scallama.cuda.{CudaError, DenseBoundary}
import scallama.gguf.{GgufFile, TensorInfo}
import EngineLoader.DraftMode
import scallama.model.{Architecture, Assisting, DenseRequest, DeviceNeeds, DFlashConfig, DFlashDrafter, DraftModel, GemmaAssistantConfig, ModelConfig, ModelStore, NextToken, PredictionLayer, Proposer, SessionCache, SourceId, Transformer}
import scallama.tokenizer.Tokenizer
import java.nio.file.Path
import scala.util.{Failure, Success, Try, Using}
import scala.util.control.NonFatal
import scala.collection.mutable

private object LoadParts:
  import SlotMemory.{laterState, reserving, residentContext, slotFirst, stateBytes, Reservation}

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
  def visionProducts(tensors: Iterable[TensorInfo], width: Int): DenseProducts =
    VectorModule.demand(VectorModule.ComputePlace.ProcessorLayers, "this model's vision encoder")
    DenseProducts.mapped(tensors, width)

  def withVision(backend: Backend, input: Option[ImageInput])(serve: (=> Option[ImageEncoder]) => Unit): Unit =
    def build(device: Backend) = input.map(i => component("vision encoder")(i.encoder(device)))
    input match
      case Some(g: Gemma3Vision) if backend.splitting =>
        val team = visionProducts(g.file.tensors.values, g.width.max(Sizes.rgbSize(g.patch, g.patch)))
        Using.resource(CpuBackend(products = Some(team))) { cpu =>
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
    // Muse Glimmer's DFlash2 is no model of its own. It reads hidden states of its target and
    // drafts for all requests in the passes they share.
    private val blockFile = draftGguf.filter(_.get[String]("general.architecture").contains(Architecture.Dflash.id))
    private val blockTried = blockFile.map(file => Try(file -> DFlashConfig.from(file, gguf, config)))
    // A model that is named as the draft model drafts on its own. So does the decoder of a
    // model's package that is an ordinary model (`PairedDecoder.Draft`). A Gemma 4 assistant
    // reads its target.
    private val ordinaryDraft = draftGguf.filter { file =>
      def ordinary = !options.assistantModel.exists(_ != "auto") && !file.get[String]("general.architecture").contains("gemma4-assistant")
      blockFile.isEmpty && (options.draftModel.isDefined || (ordinary && (!unasked || Try(!config.remembers && !ModelConfig.fromGguf(file).remembers).getOrElse(false))))
    }
    require(!ordinaryDraft.exists(_.get[String]("general.architecture").contains("gemma4-assistant")),
      "a Gemma 4 native assistant reads the target's states and KV: it is no draft model of its own")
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
      case Success(value) => Some(value)
      case Failure(_) if unasked => None
      case Failure(error) => throw error

    private val block = blockTried.flatMap(checked)
    private val compatible = ordinaryDraft.map(f => Try(checkedDraft(f)))
    val small = compatible.flatMap(checked)
    /** The draft model of the one sequence there is. It takes turns with the target. */
    val standalone = small.filter(_ => options.parallel == 1)
    /** The draft model of several sequences. It drafts in the passes they share (`DraftModel`). */
    private val alongside = small.filter(_ => options.parallel > 1)
    private val (called, sharedMode) = if block.nonEmpty then ("DFlash2 draft", DraftMode.DFlash2) else ("draft model", DraftMode.Standalone)
    private val assistantTried = draftGguf.filter(_ => ordinaryDraft.isEmpty && blockFile.isEmpty).map { file =>
      Try(Assistant(file, GemmaAssistantConfig.fromGguf(file, gguf)))
    }
    val assistant = assistantTried.flatMap(checked)
    val invalid = compatible.orElse(assistantTried).orElse(blockTried).flatMap(_.failed.toOption.map(Messages.text))
    require(small.isEmpty || (!config.remembers && !small.exists(ModelConfig.fromGguf(_).remembers)), "speculative decoding needs models that can go back to any position; models with a recurrent memory, such as Qwen3.5 and LFM3, cannot")
    def usable: Boolean = small.nonEmpty || assistant.nonEmpty
    private val requested = options.assistantModel.contains("auto") && draftGguf.isEmpty
    /** Only an explicit request can change the target layout to load a Qwen4 prediction layer. */
    private val predictsQwen4 = requested && NextToken.present(gguf)
    /** Whether the file's prediction layer is loaded where there is room (`loadPrediction`). The engine loads
      * a dense Qwen's and Lightning's by itself for a model that writes.
      */
    private def wantsAhead(sharing: Boolean): Boolean = draftGguf.isEmpty && PredictionLayer.present(gguf) &&
      (requested || (config.experts.isEmpty || config.lightning.isDefined) && config.decision.isEmpty && config.pooling.isEmpty && Speculation.takesPaired(options, sharing, together = true))
    /** Whether the card may have to multiply by the matrices of the model's own prediction layer. */
    def predicts(sharing: Boolean): Boolean = predictsQwen4 || wantsAhead(sharing)

    /** What the target has to have on the card for the decoder that is loaded with it. */
    def onCard(sharing: Boolean, withPartner: Boolean): DenseRequest.Prediction =
      import DenseRequest.Prediction
      if !withPartner then Prediction.Off
      else if predicts(sharing) then Prediction.Layer
      else if block.nonEmpty && !unasked then Prediction.Block
      else if alongside.nonEmpty then Prediction.Draft
      else if withPartner && assistant.isDefined && !unasked then Prediction.Assistant
      else Prediction.Off

    /** The bytes of what drafts next to a model of experts: a draft model with its caches of
      * `context` positions, an assistant (which reads the target's cache), or the prediction
      * layer of a Qwen4 or of Lightning with a cache of its own.
      */
    def bytes(backend: Backend, context: Int, rowBytes: Int => Long): Long =
      small.map(file => whole(file, ModelConfig.fromGguf(file), Transformer.DefaultBatch, context, options.parallel, rowBytes))
        .orElse(assistant.map(_.file.tensors.values.map(DeviceNeeds.onDevice).sum))
        .orElse(Option.when(predictsQwen4)(NextToken.bytes(gguf, config, context, rowBytes)))
        .orElse(Option.when(requested)(PredictionLayer.bytes(backend, gguf, config, context)).flatten).getOrElse(0L)

    /** Qwen4 can spend part of the automatic context on the projector, resident experts and a
      * prediction block. The engine uses the same attention measurements as for an explicit
      * request at the resulting length. Product trials still come before that allocation. A
      * split decoder needs both trials before it measures a whole pass. Only a shortage during
      * the remaining trials can be helped by unloading a partner.
      */
    def trials(model: Transformer, positions: Int): (Int, Boolean) => Unit =
      def timed[A](work: => A) = options.preparing.during(StartProgress.Step.Trials)(work)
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

    /** Decide after choosing the plain target's context and kernels. An explicit request may
      * shorten the context, and keeps every expert beside both full caches. Otherwise the layer
      * needs room only for the first positions. Its experts lie in memory that is lent until
      * conversations need it, as the target's do, and it rests while an expert is away
      * (`Predicting`). Where the backend lends nothing, all of it has to fit from the start.
      * The first estimate avoids loading weights where they cannot fit. The second sees actual
      * slabs, buffers and registered experts.
      */
    def prediction(model: Transformer, targetReserved: Long, limit: Int, sharing: Boolean)(
        use: Using.Manager): Option[NextToken[model.backend.type]] =
      val backend = model.backend
      def automatic = draftGguf.isEmpty && config.architecture == Architecture.Qwen4 &&
        config.decision.isEmpty && config.pooling.isEmpty && Speculation.takesPaired(options, sharing, together = true) &&
        model.maxPass >= 2 && backend.keepsAfter && backend.deviceMemory.isDefined && !backend.splitting && backend.kvFormat != KvCacheType.Q8 &&
        NextToken.present(gguf) && NextToken.sameFormats(gguf, config)
      def shape =
        if predictsQwen4 then
          Speculation.layoutBlocker(options, sharing, together = true).foreach(reason => throw IllegalArgumentException(reason))
          require(backend.deviceMemory.isDefined && !backend.splitting, "Qwen4 prediction needs a resident CUDA target")
          require(backend.kvFormat != KvCacheType.Q8, "Qwen4 prediction needs native KV")
          require(model.maxPass >= 2, "Qwen4 prediction needs room for two rows per pass")
          Some(NextToken.attention(gguf, config))
        else if automatic then Try(NextToken.attention(gguf, config)).toOption
        else None

      shape.flatMap { attention =>
        def allowance(): Long => Boolean =
          if config.experts.isEmpty then backend.spares
          else
            // Count both caches in whole pages below, giving back the growth reservation.
            val room = backend.residentKvRoom(targetReserved, 0, Nil)
            bytes => room.exists(_ >= bytes)

        def extra(n: Int): Long =
          val head = backend.kvCacheBytes(n, Seq(attention.kvHeads * attention.headDim))
          val index = backend.recurrentBytes(NextToken.index(config, n).toSeq.flatMap(_.devicePlanes(1)), 1)
          val check = if requested then 0L else backend.recurrentBytes(NextToken.spare(config, n), 1)
          inPlanes(backend, head) + index + check

        def fit(maximum: Int): Int =
          val room = allowance()
          def fits(n: Int) = room(slotsBytes(model, n) + extra(n))
          // The layer's matrices of attention stay. What they take is no longer lent to conversations.
          lazy val lent = backend.lentKvRoom(targetReserved, 0, Nil).map(_ - model.longerPassBytes)
          val n =
            if !options.contextAsFits || (unasked && fits(maximum)) then maximum
            else if requested then Engine.fittingContext(maximum, maximum)(fits)
            else Engine.fittingContext(maximum, maximum)(n => lent.exists(_ >= slotsBytes(model, n)))
          require(fits(n) || (unasked && lends(n)), s"Qwen4 prediction needs room for resident weights and both caches ($n positions per slot)")
          n

        def lends(n: Int) = config.experts.nonEmpty && backend.canLendExperts(slotsBytes(model, n) + extra(n))
        def fits =
          val room = allowance()
          val weights = NextToken.weightBytes(gguf, config)
          def beside(n: Int) = room(slotsBytes(model, n) + extra(n) + weights)
          beside(limit) || (lends(limit) && beside(limit.min(SessionCache.First)))
        partner(unasked) {
          Option.when(requested || fits) {
            val head = try component("prediction block")(use(model.predictor(limit, fit)))
            catch case heap: OutOfMemoryError if unasked && MemoryFault.canRecover(heap) => throw WithoutPartner(heap)
            val whole = allowance()(slotsBytes(model, head.context) + extra(head.context))
            backend.reserve(extra(if whole then head.context else head.context.min(SessionCache.First)))
            backend.onKvShortage(head.giveBack, last = true)
            head
          }
        }
      }

    /** The bytes of a cache, whose keys and values are allocated apart. */
    private def inPlanes(backend: Backend, bytes: Long): Long = 2 * backend.allocationBytes(bytes / 2)
    /** The bytes that all slots take at `positions` positions each. */
    private def slotsBytes(model: Transformer, positions: Int): Long =
      options.parallel * inPlanes(model.backend, model.cacheBytes(positions)) + model.backend.recurrentBytes(config.statePlanes(positions), options.parallel)

    /** A resident target allows a quarter of free memory for its prediction layer. A split
      * Qwen has budgeted it with the target. Its measured rounds must also beat the placement
      * without the layer. Where the sequences need the memory later, they get it back.
      */
    private def predictionLayer[M <: Transformer & Singleton](model: M, context: Int, sharing: Boolean, reserved: Long): PredictionLoad[M] =
      val backend = model.backend
      if !wantsAhead(sharing) then PredictionLoad.none
      else
        val split = model.placement.filter(_ => config.architecture == Architecture.Qwen35)
        val reason = if split.nonEmpty then
          Speculation.layoutBlocker(options, sharing, together = true)
            .orElse(Option.when(backend.kvFormat == KvCacheType.Q8)(Quantized))
            .orElse(Option.when(split.flatMap(_.draft).isEmpty)("no measurements for the prediction layer"))
        else keptApart(backend, sharing, "prediction layer")
          .orElse(PredictionLayer.bytes(backend, gguf, config, context) match
            case None => Some(PredictionLayer.Unread)
            case Some(bytes) =>
              // An unasked layer with experts does not shorten the context. As in `prediction`, the first positions have to fit.
              def beside = requested || config.experts.isEmpty ||
                backend.residentKvRoom(reserved, 0, Nil).exists(_ >= bytes + slotsBytes(model, context.min(SessionCache.First)))
              Option.unless(Speculation.fits(bytes, backend.deviceMemory.map(_.free)) && beside)(Short))
        reason match
          case Some(why) if split.nonEmpty => throw WithoutPartner(IllegalArgumentException(why))
          case None => PredictionLoad(Some(partner(!requested || split.nonEmpty)(component("prediction layer") {
            val layer = PredictionLayer[M](model, context)
            // The experts of a layer have no place on the card yet (`PredictionLoad.routed`).
            if config.experts.isEmpty then layer.rehearse(context)
            val limit = options.draftLength.min(PredictionLayer.Most).min(context - 1)
            for cost <- split.flatMap(_.draft) if !cost.pays(limit, context) do
              throw IllegalArgumentException("the measured prediction rounds do not repay the target layers they displace")
            backend.onKvShortage(layer.giveBack, last = true)
            layer
          })), None, if config.lightning.isDefined then DraftMode.Lightning else DraftMode.Qwen35, routed = config.experts.nonEmpty)
          case Some(why) => if requested then throw IllegalArgumentException(why) else PredictionLoad.none.copy(leftOut = reason)

    /** Why a decoder that works in the passes of the model cannot be loaded next to it. */
    private def keptApart(backend: Backend, sharing: Boolean, what: String): Option[String] =
      Speculation.layoutBlocker(options, sharing, together = true)
        .orElse(Option.when(backend.deviceMemory.isEmpty || backend.splitting)(s"the $what needs the whole model on a CUDA card"))
        .orElse(Option.when(backend.kvFormat == KvCacheType.Q8)(Quantized))

    /** The draft that was named, where it drafts in the passes of the model. It is loaded before the
      * sequences get their memory, which is what it leaves free.
      */
    private def drafter[M <: Transformer & Singleton](model: M, context: Int, sharing: Boolean): Option[Proposer[M]] = component(called) {
      block.filter(_ => !unasked).map { (file, shape) =>
        keptApart(model.backend, sharing, called).foreach(why => throw IllegalArgumentException(why))
        blockDrafter[M](model, file, shape)
      }.orElse(alongside.map { file =>
        val split = model.placement
        def loaded = beside(split.flatMap(_.proposer).getOrElse(model.backend), file, context, model.maxBatch.min(Transformer.DefaultBatch))
        val width = split.fold(Transformer.MaxLogitRows - 1) { _ =>
          DenseRequest.sharedLimit(options.parallel).min(context - 1).min(ModelConfig.fromGguf(file).trainedContext - 1)
        }
        val confidence = if split.isEmpty then options.draftMinConfidence else options.splitDraftConfidence
        def build() = DraftModel[M](model, loaded, options.parallel, options.draftLength.min(width), confidence)
        if split.isEmpty then build() else partner(automatic = true, () => split.foreach(_.draftShortage()))(build())
      })
    }

    private def blockDrafter[M <: Transformer & Singleton](model: M, file: GgufFile, shape: DFlashConfig): Proposer[M] =
      DFlashDrafter[M](model, file, shape, options.parallel, options.splitDraftWidth.min(shape.blockSize - 1))

    /** The DFlash2 draft that comes with the model and that nobody asked for. The context was chosen
      * as if it were not there. So it takes memory the conversations have not reached yet, and it is
      * the first to give it back: it is named to the backend before the slots are (`Scheduler`).
      */
    private def blockAsComes[M <: Transformer & Singleton](model: M, context: Int, sharing: Boolean): Option[PredictionLoad[M]] =
      block.filter(_ => unasked).map { (file, shape) =>
        val backend = model.backend
        keptApart(backend, sharing, called)
          .orElse(Option.unless(backend.deviceMemory.exists(use => SlotFit.room(use.free) >= BlockWork * file.byteSize))(Short)) match
          case Some(why) => PredictionLoad.none.copy(leftOut = Some(why))
          case None => partner(automatic = true)(component(called) {
            def free = backend.admitting(backend.deviceMemory).fold(0L)(_.free)
            val before = free
            val drafter = blockDrafter[M](model, file, shape)
            val lent = (before - free).max(0L)
            drafter.rehearse(context)
            backend.onKvShortage(drafter.giveBack)
            PredictionLoad(Some(drafter), None, DraftMode.DFlash2, lent = lent)
          })
      }

    def drafting(file: Option[GgufFile], layout: PrefixSharing, alone: => PrefixSharing, plain: EngineOptions): DenseRequest.Drafting =
      import DenseRequest.Proposer
      val limit = if standalone.nonEmpty then options.splitDraftWidth else options.draftLength
      val native = options.targetNativeKv
      val proposer = file.fold[Proposer](Proposer.CUDA) { _ =>
        Proposer.Compare(reusePlain = layout.active == alone.active &&
          options.stableText(config, layout.active) == plain.stableText(config, alone.active))
      }
      DenseRequest.Drafting(proposer, limit, native)

    /** Reads how much memory is free and reserves the caches of the slots. This comes before the
      * trials and before the other parts are loaded.
      */
    def reserveSlots(model: Transformer, contextSize: Int, limit: Option[Int], sharing: Boolean, omitted: Boolean = false): Slots[model.type] =
      Slots[model.type](model, contextSize, limit, sharing, omitted)

    /** What the slots have reserved. `resize` changes it when the loaded parts have taken their
      * share of memory and the final context is known.
      */
    final class Slots[M <: Transformer & Singleton] private[Decoder] (model: M, contextSize: Int, limit: Option[Int], sharing: Boolean, omitted: Boolean):
      private val backend = model.backend
      private val parallel = options.parallel
      private val maximum = limit.getOrElse(contextSize)
      private val drafts = if omitted then None else drafter[M](model, maximum, sharing)
      private def draftBytes(positions: Int): Long = drafts.fold(0L)(_.cacheBytes(positions))
      private def slotBytes(positions: Int): Long = model.cacheBytes(positions) + draftBytes(positions)
      private val free = backend.admitting(backend.deviceMemory).map(_.free)
      val pages = Option.when(sharing) {
        val bytes = model.placement.fold(backend.kvCacheBytes(KvPages.BlockSize, config.kvWidths.toIndexedSeq))(_ => model.cacheBytes(KvPages.BlockSize))
        backend.pageAllocation(bytes)
      }
      val pageBytes = model.cacheBytes(KvPages.BlockSize)
      // A cache in one piece can join the pool where nothing else takes memory for a sequence.
      private val whole = !config.wholeText && !config.remembers && !options.pastContext && small.isEmpty
      private def pooled(room: Long) = pages match
        case Some(allocation) => SlotPool.within(room, allocation, parallel, maximum)
        case None => SlotPool.whole(room, pageBytes, parallel, maximum)(n => Math.ceilDiv(model.cacheBytes(n), pageBytes))
      private val pool = free.filter(_ => SlotPool.chosen(model.placement.isEmpty && config.experts.isEmpty &&
        parallel > 1 && (sharing || whole))).flatMap(bytes => pooled(SlotFit.room(bytes)))
      val ordinary = if config.wholeText && model.placement.isEmpty then contextSize else
        Engine.slotContext(model.placement.fold(maximum)(p => maximum.min(p.context)), options, free, slotBytes, pages, pool)
      model.placement.foreach(p => DenseLoading.selected(p.count, ordinary))
      private val initial = model.firstPositions
      private val kv = Engine.cacheBudget(ordinary, parallel, free, slotBytes, pages, grows = backend.growsKv, first = initial)
      val state = config.statePlanes(ordinary, ordinary.min(initial))
      private val later = laterState(model, ordinary, parallel, initial)
      def reserved: Long = kv.reserved + later
      backend.reserve(reserved, kv.lending + later)

      // A memory reading can make the encoders release their workspaces. Ask only for a pool.
      def beforeParts: Option[Long] = pool.flatMap(_ => backend.admitting(backend.deviceMemory)).map(_.free)
      /** @param lent what a part has taken that gives it back to the slots */
      def shared(before: Option[Long], lent: Long): Option[SlotPool] =
        val parts = before.flatMap(n => backend.admitting(backend.deviceMemory).map(n - _.free)).getOrElse(0L) - lent
        pool.map(first => free.flatMap(bytes => pooled(SlotFit.room(bytes, parts))).getOrElse(first))

      def withExperts(draft: Option[Draft]): Int =
        // Every expert has to stay beside a requested prediction layer with experts, which is loaded after this (`loadPrediction`).
        def layer = Option.when(config.experts.nonEmpty && requested && wantsAhead(sharing))(PredictionLayer.bytes(backend, gguf, config, ordinary)).flatten.getOrElse(0L)
        if options.contextAsFits then reserving(backend, layer)(residentContext(model, ordinary, parallel, pages, kv, draft, state, resident = requested && predicts(sharing), draftBytes))
        else ordinary

      /** What drafts for the sequences in their own passes, ready to serve sequences of `context` positions.
        * Beside a model with experts nothing is rehearsed yet: they have no place on the card, and a
        * pass would choose one for them before the engine does. `Engine.serveDecoder` does it then.
        */
      def loadPrediction(context: Int, alone: Boolean): PredictionLoad[M] =
        if alone then PredictionLoad.none
        else drafts.fold(blockAsComes(model, context, sharing).getOrElse(predictionLayer(model, context, sharing, reserved))) { drafter =>
          if model.placement.nonEmpty then
            partner(automatic = true, () => model.placement.foreach(_.draftShortage()))(component(called)(drafter.rehearse(context)))
          else if backend.deviceMemory.nonEmpty && config.experts.isEmpty then component(called)(drafter.rehearse(context))
          backend.onKvShortage(drafter.giveBack, last = true)
          PredictionLoad(Some(drafter), None, sharedMode)
        }

      def resize(each: Int, draft: Option[Draft]): Reservation =
        val atEach = Reservation(ordinary, initial, kv).resize(model, parallel, free, pages, draftBytes)(each, initial)
        val first = slotFirst(model, atEach.kv, draft, each, sharing, initial)
        atEach.resize(model, parallel, free, pages, draftBytes)(each, first)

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
      draftGguf.filter(_ => unasked && usable && !(backend.splitting && alongside.nonEmpty)).flatMap { file =>
        if backend.kvFormat == KvCacheType.Q8 then Some(Quantized)
        else Option.unless(Speculation.fits(file.byteSize, backend.deviceMemory.map(_.free)))(Short)
      }

  private val Quantized = "the engine selected 8-bit KV for the context (--kv-cache native keeps the decoder, with a shorter context)"
  /** A DFlash2 draft takes about its file twice over: its weights, and its caches with what it computes in. */
  private val BlockWork = 2
  private val Short     = "too little free device memory for the decoder"

  /** What was loaded to draft in the passes of the model, or why the engine left it out.
    *
    * @param routed whether it has experts. They get their places on the card together with the
    *               target's (`experts`), and it can draft only after that
    * @param lent   the bytes it has taken and gives back where the slots need them
    */
  final case class PredictionLoad[M <: Transformer & Singleton](proposer: Option[Proposer[M]], leftOut: Option[String], mode: DraftMode, routed: Boolean = false, lent: Long = 0L)

  private object PredictionLoad:
    def none[M <: Transformer & Singleton]: PredictionLoad[M] = PredictionLoad(None, None, DraftMode.Off)

  final case class Draft(session: Transformer#Session, reserved: Long, first: Long, cacheBytes: Int => Long):
    def growth(context: Int): Long = (cacheBytes(context.min(session.contextSize)) - first).max(0L)

  val FlintDraft = "Fast CUDA needs 16-bit inputs for Flint and cannot share kernels with a separate draft. To use --draft on CUDA, select --exact."
  val RoutedDraft = "Cannot place a routed draft on CUDA beside a split target because its expert memory is allocated during requests. Use SCALLAMA_DENSE_DRAFT_DEVICE=cpu."

  /** The small model in `file` on the device of the model that it drafts for. */
  private def beside(backend: Backend, file: GgufFile, each: Int, batch: Int): Transformer =
    // The kernels of a card are compiled with the soft cap of the model the backend was opened
    // for. A second model on the card has to cap its attention scores in the same way. This is
    // checked before the draft loads.
    val config = ModelConfig.fromGguf(file)
    require(!backend.splitting || config.experts.isEmpty, RoutedDraft)
    val cap = config.attentionSoftCap
    require(backend.capsScoresAt(cap), s"the draft model ${cap.fold("does not soft-cap its attention scores")(c => s"soft-caps its attention scores at $c")} and the main model does otherwise: the two cannot share the kernels of one card")
    Transformer(backend, file, batch, positions = each)

  def draft(backend: Backend, file: GgufFile, each: Int, batch: Int, register: Transformer#Session => Unit = _ => ()): Draft =
    val small = beside(backend, file, each, batch)
    val session = if backend.splitting then small.newSession(each, paged = false, first = each, cuts = false, pages = false) else small.newSession(each)
    register(session)
    val first = small.cacheBytes(session.reservedPositions)
    val kv = Engine.cacheBudget(session.contextSize, 1, backend.deviceMemory.map(_.free), small.cacheBytes, allocated = first, grows = backend.growsKv)
    backend.reserve(kv.reserved)
    Draft(session, kv.reserved, first, small.cacheBytes)

  def slots(model: Transformer, context: Int, parallel: Int, sharing: Boolean)(create: => model.Session): mutable.ArrayBuffer[model.Session] =
    def allocate() =
      model.placement.foreach(_.acquire(context, sharing))
      val count = if model.placement.isDefined then parallel else 1
      val slots = new mutable.ArrayBuffer[model.Session](count)
      try
        for _ <- 0 until count do
          slots += component(if slots.isEmpty then "first sequence slot" else "sequence slot")(create)
          if model.placement.nonEmpty && model.config.remembers then slots.last.reserveMarks()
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
      case retry: DenseBoundary.Reopen => throw retry
      case retry: VectorModule.Requirement if retry.again => throw retry
      case NonFatal(error) =>
        if !MemoryFault.canRecover(error) then throw error
        if DenseLoading.shortage(error) then
          try onShortage()
          catch case reopen: DenseBoundary.Reopen => throw reopen.initCause(error)
        if automatic then throw WithoutPartner(error) else throw error
