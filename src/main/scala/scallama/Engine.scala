package scallama

import scallama.audio.{AudioInput, Lfm3Voice}
import scallama.sampling.{GrammarVocabulary, SamplingParams}
import scallama.backend.{Backend, CpuBackend, Foreseen, KvCacheType, KvPages, KvWanted, Measuring, Preparing, Tunable}
import scallama.cuda.{CudaBackend, CudaError}
import scallama.decision.{Ask, Decider, DecisionRequest, Decisions, Seen}
import scallama.gguf.GgufFile
import scallama.model.{Architecture, Assisting, DenseRequest, DeviceNeeds, Input, Lens, LensAsk, LensReading, ModelConfig, ModelStore, SessionCache, Transformer}
import scallama.tokenizer.{ChatFormat, ChatTemplate, SampledText, Stretch, Tokenizer}
import scallama.video.Video
import scallama.vision.{ImageInput, PixtralEncoder, PixtralVision}
import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}

/** A loaded model that serves requests on the thread that owns its backend.
  *
  * One dedicated thread runs all model work. A CUDA context belongs to one OS thread, and the
  * model's scratch memory serves one forward pass at a time. That thread runs a scheduler.
  * Requests from any thread, including virtual threads, are admitted into free sequence slots.
  * Every step advances all active sequences in one forward pass, so concurrent requests share
  * the cost of reading the weights. A sequence that is still reading its prompt contributes
  * one chunk of the prompt per step. A sequence that is generating contributes one token per
  * step.
  *
  * Decoder slots keep their key/value cache between requests. A request that continues what an
  * idle slot holds takes that slot. A conversation that extends an earlier prompt therefore
  * evaluates only the new tokens. A BERT text encoder processes complete embedding batches on
  * that thread.
  *
  * A request that cannot be carried out for a reason its caller has to handle comes back as a
  * [[Rejection]]. Exceptions are left for what should not happen: a failing device, or a
  * consumer of the text that throws an exception.
  */
final class Engine private[scallama] (val modelName: String, gguf: GgufFile, openDraft: Boolean => Option[GgufFile], mediaGguf: Option[GgufFile], options: EngineOptions, makeBackend: Option[() => Backend] = None, withoutEyes: Boolean = false)
    extends AutoCloseable:
  import EngineLoader.{Described, DraftMode}

  require(options.parallel >= 1 && options.parallel <= Transformer.MaxLogitRows, s"parallel must be 1 to ${Transformer.MaxLogitRows}")
  val config: ModelConfig = ModelConfig.fromGguf(gguf)
  NemoFiles.check(gguf, config, mediaGguf, options)
  // A looped model's layers read keys and values only in the native format (`nativeOnly` below).
  require(config.looping.isEmpty || options.kvCacheType != KvCacheType.Q8, s"$modelName is a looped model, whose keys and values are kept in the native format only: leave --kv-cache q8 out")
  private def layout(pairs: Boolean) = PrefixSharing.choose(options, config, hasMedia, pairs)
  private val requested = layout(false)
  private val plainOptions = options.copy(draftModel = None, assistantModel = None)
  private lazy val alone = PrefixSharing.choose(plainOptions, config, hasMedia)
  // An automatic decoder can veto shared pages only after validation. An eligible
  // explicit request for shared pages wins before the decoder file needs to be opened.
  private val draftGguf = openDraft(options.prefixSharing.contains(true) && requested.active)
  NemoFiles.checkDraft(config, draftGguf)
  private val decoder = LoadParts.Decoder(draftGguf, gguf, options, config)
  private val paired = if decoder.unasked && decoder.usable then layout(true) else requested
  private[scallama] def sharingChoice = loaded.layout
  def prefixSharingUnmet: Seq[String] = sharingChoice.unmet
  /** Why the engine left out a named draft or a packaged assistant. */
  def assistantLeftOut: Option[String] = loaded.leftOut
  export loaded.{assistantMode, promptLookup, speculating}

  /** Whether an automatically selected draft or assistant is in use. */
  def draftsAsComes: Boolean = decoder.unasked && speculating
  /** What this engine does not do because its pages are shared; empty otherwise. */
  lazy val prefixSharingLeavesOut: Seq[String] =
    loaded.reportBackend.toSeq.flatMap(b => servingOptions.copy(kvCacheType = b.kvFormat).sharingLeavesOut(config, prefixSharing, b.cutsKv, speculating))
  private def servingOptions = if loaded.leftOut.nonEmpty && !speculating then plainOptions else options
  /** Why stable batching, though asked for, does not apply here; empty otherwise. */
  def stableBatchingUnmet: Seq[String] = servingOptions.stableUnmet(config, prefixSharing)
  /** The most positions a sequence can have: the context size that was asked for, or all the
    * positions the model was trained for where the engine chooses the context
    * (`EngineOptions.contextAsFits`). A sequence takes memory for the positions it has reached,
    * not for this value. How far a request can get is `slotContext`.
    */
  val contextSize: Int = LoadParts.contextSize(config, modelName, options)
  // What the model needs of the GPU memory at the least. The device is checked against
  // this before anything is compiled for it.
  private def kvRowBytes(format: KvCacheType): Int => Long =
    if format == KvCacheType.Q8 then KvCacheType.q8RowBytes else width => width * (if options.exact then 4L else 2L)
  // A cache starts small and grows (`Transformer.Session`), so only its starting size has to fit at first.
  private def footprint(format: KvCacheType, sharing: Boolean) =
    DeviceNeeds(gguf, mediaGguf.filter(_ => vision.isDefined || hearing.isDefined), config, batchRows, Math.min(contextSize, SessionCache.First), kvRowBytes(format), imageScratch).withSharing(sharing)
  /** What the device chooses the format of the caches by, where the engine chooses it: the
    * full context of every sequence, and whether what was asked for needs the native format.
    */
  private def nativeOnly = config.looping.map(_ => "a looped model").orElse(config.nemo.map(_ => "NemoChonk attention"))
  private def kvWanted(sharing: Boolean, withPartner: Boolean) = Option.when(options.kvCacheType == KvCacheType.Auto) {
    val heads = config.attention.toSeq.filter(_.borrowed.isEmpty).map(_.headDim).toSet
    KvWanted(contextSize, options.parallel, footprint(KvCacheType.Native, sharing), footprint(KvCacheType.Q8, sharing), heads, (if withPartner then options.needsNativeKv else options.targetNativeKv).orElse(nativeOnly), if options.exact then "float32" else "float16", Option.when(options.contextAsFits)(KvWanted.NativeFloor))
  }
  // The model as the device keeps it with what it saw of the card: its tensors by name, shape
  // and format, never its path.
  private val tensors = gguf.tensors.values.mkString("\n")
  private def initialPositions = if options.contextAsFits then contextSize.min(SessionCache.First) else contextSize
  private def denseRequest(layout: PrefixSharing, withPartner: Boolean, minimum: Int, limit: Option[Int]) =
    DenseRequest.fromEnvironment(DenseRequest(gguf, config, batchRows,
      limit.getOrElse(initialPositions), options.parallel, decoder.standalone.filter(_ => withPartner), (vision.nonEmpty && gemmaProjector.isEmpty) || hearing.nonEmpty || voice.nonEmpty,
      sharing = layout.active, minimum = minimum, assistant = withPartner && decoder.assistant.isDefined && !decoder.unasked,
      draftLimit = options.splitDraftWidth, automaticContext = options.contextAsFits && limit.isEmpty, compareProposer = withPartner && decoder.standalone.nonEmpty, aloneNative = options.targetNativeKv,
      plainBackend = withPartner && decoder.standalone.nonEmpty && layout.active == alone.active &&
        options.stableText(config, layout.active) == plainOptions.stableText(config, alone.active),
      explicitContext = !options.contextAsFits, imageRows = gemmaProjector.fold(0)(_.frameFloor), imageHeap = gemmaProjector.fold(0L)(_.encodingHeap), prediction = decoder.predicts(layout.active)))
  // Only the worker opens a backend, after the tokenizer and prompt metadata are valid.
  private def openBackend(layout: PrefixSharing, withPartner: Boolean = true, minimum: Int = 0, limit: Option[Int] = None): Backend = makeBackend.fold[Backend] {
    EncoderWorker.device(options.device, config.pooling.isDefined) match
      case Device.Cpu => CpuBackend.forModel(config.architecture, gguf, options.kvCacheType, options.preparing)
      case _ if config.architecture.textEncoder => CudaBackend(deviceIndex = options.gpu, exact = options.exact, preparing = options.preparing, adapting = false, encoderOnly = true, stableBatching = options.stableBatching)
      case Device.Auto | Device.Cuda =>
        CudaBackend(deviceIndex = options.gpu, exact = options.exact, kvCacheType = options.kvCacheType, stableBatching = (if withPartner then options else plainOptions).stableText(config, layout.active), preparing = options.preparing, model = Some(tensors), scoreCap = config.attentionSoftCap,
          situ = config.looping.map(_.activation),
          footprint = Some(footprint(options.kvCacheType, layout.active)), expertFiles = gguf +: draftGguf.filter(_ => withPartner).toSeq, measureExpertsAgain = options.measuring == Measuring.Anew,
          adapting = options.adapting, kvWanted = kvWanted(layout.active, withPartner), dense = Some(denseRequest(layout, withPartner, minimum, limit)))
  }(_())
  val tokenizer: Tokenizer = Vocabulary.checked(config, Tokenizer.fromGguf(gguf), gguf.tensor("token_embd.weight").rows)
  val parallel: Int        = options.parallel
  private[scallama] def weightBytes: Long = gguf.byteSize

  /** The image input, if the model came with one that this engine can run. An image whose rows
    * must be evaluated together has to fit in one batch, together with one token of every other
    * sequence.
    */
  private lazy val vision: Option[ImageInput] = mediaGguf.flatMap(LoadParts.vision(_, gguf, options))

  private val imageScratch = vision match
    case Some(p: PixtralVision) =>
      require(p.dim == config.dim, s"the image encoder's projection width is ${p.dim}, where the decoder width is ${config.dim}")
      for (name, id) <- Seq(PixtralVision.CellToken -> 10, PixtralVision.BreakToken -> 12, PixtralVision.EndToken -> 13) do
        require(tokenizer.specialToken(name).contains(id), s"tokenizer.ggml.tokens needs $name at $id as a special token")
      PixtralEncoder.workspaceBytes(p)
    case _ => 0L

  /** The audio input, if the same file has one this engine can run. */
  private lazy val hearing: Option[AudioInput] = mediaGguf.flatMap(AudioInput.open)

  /** The voice, if the same file has one this engine can run. */
  private lazy val voice: Option[Lfm3Voice] = mediaGguf.flatMap(Lfm3Voice.open)
  private lazy val gemmaProjector = vision.collect { case g: scallama.vision.Gemma3Vision if config.architecture == Architecture.Gemma3 => g }
  private def hasMedia: Boolean = vision.isDefined || hearing.isDefined || voice.isDefined
  private val speechMarks              = SpeechTokens.of(tokenizer)

  /** Whether the model can answer in speech. */
  def speaks: Boolean = voice.isDefined && speechMarks.isDefined

  /** What the model comes with for images, sound and speech that the engine does not know how to use. */
  val unknownParts: UnknownParts = UnknownParts.of(modelName, mediaGguf, vision.isDefined, hearing.isDefined, voice.isDefined, ImageInput.kinds(config.architecture.id))
    .copy(crowded = withoutEyes, missing = config.architecture.pixtral && vision.isEmpty && !withoutEyes)

  /** The refusal a request for speech gets where the model has no voice here. */
  def mute: Rejection = Rejection.Unsupported(unknownParts.noSpeech.getOrElse(s"$modelName does not speak"))

  private val templateSource = ModelStore.chatTemplate(modelName, gguf)
  private val modelLabels = Seq("general.size_label", "general.name").flatMap(gguf.get[String](_))
  private[scallama] val template = ChatTemplate.select(config.architecture.id, tokenizer.specialToken(_).isDefined, templateSource, modelLabels)

  /** How the model's chat format was found: from its family's template, from the marks of a common
    * format, or not at all.
    */
  val chatFormat: ChatFormat = ChatTemplate.found(config.architecture.id, tokenizer.specialToken(_).isDefined, templateSource, modelLabels)
  private val stopTokens = PromptEncoder.stopTokens(template, tokenizer)
  // The rest of the slot is for the words around a video and for the answer.
  private def videoRoom(context: Int): Int = (context.toLong * 3 / 4).toInt
  val strictToolFormat: StrictToolFormat = template.fold(StrictToolFormat.Unsupported)(StrictToolFormat.from)
  private lazy val grammarVocabulary = GrammarVocabulary(tokenizer, stopTokens)
  private lazy val constraints = RequestConstraints(prompts, template, strictToolFormat, grammarVocabulary)

  /** Counters, latencies and occupancy of this engine; see [[Metrics]]. */
  val metrics: Metrics = Metrics()

  private val inbox            = new LinkedBlockingQueue[Command]
  private[scallama] lazy val workQueue = WorkQueue(servingLimits)
  private lazy val enqueue = QueueSubmission(inbox, workQueue)
  private[scallama] lazy val servingLimits =
    // One probability record is indivisible on the wire. A decoded vocabulary entry never has
    // more UTF-16 units than bytes.
    val longest = (0 until tokenizer.vocabSize).iterator.map(tokenizer.rawBytes(_).length).max
    // A model of experts can have a longer context once it is loaded than the engine chose at first.
    ServingLimits.resolve(minimumPart = ResponsePart.TextOverhead + 21L * (160L + 3L * longest), context = contextSize.max(slotContext))
  private val lifecycle        = EngineLifecycle(inbox, () => run())
  /** Whether this engine can take work. It is `Ready` once its scheduler is built, `Failed` when
    * the worker cannot continue, and `Closed` after a normal end. The server reads this.
    */
  def state: EngineState = lifecycle.state
  private val started          = new CompletableFuture[Described]   // what the backend says of itself once loaded
  /** Test hook: called when the worker reaches its teardown. It must exist before the worker
    * starts. A load can fail before the rest of this object is initialised.
    */
  private[scallama] val beforeTeardown = new java.util.concurrent.atomic.AtomicReference[() => Unit](() => ())
  /** Test hook: called before and after a command is offered to the worker. */
  private[scallama] val submitHook = new java.util.concurrent.atomic.AtomicReference[String => Unit](_ => ())
  private val decider = config.decision.map(Decider(_, tokenizer, batchRows))
  private[scallama] val embeddingDimensions = EmbeddingDimensions.from(gguf, config)
  private[scallama] val embeddingModelName = modelName.stripSuffix(":latest")
  // A callback that cannot wait for this worker to end leaves its files to be released at teardown.
  @volatile private var releaseOnExit = false
  private val (loaded, format, prompts) = lifecycle.start(started) { description =>
    val kv = if config.architecture.textEncoder then "none" else if description.reportBackend.exists(_.kvFormat == KvCacheType.Q8) then "q8" else if options.exact || options.device == Device.Cpu then "fp32" else "fp16"
    val context = description.slotContext
    val encoder = PromptEncoder(modelName, tokenizer, template, vision, hearing, options.stableHistory,
      videoRoom = videoRoom(context), contextSize = context, unknown = unknownParts)
    (description, kv, encoder)
  }
  export prompts.{noVideo, reader, reasonsBeforeCall, supportsAudio, supportsImages, supportsJsonTools, supportsTools}
  private[scallama] lazy val reportFormat = server.MetricsReport.format(loaded.promptLookup)

  def prefixSharing: Boolean = sharingChoice.active

  /** The KV format for `/stats`. A whole-text encoder reports `none`. */
  val kvCacheFormat: String = format

  /** What the engine says about the format of the keys and values where it chose it: why they
    * are kept in 8 bits, or why they stay in the native format though the context does not fit
    * in it.
    */
  def kvCacheSaid: Option[String] = loaded.reportBackend.flatMap(_.kvChoice.said).filter(_ => loaded.decoder.flatMap(_.placement).isEmpty)
  private[scallama] def draftPrice(file: GgufFile): Option[String] = aside(_ => loaded.decoder.flatMap(_.placement).flatMap(_.pricedHint(file, options.splitDraftWidth)), changesTuning = false).flatten
  def denseSaid: Option[String] = loaded.decoder.flatMap(_.placement).map(_.description)

  /** The host memory in which conversations whose slots are taken are parked (docs/design.md,
    * "Parked conversations"), or why none are parked. None where the store is switched off.
    */
  def parkedIn: Option[Either[String, Long]] = loaded.parkedIn

  /** How a CUDA model's experts were loaded onto the device at load. */
  def expertsSaid: Option[String] = loaded.experts

  /** The positions a request can reach. This is `contextSize`, or less where the engine chose
    * the context for several requests together and shared the device's memory among them. A
    * request can end before it reaches that limit when memory runs short
    * (`FinishReason.Context` says so).
    */
  def slotContext: Int = loaded.slotContext
  private[scallama] def goesOn: Boolean = loaded.goesOn

  def backendName: String = loaded.name
  private[scallama] def encoderDeviceError = loaded.deviceError
  private[scallama] def decoderRecovery = loaded.recovery.get
  private[scallama] def encoderCpuFallbacks: Long = loaded.encoderCpuFallbacks

  /** What the backend says about its device and the choices it measured for this model. */
  lazy val backendDescription: Seq[String] = loaded.lines.tail

  /** What the backend has found out since, while serving. */
  def backendAfterWork: Seq[String] = loaded.reportBackend.toSeq.flatMap(_.afterWork)

  /** How many passes the device was given early, before the host launched them, since the model
    * loaded, and how many of those had to be run again. None where the backend counts none.
    */
  def backendForeseenPasses: Option[Foreseen] = loaded.reportBackend.flatMap(_.foreseenPasses)

  /** The choices the backend made at load that can be tried while serving, how one of them is
    * taken in place of the current variant, and how what was taken is kept for the next start
    * (`Backend.tunables`, `Tune`). Each of these operations is done on the engine thread between
    * two passes, so requests may be generating. That is what a choice is tried with.
    */
  def tunables: Seq[Tunable]                            = aside(_.tunables, changesTuning = false).getOrElse(Seq.empty)
  def take(what: String, rows: Int, way: String): Unit = betweenPasses(Command.take(loaded.reportBackend, what, rows, way))
  // A tuning trial can change the single-request profile even when the displayed variant stays the same.
  private[scallama] def take(what: String, rows: Int, way: String, trial: Boolean): Unit = aside(_.take(what, rows, way, trial), changesTuning = true): Unit
  def keepTaken(): Unit                                 = aside(_.keepTaken(), changesTuning = false): Unit

  private[scallama] def tunePaged(reach: Int, say: String => Unit): Unit =
    TunePaged.check(this, reach, say)
    aside(_ => TunePaged.measure(loaded.decoder.get, tokenizer, parallel, contextSize, reach, say), changesTuning = true).getOrElse(throw IllegalStateException("engine closed during tune"))

  /** The temperature of the device in degrees Celsius, where the backend can report it. It is
    * read from the driver, not from the device, so it does not wait for a pass.
    */
  def temperature: Option[Int] = loaded.reportBackend.flatMap(_.temperature)

  private def betweenPasses(command: Command.BetweenPasses): Unit = submit(command, command.reply): Unit

  /** Asks the backend something on the engine thread between two passes. Returns nothing if
    * the engine is closed.
    */
  private def aside[A](ask: Backend => A, changesTuning: Boolean): Option[A] =
    val answer = new java.util.concurrent.atomic.AtomicReference(Option.empty[A])
    betweenPasses(Command.Aside(() => answer.set(loaded.reportBackend.map(ask)), new CompletableFuture(), changesTuning))
    answer.get

  /** How many positions of the context `prompt` takes. This is for a caller that asks before it
    * sends something that may not fit.
    */
  def promptLength(prompt: Prompt): Either[Rejection, Int] = promptLength(CompletionRequest(prompt))

  /** How many positions of the context `request` takes, with the prompt shape and the tool
    * grammars that the whole request uses.
    */
  def promptLength(request: CompletionRequest): Either[Rejection, Int] =
    val native = request.nativeEnvelope(strictToolFormat, reasonsBeforeCall, template.exists(_.reasonsBeforeJson))
    prompts.encode(native.prompt, autoTools = native.automaticNativeTools, json = native.jsonAnswer).map(_.inputs.length)

  private def logProbsRefusal(request: CompletionRequest, spoken: Boolean): Either[Rejection, Unit] =
    if request.logProbs.isEmpty then Right(())
    else if spoken then Left(Rejection.Unsupported("log probabilities are not available in a spoken answer"))
    // (Among several requests, an assistant drafts for those it can, and the others continue alongside them.)
    else if !loaded.mode.allowsLogProbs(options.parallel) then Left(Rejection.Unsupported("log probabilities are not available with a draft model or an assistant (speculative decoding)"))
    else if request.grammar.isDefined || request.constrainedNativeTools || request.strictTool.isDefined then
      Left(Rejection.Unsupported("log probabilities are not available with a JSON schema, strict tools or a grammar"))
    else Right(())

  /** Generates a completion. `onText` receives the decoded text and special-token IDs as they
    * are produced, on the engine thread. If it throws, for example because a client went away,
    * this generation stops and the exception is rethrown to the caller.
    */
  def complete(request: CompletionRequest)(onText: SampledText => Unit = _ => (), onTokens: Seq[TokenLogProb] => Unit = _ => ()): Either[Rejection, CompletionResult] =
    val native = request.nativeEnvelope(strictToolFormat, reasonsBeforeCall, template.exists(_.reasonsBeforeJson))
    for
      _       <- generating
      _       <- RequestValidation.sampling(native.sampling)
      _       <- logProbsRefusal(native, spoken = false)
      grammar <- constraints.sampler(native)
      encoded <- prompts.encode(native.prompt, autoTools = native.automaticNativeTools, json = native.jsonAnswer)
      result  <- {
        val rests = if config.remembers then Job.resting(encoded.inputs, prompts.stopTokens) else Nil
        val job = Job(native, encoded, onText, metrics, tokenizer, rests, constrained = prompts.afterReasoning(native, grammar, grammarVocabulary), onTokens = onTokens, silent = prompts.mediaTokens)
        try submit(Command.Generate(job), job.result)
        catch case interrupted: InterruptedException =>
          job.result.cancel(false): Unit
          throw interrupted
      }
    yield result

  /** A spoken answer to `encoded`, sent as a request among the others. Words go to `onText` and
    * sound goes to `onSound` while it is being made, and the whole answer comes back at the end.
    */
  private def spoken(request: CompletionRequest, encoded: Encoded, continuing: Boolean, speaking: Lfm3Voice, onText: String => Unit, onSound: Array[Float] => Unit): Either[Rejection, Spoken] =
    val output = SpeechOutput(continuing, onSound)
    val job   = Job(request.copy(maxTokens = Math.min(request.maxTokens, EngineLimits.MostSpeech)), encoded, chunk => onText(chunk.text), metrics, tokenizer, aloud = Some(output.aloud))
    submit(Command.Generate(job), job.result).map(r => Spoken(r.text, output.samples, speaking.rate, r.promptTokens, r.completionTokens, r.finish))

  /** The samples per second of the model's speech, if the model speaks. */
  def speechRate: Option[Int] = voice.filter(_ => speaks).map(_.rate)

  /** Reads `text` out as sound, in a female or a male voice and in `language` (a code such as
    * `de`, or a name). Only models with a voice can do this. `onSound` is given the sound as it
    * is made, a segment of samples at a time, on the engine thread.
    */
  def readOut(text: String, voice: String = "female", language: String = "en", sampling: SamplingParams = SamplingParams())(
      onSound: Array[Float] => Unit = _ => ()
  ): Either[Rejection, Spoken] =
    for
      speaking <- this.voice.filter(_ => speaks).toRight(mute)
      _        <- RequestValidation.sampling(sampling)
      prompt    = Lfm3Voice.readOutPrompt(text, voice, language)
      _        <- Preparation.prompt(prompt)
      encoded   = prompts.encodeText(prompt)
      said     <- spoken(CompletionRequest(Prompt.Raw(text), sampling, EngineLimits.MostSpeech), encoded, continuing = false, speaking, _ => (), onSound)
    yield said

  /** The answer to a chat prompt in words and in speech: the model writes a little, speaks it,
    * and so on. Words and sound are given to `onText` and `onSound` as they are made, on the
    * engine thread, and come back whole at the end.
    */
  def completeAloud(request: CompletionRequest)(onText: String => Unit = _ => (), onSound: Array[Float] => Unit = _ => ()): Either[Rejection, Spoken] =
    for
      _        <- RequestValidation.sampling(request.sampling)
      _        <- logProbsRefusal(request, spoken = true)
      _        <- Either.cond(request.grammar.isEmpty && !request.constrainedNativeTools && request.strictTool.isEmpty, (), Rejection.Unsupported("structured generation requires a text response"))
      marks    <- speechMarks.toRight(mute)
      speaking <- voice.toRight(mute)
      encoded  <- prompts.encode(request.prompt)
      // The turn starts directly with words and speech, without the reasoning block that a written answer begins with.
      unreasoned = Input.tokens(tokenizer.encode("<think></think>"))
      opened     = if encoded.inputs.endsWith(unreasoned) then encoded.inputs.dropRight(unreasoned.length) else encoded.inputs
      said     <- spoken(request, encoded.copy(inputs = opened :+ Input.token(marks.mixedStart)), continuing = true, speaking, onText, onSound)
    yield said

  /** The segments in which a video is looked at part by part: each is as long as this model
    * can be shown at the usual size and rate of its frames.
    */
  private[scallama] def videoParts(video: Array[Byte]): Either[Rejection, Seq[Stretch]] =
    for
      eyes  <- prompts.videoInput
      parts <- Video.parts(video, eyes, hearing.filter(_ => prompts.supportsAudio), videoRoom(slotContext)).left.map(Rejection.InvalidInput(_))
    yield parts

  private lazy val watching = Watching(this)

  /** The answer to `question` about a video that is looked at part by part (see [[Watching]]).
    * This is for videos too long to be shown whole in frames of a size that says anything.
    * `onNote` receives the note on each part as it is made, together with the part's number.
    */
  def watch(video: Array[Byte], question: String)(onNote: (Int, PartNote) => Unit = (_, _) => ()): Either[Rejection, Watched] =
    generating.flatMap(_ => WorkQueue.current(workQueue).duringWatch(watching.answer(video, question, onNote)))

  /** The `k` most likely next tokens after `prompt`, with their log-probabilities. */
  def nextTokenLogProbs(prompt: Prompt, k: Int): Either[Rejection, Seq[(Int, Double)]] =
    generating.flatMap(_ => prompts.encode(prompt)).flatMap { encoded =>
      val reply = new CompletableFuture[Either[Rejection, Seq[(Int, Double)]]]
      submit(Command.Probe(encoded, k, reply), reply)
    }

  /** The logit lens over `prompt`: what the state after each requested layer, at each requested
    * position, would make the model say next, together with what it actually says
    * ([[scallama.model.Lens]]).
    */
  def lens(prompt: Prompt, ask: LensAsk): Either[Rejection, LensReading] =
    Lens.refusal(config).map(why => Rejection.Unsupported(s"the lens does not read $modelName: $why")).toLeft(())
      .flatMap(_ => prompts.encode(prompt))
      .filterOrElse(_.inputs.forall(_.isToken), Rejection.InvalidInput("the lens reads text only: the prompt has an image, a recording or a video in it"))
      .flatMap(encoded => Lens.taps(config, ask, encoded.inputs.length).left.map(Rejection.InvalidInput(_)).map(encoded -> _))
      .flatMap { (encoded, taps) =>
        val reply = new CompletableFuture[Either[Rejection, LensReading]]
        submit(Command.Lens(encoded.inputs, taps, ask.top, reply), reply)
      }

  /** A model that reads a text as a whole has nothing to say about what comes next. */
  private def generating: Either[Rejection, Unit] =
    Either.cond(config.causal, (), Rejection.Unsupported(s"$modelName reads a text as a whole and does not generate"))

  /** Whether the model was made to turn texts into vectors. */
  def embeds: Boolean = config.pooling.isDefined

  /** The embedding of `text`: a unit vector (its Euclidean length is one). Texts are compared by the angle between
    * their vectors. Only models made for it have one.
    */
  def embed(text: String): Either[Rejection, Embedding] = embedAll(Seq(text)).map(_.head)

  /** Texts in request order. Truncation preserves the tokenizer's required closing token. */
  def embedAll(texts: Seq[String], truncate: Boolean = false): Either[Rejection, Seq[Embedding]] =
    EmbeddingRequests.text(this, texts, truncate, () => false)

  private[scallama] lazy val embeddingWorkspace = EmbeddingLimits.forModel(config)

  /** Extra input limit for encoders whose entire text must fit a single compute pass. */
  private[scallama] def wholeLimit: Int = if config.architecture.textEncoder then config.trainedContext else config.wholeLimit.fold(Int.MaxValue)(Math.min(_, batchRows))

  // Twice the rows where a model of experts fits at its context with room to spare. Where the
  // engine chooses the context, this uses the initial caches, because experts borrow what
  // conversations have not needed yet. The choice reads the free memory, so stable batching,
  // whose texts a later start repeats, keeps one fixed row count.
  private def passRows(backend: Backend, context: Int, drafting: => Boolean): Int = if batchRows != Transformer.DefaultBatch || options.stableBatching then batchRows else
    val sized = if options.contextAsFits then context.min(SessionCache.First) else context
    val rowBytes = kvRowBytes(if options.kvCacheType == KvCacheType.Q8 then KvCacheType.Q8 else KvCacheType.Native)
    LoadParts.passRows(backend, gguf, config, sized, options.parallel, rowBytes, if drafting then decoder.bytes(sized, rowBytes) else 0L)

  /** The rows that go through a layer together. A model that reads a prompt as a whole and can
    * be shown images needs room for their rows in one pass.
    */
  private def batchRows: Int = if !config.causal && vision.isDefined then EngineLimits.WholeWithImages else Transformer.DefaultBatch

  /** Whether the model was made to answer questions about a state with probabilities. */
  def decides: Boolean = decider.isDefined

  /** The answers to the questions of `request`, each from one reading of its prompt and
    * without generating anything. Only models made for this can.
    */
  def decide(request: DecisionRequest): Either[Rejection, Decisions] =
    for
      asking <- decider.toRight(Rejection.Unsupported(s"$modelName is not a decision model"))
      _      <- Either.cond(request.questions.nonEmpty, (), Rejection.InvalidInput("a decision request needs at least one question"))
      media  <- prompts.bare(request.files)
      heard   = media.sources.exists((_, prepared) => prepared match { case _: Prepared.Sound => true; case _ => false })
      seen    = Seen(media.inputs.length, if heard then 0 else request.files.length, heard)
      shown  <- asking.batch(request, seen).traverse(_.flatMap { ask =>
        val rows = media.inputs.length + ask.tokens.length
        Either.cond(rows <= wholeLimit, ask.copy(media = media.inputs), Rejection.PassOverflow(rows, wholeLimit))
      })
      reply   = new CompletableFuture[Either[Rejection, Seq[Seq[Double]]]]
      scores <- submit(Command.Decide(shown, media.sources, reply), reply)
    yield Decisions(request.questions.zip(scores).map((question, of) => question.id -> asking.answer(question, of, seen)), Ask.tokens(shown))

  /** Decides something nobody asked, if this is a decision model on a card. The first decision
    * of a process waits for the classes and the compiled code of all that is on its way. That
    * takes ten times as long as the next decision. What fails here is reported to the first
    * caller. (On the processor, that caller would wait for the reading itself.)
    */
  private[scallama] def rehearse(): Unit =
    if decides && loaded.reportBackend.exists(_.cudaOrdinal.isDefined) then scala.util.Try(decide(DecisionRequest.Rehearsal)): Unit

  private[scallama] def submit[A](command: Command, reply: CompletableFuture[Either[Rejection, A]]): Either[Rejection, A] =
    val unavailable = loaded.refusal
    if !state.ready || unavailable.nonEmpty then Left(unavailable.getOrElse(Rejection.Closed))
    else
      lifecycle.requesting(Some(reply)) {
        enqueue(command, reply, lifecycle.refusal(loaded.refusal.getOrElse(Rejection.Closed)), submitHook.get())
      }

  /** Test hook: how many commands are still queued for the worker. */
  private[scallama] def queued: Int = inbox.size

  /** Test hook: waits at most `millis` for the worker thread to end. */
  private[scallama] def awaitWorker(millis: Long): Boolean = { lifecycle.thread.join(millis); !lifecycle.thread.isAlive }

  /** Test hook: records a sticky fault for this engine's device, as a failed CUDA call would. */
  private[scallama] def failDevice(error: CudaError): Unit = loaded.reportBackend.flatMap(_.cudaOrdinal).foreach(device => CudaError.observed(device, error))

  private lazy val releaseDraft: Unit = draftGguf.filterNot(f => (f eq gguf) || mediaGguf.contains(f)).foreach(_.close())
  private lazy val releaseFiles: Unit =
    scala.util.Using.Manager { use =>
      use(gguf)
      mediaGguf.filterNot(_ eq gguf).foreach(file => use(file): Unit)
      use((() => releaseDraft): AutoCloseable)
      loaded.recovery.foreach(_.close())
    }.get

  // Even an engine that has failed may still have a worker serving fallback work.
  def close(): Unit =
    lifecycle.shutdown()
    lifecycle.awaiting { releaseOnExit = true } {
      lifecycle.join()
      releaseFiles
      loaded.decoder.flatMap(_.backend.admissionFailure).foreach(throw _)
    }

  /** Test hook: the worker throws `error` at its next command, as a failing device would. */
  private[scallama] def failWorker(error: Throwable): Unit =
    inbox.offer(Command.Aside(() => throw error, new CompletableFuture(), false)): Unit

  /** Body of the engine thread: loads the model, then schedules until shut down. */
  // A failed load or worker, fatal errors included, marks the engine gone and answers its callers.
  @scala.annotation.nowarn("msg=Catching Throwable") private def run(): Unit =
    try
      def load(layout: PrefixSharing, omitted: Option[String], resume: Option[DenseLoading.Boundary] = None): Unit =
        def layers = if config.architecture.textEncoder || options.device == Device.Cpu then 0 else denseRequest(layout, omitted.isEmpty, 0, None).retryLayers
        DenseLoading.place(initialPositions, !started.isDone, layers, options.contextAsFits, resume)((n, limit) => openBackend(layout, omitted.isEmpty, n, limit))(
          (b, release, limit) => serve(b, omitted, release, limit))
      try load(paired, None)
      catch
        case error: RuntimeException if !started.isDone && config.architecture.textEncoder && options.device == Device.Auto && DenseLoading.shortage(error) =>
          Console.err.println(s"$modelName: encoder weights do not fit on the card, loading on the processor")
          DenseLoading.using(CpuBackend(preparing = options.preparing))((b, release) => serve(b, None, release))
        case scallama.cuda.CudaError.Terminal(e) if !started.isDone && config.pooling.isDefined =>
          Console.err.println(s"$modelName: ${e.getMessage}. Using the processor for embeddings.")
          DenseLoading.using(CpuBackend.forModel(config.architecture, gguf, options.kvCacheType, options.preparing))((b, release) => serve(b, None, release))
        case retry: LoadParts.WithoutPartner if retry.getSuppressed.isEmpty =>
          releaseDraft
          load(alone, Some(retry.getMessage), retry.boundary)
    catch case error: Throwable =>
      // The engine reports that it is gone before anything is torn down. That way readers stop
      // sending work, and every caller still waiting gets an answer.
      lifecycle.failed()
      if !started.completeExceptionally(error) then Console.err.println(s"$modelName worker stopped: ${Messages.text(error)}")
    finally
      try
        beforeTeardown.get()()
        val reason = lifecycle.close()
        Iterator.continually(Option(inbox.poll())).takeWhile(_.isDefined).flatten.foreach(_.abandon(reason))
      finally if releaseOnExit then releaseFiles

  private def serve(backend: Backend, omittedAtOpen: Option[String], release: () => Unit, limit: Option[Int] = None): Unit =
    if config.architecture.textEncoder then
      EncoderWorker.serve(backend, gguf, config, tokenizer, contextSize, options, inbox, release, () => lifecycle.failed()) { (encoder, lines) =>
        if encoder.refusal.isEmpty then lifecycle.ready() else lifecycle.failed()
        started.complete(Described(lines, encoder, contextSize, DraftMode.Off, None, None, false, decoder.invalid, requested)): Unit
      }
    else LoadParts.withVision(backend, vision)(eyes => serveDecoder(backend, omittedAtOpen, limit, eyes))

  private def serveDecoder(backend: Backend, omittedAtOpen: Option[String], limit: Option[Int], eyes: => Option[scallama.vision.ImageEncoder]): Unit = scala.util.Using.Manager { use =>
    lazy val tower = eyes
    // The rows of a pass depend on what experts and caches find free (`passRows`). So an image
    // encoder that cannot free its memory for them is loaded before that number is chosen.
    if config.experts.nonEmpty && vision.exists(!_.givesWay) then tower: Unit
    def drafting = omittedAtOpen.isEmpty && decoder.declined(backend).isEmpty
    val model = options.preparing.during(Preparing.Step.Weights)(Transformer(backend, gguf, passRows(backend, limit.getOrElse(contextSize), drafting), positions = limit.getOrElse(contextSize)))
    // Sequence slots are created as requests need them. What a backend keeps in spare memory
    // (experts, decoded weights) must leave room for them. The measurement of the multiplication
    // variants already needs to know how much room they must leave.
    val leftOut = omittedAtOpen.orElse(model.placement.flatMap(_.declinedDraft))
    val asked = if leftOut.isDefined then alone else paired
    val choice = if asked.active && model.placement.exists(_.count == config.layers) then asked.copy(unmet = Seq("all decoder layers are on the processor")) else asked
    val sharing = choice.active
    val free = backend.admitting(backend.deviceMemory).map(_.free)
    val pages = Option.when(sharing)(backend.pageAllocation(model.placement.fold(backend.kvCacheBytes(KvPages.BlockSize, config.kvWidths.toIndexedSeq))(_ => model.cacheBytes(KvPages.BlockSize))))
    // One memory for all slots, where the engine uses it (`SlotPool.chosen`): what the caches may
    // take of the memory that is free now.
    val pageBytes = model.cacheBytes(KvPages.BlockSize)
    // A cache in one piece joins where nothing else takes memory for a sequence: no state next to
    // it, no draft, no rows taken out.
    val whole = !config.wholeText && !config.remembers && !options.pastContext && options.draftModel.isEmpty
    def pooled(room: Long) =
      pages.fold(SlotPool.whole(room, pageBytes, options.parallel, limit.getOrElse(contextSize))(n => Math.ceilDiv(model.cacheBytes(n), pageBytes)))(SlotPool.within(room, _, options.parallel, limit.getOrElse(contextSize)))
    // Sized here for the context of a slot, and again once all else is on the card (`shared`).
    val pool = free.filter(_ => SlotPool.chosen(model.placement.isEmpty && config.experts.isEmpty && options.parallel > 1 && (sharing || whole))).flatMap(bytes => pooled(SlotFit.room(bytes)))
    val ordinary = if config.wholeText && model.placement.isEmpty then contextSize else Engine.slotContext(model.placement.fold(limit.getOrElse(contextSize))(p => limit.getOrElse(contextSize).min(p.context)), options, free, model.cacheBytes, pages, pool)
    model.placement.foreach(p => DenseLoading.selected(p.count, ordinary))
    val initialFirst = model.firstPositions
    val kv = Engine.cacheBudget(ordinary, options.parallel, free, model.cacheBytes, pages, grows = backend.growsKv, first = initialFirst)
    val state = config.statePlanes(ordinary, ordinary.min(initialFirst))
    val laterState = LoadParts.laterState(model, ordinary, options.parallel, initialFirst)
    backend.reserve(kv.reserved + laterState, kv.lending + laterState)
    val tuneAttention = decoder.trials(model, ordinary)
    // The engine keeps a draft model or an assistant that it took by itself only where the device
    // has room for it, where it loads, and where the keys and values are in the native format.
    // If the engine kept the keys and values in 8 bits for the context, that choice came first.
    // The device is asked only when there is a pool, because the question makes the encoders
    // release their workspaces.
    val beforeParts = pool.flatMap(_ => backend.admitting(backend.deviceMemory)).map(_.free)
    val ears = hearing.map(input => LoadParts.component("sound encoder")(input.encoder(backend)))
    val talker = for speaking <- voice; marks <- speechMarks yield (LoadParts.component("speaker")(speaking.speaker(backend)), marks)
    val excluded = leftOut.orElse(decoder.invalid).orElse(Option.when(model.placement.nonEmpty && decoder.unasked && decoder.assistant.nonEmpty)("the native assistant needs the target KV on the card")).orElse(decoder.declined(backend))
    if leftOut.isEmpty && decoder.unasked && decoder.standalone.isDefined && model.placement.nonEmpty then
      excluded.foreach(why => throw LoadParts.WithoutPartner(IllegalArgumentException(why)))
    val proposed = LoadParts.standalone(decoder, excluded, model, ordinary, tokenizer, options.splitDraftWidth)(s => use((() => s.release()): AutoCloseable): Unit)
    import proposed.{draft, leftOut as omitted}
    val assisting = decoder.assistant.filter(_ => omitted.isEmpty)
    val pairedAutomatically = decoder.unasked && (assisting.nonEmpty || draft.nonEmpty)
    val (assistant, limitWithExperts) = LoadParts.partner(pairedAutomatically) {
      val assistant = assisting.map { (file, config) =>
        LoadParts.component("assistant")(Assisting[model.type](model, file, config, options.parallel))
      }
      // Size the cache after loading the encoder. Otherwise its resident weights and buffers
      // would come out of the space set aside for experts.
      if vision.nonEmpty then LoadParts.beforeFirst(model, ordinary, pages, state)(tower): Unit
      val each = if options.contextAsFits then LoadParts.residentContext(model, ordinary, options.parallel, pages, kv, draft, state, resident = decoder.predicts(sharing)) else ordinary
      (assistant, each)
    }
    val predictor = decoder.prediction(model, kv.reserved + laterState, limitWithExperts, sharing)(use)
    val ahead = decoder.ahead(model, limitWithExperts, sharing, alone = omitted.nonEmpty)
    val each = predictor.fold(limitWithExperts)(_.context)
    // Anything that came to the card after the pool was sized (a sound encoder, a speaker, a
    // draft, an assistant, an image encoder, a prediction block) stays there, with the scratch it
    // took as it loaded. The pool's room is counted without it, as it is counted without the
    // scratch.
    val parts = beforeParts.flatMap(before => backend.admitting(backend.deviceMemory).map(before - _.free)).getOrElse(0L)
    val shared = pool.map(first => free.flatMap(bytes => pooled(SlotFit.room(bytes, parts))).getOrElse(first))
    tuneAttention(each, pairedAutomatically)
    val (scheduler, experts, recovery) = LoadParts.partner(pairedAutomatically) {
      model.placement.foreach(p => DenseLoading.selected(p.count, each))
      val recovery = DecoderRecovery(backend, () => EngineLoader.replay(gguf, EngineLoader.replayOptions(options, each)))
      val lookup = PromptLookup.chosen(config, measuring = options.measuring).filter(_ => options.promptLookup)
      val atEach = LoadParts.rebudget(model, kv, ordinary, each, options.parallel, free, pages, initialFirst, initialFirst)
      val first = LoadParts.slotFirst(model, atEach, draft, each, sharing, initialFirst)
      val chosen = LoadParts.rebudget(model, atEach, each, each, options.parallel, free, pages, initialFirst, first)
      val scheduler = Scheduler(model, draft.map(_.session), tower, ears, talker, (if leftOut.nonEmpty then plainOptions else options).copy(contextSize = each, kvCacheType = backend.kvFormat), sharing, metrics, stopTokens, inbox, assistant, () => !lifecycle.state.ready,
        predictor = predictor, ahead = ahead.layer, weights = s"${gguf.path.getFileName}:${gguf.byteSize}", lookup = lookup.isDefined, lookupRequests = lookup.getOrElse(0), onFatal = (error, reason) => { lifecycle.failed(reason); recovery.observe(error) }, firstPositions = Some(first), pool = shared)
      use((() => scheduler.releaseSlots(includeDraft = false)): AutoCloseable)
      if sharing then model.configurePages(options.parallel, each)
      val allocated = pages.filter(_ => model.placement.isDefined).fold(scheduler.initialCacheBytes)(_.cache(each, options.parallel))
      val loaded = LoadParts.experts(model, chosen, allocated, draft, each, pairedAutomatically, predictor.isDefined)
      val experts = loaded.map(LoadParts.placementLine(_, each, contextSize, config, options.contextAsFits,
        gguf.byteSize + draftGguf.filter(_ => draft.isDefined).fold(0L)(_.byteSize)))
      (scheduler, experts, recovery)
    }
    model.placement.foreach(_.description: Unit)
    if omitted.nonEmpty then releaseDraft
    val description = backend.name +: backend.describe
    shared.foreach(pool => Console.err.println(Messages.slotPool(options.parallel, pool.pages * pageBytes)))
    backend.servingReady()
    lifecycle.ready()
    started.complete(Described(description, model, each, DraftMode.of(assistant, draft, predictor, ahead.layer), experts.map(backend.servingLine), scheduler.parkedIn, scheduler.promptLookup, omitted.orElse(ahead.leftOut), choice.afterLoad(omitted).copy(copies = scheduler.forks), Some(recovery), scheduler.goesOn, drafts = () => ahead.layer.forall(_.most > 0)))
    scheduler.schedule()
  }.get

object Engine:
  export EngineLoader.load
  export CacheSizing.{slotContext, residentContext, fittingContext, cacheBudget, CacheBudget}
