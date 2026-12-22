package scallama

import scallama.audio.{AudioInput, Lfm3Voice}
import scallama.sampling.{ConstrainedSampler, GrammarVocabulary, SamplingParams}
import scallama.backend.{Backend, CpuBackend, Foreseen, KvCacheType, KvPages, KvWanted, Measuring, Preparing, Tunable}
import scallama.cuda.{CudaBackend, CudaError}
import scallama.decision.{Ask, Decider, DecisionRequest, Decisions, Seen}
import scallama.gguf.GgufFile
import scallama.model.{Architecture, Assisting, DenseRequest, DeviceNeeds, Input, Lens, LensAsk, LensReading, ModelConfig, ModelStore, SessionCache, Transformer}
import scallama.tokenizer.{ChatFormat, ChatTemplate, SampledText, Stretch, Tokenizer, ToolChoice}
import scallama.video.Video
import scallama.vision.ImageInput
import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}

/** A loaded model that serves requests on its backend's owning thread.
  *
  * All model work runs on one dedicated thread, because a CUDA context is bound to an OS thread
  * and the model's scratch memory serves one forward pass at a time. That thread runs a
  * scheduler: requests from any thread (including virtual threads) are admitted into free
  * sequence slots, and every step advances all active sequences in one forward pass, so
  * concurrent requests share the cost of reading the weights. A sequence that is still reading
  * its prompt takes part with a chunk of it, one that is generating with a single token.
  *
  * Decoder slots keep their key/value cache between requests. A request that continues what an idle
  * slot holds takes that slot, so a conversation that extends an earlier prompt only evaluates
  * the new tokens. A BERT text encoder processes complete embedding batches on that thread.
  *
  * A request that cannot be carried out for a reason its caller has to reckon with comes back
  * as a [[Rejection]]. Exceptions are left for what should not happen: a failing device, or a
  * consumer of the text that throws.
  */
final class Engine private[scallama] (val modelName: String, gguf: GgufFile, openDraft: Boolean => Option[GgufFile], mediaGguf: Option[GgufFile], options: EngineOptions, makeBackend: Option[() => Backend] = None)
    extends AutoCloseable:
  import EngineLoader.{Described, DraftMode}

  require(options.parallel >= 1 && options.parallel <= Transformer.MaxLogitRows, s"parallel must be 1 to ${Transformer.MaxLogitRows}")
  val config: ModelConfig = ModelConfig.fromGguf(gguf)
  private def layout(pairs: Boolean) = PrefixSharing.choose(options, config, hasMedia, pairs)
  private val requested = layout(false)
  private val plainOptions = options.copy(draftModel = None, assistantModel = None)
  private lazy val alone = PrefixSharing.choose(plainOptions, config, hasMedia)
  // An automatic decoder may veto pages only after validation. An eligible explicit
  // request for pages wins before the decoder file needs opening.
  private val draftGguf = openDraft(options.prefixSharing.contains(true) && requested.active)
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
  /** The most positions a sequence can have: what was asked for, or all the model was trained
    * for where the engine chooses (`EngineOptions.contextAsFits`). A sequence takes memory
    * for what it has reached, not for this; how far a request gets is `slotContext`.
    */
  val contextSize: Int = LoadParts.contextSize(config, modelName, options)
  // What the model needs of the GPU at the least, which the device is held to before
  // anything is compiled for it.
  private def kvRowBytes(format: KvCacheType): Int => Long =
    if format == KvCacheType.Q8 then KvCacheType.q8RowBytes else width => width * (if options.exact then 4L else 2L)
  // A cache begins small and grows (`Transformer.Session`), so that is what has to fit at first.
  private def footprint(format: KvCacheType, sharing: Boolean) =
    DeviceNeeds(gguf, mediaGguf.filter(_ => vision.isDefined || hearing.isDefined), config, batchRows, Math.min(contextSize, SessionCache.First), kvRowBytes(format)).withSharing(sharing)
  /** What the device chooses the format of the caches by, where the engine chooses it: every
    * sequence at all its context, and what asked for needs the native format.
    */
  private def kvWanted(sharing: Boolean, withPartner: Boolean) = Option.when(options.kvCacheType == KvCacheType.Auto) {
    val heads = config.attention.toSeq.filter(_.borrowed.isEmpty).map(_.headDim).toSet
    KvWanted(contextSize, options.parallel, footprint(KvCacheType.Native, sharing), footprint(KvCacheType.Q8, sharing), heads, (if withPartner then options.needsNativeKv else options.targetNativeKv), if options.exact then "float32" else "float16", Option.when(options.contextAsFits)(KvWanted.NativeFloor))
  }
  // The model as the device keeps what it saw of the card with it: its tensors by name,
  // shape and format, never its path.
  private val tensors = gguf.tensors.values.mkString("\n")
  private def initialPositions = if options.contextAsFits then contextSize.min(SessionCache.First) else contextSize
  private def denseRequest(layout: PrefixSharing, withPartner: Boolean, minimum: Int, limit: Option[Int]) =
    DenseRequest.fromEnvironment(DenseRequest(gguf, config, batchRows,
      limit.getOrElse(initialPositions), options.parallel, decoder.standalone.filter(_ => withPartner), (vision.nonEmpty && gemmaProjector.isEmpty) || hearing.nonEmpty || voice.nonEmpty,
      sharing = layout.active, minimum = minimum, assistant = withPartner && decoder.assistant.isDefined && !decoder.unasked,
      draftLimit = options.splitDraftWidth, automaticContext = options.contextAsFits && limit.isEmpty, compareProposer = withPartner && decoder.standalone.nonEmpty, aloneNative = options.targetNativeKv,
      plainBackend = withPartner && decoder.standalone.nonEmpty && layout.active == alone.active &&
        options.stableText(config, layout.active) == plainOptions.stableText(config, alone.active),
      explicitContext = !options.contextAsFits, imageRows = gemmaProjector.fold(0)(_.frameFloor), imageHeap = gemmaProjector.fold(0L)(_.encodingHeap)))
  // Only the worker opens a backend, after the tokenizer and prompt metadata are valid.
  private def openBackend(layout: PrefixSharing, withPartner: Boolean = true, minimum: Int = 0, limit: Option[Int] = None): Backend = makeBackend.fold[Backend] {
    EncoderWorker.device(options.device, config.pooling.isDefined) match
      case Device.Cpu => CpuBackend.forModel(config.architecture, gguf.tensors.values, options.kvCacheType, options.preparing)
      case _ if config.architecture.textEncoder => CudaBackend(deviceIndex = options.gpu, exact = options.exact, preparing = options.preparing, adapting = false, encoderOnly = true, stableBatching = options.stableBatching)
      case Device.Auto | Device.Cuda =>
        CudaBackend(deviceIndex = options.gpu, exact = options.exact, kvCacheType = options.kvCacheType, stableBatching = (if withPartner then options else plainOptions).stableText(config, layout.active), preparing = options.preparing, model = Some(tensors), scoreCap = config.attentionSoftCap,
          footprint = Some(footprint(options.kvCacheType, layout.active)), expertFiles = gguf +: draftGguf.filter(_ => withPartner).toSeq, measureExpertsAgain = options.measuring == Measuring.Anew,
          adapting = options.adapting, kvWanted = kvWanted(layout.active, withPartner), dense = Some(denseRequest(layout, withPartner, minimum, limit)))
  }(_())
  val tokenizer: Tokenizer = Vocabulary.checked(config, Tokenizer.fromGguf(gguf), gguf.tensor("token_embd.weight").rows)
  val parallel: Int        = options.parallel
  private[scallama] def weightBytes: Long = gguf.byteSize

  /** The image input, if the model came with one this engine can run. An image whose rows have
    * to be evaluated together must fit one batch along with a token of every other sequence.
    */
  private lazy val vision: Option[ImageInput] = mediaGguf.flatMap(LoadParts.vision(_, options))

  /** The audio input, if the same file has one this engine can run. */
  private lazy val hearing: Option[AudioInput] = mediaGguf.flatMap(AudioInput.open)

  /** The voice, if the same file has one this engine can run. */
  private lazy val voice: Option[Lfm3Voice] = mediaGguf.flatMap(Lfm3Voice.open)
  private lazy val gemmaProjector = vision.collect { case g: scallama.vision.Gemma3Vision if config.architecture == Architecture.Gemma3 => g }
  private def hasMedia: Boolean = vision.isDefined || hearing.isDefined || voice.isDefined
  private val speechMarks              = SpeechTokens.of(tokenizer)

  /** Whether the model can answer in speech. */
  def speaks: Boolean = voice.isDefined && speechMarks.isDefined

  /** What the model comes with for images, sound and speech that the engine does not know. */
  val unknownParts: UnknownParts = UnknownParts.of(modelName, mediaGguf, vision.isDefined, hearing.isDefined, voice.isDefined)

  /** What a request for speech is turned away with where the model has no voice here. */
  def mute: Rejection = Rejection.Unsupported(unknownParts.noSpeech.getOrElse(s"$modelName does not speak"))

  private val templateSource = ModelStore.chatTemplate(modelName, gguf)
  private[scallama] val template = ChatTemplate.select(config.architecture.id, tokenizer.specialToken(_).isDefined, templateSource)

  /** How the model's chat format was found: by its family's template, by the marks of a common format, or not. */
  val chatFormat: ChatFormat = ChatTemplate.found(config.architecture.id, tokenizer.specialToken(_).isDefined, templateSource)
  private val stopTokens = PromptEncoder.stopTokens(template, tokenizer)
  // The rest of the slot is for the words around a video and for the answer.
  private def videoRoom(context: Int): Int = (context.toLong * 3 / 4).toInt
  val strictToolFormat: StrictToolFormat = template.fold(StrictToolFormat.Unsupported)(StrictToolFormat.from)
  val supportsCoderTools: Boolean = strictToolFormat == StrictToolFormat.CoderXml
  private lazy val grammarVocabulary = GrammarVocabulary(tokenizer, stopTokens)

  /** Counters, latencies and occupancy of this engine; see [[Metrics]]. */
  val metrics: Metrics = Metrics()

  private val inbox            = new LinkedBlockingQueue[Command]
  private[scallama] lazy val workQueue = WorkQueue(servingLimits)
  private lazy val enqueue = QueueSubmission(inbox, workQueue)
  private[scallama] lazy val servingLimits =
    // A probability record is indivisible on the wire. UTF-16 units per
    // decoded vocabulary entry never exceed its byte length.
    val longest = (0 until tokenizer.vocabSize).iterator.map(tokenizer.rawBytes(_).length).max
    ServingLimits.resolve(minimumPart = ResponsePart.TextOverhead + 21L * (160L + 3L * longest), context = contextSize)
  private val lifecycle        = EngineLifecycle(inbox, () => run())
  /** Whether this engine can take work: `Ready` once its scheduler is built, `Failed` when
    * the worker cannot go on, `Closed` after a normal end. The server reads this.
    */
  def state: EngineState = lifecycle.state
  private val started          = new CompletableFuture[Described]   // what the backend says of itself, once the model is loaded
  /** Test hook: called when the worker reaches its teardown. It must exist before the
    * worker starts, because a load can fail before the rest of this object is initialised.
    */
  private[scallama] val beforeTeardown = new java.util.concurrent.atomic.AtomicReference[() => Unit](() => ())
  /** Test hook: called before and after a command is offered to the worker. */
  private[scallama] val submitHook = new java.util.concurrent.atomic.AtomicReference[String => Unit](_ => ())
  private val decider = config.decision.map(Decider(_, tokenizer, batchRows))
  private[scallama] val embeddingDimensions = EmbeddingDimensions.from(gguf, config)
  private[scallama] val embeddingModelName = modelName.stripSuffix(":latest")
  // Set when `close` runs on the worker thread, so teardown releases the model files after the worker has finished.
  private var releaseOnExit = false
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

  /** What the engine says of the format of the keys and values where it chose it: why they are
    * kept in 8 bits, or why in the native format though the context does not fit in it.
    */
  def kvCacheSaid: Option[String] = loaded.reportBackend.flatMap(_.kvChoice.said).filter(_ => loaded.decoder.flatMap(_.placement).isEmpty)
  private[scallama] def draftPrice(file: GgufFile): Option[String] = aside(_ => loaded.decoder.flatMap(_.placement).flatMap(_.pricedHint(file, options.splitDraftWidth)), changesTuning = false).flatten
  def denseSaid: Option[String] = loaded.decoder.flatMap(_.placement).map(_.description)

  /** The host memory the conversations whose slots are taken are parked in (docs/design.md,
    * "Parked conversations"), or why none are; None where the store is switched off.
    */
  def parkedIn: Option[Either[String, Long]] = loaded.parkedIn

  /** How a CUDA model's experts came to the device at load. */
  def expertsSaid: Option[String] = loaded.experts

  /** Positions a request can reach: `contextSize`, or less where the engine chose the
    * context for several requests together and shared the device's memory among them.
    * Short of memory a request can end before it (`FinishReason.Context` says so).
    */
  def slotContext: Int = loaded.slotContext
  private[scallama] def goesOn: Boolean = loaded.goesOn

  def backendName: String = loaded.name
  private[scallama] def encoderDeviceError = loaded.deviceError
  private[scallama] def decoderRecovery = loaded.recovery.get
  private[scallama] def encoderCpuFallbacks: Long = loaded.encoderCpuFallbacks

  /** What the backend says about its device and the choices it measured for this model. */
  lazy val backendDescription: Seq[String] = loaded.lines.tail

  /** What the backend has found out since, at work. */
  def backendAfterWork: Seq[String] = loaded.reportBackend.toSeq.flatMap(_.afterWork)

  /** How many passes the device was given ahead of the host's walk since the model loaded,
    * and how many of those had to be run again; none where the backend counts none.
    */
  def backendForeseenPasses: Option[Foreseen] = loaded.reportBackend.flatMap(_.foreseenPasses)

  /** The choices the backend made at load that can be tried at work, how one of them is
    * taken in place of what stands, and how what was taken is kept for the next start
    * (`Backend.tunables`, `Tune`). Each is done on the engine thread between two passes,
    * so requests may be generating: that is what a choice is tried with.
    */
  def tunables: Seq[Tunable]                            = aside(_.tunables, changesTuning = false).getOrElse(Seq.empty)
  def take(what: String, rows: Int, way: String): Unit = betweenPasses(Command.take(loaded.reportBackend, what, rows, way))
  // A tuning trial can change the singleton profile even when its displayed way stays the same.
  private[scallama] def take(what: String, rows: Int, way: String, trial: Boolean): Unit = aside(_.take(what, rows, way, trial), changesTuning = true): Unit
  def keepTaken(): Unit                                 = aside(_.keepTaken(), changesTuning = false): Unit

  private[scallama] def tunePaged(reach: Int, say: String => Unit): Unit =
    TunePaged.check(this, reach, say)
    aside(_ => TunePaged.measure(loaded.decoder.get, tokenizer, parallel, contextSize, reach, say), changesTuning = true).getOrElse(throw IllegalStateException("engine closed during tune"))

  /** The device's temperature in degrees Celsius, where the backend can say it. It is read
    * from the driver, not the device, so it does not wait for a pass.
    */
  def temperature: Option[Int] = loaded.reportBackend.flatMap(_.temperature)

  private def betweenPasses(command: Command.BetweenPasses): Unit = submit(command, command.reply): Unit

  /** Asks the backend something on the engine thread, between two passes; nothing if the
    * engine is closed.
    */
  private def aside[A](ask: Backend => A, changesTuning: Boolean): Option[A] =
    val answer = new java.util.concurrent.atomic.AtomicReference(Option.empty[A])
    betweenPasses(Command.Aside(() => answer.set(loaded.reportBackend.map(ask)), new CompletableFuture(), changesTuning))
    answer.get

  /** How many positions of the context `prompt` takes, for a caller that asks before it sends
    * what may not fit.
    */
  def promptLength(prompt: Prompt): Either[Rejection, Int] = prompts.encode(prompt).map(_.inputs.length)

  private def logProbsRefusal(request: CompletionRequest, spoken: Boolean): Either[Rejection, Unit] =
    if request.logProbs.isEmpty then Right(())
    else if spoken then Left(Rejection.Unsupported("log probabilities are not available in a spoken answer"))
    // (Among several requests an assistant drafts for those it can, and the others go on beside them.)
    else if !loaded.mode.allowsLogProbs(options.parallel) then Left(Rejection.Unsupported("log probabilities are not available with a draft model or an assistant (speculative decoding)"))
    else if request.grammar.isDefined || request.constrainedNativeTools || request.strictTool.isDefined then
      Left(Rejection.Unsupported("log probabilities are not available with a JSON schema, strict tools or a grammar"))
    else Right(())

  /** Generates a completion. `onText` receives the decoded text and special-token IDs as they are produced, on the engine thread;
    * if it throws (for example because a client went away) this generation stops and the
    * exception is rethrown to the caller.
    */
  def complete(request: CompletionRequest)(onText: SampledText => Unit = _ => (), onTokens: Seq[TokenLogProb] => Unit = _ => ()): Either[Rejection, CompletionResult] =
    val native = request.nativeEnvelope(strictToolFormat, reasonsBeforeCall)
    for
      _       <- generating
      _       <- RequestValidation.sampling(native.sampling)
      _       <- logProbsRefusal(native, spoken = false)
      grammar <- constraint(native)
      encoded <- prompts.encode(native.prompt, autoTools = native.automaticNativeTools)
      result  <- {
        val rests = if config.remembers then Job.resting(encoded.inputs, prompts.stopTokens) else Nil
        val job = Job(native, encoded, onText, metrics, tokenizer, rests, constrained = prompts.afterReasoning(native, grammar, grammarVocabulary), onTokens = onTokens, silent = prompts.mediaTokens)
        try submit(Command.Generate(job), job.result)
        catch case interrupted: InterruptedException =>
          job.result.cancel(false): Unit
          throw interrupted
      }
    yield result

  private def constraint(request: CompletionRequest): Either[Rejection, Option[ConstrainedSampler]] =
    def canPrefill(name: String): Boolean = request.prompt match
      case chat: Prompt.Chat =>
        supportsJsonTools && chat.choice == ToolChoice.Function(name) && chat.tools.nonEmpty &&
          request.grammar.exists(_.start.step(Array('{'.toByte)).isDefined)
      case _ => false
    if (request.constrainedNativeTools || request.grammar.nonEmpty) && (request.stop.nonEmpty || request.pastEnd) then
      Left(Rejection.InvalidInput("structured generation requires the grammar to control stopping"))
    else if request.constrainedNativeTools then request.prompt match
      case chat: Prompt.Chat if request.grammar.isEmpty && request.strictTool.isEmpty => nativeConstraint(request, chat).map(Some(_))
      case _ => Left(Rejection.InvalidInput("native tool grammars require a chat tool choice and control the entire response"))
    else if !request.strictTool.forall(canPrefill) then Left(Rejection.Unsupported("strict arguments require a named JSON tool call with an object schema"))
    else Right(request.grammar.map(g => ConstrainedSampler(grammarVocabulary, g, request.strictTool.isDefined)))

  private def nativeConstraint(request: CompletionRequest, chat: Prompt.Chat): Either[Rejection, ConstrainedSampler] =
    val grammars = Seq(request.autoTools.keySet, request.coderTools.keySet, request.gemmaTools.keySet).filter(_.nonEmpty)
    val names = chat.tools.flatMap { tool =>
      tool.objOpt.flatMap(_.get("function")).getOrElse(tool).objOpt.flatMap(_.get("name")).flatMap(_.strOpt)
    }
    val forced = chat.choice match
      case ToolChoice.Function(name) => Some(name)
      case _                         => None
    val required = chat.choice == ToolChoice.Required
    val multiple = request.parallelToolCalls && forced.isEmpty
    val keys = grammars.head
    val matching = forced match
      case Some(name) => keys == Set(name) && names.count(_ == name) == 1
      case None       => chat.tools.size == keys.size && names.toSet == keys

    if grammars.size != 1 then Left(Rejection.InvalidInput("a request must use a single native tool grammar format"))
    else if !matching then Left(Rejection.InvalidInput("tool grammars must match the offered candidates or the named function"))
    else if multiple && !strictToolFormat.allowsParallel then Left(Rejection.Unsupported("this template does not support parallel strict tool calls"))
    else if required && !strictToolFormat.allowsParallel then Left(Rejection.Unsupported("this template cannot select a required tool from several constrained candidates"))
    else if !keys.forall(strictToolFormat.validName) then Left(Rejection.InvalidInput(strictToolFormat.nameProblem(keys.find(!strictToolFormat.validName(_)).getOrElse(""))))
    else strictToolFormat match
      case StrictToolFormat.QwenJson | StrictToolFormat.LlamaJson if request.autoTools.nonEmpty && (forced.isEmpty || reasonsBeforeCall(chat)) =>
        if !request.autoTools.values.forall(_.start.step(Array('{'.toByte)).isDefined) then Left(Rejection.InvalidInput("tool grammars must accept object arguments"))
        else template.flatMap(ConstrainedSampler.automatic(grammarVocabulary, _, request.autoTools, chat.thinking, multiple, required || forced.nonEmpty))
          .toRight(Rejection.Unsupported("automatic JSON tool grammars require a native JSON tool template"))
      case StrictToolFormat.GraniteXml | StrictToolFormat.CoderXml if request.coderTools.nonEmpty =>
        Right(ConstrainedSampler.coder(grammarVocabulary, request.coderTools, forced, multiple, granite = strictToolFormat == StrictToolFormat.GraniteXml,
          thinking = chat.thinking, required = required))
      case StrictToolFormat.Gemma if request.gemmaTools.nonEmpty =>
        val inThought = template.exists(_.responseOpening(chat.messages, chat.thinking).nonEmpty)
        Right(ConstrainedSampler.gemma(grammarVocabulary, request.gemmaTools, forced, multiple, required, inThought))
      case _ => Left(Rejection.Unsupported("the tool grammar does not match this model's native tool template"))

  /** A spoken answer to `encoded`, as a request among the others: words go to `onText` and
    * sound to `onSound` while it is being made, and all of it comes back at the end.
    */
  private def spoken(request: CompletionRequest, encoded: Encoded, continuing: Boolean, speaking: Lfm3Voice, onText: String => Unit, onSound: Array[Float] => Unit): Either[Rejection, Spoken] =
    val output = SpeechOutput(continuing, onSound)
    val job   = Job(request.copy(maxTokens = Math.min(request.maxTokens, EngineLimits.MostSpeech)), encoded, chunk => onText(chunk.text), metrics, tokenizer, aloud = Some(output.aloud))
    submit(Command.Generate(job), job.result).map(r => Spoken(r.text, output.samples, speaking.rate, r.promptTokens, r.completionTokens, r.finish))

  /** The samples per second of what the model speaks, if it does. */
  def speechRate: Option[Int] = voice.filter(_ => speaks).map(_.rate)

  /** Reads `text` out: the sound of it, in a female or a male voice and in `language` (a
    * code such as `de`, or a name). Only models with a voice can. `onSound` is given the
    * sound as it is made, a stretch of samples at a time, on the engine thread.
    */
  def readOut(text: String, voice: String = "female", language: String = "en", sampling: SamplingParams = SamplingParams())(
      onSound: Array[Float] => Unit = _ => ()
  ): Either[Rejection, Spoken] =
    for
      speaking <- this.voice.filter(_ => speaks).toRight(mute)
      _        <- RequestValidation.sampling(sampling)
      prompt    = Lfm3Voice.readOutPrompt(text, voice, language)
      _        <- Preparation.prompt(prompt).left.map(Rejection.InvalidInput(_))
      encoded   = prompts.encodeText(prompt)
      said     <- spoken(CompletionRequest(Prompt.Raw(text), sampling, EngineLimits.MostSpeech), encoded, continuing = false, speaking, _ => (), onSound)
    yield said

  /** The answer to a chat prompt in words and in speech: the model writes a little, speaks
    * it, and so on. Words and sound are given to `onText` and `onSound` as they are made, on
    * the engine thread, and come back whole at the end.
    */
  def completeAloud(request: CompletionRequest)(onText: String => Unit = _ => (), onSound: Array[Float] => Unit = _ => ()): Either[Rejection, Spoken] =
    for
      _        <- RequestValidation.sampling(request.sampling)
      _        <- logProbsRefusal(request, spoken = true)
      _        <- Either.cond(request.grammar.isEmpty && !request.constrainedNativeTools && request.strictTool.isEmpty, (), Rejection.Unsupported("structured generation requires a text response"))
      marks    <- speechMarks.toRight(mute)
      speaking <- voice.toRight(mute)
      encoded  <- prompts.encode(request.prompt)
      // The turn is opened for words and speech, without the block of reasoning a written answer begins with.
      unreasoned = Input.tokens(tokenizer.encode("<think></think>"))
      opened     = if encoded.inputs.endsWith(unreasoned) then encoded.inputs.dropRight(unreasoned.length) else encoded.inputs
      said     <- spoken(request, encoded.copy(inputs = opened :+ Input.token(marks.mixedStart)), continuing = true, speaking, onText, onSound)
    yield said

  /** The stretches in which a video is looked at part by part: each as long as this model
    * can be shown at the usual size and rate of its frames.
    */
  private[scallama] def videoParts(video: Array[Byte]): Either[Rejection, Seq[Stretch]] =
    for
      eyes  <- prompts.videoInput
      parts <- Video.parts(video, eyes, hearing.filter(_ => prompts.supportsAudio), videoRoom(slotContext)).left.map(Rejection.InvalidInput(_))
    yield parts

  private lazy val watching = Watching(this)

  /** The answer to `question` about a video that is looked at part by part (see [[Watching]]),
    * which is for videos too long to be shown whole in frames of a size that says anything.
    * `onNote` is told of the note on each part as it is made, with the part's number.
    */
  def watch(video: Array[Byte], question: String)(onNote: (Int, PartNote) => Unit = (_, _) => ()): Either[Rejection, Watched] =
    generating.flatMap(_ => WorkQueue.current(workQueue).duringWatch(watching.answer(video, question, onNote)))

  /** The `k` most likely next tokens after `prompt`, with their log-probabilities. */
  def nextTokenLogProbs(prompt: Prompt, k: Int): Either[Rejection, Seq[(Int, Double)]] =
    generating.flatMap(_ => prompts.encode(prompt)).flatMap { encoded =>
      val reply = new CompletableFuture[Either[Rejection, Seq[(Int, Double)]]]
      submit(Command.Probe(encoded, k, reply), reply)
    }

  /** The logit lens over `prompt`: what the state after each layer asked for, at each position
    * asked for, would have the model say next, beside what it does say ([[scallama.model.Lens]]).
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

  /** The embedding of `text`: a vector of length one, for comparing texts by the angle between
    * theirs. Only models made for it have one.
    */
  def embed(text: String): Either[Rejection, Embedding] = embedAll(Seq(text)).map(_.head)

  /** Texts in request order. Truncation preserves the tokenizer's required closing token. */
  def embedAll(texts: Seq[String], truncate: Boolean = false): Either[Rejection, Seq[Embedding]] =
    EmbeddingRequests.text(this, texts, truncate, () => false)

  private[scallama] lazy val embeddingWorkspace = EmbeddingLimits.forModel(config)

  /** Extra input limit for encoders whose entire text must fit a single compute pass. */
  private[scallama] def wholeLimit: Int = if config.architecture.textEncoder then config.trainedContext else config.wholeLimit.fold(Int.MaxValue)(Math.min(_, batchRows))

  // Twice the rows where a model of experts fits at its whole context with room to spare. The
  // choice reads the free memory, so stable batching, whose texts a later start repeats, keeps one.
  private def passRows(backend: Backend, context: Int): Int = if batchRows != Transformer.DefaultBatch || options.stableBatching then batchRows else
    LoadParts.passRows(backend, gguf, mediaGguf.filter(_ => vision.isDefined || hearing.isDefined), config, context, options.parallel, kvRowBytes(if options.kvCacheType == KvCacheType.Q8 then KvCacheType.Q8 else KvCacheType.Native))

  /** Rows that go through a layer together. A model that reads a prompt as a whole and can be
    * shown images needs room for their rows in one pass.
    */
  private def batchRows: Int = if !config.causal && vision.isDefined then EngineLimits.WholeWithImages else Transformer.DefaultBatch

  /** Whether the model was made to answer questions about a state with probabilities. */
  def decides: Boolean = decider.isDefined

  /** The answers to the questions of `request`, each from one reading of its prompt and
    * without generating anything. Only models made for it can.
    */
  def decide(request: DecisionRequest): Either[Rejection, Decisions] =
    for
      asking <- decider.toRight(Rejection.Unsupported(s"$modelName is not a decision model"))
      _      <- Either.cond(request.questions.nonEmpty, (), Rejection.InvalidInput("a decision request needs at least one question"))
      media  <- prompts.bare(request.files)
      heard   = media.sources.exists((_, prepared) => prepared match { case _: Prepared.Sound => true; case _ => false })
      seen    = Seen(media.inputs.length, if heard then 0 else request.files.length, heard)
      shown  <- asking.batch(request, seen).traverse(_.left.map(Rejection.InvalidInput(_)).flatMap { ask =>
        val rows = media.inputs.length + ask.tokens.length
        Either.cond(rows <= wholeLimit, ask.copy(media = media.inputs), Rejection.PassOverflow(rows, wholeLimit))
      })
      reply   = new CompletableFuture[Either[Rejection, Seq[Seq[Double]]]]
      scores <- submit(Command.Decide(shown, media.sources, reply), reply)
    yield Decisions(request.questions.zip(scores).map((question, of) => question.id -> asking.answer(question, of, seen)), Ask.tokens(shown))

  private[scallama] def submit[A](command: Command, reply: CompletableFuture[Either[Rejection, A]]): Either[Rejection, A] =
    val unavailable = loaded.refusal
    if !state.ready || unavailable.nonEmpty then Left(unavailable.getOrElse(Rejection.Closed))
    else
      // A callback runs on the engine's thread, which would wait here for its own answer.
      if Thread.currentThread eq lifecycle.thread then throw IllegalStateException("a request cannot be made from a text callback: it runs on the engine's thread")
      enqueue(command, reply, lifecycle.refusal(loaded.refusal.getOrElse(Rejection.Closed)), submitHook.get())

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
    if Thread.currentThread eq lifecycle.thread then releaseOnExit = true
    else
      lifecycle.join()
      releaseFiles
      loaded.decoder.flatMap(_.backend.admissionFailure).foreach(throw _)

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
          DenseLoading.using(CpuBackend.forModel(config.architecture, gguf.tensors.values, options.kvCacheType, options.preparing))((b, release) => serve(b, None, release))
        case retry: LoadParts.WithoutPartner if retry.getSuppressed.isEmpty =>
          releaseDraft
          load(alone, Some(retry.getMessage), retry.boundary)
    catch case error: Throwable =>
      // The engine says it is gone before anything is torn down, so that readers stop
      // sending work and every caller still waiting gets an answer.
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
    val model = options.preparing.during(Preparing.Step.Weights)(Transformer(backend, gguf, passRows(backend, limit.getOrElse(contextSize)), positions = limit.getOrElse(contextSize)))
    // Sequence slots are created as requests need them; what a backend keeps in spare
    // memory (experts, decoded weights) must leave room for them, and the measuring of
    // the ways to multiply already needs to know how much that is.
    val leftOut = omittedAtOpen.orElse(model.placement.flatMap(_.declinedDraft))
    val asked = if leftOut.isDefined then alone else paired
    val choice = if asked.active && model.placement.exists(_.count == config.layers) then asked.copy(unmet = Seq("all decoder layers are on the processor")) else asked
    val sharing = choice.active
    val free = backend.admitting(backend.deviceMemory).map(_.free)
    val pages = Option.when(sharing)(backend.pageAllocation(model.placement.fold(backend.kvCacheBytes(KvPages.BlockSize, config.kvWidths.toIndexedSeq))(_ => model.cacheBytes(KvPages.BlockSize))))
    val ordinary = if config.wholeText && model.placement.isEmpty then contextSize else Engine.slotContext(model.placement.fold(limit.getOrElse(contextSize))(p => limit.getOrElse(contextSize).min(p.context)), options, free, model.cacheBytes, pages)
    model.placement.foreach(p => DenseLoading.selected(p.count, ordinary))
    val kv = Engine.cacheBudget(ordinary, options.parallel, free, model.cacheBytes, pages, grows = backend.growsKv, first = model.firstPositions)
    val state = config.statePlanes(ordinary)
    val laterState = backend.recurrentBytes(state, options.parallel - 1)
    backend.reserve(kv.reserved + laterState, kv.lending + laterState)
    val tuneAttention = decoder.trials(model, ordinary)
    // A draft model or an assistant the engine took by itself is kept where the device has
    // room for it and it loads, and where the keys and values are in the native format:
    // where the engine kept them in 8 bits for the context, that came first.
    val ears = hearing.map(input => LoadParts.component("sound encoder")(input.encoder(backend)))
    val talker = for speaking <- voice; marks <- speechMarks yield (LoadParts.component("speaker")(speaking.speaker(backend)), marks)
    val excluded = leftOut.orElse(decoder.invalid).orElse(Option.when(model.placement.nonEmpty && decoder.unasked && decoder.assistant.nonEmpty)("the native assistant needs the target KV on the card")).orElse(decoder.declined(backend))
    if leftOut.isEmpty && decoder.unasked && decoder.standalone.isDefined && model.placement.nonEmpty then
      excluded.foreach(why => throw LoadParts.WithoutPartner(IllegalArgumentException(why)))
    val proposed = LoadParts.standalone(decoder, excluded, model, ordinary, tokenizer, options.splitDraftWidth)(s => use((() => s.release()): AutoCloseable): Unit)
    val draft = proposed.draft
    val omitted = proposed.leftOut
    val assisting = decoder.assistant.filter(_ => omitted.isEmpty)
    val pairedAutomatically = decoder.unasked && (assisting.nonEmpty || draft.nonEmpty)
    val (assistant, tower, limitWithExperts) = LoadParts.partner(pairedAutomatically) {
      val assistant = assisting.map { (file, config) =>
        LoadParts.component("assistant")(Assisting[model.type](model, file, config, options.parallel))
      }
      // Size the cache after loading the encoder. Its resident weights and
      // buffers would otherwise come out of the space set aside for experts.
      val tower = eyes
      val each = if options.contextAsFits then LoadParts.residentContext(model, ordinary, options.parallel, pages, kv, draft, state) else ordinary
      (assistant, tower, each)
    }
    val predictor = decoder.prediction(model, kv, limitWithExperts, sharing)(use)
    val each = predictor.fold(limitWithExperts)(_.context)
    tuneAttention(each, pairedAutomatically)
    val (scheduler, experts, recovery) = LoadParts.partner(pairedAutomatically) {
      model.placement.foreach(p => DenseLoading.selected(p.count, each))
      val recovery = DecoderRecovery(backend, () => EngineLoader.replay(gguf, EngineLoader.replayOptions(options, each)))
      val scheduler = Scheduler(model, draft.map(_.session), tower, ears, talker, (if leftOut.nonEmpty then plainOptions else options).copy(contextSize = each, kvCacheType = backend.kvFormat), sharing, metrics, stopTokens, inbox, assistant, () => !lifecycle.state.ready,
        predictor = predictor, weights = s"${gguf.path.getFileName}:${gguf.byteSize}", lookup = PromptLookup.chosen(config, measuring = options.measuring).isDefined, lookupRequests = PromptLookup.chosen(config, measuring = options.measuring).getOrElse(0), onFatal = (error, reason) => { lifecycle.failed(reason); recovery.observe(error) })
      use((() => scheduler.releaseSlots(includeDraft = false)): AutoCloseable)
      val chosen = LoadParts.rebudget(model, kv, ordinary, each, options.parallel, free, pages)
      if sharing then model.configurePages(options.parallel, each)
      val allocated = pages.filter(_ => model.placement.isDefined).fold(scheduler.initialCacheBytes)(_.cache(each, options.parallel))
      val loaded = LoadParts.experts(backend, chosen, allocated, draft, each, pairedAutomatically, predictor.isDefined)
      val experts = loaded.map(LoadParts.placementLine(_, each, contextSize, config, options.contextAsFits,
        gguf.byteSize + draftGguf.filter(_ => draft.isDefined).fold(0L)(_.byteSize)))
      (scheduler, experts, recovery)
    }
    model.placement.foreach(_.description: Unit)
    if omitted.nonEmpty then releaseDraft
    val description = backend.name +: backend.describe
    backend.servingReady()
    lifecycle.ready()
    started.complete(Described(description, model, each, DraftMode.of(assistant, draft, predictor), experts, scheduler.parkedIn, scheduler.promptLookup, omitted, choice.afterLoad(omitted), Some(recovery), scheduler.goesOn))
    scheduler.schedule()
  }.get

object Engine:
  export EngineLoader.load
  export CacheSizing.{slotContext, residentContext, fittingContext, cacheBudget, CacheBudget}
