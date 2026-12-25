package scallama

import scallama.backend.{Backend, MemoryFault}
import scallama.cuda.CudaError
import scallama.gguf.GgufFile
import scallama.model.{Architecture, Assisting, ModelStore, NextToken, PredictionLayer, Transformer}
import java.nio.file.{Files, Path}
import scala.collection.mutable
import scala.util.control.NonFatal

private[scallama] object EngineLoader:
  /** The n-gram table of a Qwen4 and the scale it may come with, which `--ngram-table` takes from another file. */
  private val NgramTable = Seq("per_layer_token_embd.weight", "per_layer_token_embd.scale")

  /** Loads a model given a GGUF path or a local Ollama model name. A model that cannot be
    * loaded is an error of the surroundings (a missing file, no device, too little memory) and
    * is thrown.
    */
  def load(modelRef: String, options: EngineOptions = EngineOptions()): Engine =
    seeing(eyes => openEngine(modelRef, options, None, eyes))

  def replay(original: GgufFile, options: EngineOptions): Engine =
    openEngine(original.path.toString, options, Some(original))

  /** A model that did not load because its packaged image encoder found no room beside it. */
  private final class NoRoomForEyes(cause: Throwable) extends RuntimeException(Messages.text(cause), cause)

  /** Loads with the packaged image encoder, or where that has no room beside the model without
    * it: the layers of a model with an encoder on the card cannot be split with the processor.
    */
  private def seeing(load: Boolean => Engine): Engine =
    try load(true)
    catch case _: NoRoomForEyes => load(false)

  /** Whether `error` says that a card could not take what it was given; a card that is lost is not that. */
  private[scallama] def refusedByCard(error: Throwable): Boolean =
    MemoryFault.find(error) { case e: CudaError => !e.terminal }.contains(true)

  /** The options of a processor engine replaying a request: the card engine's slots and n-gram
    * table, in the given context.
    */
  private[scallama] def replayOptions(options: EngineOptions, contextSize: Int): EngineOptions =
    EngineOptions(device = Device.Cpu, contextSize = contextSize, parallel = options.parallel, ngramTable = options.ngramTable)

  private def openEngine(modelRef: String, options: EngineOptions, original: Option[GgufFile], eyes: Boolean = true): Engine =
    // Files stay open for the engine's life; if loading fails, the ones opened so far are closed.
    val opened = mutable.ListBuffer.empty[GgufFile]
    def kept(file: GgufFile): GgufFile =
      opened += file
      file
    def open(path: Path): GgufFile = kept(GgufFile.open(path))
    def resolve(ref: String): Path = ModelStore.resolve(ref).fold(msg => throw IllegalArgumentException(msg), identity)
    try
      val model = open(resolve(modelRef))
      // The table of a split model may be named as the part that has it: the model has it then.
      def has(file: Path) = model.tensorOpt(NgramTable.head).nonEmpty && model.files.exists(Files.isSameFile(_, file))
      val gguf  = options.ngramTable.map(resolve).filterNot(has).fold(model) { path =>
        val table = kept(GgufFile.openForTensor(path))
        if table.tensorOpt(NgramTable.head).isEmpty then throw IllegalArgumentException(s"${table.path} has no n-gram table (${NgramTable.head})")
        val both = model.supplied(table, NgramTable)
        opened.clear() // closing `both` closes the two
        opened += both
        both
      }
      original.foreach(file => require(file.mappedIdentity.exists(gguf.mappedIdentity.contains), "cannot verify the original embedding checkpoint for replay"))
      // A family the engine has no pass for is refused here, on both devices, before anything
      // else of the model is read.
      if gguf.get[String]("general.architecture").contains(Architecture.Inkling2Loop.id) then
        throw IllegalArgumentException("inkling2_loop has no engine pass yet: only the reference pass of the test suite (scallama.model.inkling2) runs it")
      def draft(pagesRequired: Boolean) =
        options.draftModel.map(resolve).orElse(options.assistantModel.filterNot(_ == "auto" && (NextToken.present(gguf) || PredictionLayer.present(gguf))).map {
          case "auto" => PairedDecoder.asked(modelRef).fold(msg => throw IllegalArgumentException(msg), identity)
          case ref    => resolve(ref)
        }).orElse(Option.when(Speculation.choosesPaired(options, pagesRequired))(modelRef).flatMap(PairedDecoder.of).collect {
          case (path, kind) if kind.usable && Speculation.takesPaired(options, pagesRequired, kind == PairedDecoder.Assistant) => path
        }).map(open)
      // Gemma's embedding route takes text. Its packaged media tower can be larger than
      // the text model itself. Other families may carry their encoder inside the GGUF.
      val textOnly = gguf.get[String]("general.architecture").contains(Architecture.GemmaEmbedding2.id)
      val named    = options.projector.map(p => open(Path.of(p)))
      val packaged = Option.when(eyes && named.isEmpty && !textOnly)(ModelStore.projector(modelRef).map(open)).flatten
      val media = named.orElse(packaged).orElse(Option.unless(textOnly)(gguf))
      val engine =
        try new Engine(modelRef, gguf, draft, media, options, withoutEyes = !eyes)
        catch case NonFatal(error) if refusedByCard(error) && packaged.flatMap(LoadParts.vision(_, options)).exists(_.dispensable) => throw NoRoomForEyes(error)
      opened.clear() // the engine now owns the files
      engine
    finally opened.foreach(_.close())

  enum DraftMode(val label: String):
    case Off extends DraftMode("none")
    case Standalone extends DraftMode("standalone")
    case Gemma4 extends DraftMode("gemma4-assistant")
    case Qwen4 extends DraftMode("qwen4-nextn")
    case Qwen35 extends DraftMode("qwen35-nextn")

    def allowsLogProbs(parallel: Int): Boolean = this == Off || this == Qwen4 || this == Qwen35 || parallel > 1

  object DraftMode:
    def of(assistant: Option[Assisting[?]], draft: Option[LoadParts.Draft], head: Option[NextToken[?]], layer: Option[PredictionLayer[?]]): DraftMode =
      if head.nonEmpty then Qwen4
      else if layer.nonEmpty then Qwen35
      else if assistant.nonEmpty then Gemma4
      else if draft.nonEmpty then Standalone
      else Off

  /** What a backend says of itself once the model is loaded: its name and then what it
    * chose, and the backend, to ask what it has found out since, at work.
    */
  final case class Described(lines: Seq[String], model: Transformer | EncoderService, slotContext: Int, mode: DraftMode, experts: Option[String],
      parkedIn: Option[Either[String, Long]], promptLookup: Boolean, leftOut: Option[String], layout: PrefixSharing, recovery: Option[DecoderRecovery] = None, goesOn: Boolean = false,
      drafts: () => Boolean = () => true):
    /** What drafts now: a prediction layer can have given its memory back. */
    def assistantMode: String = if drafts() then mode.label else DraftMode.Off.label
    def speculating: Boolean = mode != DraftMode.Off
    def deviceError: Option[String] = model match
      case e: EncoderService => e.deviceFault
      case _: Transformer => recovery.flatMap(_.reason)
    def name: String = model match
      case e: EncoderService => e.name
      case d: Transformer => recovery.fold(d.backend.name)(_.name)
    def reportBackend: Option[Backend] = model match
      case e: EncoderService => e.available
      case d: Transformer => Option.when(recovery.forall(_.reason.isEmpty))(d.backend)
    def refusal: Option[Rejection] = model match
      case e: EncoderService => e.refusal
      case _: Transformer => recovery.flatMap(_.refusal)
    def encoderCpuFallbacks: Long = model match
      case e: EncoderService => e.cpuFallbacks
      case _: Transformer => recovery.fold(0L)(_.cpuTexts)
    def decoder: Option[Transformer] = model match
      case d: Transformer => Some(d)
      case _: EncoderService => None
