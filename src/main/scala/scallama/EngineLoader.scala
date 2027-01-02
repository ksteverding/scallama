package scallama

import scallama.backend.{Backend, MemoryFault}
import scallama.gguf.GgufFile
import scallama.model.{Architecture, Assisting, ModelStore, NextToken, PredictionLayer, Transformer}
import java.nio.file.{Files, Path}
import scala.collection.mutable
import scala.util.control.NonFatal

private[scallama] object EngineLoader:
  /** The n-gram table of a Qwen4 and the scale it may come with, which `--ngram-table` takes from another file. */
  private val NgramTable = Seq("per_layer_token_embd.weight", "per_layer_token_embd.scale")

  /** Loads a model from a GGUF path or a local Ollama model name. If the model cannot be
    * loaded, the cause lies in the surroundings (a missing file, no device, too little memory),
    * and the error is thrown.
    */
  def load(modelRef: String, options: EngineOptions = EngineOptions()): Engine =
    seeing(eyes => openEngine(modelRef, options, None, eyes))

  /** The processor engine that replays what an engine with these `options` could not finish on the card. It takes that
    * engine's own options, so that no caller decides which of them a replay keeps (`replayOptions`).
    */
  def replay(original: GgufFile, options: EngineOptions, contextSize: Int): Engine =
    openEngine(original.path.toString, replayOptions(options, contextSize), Some(original))

  /** A model that did not load because its packaged image encoder found no room next to it. */
  private final class NoRoomForEyes(cause: Throwable) extends RuntimeException(Messages.text(cause), cause)

  /** Loads the model with its packaged image encoder. Where the encoder has no room next to
    * the model, this loads the model without it: the layers of a model with an encoder on the
    * card cannot be split with the processor.
    */
  private def seeing(load: Boolean => Engine): Engine =
    try load(true)
    catch case _: NoRoomForEyes => load(false)

  private[scallama] def refusedByCard(error: Throwable): Boolean =
    DenseLoading.shortage(error) || (MemoryFault.canRecover(error) && MemoryFault.find(error) {
      case _: cuda.Fits.PlacementRefusal => ()
    }.isDefined)

  /** The options for a processor engine that replays a request: the card engine's slots and
    * its n-gram table, with the given context size.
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
      def draft(pagesRequired: Boolean) =
        options.draftModel.map(resolve).orElse(options.assistantModel.filterNot(_ == "auto" && (NextToken.present(gguf) || PredictionLayer.present(gguf))).map {
          case "auto" => PairedDecoder.asked(modelRef).fold(msg => throw IllegalArgumentException(msg), identity)
          case ref    => resolve(ref)
        }).orElse(Option.when(Speculation.choosesPaired(options, pagesRequired))(modelRef).flatMap(PairedDecoder.of).collect {
          case (path, kind) if kind.usable && Speculation.takesPaired(options, pagesRequired, kind.together) => path
        }).map(open)
      // Gemma's embedding route takes text. Its packaged media tower can be larger than the
      // text model itself. Other model families may carry their encoder inside the GGUF file.
      val textOnly = gguf.get[String]("general.architecture").contains(Architecture.GemmaEmbedding2.id)
      val named    = options.projector.map(p => open(Path.of(p)))
      val packaged = Option.when(eyes && named.isEmpty && !textOnly)(ModelStore.projector(modelRef).map(open)).flatten
      val media = named.orElse(packaged).orElse(Option.when(eyes && !textOnly)(gguf))
      def optionalVision = media.filter(_ => named.isEmpty).flatMap(LoadParts.vision(_, gguf, options)).exists { input =>
        input.dispensable || gguf.get[String]("general.architecture").contains(Architecture.Qwen35.id)
      }
      val engine =
        try new Engine(modelRef, gguf, draft, media, options, withoutEyes = !eyes)
        catch case NonFatal(error) if refusedByCard(error) && optionalVision => throw NoRoomForEyes(error)
      opened.clear() // the engine now owns the files
      engine
    finally opened.foreach(_.close())

  enum DraftMode(val label: String):
    case Off extends DraftMode("none")
    case Standalone extends DraftMode("standalone")
    case Gemma4 extends DraftMode("gemma4-assistant")
    case Qwen4 extends DraftMode("qwen4-nextn")
    case Qwen35 extends DraftMode("qwen35-nextn")
    case Lightning extends DraftMode("lightning-nextn")
    case DFlash2 extends DraftMode("dflash2")
    case DSpark extends DraftMode("dspark")

    def allowsLogProbs(parallel: Int): Boolean = this match
      case Standalone | Gemma4 => parallel > 1
      case Off | Qwen4 | Qwen35 | Lightning | DFlash2 | DSpark => true

  object DraftMode:
    def of(assistant: Option[Assisting[?]], draft: Option[LoadParts.Draft], head: Option[NextToken[?]], ahead: LoadParts.PredictionLoad[?]): DraftMode =
      if head.nonEmpty then Qwen4
      else if ahead.proposer.nonEmpty then ahead.mode
      else if assistant.nonEmpty then Gemma4
      else if draft.nonEmpty then Standalone
      else Off

  /** What a backend reports about itself after the model is loaded: its name, then what it
    * chose. It also carries the backend, to ask what it has found out since, while serving.
    */
  final case class Described(lines: Seq[String], model: Transformer | EncoderService, slotContext: Int, mode: DraftMode, experts: Option[String],
      parkedIn: Option[Either[String, Long]], promptLookup: Boolean, leftOut: Option[String], layout: PrefixSharing, recovery: Option[DecoderRecovery] = None, beyondContext: Boolean = false,
      drafts: () => Boolean = () => true):
    /** What drafts now: a prediction layer can have given its memory back. */
    def assistantMode: String = if drafts() then mode.label else DraftMode.Off.label
    def speculating: Boolean = mode != DraftMode.Off && (mode != DraftMode.Qwen4 || drafts())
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
