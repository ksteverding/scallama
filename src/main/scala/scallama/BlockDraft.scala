package scallama

import scallama.backend.{Backend, PageAllocation}
import scallama.gguf.GgufFile
import scallama.model.{Architecture, CheckStates, DFlashConfig, DFlashDrafter, DSparkConfig, DSparkDrafter, ModelConfig, Proposer, Transformer}
import EngineLoader.DraftMode
import scala.util.Try

/** A paired block drafter that reads hidden states of its target (`dflash` GGUF):
  * Muse Glimmer's DFlash2 or Inkling 2 Mini's DSpark.
  */
private[scallama] sealed trait BlockDraft:
  def file: GgufFile
  def called: String
  def mode: DraftMode
  def bytes(backend: Backend, target: ModelConfig, context: Int, passRows: Int): Long
  def build[M <: Transformer & Singleton](model: M, options: EngineOptions, context: Int): Proposer[M]

private[scallama] object BlockDraft:
  /** A block draft takes about twice its starting size to leave room for work and growth. */
  private val Work         = 2
  private val Short        = "too little free device memory for the decoder"
  private val ShortExperts = "too little free device memory to keep the context, experts and drafter on the card"

  final case class DFlash2(file: GgufFile, config: DFlashConfig) extends BlockDraft:
    def called: String  = "DFlash2 draft"
    def mode: DraftMode = DraftMode.DFlash2
    def bytes(backend: Backend, target: ModelConfig, context: Int, passRows: Int): Long = 0L
    def build[M <: Transformer & Singleton](model: M, options: EngineOptions, context: Int): Proposer[M] =
      DFlashDrafter[M](model, file, config, options.parallel, options.splitDraftWidth.min(config.blockSize - 1))

  final case class DSpark(file: GgufFile, config: DSparkConfig) extends BlockDraft:
    def called: String  = "DSpark draft"
    def mode: DraftMode = DraftMode.DSpark
    def bytes(backend: Backend, target: ModelConfig, context: Int, passRows: Int): Long =
      DSparkDrafter.bytes(backend, file, target, config, context, passRows)
    def build[M <: Transformer & Singleton](model: M, options: EngineOptions, context: Int): Proposer[M] =
      val proposals = options.splitDraftWidth.min(config.blockSize - 1).min(CheckStates.Rows - 1)
      DSparkDrafter[M](model, file, config, proposals, context)

  def isBlock(file: GgufFile): Boolean =
    file.get[String]("general.architecture").contains(Architecture.Dflash.id)

  def open(file: GgufFile, target: GgufFile, config: ModelConfig): Try[BlockDraft] =
    if config.architecture == Architecture.Inkling2Loop then Try(DSpark(file, DSparkConfig.from(file, target, config)))
    else Try(DFlash2(file, DFlashConfig.from(file, target, config)))

  /** Whether `backend` has room to load `draft` unasked without shortening `context` or displacing
    * resident experts. Returns `None` if it fits, or the reason it is left out.
    */
  def roomFor(draft: BlockDraft, model: Transformer, context: Int, parallel: Int, pages: Option[PageAllocation],
      reserved: Long, state: Seq[Long]): Option[String] =
    val backend = model.backend
    draft match
      case DFlash2(file, _) =>
        Option.unless(backend.deviceMemory.exists(use => SlotFit.room(use.free) >= Work * file.byteSize))(Short)
      case d @ DSpark(_, _) =>
        val need       = d.bytes(backend, model.config, context, model.maxPass)
        val firstCache = if pages.nonEmpty then 0L else model.cacheBytes(context.min(model.firstPositions))
        val fullSlots  = PageAllocation.slotBytes(pages, context, parallel)(model.cacheBytes(context)) +
          SlotMemory.stateBytes(backend, model.config, context, parallel)
        val slotExtra  = fullSlots - reserved
        val room       = backend.residentKvRoom(reserved, firstCache, state)
        val headroom   = room.exists(_ >= firstCache + Work * need)
        val resident   = !backend.holdsExperts(slotExtra) || backend.holdsExperts(Math.addExact(slotExtra, need))
        Option.unless(headroom && resident)(ShortExperts)
