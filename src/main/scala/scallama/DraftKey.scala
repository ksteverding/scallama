package scallama

import scallama.cuda.{CudaBackend, FileStore}
import scallama.gguf.GgufFile
import scala.io.Source
import scala.util.Using

/** The same target, settings and card on both sides. The draft can change the kernels,
  * split, cache format and sharing. Each side has to repeat its own layout.
  */
private[scallama] final case class DraftKey(target: String, run: String, lookup: Boolean, context: Int)

private[scallama] object DraftKey:
  private lazy val build = Using.resource(Source.fromResource("scallama/processor-build.txt"))(_.mkString.trim)

  def apply(target: GgufFile, media: Option[GgufFile], draft: Option[GgufFile], loaded: EngineLoader.Described,
      options: EngineOptions): Option[DraftKey] =
    def id(file: Option[GgufFile]) = file.fold(Option("-"))(_.mappedIdentity)
    for
      gpu <- loaded.reportBackend.collect { case cuda: CudaBackend => cuda }
      device <- gpu.draftDevice if gpu.trialBasis.keep && options.ngramTable.isEmpty
      model <- loaded.decoder
      weights <- target.mappedIdentity
      projector <- id(media.filterNot(_ eq target))
      partner <- id(draft)
    yield
      val key = settings(options, device, weights, projector)
      val split = model.placement.map(p => (p.count, p.processor.kvFormat, p.stage.map(_.overlap), p.proposer.nonEmpty))
      val layout = Seq(gpu.kvFormat, model.maxBatch, loaded.layout.active, loaded.promptLookup, loaded.mode, split).mkString("|")
      DraftKey(key, FileStore.key(key, partner, gpu.draftKernels, layout), loaded.promptLookup, loaded.slotContext)

  /** Automatic context can vary with free memory. A short request never reaches its end.
    * Ignore launcher and service options so a measurement can follow the user into chat.
    */
  def settings(o: EngineOptions, device: String, weights: String, projector: String, env: Map[String, String] = sys.env): String =
    val ignored = Set("AOT", "BACKEND", "CACHE_DIR", "DENSE_DRAFT_REMEASURE", "LAUNCHER", "PARKED_MB", "VECTOR_RECORD", "VECTOR_TTL_MINUTES")
    val overrides = env.iterator.collect {
      case (s"SCALLAMA_$name", value) if !ignored(name) && !name.startsWith("SERVE_") => s"$name=$value"
    }.toSeq.sorted
    val context = if o.contextAsFits then 0 else o.contextSize
    val settings = Seq(o.parallel, context, o.exact, o.kvCacheType, o.stableBatching, o.prefixSharing, o.promptLookup,
      o.imageTokens, o.imageMinTokens, o.draftLength, o.draftMinConfidence, o.splitDraftWidth, o.splitDraftConfidence)
    FileStore.key((Seq("draft-v1", build, device, weights, projector, settings.mkString("|")) ++ overrides)*)
