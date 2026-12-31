package scallama.cuda

import scallama.backend.{Footprint, KvCacheType, KvChoice, KvFormatNeeds}
import scallama.model.DenseRequest

/** Whether a model fits the memory that is free on the device. This is asked before
  * anything is compiled or loaded for the model (`Footprint`).
  */
private[scallama] object Fits:
  /** The footprint exceeds free memory or the media encoder alone blocks a requested split. */
  final class PlacementRefusal(message: String) extends RuntimeException(message)

  /** One snapshot of physical memory and one placement rule for every alternative at this admission. */
  private final class Admission(arena: DeviceMemory, libraryCode: Long = 0L):
    private lazy val memory =
      val available = arena.admissionMemory
      available.copy(free = (available.free - libraryCode).max(0L))
    private def sized(needs: Footprint): Footprint =
      needs.copy(page = arena.granule, packed = WeightSlabs.Small, padding = WeightUpload.Padding, alignment = WeightSlabs.Alignment,
        sharedPages = needs.sharedPages.map(p => arena.pageAllocation(p.pageBytes)))

    def choice(wanted: Option[KvFormatNeeds], format: KvCacheType): KvChoice =
      wanted.filter(_ => format == KvCacheType.Auto).fold(KvChoice.asked(format)) { w =>
        w.copy(native = sized(w.native), packed = sized(w.packed)).choose(memory.free, Kernels.Q8FastHeads)
      }

    def fit(needs: Footprint, dense: Option[DenseRequest]): Option[DenseRequest] =
      val refusal = sized(needs).refusal(memory)
      placement(refusal, dense) match
        case Left(message) =>
          val lacksRoom = refusal.nonEmpty || dense.exists(r => r.media && r.copy(media = false).obstacle.isEmpty)
          val error     = CudaError(message)
          throw (if lacksRoom then error.initCause(PlacementRefusal(message)) else error)
        case Right(choice) => choice

  def choice(wanted: Option[KvFormatNeeds], format: KvCacheType, arena: DeviceMemory): KvChoice =
    Admission(arena).choice(wanted, format)

  /** Both admissions are computed before the weights are loaded. An empty backend can
    * be reused only when it has the same split, arithmetic and cache format as an
    * independent plain load.
    */
  final class Target(arena: DeviceMemory, wanted: Option[KvFormatNeeds], format: KvCacheType, footprint: Option[Footprint], request: Option[DenseRequest], libraryCode: Long):
    private val admission = Admission(arena, libraryCode)
    private def placement(kv: KvChoice, r: Option[DenseRequest]) =
      wanted.map(_.footprint(kv.format)).orElse(footprint).flatMap(admission.fit(_, r))
    private val paired = admission.choice(wanted, format)
    val split = placement(paired, request)
    private val drafted = split.filter(r => r.draft.nonEmpty || r.splitPrediction)
    val alone = drafted.fold(paired)(r => admission.choice(wanted.map(_.copy(needsNative = r.aloneNative)), format))
    val choice = if drafted.exists(_.compareProposer) then alone else paired
    val reusePlain = split.exists(r => r.minimum == 0 && r.plainBackend && choice.format == alone.format && placement(alone, Some(r.unpaired)).nonEmpty)

  /** Selects a dense placement for an eligible target that is too large. An unsupported
    * target keeps its footprint refusal and the reason its layers cannot be split.
    */
  def apply(arena: DeviceMemory, needs: Footprint, dense: Option[DenseRequest]): Option[DenseRequest] =
    Admission(arena).fit(needs, dense)

  private[cuda] def placement(refusal: Option[String], dense: Option[DenseRequest]): Either[String, Option[DenseRequest]] =
    val choice = dense.filter(r => !r.forced.contains(0) && (refusal.nonEmpty || r.minimum > 0 || r.forced.exists(_ > 0)))
    val blocked = if choice.isEmpty then refusal else choice.flatMap(_.obstacle).map(reason => (refusal.toSeq :+ reason).mkString(" "))
    blocked.toLeft(choice)

  /** Probe in an arena even when only the geometry was requested. */
  private[scallama] def page(driver: DeviceBlocks): Long =
    val arena = DeviceMemory(driver)
    try arena.granule finally arena.release()

  private[cuda] def page(driver: DeviceBlocks, acquire: Long => DevPtr, release: DevPtr => Unit): Long =
    val large = 2L << 20
    // Available host RAM changes with the file cache and other tasks. On a shared pool,
    // use the mapping size or, where it is unavailable, a conservative two-MiB granule
    // after a successful probe. A failed probe still selects single pages.
    def sample = if driver.integrated then None else CudaError.optional(driver.memory.free)
    val before = sample
    val size = CudaError.optional(acquire(large + (64L << 10))).flatMap { probe =>
      val (extent, held) =
        try (CudaError.optional(driver.allocationBytes(probe)).flatten, sample)
        finally release(probe)
      if driver.integrated then extent.orElse(Some(2 * large))
      else for
        start <- before
        free <- held
        end <- sample
        if start == end && extent.forall(_ == end - free)
      yield end - free
    }
    if size.contains(2 * large) then large else 1L
