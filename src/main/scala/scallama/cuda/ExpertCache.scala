package scallama.cuda

import scallama.VectorModule
import scallama.backend.{Closing, ExpertBias, ExpertCacheUse, ExpertLoad, Footprint, LendingWorth, Preparing}
import scallama.gguf.{GgmlType, GgufFile, TensorInfo}
import CudaBackend.DevWeight
import java.lang.foreign.MemorySegment
import java.nio.file.Path
import scala.collection.mutable

/** Experts on the device. They stay in host memory (the mapped file), and as many as fit are
  * kept here. Partial pools use aged counts, and the upload override uses recency. Where all
  * experts fit, they are brought at the start (`fill`) and stay. A layer whose experts are all
  * here has a table of where they are on the device (`table`), and the device itself can
  * choose among them through it.
  *
  * @param fixedBytes the size of the cache, or `None` for the memory that is free when an
  *                   expert is first needed, less what was reserved and a margin for scratch
  * @param rewrite    the kernel of `expert_down.cu`, asked for when a layer needs it (`RewrittenDown`)
  * @param instead    copies pinned memory to the card in place of the driver, for a test
  */
private final class ExpertCache(driver: Driver, memory: DeviceMemory, fixedBytes: Option[Long], rewrite: => Driver#Kernel, instead: Option[(DevPtr, MemorySegment) => Unit] = None, libraryCode: Long = 0L):
  import ExpertCache.*

  private val sets       = mutable.ArrayBuffer.empty[DevExperts]
  private val placements = mutable.Map.empty[Int, Placement]
  private val hybrids    = mutable.ArrayBuffer.empty[HybridExperts]
  private var budget     = Budget(0L, 0L)
  private var use        = ExpertCacheUse(0, 0, 0, 0, 0, 0)

  private[cuda] val rewriter = DownRewriter(driver, memory, rewrite)

  def register(gate: TensorInfo, up: TensorInfo, down: TensorInfo): DevExperts =
    register(gate, up, down, Math.min(gate.shape(0), MinSlots))

  def register(gate: TensorInfo, up: TensorInfo, down: TensorInfo, used: Int, bias: Option[ExpertBias[TensorInfo]] = None,
      routerBias: DevPtr = DevPtr.Null, choice: Option[DevExperts.Choice] = None): DevExperts =
    Seq(gate, up, down).foreach(WeightUpload.requireKernel)
    val set = DevExperts(sets.length, gate, up, down, used, bias, routerBias, choice = choice)
    sets += set
    set

  /** Experts with only an up matrix and a down matrix. NemoChonk routes at the model width,
    * but the two products use the latent width. With `choice`, it is a gated expert whose gate
    * is its up matrix (`Backend.squaredExperts`).
    */
  def registerUngated(up: TensorInfo, down: TensorInfo, used: Int, choice: Option[DevExperts.Choice] = None): DevExperts =
    require(choice.isDefined || up.tpe == down.tpe && Set(GgmlType.MXFP4, GgmlType.F32)(up.tpe), s"unsupported ungated experts: $up, $down")
    Seq(up, down).foreach(WeightUpload.requireKernel)
    val set = DevExperts(sets.length, up, up, down, used, choice = choice, ungated = true, uncapped = choice.isDefined)
    require(set.dim > 0 && set.hidden > 0 && set.count <= ExpertFfn.MostExperts && used <= ExpertFfn.MostUsed,
      s"unsupported ungated expert shape: $up, $down, $used used")
    sets += set
    set

  /** A set whose gate and up matrices are one tensor (`Backend.fusedExperts`). */
  def registerFused(gateUp: TensorInfo, down: TensorInfo, used: Int, downScale: Option[IArray[Float]], choice: Option[DevExperts.Choice] = None): DevExperts =
    WeightUpload.requireKernel(gateUp)
    val set = DevExperts(sets.length, gateUp, gateUp, down, used, fused = true, downScale = downScale, choice = choice)
    WeightUpload.requireKernel(set.down)
    set.rewritten.foreach(rewriter.register)
    sets += set
    set

  /** Uses a real expert matrix of each shape for the same load trials as dense weights.
    * Ungated experts use floating inputs for both card products at every batch size. Staged
    * addresses are never eligible for the persistent decoded-weight cache.
    */
  def withTrialWeights(most: Int)(run: Seq[Seq[(DevWeight, Int)]] => Unit): Unit =
    val shapes = fresh.filterNot(_.ungated).flatMap(s => Seq(s.gate, s.up, s.down)).filter(_.tpe == GgmlType.MXFP4)
      .distinctBy(t => (t.tpe, t.shape(1), t.cols)).toList
    def take(rest: List[TensorInfo], samples: List[(DevWeight, Int)]): Unit = rest match
      case Nil => run(samples.map(Seq(_)))
      case t :: tail =>
        val bytes = t.tpe.byteSize(t.shape(1).toLong * t.cols)
        val allocated = CudaError.unlessShort(driver.alloc(bytes + WeightUpload.Padding))
        allocated match
          case None => take(tail, samples)
          case Some(ptr) =>
            try
              val src = pinned(bytes).asSlice(0, bytes)
              src.copyFrom(t.data.asSlice(0, bytes))
              driver.upload(ptr, src)
              take(tail, (DevWeight(ptr, t.tpe, t.shape(1), t.cols, staged = true) -> most) :: samples)
            finally driver.free(ptr)
    take(shapes, Nil)

  /** Keeps `bytes` of device memory out of a cache that is sized later. */
  def reserve(bytes: Long): Unit = budget = budget.copy(reserved = Math.addExact(budget.reserved, bytes))

  def usage: Option[ExpertCacheUse] = Option.when(placements.nonEmpty)(use)

  /** Whether a model has experts here; they then have the device's spare memory. */
  def registered: Boolean = sets.nonEmpty

  sealed trait Placement
  private sealed trait Pooled extends Placement:
    val pool: ExpertPool

  private final case class ByUse(pool: ExpertPool) extends Pooled
  private final case class Resident(pool: ExpertPool, table: DevPtr) extends Pooled
  final class Hybrid(val tier: HybridExperts) extends Placement:
    /** Where the experts are, after bringing those that have no expert slot to the stage.
      *
      * @param ahead whether the pass is a prompt's, for which the experts of the next layer may be
      *              brought early
      */
    def addresses(set: DevExperts, experts: Seq[Int], ahead: Boolean): Map[Int, DevPtr] =
      val resident = Map.newBuilder[Int, DevPtr]
      val absent = Vector.newBuilder[Int]
      for e <- experts do tier.address(set, e) match
        case Some(at) => resident += e -> at
        case None     => absent += e
      val slots = resident.result()
      val missing = absent.result()
      if missing.isEmpty then slots else slots ++ onStage(set, missing, tier.staging, if ahead then tier.next(set) else None)

  final case class ExactStream private[ExpertCache] (private[ExpertCache] val pool: ExpertPool) extends Placement:
    def address(set: DevExperts, expert: Int, uses: Int): DevPtr =
      pool.find(set.key(expert)) match
        case Some(at) =>
          served(uses, 0, 0)
          at
        case None =>
          served(0, 0, uses)
          // The products of the previous expert may still read the expert slot that is written
          // next. A copy on the card's own stream comes after them; a copy whose down matrix the
          // card writes anew does not.
          if set.rewritten.isDefined then driver.synchronize()
          if pool.slots > 0 then
            val at = pool.admit(set, expert)
            use = use.copy(loaded = use.loaded + 1)
            at
          else
            val at = stages.cleared(pool.bytes)
            upload(set, expert, at)
            use = use.copy(staged = use.staged + 1)
            at

  def placement(set: DevExperts): Option[Placement] = placements.get(set.id)

  private def pooled(size: ExpertPools.Size, slots: Int, whole: Boolean): ExpertPool = ExpertPool(size.bytes, slots, size.count, whole, memory)(upload)

  /** The layers that have no cache yet. */
  def fresh: Seq[DevExperts] = sets.filterNot(s => placements.contains(s.id)).toSeq

  private def groups = fresh.groupBy(_.slotBytes).toVector
  private def size(bytes: Long, layers: Seq[DevExperts]) = ExpertPools.Size(bytes, layers.map(_.count).sum, layers.map(_.used).max, layers.map(_.count))
  private def payload = fresh.map(s => s.slotBytes * s.count).sum
  private def remainingCap = fixedBytes.map(_ - use.cachedBytes)

  def residentKvRoom(kvReserved: Long, first: Long, state: Seq[Long]): Option[Long] =
    val bytes = payload
    Option.when(bytes > 0 && remainingCap.forall(_ >= bytes))(kvRoom(bytes, kvReserved, first, state))

  /** The same as `residentKvRoom`, next to a partial pool. The pool lends its experts what the
    * caches do not use, so the caches can be given all there is except the scratch and a stage
    * for one layer's misses, or for one expert where the products are `exact`.
    */
  def lentKvRoom(kvReserved: Long, first: Long, state: Seq[Long], exact: Boolean): Option[Long] =
    Option.when(payload > 0)(kvRoom(fresh.map(s => ExpertPools.stage(s.slotBytes, s.count, exact, memory.granule)).max, kvReserved, first, state))

  private def kvRoom(experts: Long, kvReserved: Long, first: Long, state: Seq[Long]): Long =
    // What the trials of a first start left in their operands counts as room, as it does at a later start.
    memory.settle()
    val page = memory.granule
    val padding = 2 * rounded(first / 2, page) - first
    memory.free - experts - Footprint.ScratchReserve - padding - (budget.reserved - kvReserved) - state.map(rounded(_, page)).sum

  /** Keeps the outstanding KV for first use too, including when uploads by use were forced. */
  def fits(more: Long): Option[ExpertLoad] =
    budget = budget.copy(more = more)
    Option.when(fresh.nonEmpty)(atLoad(payload, remainingCap, memory.free, budget.reserved, more))

  /** Whether all experts without a cache fit, where the dense weights decoded so far would free their memory. */
  def holds(more: Long, decoded: DecodedWeights): Boolean = fresh.isEmpty || {
    memory.settle()
    atLoad(payload, remainingCap, memory.free + decoded.heldBytes, budget.reserved, more) == ExpertLoad.Fill(payload)
  }

  /** Whether a partial placement with `more` bytes more will have room under any cap to lend
    * memory to experts.
    */
  def canLend(more: Long, way: Option[ExpertWay], exact: Boolean): Boolean =
    fresh.nonEmpty && remainingCap.forall { cap =>
      val spare = (memory.free - Math.addExact(budget.reserved, more) - Footprint.ScratchReserve).max(0L)
      val stage = if exact then fresh.map(_.slotBytes).max else if way.isDefined then 0L else fresh.map(s => s.count * s.slotBytes).max
      cap > 0 && (spare - (if spare >= stage then stage else 0L)).max(0L) < cap
    }

  def prefetch(more: Long, byUse: Boolean, decoded: DecodedWeights, preparing: Preparing): Option[ExpertLoad] =
    // A fixed context skips `residentKvRoom`. Empty the operands that a first calibration left
    // in use before choosing the pool in either case.
    if fresh.nonEmpty then memory.settle()
    val initial = fits(more)
    val choice = if byUse then initial.map(_ => ExpertLoad.ByRequest) else initial match
      // Give back a dense target's decoded weights only if that would admit its draft.
      case Some(ExpertLoad.Context | ExpertLoad.Scratch) if decoded.heldBytes > 0 && holds(more, decoded) =>
        decoded.giveBack()
        fits(more)
      case _ => initial
    choice.map {
      case chosen @ ExpertLoad.Fill(bytes) =>
        preparing.during(Preparing.Step.Weights, Some(bytes))(fill(preparing.advanced(Preparing.Step.Weights, _)))
        chosen
      case deferred =>
        val floor = ExpertPools.minimum(groups.map(size))
        ExpertPools.shortage(floor, memory.free, remainingCap).fold(deferred)(ExpertLoad.NoRoom(_))
    }

  /** The all-resident and explicitly requested upload modes keep their original load and
    * launch paths. Only a partial automatic pool pays for trials and CPU workers.
    */
  def start(more: Long, way: Option[ExpertWay], exact: Boolean, decoded: DecodedWeights, preparing: Preparing, history: => Option[ExpertHistory],
      again: Boolean, wideExperts: Boolean = false, files: Seq[GgufFile | Path] = Nil): Option[ExpertLoad] =
    prefetch(more, way.contains(ExpertWay.ByUse), decoded, preparing).map:
      case ExpertLoad.Context | ExpertLoad.Scratch | ExpertLoad.CacheLimit | ExpertLoad.NoRoom(_) if way.forall(_.usesCpu) =>
        if exact then startExact(way) else
          // The pool's trial and the mix it serves for missing expert slots use the CPU's vector
          // kernels, and the history's key names the CPU's vector species. Ask before `history`
          // is evaluated, because its parameter is by name.
          ExpertCache.withHistory(history)(known => startHybrid(way, preparing, known, again, wideExperts, files))
      case other => other

  /** A partial exact pool needs one transient expert even with a zero resident cap. The next
    * lookup may reuse an address, and waits for the products that read it (`ExactStream`).
    */
  private def startExact(way: Option[ExpertWay]): ExpertLoad =
    require(way.isEmpty, s"exact CUDA requires GPU expert products in a partial pool (SCALLAMA_EXPERTS=${way.get.name})")
    val waiting = groups
    val sizes = waiting.map(size)
    val plan = ExpertPools.exact(sizes, memory.free, budget.outstanding, remainingCap)
    stage(plan.staging)
    val made = memory.allocatingState(sizes.zip(plan.slots).map((s, n) => pooled(s, n, whole = false)))
    waiting.zip(made).foreach { case ((_, layers), pool) =>
      val stream = ExactStream(pool)
      layers.foreach(s => placements(s.id) = stream)
    }
    val bytes = made.map(p => p.bytes * p.slots).sum
    use = use.copy(cachedBytes = use.cachedBytes + bytes, totalBytes = use.totalBytes + sizes.map(s => s.bytes * s.count).sum)
    ExpertLoad.Hybrid(s"exact experts: GPU float32 in routing order, ${plan.slots.sum} cached slots, misses uploaded on demand")

  @scala.annotation.nowarn("msg=Catching Throwable") // Release worker teams even if a later trial runs out of memory.
  private def startHybrid(way: Option[ExpertWay], preparing: Preparing, history: Option[ExpertHistory], again: Boolean, wideExperts: Boolean, files: Seq[GgufFile | Path]): ExpertLoad =
    val waiting = groups.sortBy(_._1)
    val sizes = waiting.map(size)
    val free = memory.free
    val stageBytes = if way.isDefined then 0L else fresh.map(s => s.count * s.slotBytes).max
    val plan = ExpertPools.partial(sizes, stageBytes, free, budget.outstanding, remainingCap)
    // Scratch belongs to the cache and survives a failed pool allocation. It is taken here, at
    // load, so a pass that stages its misses allocates nothing after readiness. A trial can
    // temporarily use it when the cap leaves a size with no resident destination.
    val staging = Option.when(plan.staging > 0)(stages.cleared(plan.staging))
    // Expert slots lent later also need the way to the card measured, where there is nothing to copy to yet.
    val passing = Option.when(staging.isEmpty && plan.slots.contains(0) && remainingCap.forall(_ > 0))(sizes.map(_.bytes).max).flatMap { bytes =>
      CudaError.unlessShort(memory.alloc(bytes))
    }
    val probe = staging.orElse(passing).filter(_ => plan.slots.contains(0))
    val tables = memory.alloc(fresh.map(_.count * 8L).sum)
    val (hybrid, line) = try memory.allocatingState {
      val tiers = waiting.zip(plan.slots).map { case ((_, layers), slots) => ExpertTier(layers.toIndexedSeq, slots, memory, history.map(_.heat(layers))) }
      val made = HybridExperts(driver, rewriter, tiers, way, () => stageOf(stageBytes), probe, history, again, tables)
      try made -> preparing.during(Preparing.Step.Trials) {
        made.prepare(wideExperts, upload, bytes => use = use.copy(uploadedBytes = use.uploadedBytes + bytes)) {
          pinExperts(made.layers, files.collect { case file: GgufFile => file.byteSize }.sum,
            ExpertPools.onCard(sizes.zip(plan.slots).map((s, n) => s.bytes * n).sum, memory.free, budget.outstanding, remainingCap, libraryCode))
        }
      }
      catch
        case failure: Throwable =>
          made.close()
          throw failure
    }
    finally passing.foreach(memory.release)
    hybrids += hybrid
    val placed = Hybrid(hybrid)
    hybrid.layers.foreach(s => placements(s.id) = placed)
    val resident = hybrid.tiers.map(t => t.capacity * t.bytes).sum
    use = use.copy(cachedBytes = use.cachedBytes + resident, totalBytes = use.totalBytes + sizes.map(s => s.count * s.bytes).sum,
      loaded = use.loaded + plan.slots.sum)
    ExpertLoad.Hybrid(line + f", ${free / 1e9}%.2f GB free at placement, ${budget.outstanding / 1e9}%.2f GB outstanding cache and state, " +
      f"${Footprint.ScratchReserve / 1e9}%.2f GB scratch, ${plan.staging / 1e9}%.2f GB stage, ${resident / 1e9}%.2f GB resident")

  /** Sizes the pools that are filled by use before anything is served, so the rest can be lent
    * next to them. Where one token's experts do not fit, the first request says so. Part of the
    * scratch margin stays free for the driver and library code. A context beyond physical
    * capacity still gets the room that is available.
    */
  def prepareServing(): Boolean =
    if fresh.nonEmpty && ExpertPools.shortage(ExpertPools.minimum(groups.map(size)), memory.free, remainingCap).isEmpty then setUp()
    val active = partial
    if active then
      reserveWorkspace()
      pinning.get().foreach(_.cardPlanned())
      driver.guardAllocations(memory)
      val tiers = hybrids.toSeq.flatMap(_.lendable)
      // A stage that did not fit next to the reservations remains in the workspace until they need it.
      val lacking = hybrids.filter(_.staged && stage.capacity == 0).flatMap(_.layers).map(s => s.count * s.slotBytes).maxOption
      lending = memory.lending { space =>
        def again(unused: Long): Unit = lacking.filter(bytes => stage.capacity == 0 && unused >= bytes && space.holds(bytes)).foreach(stage(_))
        if lacking.isDefined then memory.onShortageFirst(() => leaveStage())
        val lent = ExpertLending(space, tiers ++ byUse, gone => hybrids.foreach(_.leave(gone)(promoted)), (from, to, bytes) => driver.copy(to, from, bytes), driver.synchronize,
          () => remainingCap.getOrElse(Long.MaxValue), bytes => use = use.copy(cachedBytes = use.cachedBytes + bytes), again, memory.trim, () => whole)
        again(space.free)
        lent.lend(Long.MaxValue)
        space.calm(): Unit
        lent
      }
      val filled = tiers.map(_.fill(upload)).sum // counts what it uploads itself
      use = use.copy(loaded = use.loaded + filled)
      pinning.get().foreach(_.serving())
    active

  private[cuda] val pinning = new java.util.concurrent.atomic.AtomicReference(Option.empty[PinnedExperts])

  /** Begins to pin the experts of `layers`, all that the model and its draft have, which are
    * placed together. The load continues at the same time.
    *
    * @param files  the size of the model's files, 0 where it was not opened from files that say it
    * @param onCard bytes of experts that the card will hold
    */
  private def pinExperts(layers: Seq[DevExperts], files: Long, onCard: Long): Unit =
    if files > 0 && !driver.integrated && pinning.get().isEmpty then pinning.set(Some(PinnedExperts.of(layers, driver, files, onCard, libraryCode)))

  /** The most that pinning, which continues while the model serves, takes on the card. */
  def pinningBytes: Long = pinning.get().fold(0L)(_.cardBytes)

  // Set once the workspace is there, which is after the last load.
  private var lending = Option.empty[ExpertLending]

  /** The startup line with the experts in lent memory included among those on the card, where
    * it counts them.
    */
  def servingLine(line: String): String = lending.map(_.lent).filter(_.slots > 0).fold(line)(HybridExperts.serving(line, hybrids.toSeq, _))

  def lendingWorth(bytes: Long): Option[LendingWorth] = lending.flatMap { lender =>
    hybrids.find(_.lendable.nonEmpty) match
      case Some(model) => Some(lender.worth(bytes, model.link)(hybrids.toSeq.flatMap(_.savings)))
      case None => Option.when(uploading > 0)(lender.worth(bytes, use.uploadedBytes.toDouble / uploading)(savings))
  }

  /** Whether experts borrow unused conversation memory, or can still borrow freed memory. */
  def borrows: Boolean = lending.exists(l => l.lent.slots > 0 || (remainingCap.forall(_ > 0) && (hybrids.exists(_.lendable.nonEmpty) || byUse.nonEmpty)))

  /** For each expert that a pool filled by use lacks, how much less time a row would take with
    * it here. Such a pool keeps no counts, so every one of them has the same share of the misses
    * since this was last asked.
    */
  private def savings: Seq[(Long, Double)] =
    def misses(u: ExpertCacheUse) = u.loaded + u.staged
    val missed = (misses(use) - misses(counted)).toDouble / (use.found + misses(use) - counted.found - misses(counted)).max(1L)
    counted = use
    byUse.toSeq.flatMap { pool =>
      val uses = sets.iterator.filter(_.slotBytes == pool.bytes).map(_.used).sum
      val each = uses * missed * pool.bytes * uploading / use.uploadedBytes / (pool.experts - pool.slots).max(1)
      Seq.fill(pool.experts - pool.slots)(pool.bytes -> each)
    }
  private var counted = use
  private var uploading = 0L // nanoseconds spent on uploads in the foreground

  /** The partial pools that are filled by use. */
  private def byUse: Set[ExpertPool] = placements.valuesIterator.collect { case ByUse(pool) => pool; case ExactStream(pool) => pool }.filterNot(_.whole).toSet

  private def promoted(bytes: Long, completed: Int): Unit =
    use = use.copy(loaded = use.loaded + completed, uploadedBytes = use.uploadedBytes + bytes, promotedBytes = use.promotedBytes + bytes)

  // A pool filled by use stages what a batch misses in the workspace too, as its expert slots were planned for.
  private def reserveWorkspace(): Unit =
    val stages = if placements.valuesIterator.exists { case ByUse(_) => true; case _ => false } then sets.map(s => s.count * s.slotBytes).max else 0L
    val pending = placements.iterator.collect { case (id, ByUse(pool)) if pool.whole => sets(id).count }
    memory.reserveExperts(ExpertPools.workspaceOrShortage(ExpertPools.work(memory.free, budget.outstanding, stages), libraryCode, memory.granule, pending)*)

  def partial: Boolean = hybrids.nonEmpty || placements.valuesIterator.exists {
    case _: ExactStream => true
    case ByUse(pool) => !pool.whole
    case _ => false
  }

  def admit(set: DevExperts, expert: Int, to: DevPtr): Unit =
    upload(set, expert, to)
    use = use.copy(loaded = use.loaded + 1, admitted = use.admitted + 1)

  def bring(experts: Seq[ExpertUploads.Item]): Unit =
    upload(experts)
    use = use.copy(loaded = use.loaded + experts.size, admitted = use.admitted + experts.size, shared = use.shared + experts.size)

  /** @param chosen how many of those found on the card the card grouped without the host's help */
  def served(card: Int, cpu: Int, streamed: Int, chosen: Int = 0): Unit =
    use = use.copy(found = use.found + card, chosen = use.chosen + chosen, residentUses = use.residentUses + card, cpuUses = use.cpuUses + cpu, streamedUses = use.streamedUses + streamed)

  /** @param steps how many steps of text each sequence of a decode pass takes: that many uses
    *              count as if they were in passes of their own
    */
  def pass[A](decode: => Boolean, steps: Int = 1)(work: => A): A =
    if !partial then work
    else
      val timed = decode
      hybrids.foreach(_.beginPass(if timed then steps else 1))
      // The end of pinning is seen once. Where the stage has given its memory away, it is seen
      // only after the stage has its memory again.
      if hybrids.exists(_.staging > 0) && pinning.get().exists(_.finished()) then hybrids.filter(_.staging > 0).foreach(h => h.timeAgain(stages.cleared(h.staging), upload))
      val before = use
      val start = if timed && hybrids.nonEmpty then System.nanoTime() else 0L
      val result = work
      val grant = if timed && hybrids.nonEmpty then (System.nanoTime() - start) / hybrids.size else 0L
      if timed then use = use.copy(decodeResident = use.decodeResident + use.residentUses - before.residentUses,
        decodeUses = use.decodeUses + use.splitUses - before.splitUses)
      hybrids.foreach(_.between(grant)(promoted))
      lending.foreach(_.passed())
      result

  /** Brings every expert that has no cache yet to the device now, where `fits` says they fit.
    * Where they do not fit, the cache is sized when an expert is first needed and fills by use.
    * A start then waits for what its first requests would have waited for: 2.2 s for the 4,200
    * experts that four requests of qwen3:30b-a3b needed on an RTX 4090. Every layer then has its
    * `table`.
    *
    * @param told hears of the bytes of every expert brought
    */
  def fill(told: Long => Unit): Unit =
    val waiting = fresh
    if waiting.nonEmpty then setUp(whole = true)
    for set <- waiting; expert <- 0 until set.count do
      locate(set, Seq(expert), replacing = false): Unit
      told(set.slotBytes)

  /** Where the experts of `set` are, as a table on the device with one address for each. The
    * table exists if all of them are here and none makes room for another in this pass, unless
    * `ExpertLending` says so (`ExpertLending.settled`).
    */
  def table(set: DevExperts): Option[DevPtr] = placement(set).flatMap {
    case Resident(_, at) => Some(at)
    case hybrid: Hybrid  => hybrid.tier.table(set)
    case _               => None
  }

  /** Whether a pass finds every expert on the device, as far as nothing asks for lent memory. */
  def whole: Boolean = !partial || (byUse.isEmpty && hybrids.forall(_.whole))

  /** Records uses routed and served on the device. In a partial pool these also count as
    * resident hits in the pass and decode statistics.
    */
  def taken(uses: Int, partial: Boolean = false): Unit =
    use = use.copy(found = use.found + uses, chosen = use.chosen + uses, residentUses = use.residentUses + (if partial then uses else 0))

  /** Gives the layers that have no cache yet one pool for each expert size, splitting the
    * memory among the sizes in proportion to their share of those experts.
    */
  private def setUp(whole: Boolean = false): Unit =
    val waiting = groups
    val sizes = waiting.map(size)
    val slots = if whole then sizes.map(_.count) else
      ExpertPools.slots(sizes, fresh.map(s => s.count * s.slotBytes).max, memory.free, budget.outstanding, remainingCap, libraryCode, memory.granule)
    // Publish the pools only when all allocations succeeded.
    val made = memory.allocatingState {
      sizes.zip(slots).map((size, n) => pooled(size, n, whole = n == size.count))
    }
    waiting.zip(made).foreach { case ((_, layers), pool) =>
      val placed = ByUse(pool)
      layers.foreach(s => placements(s.id) = placed)
    }
    val bytes = made.map(p => p.bytes * p.slots).sum
    val total = sizes.map(s => s.bytes * s.count).sum
    use = use.copy(cachedBytes = use.cachedBytes + bytes, totalBytes = use.totalBytes + total)
    if driver.profiling then Console.err.println(f"expert cache: ${bytes / 1e6}%.0f MB for ${total / 1e6}%.0f MB of experts")

  // One expert's worth of pinned host memory. An expert is assembled there and uploaded from
  // there, which is about twice as fast as uploading from the mapped file.
  private val pinned = PinnedBuffer(driver.allocPinned, driver.freePinned)

  private def upload(set: DevExperts, expert: Int, to: => DevPtr): Unit =
    timed(assemble(set, expert, to))
    use = use.copy(uploadedBytes = use.uploadedBytes + set.slotBytes)

  private def assemble(set: DevExperts, expert: Int, to: => DevPtr): Unit =
    driver.profiled("expert_upload") {
      if set.rewritten.isDefined then uploads.send(Seq(ExpertUploads.Item(set, expert, to)))
      else
        val staging = pinned(set.slotBytes)
        set.copyTo(expert, 0L, staging.asSlice(0L, set.slotBytes))
        // Claim the expert slot only after all its matrices are ready. With pinned memory,
        // cuMemcpyHtoD waits for the transfer, and it can also report an earlier asynchronous failure.
        instead.getOrElse((at: DevPtr, from: MemorySegment) => driver.upload(at, from))(to, staging.asSlice(0L, set.slotBytes))
    }

  private val uploads = ExpertUploads(PinnedBuffer(driver.allocPinned, driver.freePinned),
    instead.fold(ExpertUploads.Link.beside(driver, rewriter))(ExpertUploads.Link.direct))

  /** Several experts, whose expert slots the caller has claimed. */
  private def upload(experts: Seq[ExpertUploads.Item]): Unit =
    timed(uploads.send(experts))
    use = use.copy(uploadedBytes = use.uploadedBytes + experts.map(_.set.slotBytes).sum)

  /** Brings experts to where they go, for trials. Nothing is counted. */
  def deliver(experts: Seq[ExpertUploads.Item]): Unit = uploads.send(experts)

  /** Reads a layer's choices while other threads bring experts. */
  val read = ReadsBeside(driver)

  private val stage  = memory.scratch(cached = true)
  private val stages = ExpertStage(stage(_), uploads.send)
  private def stageOf(whole: Long): Long = if stage.capacity >= whole then whole else 0L

  /** Gives the stage's memory to a conversation that needs it. Anything on its way there has
    * ended before.
    */
  private def leaveStage(): Boolean = stage.capacity > 0 && {
    stages.forget()
    stage.discard()
    ExpertLending.stale()
    true
  }

  private def timed[A](uploads: => A): A =
    val start = System.nanoTime()
    try uploads finally uploading += System.nanoTime() - start

  /** The stage outside a scope: one memory for all passes. A scope has a stage of its own, which
    * ends with it.
    */
  private object Lasting

  private def onStage(set: DevExperts, experts: Seq[Int], extent: Long, next: => Option[ExpertStage.Next]): Map[Int, DevPtr] =
    val owner = if PassScratch.active.isBound then PassScratch.active.get() else Lasting
    val placed = timed(stages.addresses(owner, set, experts, extent, next))
    use = use.copy(staged = use.staged + placed.staged + placed.early, early = use.early + placed.early, uploadedBytes = use.uploadedBytes + placed.bytes)
    placed.at

  /** Where each of the `needed` experts of `set` is on the device, after bringing the ones
    * that were not there.
    *
    * @param replacing whether a brought-in expert replaces a cached one when the cache is full
    *                  and the pass fits. Decoding wants that: what it uses now it will use again.
    *                  A batch uses nearly every expert once, so it must not empty the cache of the
    *                  hot ones; what does not fit is staged for the pass.
    */
  def locate(set: DevExperts, needed: Seq[Int], replacing: Boolean): Map[Int, DevPtr] =
    if !placements.contains(set.id) then setUp()
    val pool = placements(set.id) match
      case p: Pooled => p.pool
      case _ => throw IllegalStateException("group lookup requires a by-use or resident expert pool")
    // Cached ones are marked as used before any expert is replaced, so no expert of this pass
    // makes room for another.
    val cached = needed.flatMap(e => pool.find(set.key(e)).map(e -> _)).toMap
    val missing = needed.filterNot(cached.contains).distinct
    // A short pass can route its rows to more experts than the pool holds. Stage any overflow,
    // so that all of their addresses stay valid through the pass.
    val canReplace = replacing && cached.size + missing.size <= pool.slots
    // A pool with room takes the first of them, and a pool that may replace takes all.
    val (kept, passing) = if canReplace then (missing, Nil) else missing.splitAt(pool.room)
    val brought = kept.map { e =>
      val to = pool.admit(set, e)
      use = use.copy(loaded = use.loaded + 1)
      e -> to
    } ++ onStage(set, passing, set.count * set.slotBytes, None)
    use = use.copy(found = use.found + cached.size)
    val here = cached ++ brought
    // When the last expert of a layer that stays is here, make the layer's table.
    if brought.nonEmpty && pool.complete(set) then
      val places = memory.alloc(set.count * 8L)
      driver.upload(places, Array.tabulate(set.count)(e => here.getOrElse(e, pool.find(set.key(e)).get).address))
      placements(set.id) = Resident(pool, places)
    here

  def close(): Unit =
    if driver.profiling then
      usage.foreach(u => Console.err.println(f"experts: ${u.found} found in the cache (${u.chosen} of them chosen by the device), ${u.loaded} loaded into it, ${u.staged} staged (${u.uploadedBytes / 1e6}%.0f MB uploaded)"))
    try Closing.all(hybrids.toSeq)
    finally Closing.inOrder(stages.close, uploads.close, read.close, () => pinning.get().foreach(_.close()), pinned.close)

private object ExpertCache:
  /** Bytes a device keeps free beyond a model's count and the scratch reserve before it takes
    * the larger pass. This covers what the count does not know: the end of a slab of weights,
    * whole pages, and the kernels loaded by then (up to 120 MiB of the models that
    * `LargerPassLoadSuite` loads).
    */
  val Spare: Long = 256L << 20

  /** Whether `free` bytes hold `bytes`, the scratch that grows later and `Spare`. */
  def spares(free: Long, bytes: Long): Boolean = free - Footprint.ScratchReserve - Spare >= bytes

  /** A partial pool's trial and the CPU's share of its misses use the vector kernels,
    * and the history's key names the CPU's vector species. Ask before `history` is evaluated,
    * not after its key is already being made.
    */
  def withHistory[A](history: => Option[ExpertHistory])(body: Option[ExpertHistory] => A): A =
    VectorModule.demand(VectorModule.Place.HostExperts, "this model")
    body(history)

  private final case class Budget(reserved: Long, more: Long):
    def outstanding: Long = Math.addExact(reserved, more)

  def rounded(bytes: Long, page: Long): Long = Math.multiplyExact(Math.ceilDiv(bytes, page), page)

  /** The cap pays for expert payload alone. Device memory must also cover every reservation,
    * the rest of the requested caches and the scratch.
    */
  def atLoad(payload: Long, remainingCap: Option[Long], free: Long, reserved: Long, more: Long): ExpertLoad =
    val afterKv = free - Math.addExact(reserved, more)
    if remainingCap.exists(_ < payload) then ExpertLoad.CacheLimit
    else if afterKv < payload then ExpertLoad.Context
    else if afterKv - payload < Footprint.ScratchReserve then ExpertLoad.Scratch
    else ExpertLoad.Fill(payload)

  final class PinnedBuffer(allocate: Long => MemorySegment, release: MemorySegment => Unit):
    private var owned = Option.empty[MemorySegment]

    def apply(bytes: Long): MemorySegment =
      owned.filter(_.byteSize() >= bytes).getOrElse {
        val fresh = allocate(bytes)
        val old   = owned
        owned = Some(fresh)
        old.foreach(release)
        fresh
      }

    def close(): Unit =
      val old = owned
      owned = None
      old.foreach(release)

  /** Fallback for a caller that registers experts without a router width. */
  val MinSlots = 64
