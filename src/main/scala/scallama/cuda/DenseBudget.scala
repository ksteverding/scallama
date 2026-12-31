package scallama.cuda

import scallama.HeapRestart
import scallama.Sizes.{aligned as round}
import scallama.backend.{CpuAttention, HeapMemory, HostMemory, KvCacheType, KvLayer, KvLayout, KvPages, MemoryUse}
import scallama.gguf.{Recode, GgmlType, GgufFile, TensorInfo}
import scallama.model.{Architecture, AttentionShape, Batches, DenseRequest, DeviceNeeds, ModelConfig, PredictionLayer, SessionCache, Transformer}
import scala.annotation.tailrec
import scala.collection.mutable

/** Compares splits only at complete layer boundaries. A staging block may share memory
  * with the first resident layer and restores that layer's weights afterwards. It prefers
  * placements with the most layers on the card, then streaming if it fits at the same
  * boundary.
  */
private[scallama] object DenseBudget:
  final case class Shared(free: Long, reservedHeap: Long)
  /** Host KV formats to try for a device format, in order. Native host attention reads float
    * values directly, so with automatic device Q8 it comes first when it fits. A heap that a
    * restart gave was sized for the packed format, so only the packed format is tried in
    * that heap.
    */
  def hostFormats(device: KvCacheType, automatic: Boolean, restarted: Boolean): Seq[KvCacheType] =
    if automatic && device == KvCacheType.Q8 && !restarted then Seq(KvCacheType.Native, KvCacheType.Q8) else Seq(device)

  final case class RestartPlacement(count: Int, stage: Long, heap: Long)

  /** The placement with the most layers on the card. Ties prefer a staged boundary, then
    * the smallest heap.
    */
  def smallestHeap[A](placements: Seq[(RestartPlacement, A)]): Option[A] =
    placements.minByOption((p, _) => (p.count, p.stage == 0, p.heap)).map(_._2)

  final case class HostRoom(heap: HeapMemory.Heap, ram: Option[Long], shared: Option[Shared] = None):
    // The card budget already excludes uncommitted heap. Only heap allocations can use
    // that reserve, and only up to the amount set aside at admission.
    def after(device: Long, heapNeed: Long): Option[Long] = shared.fold(ram) { pool =>
      val left = (pool.free - device).max(0L) + heapNeed.min(pool.reservedHeap)
      Some(ram.fold(left)(left.min))
    }

    // Optional copies still have to fit now. Some target and device allocations may
    // already be live, so the reading is capped rather than subtracted twice.
    def live(device: => Long, heapNeed: => Long, held: => Long, now: Option[Long] = HostMemory.available): Option[Long] =
      if shared.isEmpty then now else
        for bytes <- now; budget <- after(device, heapNeed) yield bytes.min(budget - held)

  final case class Snapshot(free: Long, host: HostRoom)
  def snapshot(reported: MemoryUse, integrated: Boolean): Snapshot =
    val host = hostSnapshot
    if !integrated then Snapshot(reported.free, host) else
      val reserved = if host.ram.isDefined then SharedMemory.heapReserve else 0L
      val free = SharedMemory.free(reported, host.ram, reserved).free
      Snapshot(free, host.copy(shared = Some(Shared(free, reserved))))

  def hostSnapshot: HostRoom =
    HostRoom(HeapMemory.snapshot, HostMemory.available)

  /** Whether layer `i` can be staged on the card as it is stored: the card holds every one of
    * its tensors in the format of the file, and no rotation is applied to their rows.
    */
  def stagesStored(file: GgufFile, i: Int): Boolean =
    file.get[Int]("prism.hadamard.block_size").isEmpty &&
      file.tensors.values.forall(t => !t.name.startsWith(s"blk.$i.") || DeviceNeeds.readable(t)(t.tpe))

  final case class Layer(weights: Seq[Long], host: Long, cache: Long, hostCache: Long, canStage: Boolean):
    val stage: Long = weights.map(aligned).foldLeft(0L)(Math.addExact)

  final case class Split(count: Int, stage: Long, weights: Long, device: Long, host: Long, extra: Long, layerSlabs: Boolean)
  object Split:
    given Ordering[Split] = Ordering.by(s => (s.count, s.stage == 0))

  /** The prompt chunks to compare, largest first. The caller chooses the largest chunk at
    * the best layer boundary. Noncausal text has to fit in a single batch. Causal
    * verification still fits all its logit rows.
    */
  def batches(limit: Int, causal: Boolean, imageRows: Int = 0): Seq[Int] =
    require(imageRows <= limit, "the batch must fit one image")
    val floor = Transformer.MaxLogitRows.max(imageRows).min(limit)
    if !causal then Seq(limit)
    else Iterator.iterate(limit)(_ / 2).takeWhile(_ > floor).toVector :+ floor

  final case class Pick[A](size: A, split: Split)

  def best[A](choices: Seq[(A, Either[String, Split])]): Either[String, Pick[A]] =
    val tried = choices.map((size, split) => split.map(Pick(size, _)))
    tried.collect { case Right(pick) => pick }.minByOption(_.split) match
      case Some(pick) => Right(pick)
      case None       => tried.last

  def aligned(bytes: Long): Long = round(Math.addExact(bytes, WeightUpload.Padding), WeightSlabs.Alignment)

  def buffers(bytes: Seq[Long], page: Long): Long = bytes.foldLeft(0L)((total, b) => Math.addExact(total, round(b, page)))

  def separate(weights: Seq[Long], page: Long): Long = buffers(weights.map(Math.addExact(_, WeightUpload.Padding)), page)

  /** A projection can load library code even when a fused kernel serves all attention. */
  def libraryAllowance(blas: Boolean): Long = if blas then Cublas.LibraryCodeAllowance else 0L

  import Batches.ResidualBatches

  /** Budgets the residual stream memory for a long pass, before spare room is used for
    * more rows (Transformer.passRows).
    */
  def residualGrowth(batch: Int, rows: Int, dim: Int, page: Long): Long =
    round(4L * rows * dim, page) - round(4L * Batches.residualRows(batch) * dim, page)

  /** Uses only the space left after the chosen layer boundary and all of its serving slots. */
  def residualRows(batch: Int, context: Int, dim: Int, page: Long, deviceRoom: Long)(hostFits: (Long, Long) => Boolean): Int =
    val usual = Batches.residualRows(batch)
    val limit = context.min((Int.MaxValue - 8) / dim).max(usual)
    largestContext(usual, limit) { rows =>
      val device = residualGrowth(batch, rows, dim, page)
      device <= deviceRoom && hostFits(device, residualGrowth(batch, rows, dim, 1))
    }

  /** The permanent Transformer, Layers and slice buffers on a split. Independent
    * allocations each pay the driver granule. Inactive layer branches share one
    * placeholder.
    */
  def activations(f: GgufFile, c: ModelConfig, batch: Int, page: Long): Long =
    activations(f, c, batch, page, output = true)

  private[cuda] def activations(f: GgufFile, c: ModelConfig, batch: Int, page: Long, output: Boolean): Long =
    val gated = c.attention.indices.exists(i => f.tensorOpt(s"blk.$i.attn_q.weight").exists(_.rows == 2L * c.heads * c.attention(i).headDim))
    val gateRows = c.attention.indices.iterator.filter(i => c.attention(i).kvHeads > 0)
      .flatMap(i => f.tensorOpt(s"blk.$i.attn_gate.weight")).map(_.rows.toLong).maxOption.getOrElse(0L)
    val gates = if gated then Seq(2L * c.qDim, c.qDim.toLong) else if gateRows > 0 then Seq(gateRows) else Nil
    val rotation = f.get[IArray[Int]]("prism.hadamard.sign_widths").flatMap(_.maxOption).getOrElse(0)
    // Only statesOf with a projection creates projectedStates. Decision heads and
    // recurrent convolutions, which own headRows and aside, cannot be split.
    val projection = f.tensorOpt("cls.output.weight").isDefined || c.architecture == Architecture.GemmaEmbedding2
    val projected = Option.when(projection)(c.projected.getOrElse(c.dim).toLong)
    val perBatch = Seq[Long](ResidualBatches.toLong * c.dim, c.dim, c.dim, c.qDim, c.qDim, c.kvDim, c.kvDim,
      c.ffnDim, c.ffnDim, rotation) ++ projected ++ gates ++ c.restingShapes.map(s => c.heads.toLong * s.headDim) ++ DenseRecurrent.widths(f, c)
    val perLogit = if output then Seq(c.vocabSize, c.dim, c.dim).map(_ * 4L * Transformer.MaxLogitRows) else Nil
    buffers(perBatch.map(_ * 4L * batch) ++ perLogit :+ 4L, page)

  /** Large weights are separate driver allocations. This simulates the allocator's
    * best-fit packing of the remaining weights into whole slabs.
    */
  def allocated(weights: Seq[Long], page: Long): Long =
    val (small, large) = weights.partition(_ <= WeightSlabs.Small - WeightUpload.Padding)
    val tails = mutable.ArrayBuffer.empty[Long]
    small.foreach { bytes =>
      val n = aligned(bytes)
      tails.indices.filter(i => tails(i) >= n).minByOption(tails(_)) match
        case Some(i) => tails(i) -= n
        case None => tails += WeightSlabs.Slab - n
    }
    large.foldLeft(tails.size * WeightSlabs.Slab)((n, b) => Math.addExact(n, round(Math.addExact(b, WeightUpload.Padding), page)))

  private final case class Resident(bytes: Long, layerSlabs: Boolean)

  final case class Footprint(layers: IndexedSeq[Layer], global: Seq[Long], fixed: Long, hostScratch: Long, page: Long):
    /** Each eligible resident layer can use one allocation with padded tensor offsets.
      * Small layers can share ordinary slabs more economically. Both layouts are priced.
      */
    private def resident(from: Int): Resident =
      val remaining = layers.drop(from)
      val ordinary = allocated(global ++ remaining.flatMap(_.weights), page)
      val (direct, recoded) = remaining.partition(_.canStage)
      val compact = direct.map(l => round(l.stage, page)).sum + allocated(global ++ recoded.flatMap(_.weights), page)
      if compact < ordinary then Resident(compact, layerSlabs = true) else Resident(ordinary, layerSlabs = false)

    def choose(free: Long, cache: Int => Long, forced: Option[Int], streaming: Option[Boolean], minimum: Int = 1,
        unstaged: Option[Int => Long] = None): Either[String, Split] =
      // A split that stages nothing reserves no staging memory; `unstaged` prices it where that differs.
      val plain = unstaged.getOrElse(cache)
      val allocations = (0 to layers.size).map(resident)
      // The ordinary loader with the whole model on the card uses its shared weight slabs.
      val full = allocated(global ++ layers.flatMap(_.weights), page) + fixed + cache(0)
      val counts = forced.fold(minimum.max(1) to layers.size)(n => n to n)
      require(counts.start >= 1 && counts.end <= layers.size)

      def split(n: Int, slot: Long, allocation: Resident, kv: Long): Split =
        val need = fixed + (allocation.bytes + slot) + kv
        val weights = layers.drop(n).flatMap(_.weights).sum + global.sum
        val host = hostScratch + layers.take(n).map(l => l.host + l.hostCache).sum
        Split(n, slot, weights, need, host, (full - free).max(0L), allocation.layerSlabs)

      def staged(n: Int): Seq[Split] =
        val prefix = layers.take(n + 1)
        Option.when(prefix.forall(_.canStage)) {
          val slot = round(prefix.map(_.stage).max, page)
          split(n, slot, allocations((n + 1).min(layers.size)), cache(n))
        }.toSeq
      def serial(n: Int): Split = split(n, 0L, allocations(n), plain(n))

      val tried = counts.flatMap { n =>
        streaming match
          case Some(true)  => staged(n)
          case Some(false) => Seq(serial(n))
          case None        => staged(n) :+ serial(n)
      }
      tried.find(_.device <= free).toRight(refusal(tried, free))

    private def refusal(tried: Seq[Split], free: Long): String = tried.minByOption(_.device) match
      case None => "The requested layers cannot be staged in their stored format."
      case Some(least) =>
        f"The model does not fit this GPU even with ${least.count} layers on the processor. The output weights, scratch, KV and any draft need ${least.device / 1e9}%.2f GB on the card, with ${free / 1e9}%.2f GB free."

  /** The largest number of positions from `least` to `most` for which `fits` is true.
    * `fits` must be true up to some number and false above it.
    */
  def largestContext(least: Int, most: Int)(fits: Int => Boolean): Int =
    @tailrec def fit(lo: Int, hi: Int): Int =
      if lo == hi then lo else
        val mid = lo + Math.ceilDiv(hi.toLong - lo, 2L).toInt
        if fits(mid) then fit(mid, hi) else fit(lo, mid - 1)
    fit(least, most)

  /** All slots can be full while one ring buffer grows. Its old planes stay live until
    * the new planes contain the copied keys. A long append can leave the old capacity
    * just one position below the context. Paged host KV needs no copying.
    */
  def hostCache(layout: KvLayout, slots: Int, initial: Int, format: KvCacheType): Long =
    layout.layers.foldLeft(0L)((total, l) => Math.addExact(total, hostRows(l, layout, slots, initial, format)))

  private[cuda] def hostRows(l: KvLayer, layout: KvLayout, slots: Int, initial: Int, format: KvCacheType): Long =
    val row = if format == KvCacheType.Q8 then KvCacheType.q8RowBytes(l.width) else 4L * l.width
    val rows = if layout.compact then l.capacity.toLong else round(layout.positions, KvPages.BlockSize)
    val copying = if layout.compact && layout.positions > initial then rows.min(layout.positions - 1L) else 0L
    Math.multiplyExact(2 * row, slots * rows + copying)

  def hostRoom(need: Long, available: Option[Long]): Either[String, Unit] =
    available.filter(_ < need).toLeft(()).left.map { bytes =>
      f"The dense split needs ${need / 1e9}%.2f GB of available host RAM for processor weights, KV and scratch. Only ${bytes / 1e9}%.2f GB is available."
    }

  def attentionHeap(config: ModelConfig, batch: Int): Long =
    config.attention.iterator.map(_.headDim).maxOption.fold(0L)(CpuAttention.scratchBytes(_, config.heads, batch))

  def fixedHeap(request: DenseRequest, cardDraft: Option[ModelConfig]): Long =
    // A full-logit check leaves its extra vocabulary rows with the session.
    val checks = if request.splitPrediction || request.lanes > 1 then
      4L * request.slots * request.config.vocabSize * (1L + request.verificationLimit)
    else 0L
    request.imageHeap + checks + attentionHeap(request.config, request.batch) + activations(request.file, request.config, request.batch, 1) +
      cardDraft.fold(0L) { c =>
        val outputs = if request.slots > 1 then 4L * request.slots * c.vocabSize else 0L
        4L * ResidualBatches * request.batch.min(Transformer.DefaultBatch) * c.dim + outputs
      }

  sealed trait HostFailure:
    def message: String
  final case class RamShortage(message: String) extends HostFailure
  final case class HeapShortage(need: Long, live: Long, limit: Long, free: Long, hostFree: Option[Long], mapped: Long = 0L) extends HostFailure:
    // It includes the live heap and leaves room for garbage collection. The launcher takes -Xmx in GiB.
    def gib: Long = HeapRestart.gib(live)
    private def physical: String = hostFree.fold("")(n => f" Host RAM has ${n / 1e9}%.2f GB available and fits this placement.")
    def restartMessage: String =
      f"The JVM heap limit is ${limit / 1e9}%.2f GB, with ${free / 1e9}%.2f GB free for ${need / 1e9}%.2f GB of KV and scratch." + physical
    def message: String =
      restartMessage + s" Relaunch bin/scallama with SCALLAMA_HEAP=${gib}g (launcher default 6g), or reduce the context or request slots."
    def demand(): Unit = HeapRestart.demand(live, limit, hostFree, restartMessage, message, mapped)

  def heapShortage(need: Long, room: HostRoom, mapped: Long = 0L): Option[HeapShortage] =
    val free = room.heap.freeFor(_ >= need)
    val limit = room.heap.limit
    Option.unless(need <= free)(HeapShortage(need, limit - free + need, limit, free, room.ram, mapped))

  /** Ask for a restart when the best placement that fits the card and host RAM fails only
    * because the JVM heap is too small.
    */
  def demandHeap(fits: Seq[Seq[(DenseSize, Either[String, Split])]]): Unit =
    val shortages = for
      group <- fits
      (size, split) <- group
      s <- split.toOption
      shortage <- size.heapShort(s)
    yield RestartPlacement(s.count, s.stage, shortage.live) -> shortage
    smallestHeap(shortages).foreach(_.demand())

  /** A dense split needs the vector module before it reads its history or weights. */
  def denseSelected(count: Int, context: Int): Unit =
    scallama.VectorModule.demand(scallama.VectorModule.ComputePlace.ProcessorLayers, "this model")
    scallama.DenseLoading.selected(count, context)

/** The GGUF mapping and both KV cache layouts, before any permanent weight upload. */
private[cuda] final class DenseSize(request: DenseRequest, kernels: Kernels, arena: DeviceMemory, exact: Boolean, format: KvCacheType, val hostFormat: KvCacheType, room: DenseBudget.HostRoom):
  import request.{config, file, positions, slots}
  private def stored(t: TensorInfo): GgmlType =
    Recode.storedType(t.tpe, DeviceNeeds.readable(t, kernels.matmul.contains))
  private def device(t: TensorInfo): Long = stored(t).byteSize(t.elems)

  private def kv(width: Int): Long =
    if format == KvCacheType.Q8 then KvCacheType.q8RowBytes(width) else width * (if exact then 4L else 2L)
  private val tensors = file.tensors.values.toVector
  val blocks = Vector.tabulate(config.layers)(i => tensors.filter(_.name.startsWith(s"blk.$i.")))
  val matrices = blocks.map(_.filter(t => t.shape.length == 2 && !t.name.endsWith(".ssm_conv1d.weight")))
  private val embedding = file.tensor("token_embd.weight")
  private val projects = config.architecture == Architecture.GemmaEmbedding2
  private val output = file.tensorOpt("output.weight").filterNot(_ => projects).getOrElse(embedding)
  val outputBytes = device(output)
  private val global = Seq(output, file.tensorOpt("output_norm.weight").getOrElse(file.tensor("token_embd_norm.weight"))) ++
    file.tensorOpt("cls.output.weight") ++ file.tensorOpt("cls.output.bias") ++ file.tensorOpt("output.weight").filter(_ => projects)
  private val signs = file.get[IArray[Int]]("prism.hadamard.sign_widths").toSeq.flatMap(_.toSeq.map(_ * 4L))
  private val layout = SessionCache.layout(config, request.batch, Batches.residualRows(request.batch))
  private val atLoad = layout(positions)
  private val layers = blocks.indices.map { i =>
    val ts = blocks(i)
    val l = atLoad.layers(i)
    DenseBudget.Layer(ts.map(device), ts.map(_.data.byteSize()).sum, Math.multiplyExact(2 * kv(l.width), l.capacity.toLong),
      DenseBudget.hostRows(l, atLoad, slots, positions, hostFormat), DenseBudget.stagesStored(file, i))
  }
  def slabLayers(from: Int): IndexedSeq[Seq[TensorInfo]] = blocks.indices.drop(from).collect { case i if layers(i).canStage => blocks(i) }

  private def pageBytes(from: Int) = 2 * atLoad.layers.drop(from).map(l => kv(l.width) * KvPages.BlockSize).sum
  private def cardCache(from: Int, n: Int): Long =
    if request.sharing then arena.pageAllocation(pageBytes(from)).cache(n, slots) + slots * DenseBudget.buffers(Seq(CacheStorage.bucket(Math.ceilDiv(n, KvPages.BlockSize)) * 8), arena.granule)
    else
      val plane = if n == positions then layers.drop(from).map(_.cache).foldLeft(0L)(Math.addExact) / 2
        else layout(n).layers.drop(from).map(l => Math.multiplyExact(kv(l.width), l.capacity.toLong)).foldLeft(0L)(Math.addExact)
      Math.multiplyExact(2L * slots, round(plane, arena.granule))

  val batch = request.batch
  private val draftBatch = batch.min(Transformer.DefaultBatch)
  val hostDraft = request.draft.filter(_ => request.hostDraft).map(DraftPlacement.Host(_, draftBatch, slots))
  private val draft = request.draft.filterNot(_ => request.hostDraft).map(f => f -> ModelConfig.fromGguf(f))
  private val draftNeeds = draft.map((f, c) => DeviceNeeds(f, None, c, if slots == 1 then Transformer.DefaultBatch else draftBatch, c.trainedContext, kv))
  private val head = Option.when(request.splitPrediction)(PredictionLayer.attention(file, config)).flatten
    .map(DenseRecurrent.Head(file, config, _, arena.granule))
  private def draftCache(n: Int): Long = head.fold(0L)(_.cache(n, kv)) + draftNeeds.fold(0L)(DraftPlacement.cache(_, n, slots, arena.granule))
  private val partner = draftCache(positions) + head.fold(0L)(h => h.fixed(device) + DenseRecurrent.rotations(config, Seq(h.shape), arena.granule)) + draft.fold(0L) { (f, c) =>
    val weights = f.tensors.values.filter(t => t.name.startsWith("blk.") || t.name == "output_norm.weight").map(device).toVector :+ device(f.tensorOpt("output.weight").getOrElse(f.tensor("token_embd.weight")))
    val model = if slots == 1 then DenseBudget.allocated(weights, arena.granule) else DenseBudget.separate(weights, arena.granule)
    val tables = if slots == 1 then 0L else DenseRecurrent.rotations(c, c.attention.toSeq, arena.granule)
    model + tables + DenseBudget.activations(f, c, draftBatch, arena.granule)
  }
  // The two models share the product operands. The target vocabulary projection
  // uses the row kernels. These operands can coexist: one expanded matrix, the half
  // input, the integer input with its two float-sized tables per warp, and the rounded
  // tile input.
  import DenseWorkspace.Operand.*
  private val blas = kernels.workspace.exists(_.blas)
  // The cuBLAS workspace is allocated before the free memory snapshot, so it is already
  // outside this budget. Library code loaded after readiness is not, so reserve it for
  // any product.
  private val libraryCode = DenseBudget.libraryAllowance(blas)
  private val productPlans = mutable.Map.empty[Int, DenseWorkspace.Plan]
  private def products(from: Int): DenseWorkspace.Plan = if exact then Map.empty else productPlans.getOrElseUpdate(from, {
    val ms = matrices.drop(from).flatten ++ global.filter(t => t.shape.length == 2 && t != output) ++ draft.toSeq.flatMap((f, _) => f.tensors.values.filter(t => t.shape.length == 2))
    productPlan(ms, batch)
  })

  private def productPlan(ms: Seq[TensorInfo], rows: Int): DenseWorkspace.Plan =
    val decoded = ms.filter(t => kernels.dequant.contains(stored(t))).map(_.elems * 2).maxOption.getOrElse(0L)
    val half = 2L * rows * ms.map(_.cols).maxOption.getOrElse(0)
    val quant = (ms :+ output).filter(t => kernels.integer.contains(stored(t))).map(_.cols).maxOption.getOrElse(0)
    val scales = 4L * rows * (quant / Kernels.Warp)
    val tiles = ms.filterNot(t => kernels.directTiles.takes(stored(t), t.cols)).groupBy(stored).iterator.flatMap { (format, ts) => kernels.laid.get(format).map { layout =>
      val width = ts.map(t => Math.ceilDiv(t.cols, Kernels.LaidColumns)).max
      (1 to rows).map { n =>
        val inputs = layout.forRows(n)._2
        Math.ceilDiv(n, inputs).toLong * width * Kernels.tileWords(inputs) * 4
      }.max
    }}.maxOption.getOrElse(0L)
    Map(Temporary -> (if blas then decoded else 0L), HalfInput -> half, Quantized -> (rows.toLong * quant * kernels.codeBytes), Scales -> scales, Sums -> scales, Tiles -> tiles)

  private val headProducts = head.filterNot(_ => exact).map(h => productPlan(h.tensors.filter(_.shape.length == 2), PredictionLayer.Rows))
  private val recurrent = DenseRecurrent.scratch(config, batch, slots, exact).plan

  private final case class Fused(rows: Int, heads: Int, kvHeads: Int, dim: Int, shared: Boolean):
    def bytes: Long =
      val linear = kernels.attendBatch.get(dim)
      val paged = if shared then kernels.attendBatchPaged.get(dim) else None
      (linear ++ paged).iterator.map { f =>
        DenseWorkspace.fused(rows, heads, kvHeads, dim, f.wide, f.tile, f.kernel.maxBlockThreads / Kernels.Warp, kernels.driver.multiprocessors)
      }.maxOption.getOrElse(0L).max(
        // The kernels that use 16 rows per warp split a batch into other blocks, with slices of their own.
        if dim == WideBatch.HeadDim && kernels.attendBatchModule.isDefined then WideBatch.mostPartialBytes(rows, heads, kvHeads, kernels.driver.multiprocessors) else 0L)
  private val fusedPlans = mutable.Map.empty[Fused, Long]

  private final class AttentionPass(c: ModelConfig, rows: Int, shared: Boolean):
    def scores(a: AttentionShape, cap: Int, slots: Int, packed: Long): DenseWorkspace.Plan =
      val once = kernels.onceShape(c.heads, a.kvHeads, a.headDim).isDefined
      val shape = Fused(rows, c.heads, a.kvHeads, a.headDim, shared)
      val fused = fusedPlans.getOrElseUpdate(shape, shape.bytes)
      DenseWorkspace.attention(rows, slots, cap, c.heads, a.headDim, exact, once, blas, fused, packed)

    def layer(a: AttentionShape, positions: Int, slots: Int): DenseWorkspace.Plan =
      val width = a.kvHeads * a.headDim
      val cap = (if c.causal then a.window.toLong - 1 + rows else Int.MaxValue.toLong).min(positions).toInt
      val q8 = format == KvCacheType.Q8
      val packed = if q8 && Kernels.Q8HeadDims(a.headDim) then
        kernels.q8Room(c.heads, a.kvHeads, a.headDim, cap, if shared then slots.min(rows) else 1)
      else 0L
      DenseWorkspace.combine(scores(a, cap, slots, packed),
        DenseWorkspace.reads(KvLayer(width, cap, a.window), positions, rows, q8, shared, if exact then 4L else 2L))

    def plan(from: Int, positions: Int, slots: Int): DenseWorkspace.Plan =
      val shapes = c.attention.toIndexedSeq.drop(from).distinct.filter(a => a.kvHeads > 0 && a.borrowed.isEmpty)
      val parts = shapes.map(layer(_, positions, slots))
      val descriptors = CacheStorage.bucket(slots.min(rows))
      DenseWorkspace.combine((parts :+ Map(Top -> TopRows.workspace(c.vocabSize, Transformer.MaxLogitRows),
        Axes -> (if c.ropeAxes.isDefined then 3L * 4 * rows * 4 else 0L),
        DenseRows -> (if slots > 1 && !shared then descriptors * 24 else 0L),
        PagedRows -> (if shared then CacheStorage.bucket(rows) * 16 else 0L)))*)

  private def work(from: Int, n: Int, staged: Boolean): DenseWorkspace.Plan =
    // The batches of a staged layer attend on the card to a copy of the rows the CPU
    // holds (`HostAttention`). Their workspace covers their scores, the copy of one layer's
    // rows and where rows land, whether or not there is a window. A model whose staged
    // layers all have a window still needs them.
    val held = if !staged then Nil else
      val pass = AttentionPass(config, batch, shared = false)
      config.attention.toIndexedSeq.take(from).distinct.filter(a => a.kvHeads > 0 && a.borrowed.isEmpty).map { a =>
        DenseWorkspace.combine(pass.scores(a, n, request.attentionRows(n), packed = 0L),
          Map(Joined -> HostAttention.bytes(a.kvHeads * a.headDim, n, exact), RawPages -> HostAttention.StagingBytes))
      }
    val operands = products(if staged then 0 else from)
    val target = AttentionPass(config, batch, request.sharing).plan(from, n, request.attentionRows(n))
    val proposer = draft.map { (_, c) =>
      AttentionPass(c, draftBatch, shared = false).plan(0, n.min(c.trainedContext), slots)
    }
    val prediction = head.map(h => AttentionPass(config, PredictionLayer.Rows, shared = false).layer(h.shape, n, slots = 1))
    DenseWorkspace.combine((Seq(operands, target, recurrent) ++ held ++ proposer ++ headProducts ++ prediction)*)

  private def workBytes(from: Int, n: Int, staged: Boolean) = DenseWorkspace.bytes(work(from, n, staged), arena.granule)

  def acquire(split: DenseBudget.Split, n: Int, shared: Boolean): Unit =
    kernels.workspace.get.acquire(work(split.count, n, split.stage > 0))
    if shared then arena.pagePool.reserve(pageBytes(split.count), n, slots)
  private val activations = DenseBudget.activations(file, config, batch, arena.granule)
  private val heapFixed = DenseBudget.fixedHeap(request, draft.map(_._2)) + head.fold(0L)(_.heap)
  private val hostScratch = heapFixed + embedding.data.byteSize() + draft.filter(_ => slots > 1).fold(0L)((f, _) => f.tensor("token_embd.weight").data.byteSize())
  private val memories = DenseRecurrent.device(config, slots, arena.granule)
  private val tables = if memories == 0 then 0L else DenseRecurrent.rotations(config, config.attention.toSeq, arena.granule)
  private val fixed = activations + partner + libraryCode + memories + tables

  def choose(free: Long, stream: Option[Boolean]): Either[String, DenseBudget.Split] =
    val footprint = DenseBudget.Footprint(layers, global.map(device) ++ signs, fixed, hostScratch, arena.granule)
    def cache(from: Int, staged: Boolean) = cardCache(from, positions) + workBytes(from, positions, staged)
    footprint.choose(free, cache(_, stream.forall(identity)), request.forced, stream, request.minimum, unstaged = Some(cache(_, staged = false)))

  def ledger(split: DenseBudget.Split, free: Long, rows: Int): String =
    val extraResidual = DenseBudget.residualGrowth(batch, rows, config.dim, arena.granule)
    val cache = cardCache(split.count, positions)
    val boundary = layers.lift(split.count).filter(_ => split.stage > 0).fold(0L)(_.weights.sum)
    val extra = split.stage - boundary
    val reads = workBytes(split.count, positions, split.stage > 0)
    val padding = split.device - fixed - cache - reads - split.weights - extra
    val states = if memories == 0 then "" else f"recurrent states and tables ${(memories + tables) / 1e9}%.3f, "
    f"Card budget GB: weights ${split.weights / 1e9}%.3f, staging above the boundary ${extra / 1e9}%.3f, " +
      f"layer slabs ${split.layerSlabs}, slabs and rounding ${padding / 1e9}%.3f, target KV ${cache / 1e9}%.3f, serving workspace ${reads / 1e9}%.3f, activations and logits ${(activations + extraResidual) / 1e9}%.3f, " +
      states + f"library code ${libraryCode / 1e9}%.3f, draft ${partner / 1e9}%.3f, unassigned ${(free - split.device - extraResidual) / 1e9}%.3f of ${free / 1e9}%.3f free, $batch rows per chunk, $rows budgeted residual rows."

  val draftWeights: Long = draft.fold(0L)((f, _) =>
    f.tensors.values.filter(_.name.startsWith("blk.")).map(device).sum + device(f.tensorOpt("output.weight").getOrElse(f.tensor("token_embd.weight"))))

  /** The private host KV grows in the JVM heap. Mapped weights need physical memory
    * outside that heap. Automatic context is bounded by both, including every slot.
    */
  private def mappedHost(split: DenseBudget.Split) = blocks.take(split.count).flatten.map(_.data.byteSize()).sum
  private def fixedHost(split: DenseBudget.Split) = hostScratch + mappedHost(split)
  private def hostCache(split: DenseBudget.Split, n: Int) =
    val part = layout(n).keeping(_ < split.count)
    DenseBudget.hostCache(part, slots, SessionCache.initial(batch), hostFormat) +
      DenseRecurrent.host(config, split.count, slots) + DenseRecurrent.processor(config, split.count)
  def hostNeed(split: DenseBudget.Split, n: Int, rows: Int = Batches.residualRows(batch)): Long =
    fixedHost(split) + hostCache(split, n) + hostDraft.fold(0L)(_.bytes(n)) + DenseBudget.residualGrowth(batch, rows, config.dim, 1)
  def hostFit(split: DenseBudget.Split, withProposer: Boolean = true): Either[DenseBudget.HostFailure, Unit] =
    val partner = hostDraft.filter(_ => withProposer)
    val cache = hostCache(split, positions)
    val needed = cache + heapFixed + partner.fold(0L)(_.heap(positions))
    val physical = fixedHost(split) + cache + partner.fold(0L)(_.bytes(positions))
    for
      _ <- DenseBudget.hostRoom(physical, room.after(split.device, needed)).left.map(DenseBudget.RamShortage(_))
      _ <- DenseBudget.heapShortage(needed, room, mappedHost(split)).toLeft(())
    yield ()
  def fitsHost(split: DenseBudget.Split, withProposer: Boolean = true): Either[String, Unit] =
    hostFit(split, withProposer).left.map(_.message)
  def heapShort(split: DenseBudget.Split, withProposer: Boolean = true): Option[DenseBudget.HeapShortage] =
    hostFit(split, withProposer).left.toOption.collect { case shortage: DenseBudget.HeapShortage => shortage }

  private def onCard(split: DenseBudget.Split, n: Int) =
    cardCache(split.count, n) + workBytes(split.count, n, split.stage > 0) + draftCache(n)

  private def deviceNeed(split: DenseBudget.Split, n: Int) =
    split.device - onCard(split, positions) + onCard(split, n)

  private def heapNeed(split: DenseBudget.Split, n: Int) =
    heapFixed + hostCache(split, n) + hostDraft.fold(0L)(_.heap(n))

  def available(split: DenseBudget.Split, n: Int, rows: Int = Batches.residualRows(batch), held: => Long = 0L): Option[Long] =
    room.live(deviceNeed(split, n) + DenseBudget.residualGrowth(batch, rows, config.dim, arena.granule),
      heapNeed(split, n) + DenseBudget.residualGrowth(batch, rows, config.dim, 1), held)

  def residualRows(split: DenseBudget.Split, n: Int, free: Long): Int =
    if split.stage == 0 || !config.causal || config.attention.exists(_.borrowed.nonEmpty) || n <= Batches.residualRows(batch) then Batches.residualRows(batch) else
      val device = deviceNeed(split, n)
      val needed = hostNeed(split, n)
      val heap = heapNeed(split, n)
      DenseBudget.residualRows(batch, n, config.dim, arena.granule, free - device) { (growth, extra) =>
        def heapFits(free: Long) = heap + extra <= HostMemory.kvBudget(free)
        room.after(device + growth, heap + extra).forall(free => needed + extra <= HostMemory.kvBudget(free)) && heapFits(room.heap.freeFor(heapFits))
      }

  def context(split: DenseBudget.Split, free: Long): Int =
    val fixedRam = fixedHost(split)
    val fixedDevice = split.device - onCard(split, positions)
    def device(n: Int) = fixedDevice + onCard(split, n)
    def needed(n: Int) = hostCache(split, n) + hostDraft.fold(0L)(_.heap(n)) + heapFixed
    def hostFits(n: Int) =
      room.after(device(n), needed(n)).forall(_ - fixedRam >= hostCache(split, n) + hostDraft.fold(0L)(_.bytes(n)))
    def fits(n: Int) = device(n) <= free && hostFits(n) && room.heap.freeFor(_ >= needed(n)) >= needed(n)
    val target = config.automaticContext.max(positions)
    val chosen = DenseBudget.largestContext(positions, target)(fits)
    if request.automaticContext then
      val hostLimit = DenseBudget.largestContext(positions, target)(n => device(n) <= free && hostFits(n))
      if chosen < hostLimit then
        DenseBudget.heapShortage(needed(hostLimit), room, mappedHost(split)).foreach(_.demand())
    chosen

  def isOutput(t: TensorInfo): Boolean = t eq output

private[cuda] final class DenseHostShortage(message: String) extends IllegalArgumentException(message)
