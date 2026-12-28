package scallama.cuda

import scallama.model.{DensePlacement, DenseRequest}
import scallama.Top
import scallama.backend.{Activation, AxisPositions, ByDistance, Closing, DeltaShape, ExpertBias, ExpertCacheUse, ExpertLoad, ExpertRouting, Footprint, Heads, KvCacheType, KvLayout, KvWanted, KvWrites, Loudness, MambaShape, MambaWeights, Measuring, MemoryUse, Preparing, RopePairing, Rotation, Span, SquaredExperts, StablePass}
import scallama.gguf.{GgmlType, TensorInfo}
import scala.annotation.unroll
import scala.util.Try

/** A backend that keeps weights and activations in GPU memory and runs every operation as a
  * CUDA kernel. Weights stay in their GGUF storage format, and the matrix multiplication
  * kernels decode them on the fly.
  *
  * Row products with K-quantized weights use integer dot products. Activations use eight
  * bits per value, or sixteen bits where `DenseEntries` selects wider inputs. With
  * `exact = true`, these products use float throughout, as on the reference CPU path.
  *
  * In fast mode, a batch of `gemmMinBatch` rows or more can use cuBLAS with float16 operands
  * and float32 accumulation. Exact mode uses the same float reductions for every batch size.
  *
  * Cached keys and values use float16 by default. They use float32 in exact mode. In fast
  * mode they use Q8 blocks where that was asked for, or where the engine chose them to save memory.
  *
  * The experts of mixture-of-experts layers stay in host memory, in the mapped file. As many
  * experts as fit stay resident on the device; all of them are there from the start where
  * the payload fits. Partial pools compute misses on the processor, or stage them for a
  * prompt by measured cost. The byte cap, outstanding KV, scratch, and staging determine
  * the available expert slots.
  *
  * Which kernel multiplies a weight with a batch, and which computes the attention of a
  * span, is measured when a model has been loaded. The task chooses which one is used
  * (`Products`, `Attention`). `productsBy` and `attentionBy` name one way to use wherever it
  * exists, in place of the measured choice. Their names are those of `Calibration.Route` and
  * `AttentionPlan.Way`. The environment variables `SCALLAMA_PRODUCTS` and
  * `SCALLAMA_ATTENTION` do the same for a whole process. `tiledMaxRows` and
  * `largerTilesFrom` fix which batches and which matrices go to the two kinds of
  * tensor-core products; they are for tests. `rowWarps` (`SCALLAMA_ROW_WARPS`) sets how
  * many warps share a weight row in the products of a few rows. `rowTiles`
  * (`SCALLAMA_ROW_TILES`) sets from how many rows on those products go to the tensor cores
  * in tiles. Each replaces what is measured (`RowSharing`). `halfRows`
  * (`SCALLAMA_HALF_ROWS`) forces (`1`) or disables (`0`) the float16 rows kernel, in place
  * of the measured choice and without tiles. That kernel reads a weight row once for
  * several input rows. `powerThrottled` (`SCALLAMA_POWER_LIMIT=throttled` or `free`, and no
  * other value) says whether the card is throttled by its power limit while serving, in
  * place of what was seen of it (`PowerLimit`). When it is set, the rules or the measured
  * set for a few requests is the one used. Otherwise, with `adapting` on, the rules and the
  * measured set are compared while serving on the steps of two to eight requests, and the
  * faster one is kept. The comparison depends on the state of the card (`Adaptive`). It is
  * not made where the text has to repeat (`stableBatching`, `exact`). Without `foresight`
  * (`SCALLAMA_FORESIGHT=0`), no pass is launched early, before the host reaches it
  * (`Foresight`). `preparing` reports how the start is going: kernel modules loaded, bytes
  * of weights uploaded, and choices measured. `model` tells the model being loaded
  * apart from others, by its tensors as text. What was seen of the card while serving with
  * it is kept for this model. Without `model`, none of that is kept or read. Where
  * `footprint` says that the model cannot fit in the free memory, the backend says so
  * before it compiles anything. Where `kvCacheType` is the engine's choice, `kvWanted`
  * says what it chooses the format by (`kvChoice`), and the footprint is the one for the
  * chosen format. `scoreCap` is the bound of a model that soft-caps its attention scores
  * (Gemma 2). The kernels that score keys are compiled with it. A backend therefore attends
  * for models with that cap and no other, and what was measured with those kernels is kept
  * apart. `situ` is the gate of a model's experts where that gate is Inkling 2's. Its two
  * bounds are compiled into the kernels that gate.
  *
  * An encoder-only worker keeps full-batch product operands that can be replaced. It
  * measures the small FP16 tiles against cuBLAS without the cost of interrupting a decode
  * graph.
  *
  * Kernel launches are asynchronous. Reads on the host synchronize the work they need,
  * including routing decisions and normalized rows for partial expert pools.
  */
final class CudaBackend(
    val deviceIndex: Int = 0, exact: Boolean = false, gemmMinBatch: Int = 9, expertCacheBytes: Option[Long] = None, tiledMaxRows: Option[Int] = None,
    largerTilesFrom: Option[Int] = None, productsBy: Option[String] = None, attentionBy: Option[String] = None, rowWarps: Option[Int] = None, rowTiles: Option[Int] = None,
    foresight: Boolean = true, powerThrottled: Option[Boolean] = None, @unroll kvCacheType: KvCacheType = KvCacheType.Auto, @unroll pagedAttentionBy: Option[String] = None,
    @unroll stableBatching: Boolean = false, @unroll preparing: Preparing = Preparing.Silent, @unroll model: Option[String] = None, @unroll footprint: Option[Footprint] = None,
    @unroll adapting: Boolean = true, @unroll kvWanted: Option[KvWanted] = None, @unroll halfRows: Option[Boolean] = None,
    @unroll expertsBy: Option[String] = None, @unroll expertFiles: Seq[scallama.gguf.GgufFile | java.nio.file.Path] = Nil, @unroll measureExpertsAgain: Boolean = false, @unroll dense: Option[DenseRequest] = None, @unroll encoderOnly: Boolean = false, @unroll scoreCap: Option[Float] = None,
    @unroll addedGroups: Option[Set[KernelRows.Added]] = None, @unroll pagedPrepareBy: Option[String] = None, @unroll situ: Option[Activation.Situ] = None, @unroll reporting: Boolean = false,
)
    extends CudaSequences:
  import CudaBackend.*
  import Kernels.{MaxFrame, MaxGridY, MaxReach, Warp, blocks}
  import Overrides.named

  type Weight  = DevWeight
  type Experts = DevExperts

  require(!encoderOnly || scoreCap.isEmpty, "an encoder cannot cap decoder attention scores")
  require(!(exact && kvCacheType == KvCacheType.Q8), "exact CUDA requires a float32 KV cache; q8 KV cache is unsupported")

  private[cuda] final class Setup(take: Closing.Acquisition, val driver: Driver):
    val shared = EncoderMemory.on(deviceIndex)
    private val allocations = if arenaDriver.isBound then arenaDriver.get()(driver) else driver
    val arena = take(DeviceMemory(allocations, Option.unless(encoderOnly)(shared)))(_.release())
    val slabs = WeightSlabs(arena)
    val blas = Option.unless(exact)(Cublas.optional(driver, take)).flatten
    blas.foreach(_.workspace(arena))
    val libraryCode = DenseBudget.libraryAllowance(blas.isDefined)
    val admission = Fits.Target(arena, kvWanted, kvCacheType, footprint, dense, libraryCode)
    export admission.{choice, split}
    val checking = sys.env.get("SCALLAMA_TEST_DENSE_ADMISSION").contains("1")
    val meter = if checking || !exact then take(Nvml.meter(driver))(_.foreach(_.close())) else None
    /** What is kept on disk between runs is the compiled kernels and what was measured on
      * this device with them (`Kept`). `SCALLAMA_CACHE_DIR` says where. If it is empty,
      * nothing is kept.
      */
    val kept       = Kept.byDefault.reporting(preparing)
    val packedKv = choice.format == KvCacheType.Q8
    val pagedMode = named("paged_attention", pagedAttentionBy, Overrides.pagedAttentionWays)(identity)
    val attentionWay = named("attention", attentionBy, AttentionPlan.Way.values)(_.name)
    private val preparation = named("paged_prepare", pagedPrepareBy, PagedAttention.Preparation.values)(_.name)
    private val entries = split.orElse(dense).map(DenseEntries(_, packedKv, attentionWay, pagedMode.contains("gather"), preparation))
    val kernels = take(Kernels(driver, exact, kept, arena, stableBatching, encoder = encoderOnly, scoreCap = scoreCap,
      workspace = split.map(_ => DenseWorkspace(arena, blas.isDefined)), entries = entries, groups = addedGroups, situ = situ, packedKv = packedKv))(_.unload())
    blas.foreach(_.warm(kernels.kernel("fallback_gemm")))
    // The key covers the card itself and its driver, not its name alone. A driver update, or
    // another card of the same name, measures everything anew, including what was found
    // while serving. That takes a second or two.
    val calibration = EncoderImages.Keys(driver, kernels, exact, gemmMinBatch, rowWarps, rowTiles, halfRows)
    private val measurements = if driver.tuningDevice.isDefined then kept else Kept(None, preparing)
    // What was seen of the card while serving belongs to the card together with the model,
    // independently of the kernels. When the card is stated to be throttled or free, nothing an earlier run tried while
    // serving is taken either. The start then makes the choice of a start that knows nothing.
    // The two sets for a few requests are compared while serving, and the faster one is
    // kept (`Adaptive`).
    val saidThrottled = Overrides.throttled(powerThrottled)
    val atWork      = PowerLimit.store(measurements, driver.card, model.map(KernelCache.decoderKey(_, scoreCap)), PowerLimit.setLimit(driver), reporting = reporting)
    val powerLimit  = take(Option.unless(exact)(PowerLimit(driver.pciBusId, atWork, saidThrottled)))(_.foreach(_.close()))
    val adaptive    = take(Adaptive.when(!exact && !stableBatching && adapting && saidThrottled.isEmpty, driver.pciBusId, atWork, powerLimit.exists(_.throttled)))(_.foreach(_.close()))
    lazy val expertHistory = ExpertHistory.forFiles(kept, expertFiles, calibration.source)
    val expertStore = take(ExpertCache(driver, arena, Overrides.expertCacheBytes(expertCacheBytes), kernels.load("expert_down.cu").kernel("rewrite_down"), libraryCode = libraryCode))(_.close())
    val remembering = Recurrent(driver, arena, kernels)
    val expertWay     = Overrides.expertWay(expertsBy)
    lazy val mixtures = ExpertFfn(driver, arena, kernels, products, expertStore, expertWay)


    val remembered = calibration.remembered(measurements, encoderOnly, packedKv, blas, powerLimit.exists(_.throttled))
    dense.foreach(d => EncoderAttention.checkWhole(d.config, exact, blas.isDefined, kernels.attendBatch.keySet))
    private val attentionStore = if encoderOnly || exact then remembered else Remembered(measurements, s"${calibration.source}|attention|q8=$packedKv|cuBLAS=${blas.map(_.version)}")
    val decodedWeights = DecodedWeights(arena, () => !expertStore.registered)
    val products       = Products(
      driver, arena, kernels, blas, gemmMinBatch, tiledMaxRows, largerTilesFrom, decodedWeights, named("products", productsBy, Calibration.Route.values)(_.name),
      Some(remembered), calibration.warps,
      calibration.tiles, powerLimit.exists(_.throttled), tried = saidThrottled.isEmpty, adaptive = adaptive, halfRows = calibration.half, split = split.nonEmpty, encoder = encoderOnly,
    )

    val attending = Attention(driver, arena, kernels, exact, blas, gemmMinBatch, attentionWay, Some(attentionStore), () => products.pass.apart, q8 = packedKv)
    val target = DenseTarget(split, r => DenseDevice(r,
      DensePlan(arena, kernels, stable = stableBatching, format = choice.format, autoKv = kvCacheType == KvCacheType.Auto, deviceKey = calibration.source, again = measureExpertsAgain, reporting = reporting),
      products, admission, DensePartner.draftStep(deviceIndex, exact = exact, stable = stableBatching, format = choice.format, gemmMinBatch = gemmMinBatch)))

    val caches = CacheStorage(driver, arena, kernels, exact, packedKv, direct = attentionWay.forall(_ == AttentionPlan.Way.Rows), pagedMode.contains("gather"))

    val pageReads = PagedAttention(driver, arena, kernels, attending, caches, pagedMode, !exact && attentionWay.forall(_ == AttentionPlan.Way.Rows),
      packedKv, Option.when(saidThrottled.isEmpty)(kept), calibration.source, preparation)

    // Scratch memory, with a separate block for each purpose so that no kernel reads what
    // another is writing.
    val axisPlaces   = kernels.operand(DenseWorkspace.Operand.Axes) // positions on several axes, for rotary embedding
    val largest      = TopRows(driver, arena, kernels)
    val workspace = EncoderWorkspace(arena, () => products.discardEncoderOperands(), Option.when(encoderOnly)(shared))
    val loan = take(Option.when(encoderOnly)(shared.lend(workspace)))(_.foreach(_.close()))

  private[cuda] val setup = Closing.constructing { take =>
    val driver = take(scallama.DenseLoading.opening(None)(Driver(deviceIndex)))(_.close())
    scallama.DenseLoading.opening(Some(driver.memory.free), driver.integrated)(new Setup(take, driver))
  }
  import setup.*
  private val fused = FusedProducts(products, encoderOnly)
  private[cuda] val arena = setup.arena
  private[cuda] val remembered = setup.remembered
  override private[scallama] lazy val encoderOps: CudaEncoderOps = CudaEncoderOps(driver, arena, kernels, products, blas.isDefined, workspace, stableBatching, () => trialReading)
  override private[scallama] lazy val overRows: Option[HeldAttention] = Some(HeldAttention(driver, caches, attending, exact, capsScoresAt, gainOf))
  override val kvChoice = setup.choice
  override private[scallama] def splitting: Boolean = split.nonEmpty
  override private[scallama] def moreDenseLayers: Option[Int] = dense.flatMap(target.more)
  override private[scallama] def densePlacement(file: scallama.gguf.GgufFile): Option[DensePlacement] = target(file, kernels)
  override def pagedAttentionUsage = pageReads.usage; override private[scallama] def pagedQ8Tuning: Option[scallama.backend.PagedQ8Tuning] = pageReads.plan

  override private[scallama] def passScratch[A](run: => A): A = PassScratch.during(run)
  override private[scallama] def imagePass[A](layout: KvLayout)(run: (Int => Buf, KvCache) => A): A = arena.images(caches.planes(layout, _))(run)
  override private[scallama] val cudaOrdinal = Some(deviceIndex)
  val name: String = s"cuda:${driver.deviceName}"

  override private[scallama] def admitting[A](read: => A): A = arena.admitting(read)
  // None if the driver does not report it.
  override def deviceMemory: Option[MemoryUse]      = CudaError.optional(driver.memory)
  override private[scallama] def freeForKv: Option[Long] = CudaError.optional(arena.kvRoom(libraryCode))
  override def expertCache: Option[ExpertCacheUse]  = expertStore.usage; override private[scallama] def lendingWorth(bytes: Long) = expertStore.lendingWorth(bytes)
  override private[scallama] def expertsBorrow: Boolean = expertStore.borrows
  override private[scallama] def expertsLentWhole: Boolean = arena.lentWhole
  override private[scallama] def canLendExperts(yetToCome: Long): Boolean = expertStore.borrows || expertStore.canLend(yetToCome, expertWay, exact)
  override private[scallama] def spares(bytes: Long): Boolean = arena.admitting(ExpertCache.spares(arena.free, bytes))
  override def onKvShortage(reclaim: () => Boolean, last: Boolean): Unit = arena.onShortage(reclaim, last)
  override def capKvPages(pageBytes: Long, pages: Long, reclaim: () => Boolean): Unit = arena.pagePool.cap(pageBytes, pages, reclaim)
  override def releaseKv(cache: KvCache): Unit = caches.release(cache)
  override private[scallama] def allocationBytes(bytes: Long): Long = ExpertCache.rounded(bytes, arena.granule)
  override def reserve(bytes: Long, lending: Long): Unit =
    expertStore.reserve(bytes); decodedWeights.reserve(lending)

  // Where all the experts fit, the start waits for them, not for the first requests. The
  // device can then choose among a layer's experts (`ExpertFfn`).
  override def prefetch(yetToCome: Long): Unit = prefetchAtLoad(yetToCome): Unit

  override private[scallama] def residentKvRoom(kvReserved: Long, first: Long, state: Seq[Long]): Option[Long] = if expertWay.contains(ExpertWay.ByUse) then None else arena.admitting(expertStore.residentKvRoom(kvReserved, first, state).map(_ + decodedWeights.heldBytes))

  override private[scallama] def lentKvRoom(kvReserved: Long, first: Long, state: Seq[Long]): Option[Long] = arena.admitting(expertStore.lentKvRoom(kvReserved, first, state, exact && !expertWay.contains(ExpertWay.ByUse)))

  override private[scallama] def holdsExperts(yetToCome: Long): Boolean = expertStore.holds(yetToCome, decodedWeights)
  override private[scallama] def prefetchAtLoad(yetToCome: Long): Option[ExpertLoad] = expertStore.start(yetToCome, expertWay, exact, decodedWeights, preparing, expertHistory, measureExpertsAgain, kernels.wideExperts, expertFiles)
  override private[scallama] def expertPass[A](decode: => Boolean, steps: Int)(pass: => A): A = arena.checked(expertStore.pass(decode, steps)(if splitting then pass else arena.pass(pass)))

  def alloc(elems: Int): Buf = DevBuf(arena.state(elems * 4L), Some(elems.toLong))
  override private[scallama] def discardResidual(previous: Buf): Unit = arena.release(previous.ptr)
  override private[scallama] def within(x: Buf, first: Int, elems: Int): Option[Buf] = Some(DevBuf(x.ptr.floats(first.toLong), Some(elems.toLong)))

  private val foreseeing = !splitting && foresight && !sys.env.get("SCALLAMA_FORESIGHT").contains("0")
  private val decode = DecodePasses(driver, products, pageReads, expertStore, remembering, powerLimit, adaptive, foreseeing)
  override def foreseen[A](of: Any, sequences: Seq[(DevKv, Int)], meanwhile: () => Unit)(pass: => A): A = decode.foreseen(of, sequences, meanwhile)(pass)
  override private[scallama] def foreseen[A](of: Any, sequences: Seq[(DevKv, Int)], meanwhile: () => Unit, memories: Seq[Recurrent.State])(pass: => A): A = decode.foreseen(of, sequences, meanwhile, memories)(pass)

  def weight(stored: TensorInfo): Weight = target.weight(stored)(WeightUpload.checked(stored, kernels, driver, slabs, preparing, _))

  override private[scallama] def imageStage(total: Long, largest: Long, temporary: Boolean, buffers: Long): Option[TensorInfo => Weight] =
    Option.when(total > largest && residentKvRoom(0, 0, Nil).exists(_ < WeightSlabs.atMost(total) + buffers))(WeightUpload.imageStage(largest, kernels, driver, slabs, temporary))

  def experts(gate: TensorInfo, up: TensorInfo, down: TensorInfo): Experts = expertStore.register(gate, up, down)

  override def experts(gate: TensorInfo, up: TensorInfo, down: TensorInfo, used: Int): Experts = expertStore.register(gate, up, down, used)

  override def experts(gate: TensorInfo, up: TensorInfo, down: TensorInfo, used: Int, bias: Option[ExpertBias[Weight]], choice: Option[TensorInfo]): Experts =
    require(bias.isEmpty, "the card takes expert biases as mapped tensors (mappedExperts)")
    expertStore.register(gate, up, down, used, choice = choice.map(t => DevExperts.Choice.of(t, weight(t))))

  def fusedExperts(gateUp: TensorInfo, down: TensorInfo, used: Int, downScale: Option[IArray[Float]], choice: Option[TensorInfo]): Experts = expertStore.registerFused(gateUp, down, used, downScale, choice.map(t => DevExperts.Choice.of(t, weight(t))))

  override def mappedExperts(gate: TensorInfo, up: TensorInfo, down: TensorInfo, used: Int, bias: ExpertBias[TensorInfo]): Experts =
    expertStore.register(gate, up, down, used, Some(bias), weight(bias.router).ptr)

  def write(dst: Buf, src: Array[Float], elems: Int): Unit = driver.upload(driver.floatRange(dst, 0, elems), src, elems)
  private lazy val tableRows = TableRows(driver, arena, kernels)
  override def lookUp(table: TensorInfo, rows: Array[Int], n: Int, out: Buf): Unit = if !tableRows(table, rows, n, out) then super.lookUp(table, rows, n, out)
  override def normalizeRows(x: Buf, n: Int, dim: Int, eps: Float): Unit = tableRows.normalize(x, n, dim, eps)
  def read(src: Buf, offset: Int, dst: Array[Float]): Unit = driver.download(driver.floatRange(src, offset, dst.length), dst)
  /** Disjoint ranges use a kernel queued like the rest of a pass. A copy by the driver
    * would make the host wait until the device has finished all work asked of it before, in
    * the middle of a token. That happened once on Qwen3, where the last row is reserved
    * for the output, and nine times on Gemma 4.
    */
  def copy(src: Buf, srcOffset: Int, dst: Buf, dstOffset: Int, elems: Int): Unit = driver.copyFloats(src, srcOffset, dst, dstOffset, elems, kernels.copyFloats)

  override private[scallama] def gatherRows(order: Array[Int], width: Int): (Buf, Int, Buf) => Buf =
    val rows = arena.table(order)
    (src, n, dst) =>
      for first <- 0 until n by MaxGridY do
        kernels.expertGather.launch(blocks(width, 256), (n - first).min(MaxGridY), 256)(
          src.ptr, rows + first * 4L, dst.ptr.floats(first.toLong * width), width)
      dst

  // Where a row's candidates fit the fixed buffer, the top values are found on the device
  // (`TopRows`); otherwise the rows are read whole.
  override private[scallama] def claimTop(width: Int, k: Int): Unit = largest.claim(width, k)
  override def top(x: Buf, n: Int, width: Int, k: Int): IndexedSeq[Top] = largest(x.ptr, n, width, k)((rows, m) => super.top(DevBuf(rows, Some(m.toLong * width)), m, width, k))

  def matmul(x: Buf, n: Int)(pairs: (Weight, Buf)*): Unit =
    require(pairs.forall(_(0).cols == pairs.head(0).cols), "weights multiplied with one input must have the same width")
    products.matmul(x.ptr, n, pairs.map((w, out) => (w, out.ptr)))

  override def calibrate(groups: Seq[Seq[(Weight, Int)]], measuring: Measuring): Unit = if !exact then Trials.optional("products", arena.settle, () => trialReading)(products.calibrate(groups, measuring, expertStore, mixtures))
  override private[scallama] def multipliesAlike(weight: Weight): Boolean = products.multipliesAlike(weight)
  // Q8 calls with several rows use these same FP16 kernels after gathering the visible rows,
  // except where the Q8-K kernel reads the keys as they are (`Attention.usesDirectQ8K`).
  // Direct Q8 calls with a single row do not use this FP16 route table.
  override def calibrateAttention(heads: Seq[Heads], positions: Int, rows: Int, measuring: Measuring): Unit = Trials.optional("attention", arena.settle, () => trialReading)(attending.calibrate(heads, positions, rows, again = measuring == Measuring.Anew))
  override private[scallama] def widthIndependent: Boolean = exact
  override private[scallama] def stablePass[A](pass: StablePass)(body: => A): A = products.pass.during(pass)(body)
  override def repeating[A](batches: Int)(pass: => A): A = products.repeating(batches)(pass)
  override def describe: Seq[String] =
    val MemoryUse(free, total) = driver.memory
    val device = f"$name: compute capability ${driver.capabilityDescribed}, ${driver.multiprocessors} multiprocessors, " +
      f"${total / 1e9}%.1f GB of memory (${free / 1e9}%.1f GB free)"
    device +: (powerLimit.toSeq.map(_.described) ++ adaptive.flatMap(_.described) ++ Option.unless(exact)(products.singletonReport) ++ (if exact then Seq("products: fixed float32 row reductions") else products.describe) ++ Option.when(packedKv)("KV cache: Q8 blocks, FP16 gathered attention for prompt batches (keys left in Q8 for the Q8-K kernel)") ++ attending.describe)
  override def afterWork: Seq[String] = powerLimit.toSeq.flatMap(_.afterWork) ++ Option.unless(exact)(products.singletonReport) ++ adaptive.toSeq.flatMap(_.afterWork)
  override private[scallama] def servingReady(): Unit = if expertStore.prepareServing() || splitting then
    val _ = decodedWeights.room
    arena.ready(checking, process = () => meter.filter(_ => checking).flatMap(_.processBytes), allowance = libraryCode + expertStore.pinningBytes)
  override private[scallama] def servingLine(experts: String) = expertStore.servingLine(experts); override private[scallama] def admissionFailure = arena.admissionFailure
  override private[scallama] def unseededStep[A](body: => A): A = adaptive.fold(body)(_.unseededStep(body))

  override def passed(sequences: Int, rows: Int, nanos: Long): Unit = decode.passed(sequences, rows, nanos)
  override def tunables: Seq[scallama.backend.Tunable]              = products.tunables
  override def take(what: String, rows: Int, way: String): Unit = products.take(what, rows, way)
  override private[scallama] def take(choice: scallama.backend.Tunable, way: String): Boolean = products.take(choice, way)
  override private[scallama] def take(what: String, rows: Int, way: String, trial: Boolean): Unit = products.take(what, rows, way, trial)
  override def keepTaken(): Unit                                    = products.keepTaken()
  override private[scallama] def trialReading: scallama.backend.TrialReading = meter.fold(scallama.backend.TrialReading.host)(_.reading)
  override def temperature: Option[Int]                             = Try(scala.util.Using.resource(Nvml(driver.pciBusId))(_.degrees)).toOption

  /** Threads of a block that normalizes one row. */
  private def normThreads(dim: Int): Int = if dim <= 256 then Warp else 256

  def rmsNorm(x: Buf, gain: Weight, n: Int, dim: Int, eps: Float, out: Buf, first: Int): Unit =
    require(gain.tpe == GgmlType.F32, "normalization gains must be F32")
    val skipped = first.toLong * dim
    if n > 0 && dim > 0 then kernels.rmsNorm.launch(n, 1, normThreads(dim))(x.ptr.floats(skipped), gain.ptr, out.ptr.floats(skipped), n, dim, eps)

  def layerNorm(x: Buf, gain: Weight, bias: Weight, n: Int, dim: Int, eps: Float, out: Buf): Unit =
    require(gain.tpe == GgmlType.F32 && bias.tpe == GgmlType.F32, "normalization gains and biases must be F32")
    if n > 0 && dim > 0 then kernels.layerNorm.launch(n, 1, normThreads(dim))(x.ptr, gain.ptr, bias.ptr, out.ptr, n, dim, eps)

  def addBias(x: Buf, bias: Weight, n: Int, dim: Int): Unit =
    require(bias.tpe == GgmlType.F32 && bias.cols == dim, "biases must be F32 and match the output width")
    if n > 0 && dim > 0 then kernels.addBias.launch(blocks(n.toLong * dim, 256), 1, 256)(x.ptr, bias.ptr, n.toLong * dim, dim)

  override def qkvBias(q: Buf, k: Buf, v: Buf, n: Int, width: Int, kvWidth: Int, biases: Seq[Option[Weight]]): Unit =
    fused.checkBiases(width, kvWidth, biases)
    if !fused.biasQkv(q.ptr, k.ptr, v.ptr, n, width, kvWidth, biases) then super.qkvBias(q, k, v, n, width, kvWidth, biases)

  def add(x: Buf, y: Buf, elems: Int): Unit          = if elems > 0 then kernels.add.launch(blocks(elems, 256), 1, 256)(x.ptr, y.ptr, elems)
  def scale(x: Buf, factor: Float, elems: Int): Unit = if elems > 0 then kernels.scale.launch(blocks(elems, 256), 1, 256)(x.ptr, factor, elems)

  def gridConv(x: Buf, columns: Int, rows: Int, width: Int, taps: Weight, out: Buf): Unit =
    require(taps.tpe == GgmlType.F32, "the taps of a convolution must be F32")
    if rows > 0 && columns > 0 && width > 0 then kernels.gridConv.launch(blocks(rows.toLong * columns * width, 256), 1, 256)(x.ptr, out.ptr, taps.ptr, columns, rows, width)

  def halvingConv(x: Buf, rows: Int, columns: Int, in: Int, taps: Weight, out: Int, perChannel: Boolean, offset: Int, made: Int, y: Buf): Unit =
    require(taps.tpe == GgmlType.F32, "the taps of a convolution must be F32")
    val values = made.toLong * ((columns + 1) / 2) * out
    if values > 0 then kernels.halvingConv.launch(blocks(values, 256), 1, 256)(x.ptr, y.ptr, taps.ptr, rows, columns, in, out, if perChannel then 1 else 0, offset, made)

  def clamp(x: Buf, low: Float, high: Float, elems: Int): Unit = if elems > 0 then kernels.clamp.launch(blocks(elems, 256), 1, 256)(x.ptr, low, high, elems)
  def softCap(x: Buf, cap: Float, elems: Int): Unit  = if elems > 0 then kernels.softCap.launch(blocks(elems, 256), 1, 256)(x.ptr, cap, elems)

  def activate(x: Buf, elems: Int, activation: Activation): Unit = if elems > 0 then kernels.activate.launch(blocks(elems, 256), 1, 256)(x.ptr, elems.toLong, activation.code)

  def gated(gate: Buf, up: Buf, elems: Int, activation: Activation): Unit = if elems > 0 then kernels.gated.launch(blocks(elems, 256), 1, 256)(gate.ptr, up.ptr, elems, activation.code)

  override private[scallama] def prepareRotation(values: Array[Double] | Array[Int]): Unit = if splitting then { val _ = arena.table(values) }
  private val rotationOnDevice = CudaRotation(driver, arena, axisPlaces)

  def rope(x: Buf, span: Span, heads: Int, headDim: Int, frequencies: Array[Double], pairing: RopePairing, positions: Option[AxisPositions]): Unit =
    if headDim >= 2 then rotationOnDevice.turn(kernels.rope, x.ptr, span, heads, headDim, Rotation(frequencies, pairing, positions))

  // ---- steps of a layer in one launch each ----

  private def gainOf(norm: Option[Weight]): DevPtr = norm.fold(DevPtr.Null) { gain =>
    require(gain.tpe == GgmlType.F32, "normalization gains must be F32")
    gain.ptr
  }

  override private[scallama] def prepareQueries(q: Buf, span: Span, heads: Int, headDim: Int, norm: Option[Weight], eps: Float, rotation: Rotation, packed: Boolean): Unit =
    if !CudaRotation.fusedHeads(headDim) then super.prepareQueries(q, span, heads, headDim, norm, eps, rotation, packed)
    else
      val r = rotationOnDevice(rotation, span, headDim)
      val prepare = if packed && Kernels.q8FusedHead(headDim) then kernels.q8PrepareQueries else kernels.prepareQueries
      prepare.launch(span.n * heads, 1, CudaRotation.headThreads(headDim))(q.ptr.floats(span.row0.toLong * heads * headDim), gainOf(norm), r.frequencies, heads, headDim, span.pos0, r.lead, r.at, r.axes, eps)

  override def storeKeysValues(
      cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf, kvHeads: Int, headDim: Int,
      keyNorm: Option[Weight], valueNorm: Option[Weight], eps: Float, rotation: Rotation,
  ): Unit =
    if packedKv || cache.paging.nonEmpty then caches.checkKeys(cache, layer, span, kvHeads, headDim)
    if !CudaRotation.fusedHeads(headDim) then
      if packedKv || k.ptr == v.ptr then caches.withFloatInputs(span, kvHeads * headDim, k, v) { (local, keys, values) =>
        super.storeKeysValues(cache, layer, local, keys, values, kvHeads, headDim, keyNorm, valueNorm, eps, rotation)
      }
      else super.storeKeysValues(cache, layer, span, k, v, kvHeads, headDim, keyNorm, valueNorm, eps, rotation)
    else
      caches.storeHeads(cache, layer, span, k, v, kvHeads, headDim, gainOf(keyNorm), gainOf(valueNorm),
        rotationOnDevice(rotation, span, headDim), eps, CudaRotation.headThreads(headDim))

  override def attend(q: Buf, k: Buf, v: Buf, out: Buf, layer: Int, sequences: Seq[Sequence], heads: Int, kvHeads: Int, headDim: Int,
      frequencies: Array[Double], pairing: RopePairing, queryNorm: Option[Weight], keyNorm: Option[Weight], valueNorm: Option[Weight],
      eps: Float, scale: Float, window: Int, sinks: Option[Weight], cap: Option[Float]): Unit =
    attentionBatch(sequences)(q, k, v, out, layer, heads, kvHeads, headDim, frequencies, pairing, queryNorm, keyNorm, valueNorm, eps, scale, window, sinks, cap)

  /** Prepares independent text rows together. The read has its own eligibility: a prompt
    * may store all its rows together and still attend one span at a time.
    */
  override private[scallama] def attentionBatch(sequences: Seq[Sequence]): AttentionBatch =
    // A page that is read can be shared. Check every destination before the first store,
    // including per-slot writes and rows beyond a fixed mask.
    sequences.foreach(s => s.cache.paging.foreach(_.checkWrite(s.span.pos0, s.span.n)))
    val paged = Option.when(sequences.head.cache.paging.nonEmpty) {
      pageReads.Batch(sequences.map(s => s.cache -> s.span), sequences.size, exact, sequences.forall(_.places.isEmpty))
    }
    val distinctCaches = paged.isEmpty && sequences.sizeIs > 1 && sequences.distinctBy(_.cache.k).size == sequences.size
    (q, k, v, out, layer, heads, kvHeads, headDim, frequencies, pairing, queryNorm, keyNorm, valueNorm, eps, scale, window, sinks, cap) =>
      requireCap(cap)
      val sink = gainOf(sinks)
      val shape = Heads(heads, kvHeads, headDim, window)
      val rows = paged.filter(p => pageReads.supports(shape, sequences.size) && pageReads.eligible(p.rows, layer, shape))
      for Sequence(cache, span, _, _) <- sequences do
        caches.arrived(cache, layer)
        if packedKv || cache.paging.nonEmpty || cache.layout.compact then caches.prepare(cache, layer, span, heads, kvHeads, headDim, window, attending, rows.isDefined || caches.readsPages(cache, span, shape, attending))
      val read = rows.map(_.prepare(layer, shape))
      val row0       = sequences.head.span.row0
      val oneRowEach = distinctCaches && sequences.zipWithIndex.forall { (s, i) =>
        s.cache.paging.isEmpty && s.span.n == 1 && s.span.causal && s.places.isEmpty && s.span.row0 == row0 + i &&
          s.cache.layout.layers(layer).capacity == s.cache.layout.positions && s.cache.offsets(layer) == sequences.head.cache.offsets(layer)
      }
      if !CudaRotation.fusedHeads(headDim) then
        super.attend(q, k, v, out, layer, sequences, heads, kvHeads, headDim, frequencies, pairing, queryNorm, keyNorm, valueNorm, eps, scale, window, sinks, cap)
      else if !(oneRowEach && !packedKv && !exact && attending.hasRows(heads, kvHeads, headDim)) then
        paged match
          case Some(p) if p.writes(layer, shape, read) =>
            p.write(layer, read, q, k, v, shape, gainOf(queryNorm), gainOf(keyNorm), gainOf(valueNorm), arena.table(frequencies), pairing.splitPairs(headDim).getOrElse(-1), eps, CudaRotation.headThreads(headDim))
            for s <- sequences do scaleQueries(q, s.span, heads * headDim, s.temperature, s.places)
            if read.isEmpty then for s <- sequences do caches.attend(q, out, s.cache, layer, s.span, shape, scale, attending, sink)
          case _ =>
            for Sequence(cache, span, places, temperature) <- sequences do
              val r = rotationOnDevice(Rotation(frequencies, pairing, places), span, headDim)
              caches.prepareSequence(cache, layer, span, q, k, v, shape, gainOf(queryNorm), gainOf(keyNorm), gainOf(valueNorm), r, eps, CudaRotation.headThreads(headDim))
              scaleQueries(q, span, heads * headDim, temperature, places)
              if read.isEmpty then caches.attend(q, out, cache, layer, span, shape, scale, attending, sink)
        read.foreach(pageReads.run(_, q, out, shape, scale, sink))
      else
        val n = sequences.size
        val start = sequences.head.cache.offsets(layer)
        val places = caches.rowPlaces(sequences.map(s => (s.cache, s.span.pos0)))
        val queries = caches.prepareRows(q, k, v, n, row0, start, places, shape, gainOf(queryNorm), gainOf(keyNorm), gainOf(valueNorm),
          arena.table(frequencies), pairing.splitPairs(headDim).getOrElse(-1), eps, CudaRotation.headThreads(headDim))
        for s <- sequences do scaleQueries(q, s.span, heads * headDim, s.temperature, s.places)
        if products.independentRows || (attentionWay.contains(AttentionPlan.Way.Products) && blas.isDefined) then
          for s <- sequences do caches.attend(q, out, s.cache, layer, s.span, shape, scale, attending, sink)
        else
          val reach = sequences.map(s => Math.min(s.span.pos0 + 1, window)).max
          attending.rows(queries, out.ptr.floats(row0.toLong * heads * headDim), places, start, n, reach, heads, kvHeads, headDim, scale, window, sink)

  override private[scallama] lazy val streamOps: Option[CudaStreams] = Some(CudaStreams(arena, kernels, remembering, this, exact, packedKv, fusing = !exact && !stableBatching))

  override private[scallama] lazy val nemoOps: Option[CudaNemo] = Some(CudaNemo(this))

  override private[scallama] lazy val loopOps: Option[CudaLoop] = Some(CudaLoop(driver, arena, kernels, caches, products, () => mixtures, this, exact, packedKv))

  private def onDevice(runs: Seq[Continued]): Seq[Recurrent.Run] = runs.map(run => Recurrent.Run(run.memory, run.span))

  override private[scallama] def mamba(projected: Buf, runs: Seq[Continued], slot: Int, weights: MambaWeights[Weight], shape: MambaShape, eps: Float, out: Buf): Unit = remembering.mamba(projected.ptr, onDevice(runs), slot, weights, shape, eps, out.ptr)

  override private[scallama] def squaredExperts(up: TensorInfo, down: TensorInfo, choice: TensorInfo, used: Int, routing: ExpertRouting): SquaredExperts[Buf, Weight] =
    val set = expertStore.registerUngated(up, down, used, Some(DevExperts.Choice.of(choice, weight(choice))))
    (x, router, n, out) => mixtures(x.ptr, n, router, set, used, Activation.Relu, out.ptr, routing)

  def deltaNet(mixed: Buf, gate: Buf, beta: Buf, alpha: Buf, runs: Seq[Continued], slot: Int, weights: DeltaWeights, shape: DeltaShape, eps: Float, out: Buf): Unit =
    import weights.*
    require(Seq(taps, decayBias, decayFactor, gain).forall(_.tpe == GgmlType.F32), "the convolution, decays and gain of linear attention must be F32")
    val plain = Recurrent.Weights(taps.ptr, decayBias.ptr, decayFactor.ptr, gain.ptr)
    remembering.delta(mixed.ptr, gate.ptr, beta.ptr, alpha.ptr, onDevice(runs), slot, plain, shape, eps, out.ptr)

  def shortConv(bcx: Buf, runs: Seq[Continued], slot: Int, taps: Weight, dim: Int, kernel: Int, out: Buf): Unit =
    require(taps.tpe == GgmlType.F32 && kernel > 0, s"a short convolution needs F32 taps and a positive count of them, got $kernel in ${taps.tpe}")
    remembering.shortConv(bcx.ptr, onDevice(runs), slot, taps.ptr, dim, kernel, out.ptr)

  override private[scallama] def supportsHadamardBlock(block: Int): Boolean = block >= 2 && block <= 1024 && super.supportsHadamardBlock(block)

  def hadamard(x: Buf, n: Int, width: Int, block: Int, signs: Option[Weight], out: Buf): Unit =
    require(supportsHadamardBlock(block) && width % block == 0, s"a Hadamard block of $block in rows of $width")
    if n > 0 && width > 0 then kernels.hadamard.launch(n * (width / block), 1, block / 2)(x.ptr, out.ptr, gainOf(signs), width)

  def columns(src: Buf, n: Int, width: Int, from: Int, count: Int, dst: Buf): Unit =
    if n > 0 && count > 0 then kernels.columns.launch(blocks(n.toLong * count, 256), 1, 256)(src.ptr, dst.ptr, n.toLong * count, width, from, count)

  def unzip(pairs: Buf, units: Int, width: Int, first: Buf, second: Buf): Unit =
    val elems = 2L * units * width
    if elems > 0 then kernels.unzip.launch(blocks(elems, 256), 1, 256)(pairs.ptr, first.ptr, second.ptr, elems, width)

  def spectrogram(samples: Buf, frames: Int, hop: Int, size: Int, window: Weight, filters: Weight, bands: Int, loudness: Loudness, out: Buf): Unit =
    require(window.tpe == GgmlType.F32 && filters.tpe == GgmlType.F32, "the window and the bands of a spectrogram must be F32")
    require(size <= MaxFrame, s"a frame of a spectrogram has at most $MaxFrame samples")
    if frames > 0 && bands > 0 then kernels.spectrogram.launch(frames, 1, 256)(samples.ptr, window.ptr, filters.ptr, out.ptr, hop, size, bands, loudness.ordinal, loudness.value.toFloat)

  def rowConv(x: Buf, n: Int, width: Int, taps: Weight, kernel: Int, behind: Int, out: Buf): Unit =
    require(taps.tpe == GgmlType.F32, "the taps of a convolution must be F32")
    if n > 0 && width > 0 then kernels.rowConv.launch(blocks(n.toLong * width, 256), 1, 256)(x.ptr, out.ptr, taps.ptr, n, width, kernel, behind)

  def attendByDistance(q: Buf, toDistances: Buf, k: Buf, v: Buf, distances: Buf, n: Int, how: ByDistance, gain: Option[Weight], out: Buf): Unit =
    import how.{ahead, back, cap, headDim, heads, offset}
    require(Math.min(n, back + ahead + 1) <= MaxReach, s"a row attends to at most $MaxReach rows by distance")
    if n > 0 && heads > 0 then kernels.byDistance.launch(n * heads, 1, 256)(
      q.ptr, toDistances.ptr, k.ptr, v.ptr, distances.ptr, gainOf(gain), out.ptr, n, heads, headDim, back, ahead, offset, how.scale, cap.getOrElse(0f),
    )

  def gateBy(x: Buf, gate: Buf, units: Int, width: Int): Unit =
    val elems = units.toLong * width
    if elems > 0 then kernels.gateBy.launch(blocks(elems, 256), 1, 256)(x.ptr, gate.ptr, elems, width)

  override def residual(x: Buf, y: Buf, n: Int, dim: Int, norm: Option[Weight], eps: Float, factor: Float): Unit =
    val shares = if x.ptr == y.ptr && norm.isDefined then 1 else rowShares(n, dim, keepWide = norm.isDefined)
    if n > 0 && dim > 0 then for first <- 0 until n by MaxGridY do
      kernels.residual.launch(shares, Math.min(MaxGridY, n - first), 256)(x.ptr.floats(first.toLong * dim), y.ptr.floats(first.toLong * dim), gainOf(norm), dim, eps, factor)

  /** The number of blocks that share a row in kernels that reduce it. At low batch sizes
    * (decode), several blocks fill the SMs. Once `n` rows already fill the card's SMs, one
    * block per row keeps the row in registers and avoids redundant DRAM reads.
    */
  private def rowShares(n: Int, dim: Int, keepWide: Boolean = false): Int =
    val most = Math.clamp(dim / 1024L, 1, 4)
    if keepWide && dim > 6144 then most
    else if n >= driver.multiprocessors then 1 else Math.clamp(Math.min(most, (2L * driver.multiprocessors + n - 1) / Math.max(n, 1)), 1, 4)

  override def normalizedBiasedQkv(x: Buf, gain: Weight, n: Int, dim: Int, eps: Float, normalized: Buf)(
      q: (Weight, Buf), k: (Weight, Buf), v: (Weight, Buf), width: Int, kvWidth: Int, biases: Seq[Option[Weight]]): Unit =
    def product(p: (Weight, Buf)) = p._1 -> p._2.ptr
    require(q._1.cols == dim && k._1.cols == dim && v._1.cols == dim, "QKV inputs must match the normalized width")
    require(q._1.rows == width && k._1.rows == kvWidth && v._1.rows == kvWidth, "incompatible QKV output widths")
    fused.checkBiases(width, kvWidth, biases)
    val joined = n == 1 && fused.projectQkv(product(q), product(k), product(v), biases) {
      rmsNorm(x, gain, n, dim, eps, normalized)
      normalized.ptr
    }
    if !joined then super.normalizedBiasedQkv(x, gain, n, dim, eps, normalized)(q, k, v, width, kvWidth, biases)

  override def biasedMatmulAdding(x: Buf, n: Int)(w: Weight, bias: Weight, width: Int, into: Buf, via: Buf): Unit =
    require(w.rows == width && bias.tpe == GgmlType.F32 && bias.cols == width, "projection and F32 bias must match the residual width")
    if n != 1 || !fused.biasedAdding(x.ptr, w, bias, into.ptr) then super.biasedMatmulAdding(x, n)(w, bias, width, into, via)

  // Both steps hand their rows to the products in the form the products take them: integer
  // codes, or float16 for cuBLAS. The normalization can also write both in one launch.
  override def normalizedMatmul(x: Buf, gain: Weight, n: Int, dim: Int, eps: Float, normalized: Buf)(pairs: (Weight, Buf)*): Unit =
    val to = pairs.map((w, out) => (w, out.ptr))
    fused.normalized(x.ptr, gainOf(Some(gain)), n, dim, eps, normalized.ptr, rowShares(n, dim), to) {
      super.normalizedMatmul(x, gain, n, dim, eps, normalized)(pairs*)
    }

  override def gatedMatmul(gate: Buf, up: Buf, n: Int, dim: Int, activation: Activation)(pairs: (Weight, Buf)*): Unit =
    require(pairs.forall((w, _) => w.cols == dim), s"gated input width $dim must match every projection")
    val to = pairs.map((w, out) => (w, out.ptr))
    fused.gated(gate.ptr, up.ptr, n, dim, activation)(products.integer(n, to), products.float16(n, to)) {
      super.gatedMatmul(gate, up, n, dim, activation)(pairs*)
    }

  // Only our own kernels can add directly. Library products use the caller's temporary
  // buffer, so replacing a refused product cannot add a residual twice.
  override def matmulAdding(x: Buf, n: Int)(w: Weight, width: Int, into: Buf, via: Buf): Unit =
    require(w.rows == width, "projection must match the residual width")
    (products.integerAdding(n, w, into.ptr), products.float16Adding(n, w, into.ptr)) match
      case (Some(adding), _) => adding(products.quantize(x.ptr, n, w.cols))
      case (_, Some(adding)) =>
        val input = products.halfInput(n, w.cols)
        kernels.convert(kernels.toHalf, x.ptr, input, n.toLong * w.cols)
        adding(input)
      case _ => super.matmulAdding(x, n)(w, width, into, via)

  override def gatedMatmulAdding(gate: Buf, up: Buf, n: Int, dim: Int, activation: Activation)(w: Weight, width: Int, into: Buf, via: Buf): Unit =
    require(w.cols == dim, s"gated input width $dim must match the projection")
    require(w.rows == width, "projection must match the residual width")
    fused.gated(gate.ptr, up.ptr, n, dim, activation)(products.integerAdding(n, w, into.ptr), products.float16Adding(n, w, into.ptr)) {
      super.gatedMatmulAdding(gate, up, n, dim, activation)(w, width, into, via)
    }

  def kvStore(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf): Unit = caches.store(cache, layer, span, k, v)

  override def encoderAttention(q: Buf, k: Buf, v: Buf, spans: Seq[Span], heads: Int, headDim: Int, scale: Float, out: Buf): Unit =
    encoderOps.direct(q, k, v, spans, heads, headDim, scale, out)

  /** The soft cap of attention scores is compiled into this backend's kernels (`scoreCap`).
    * A call that wants another cap, or none where the kernels have one, cannot be served by
    * them.
    */
  override def capsScoresAt(cap: Option[Float]): Boolean = cap == scoreCap
  private def requireCap(cap: Option[Float]): Unit = require(capsScoresAt(cap), s"attention scores capped at ${cap.fold("nothing")(_.toString)} on a backend whose kernels cap them at ${scoreCap.fold("nothing")(_.toString)}")

  def attention(q: Buf, cache: KvCache, layer: Int, span: Span, heads: Int, kvHeads: Int, headDim: Int, scale: Float, window: Int, out: Buf, sinks: Option[Weight], cap: Option[Float]): Unit =
    requireCap(cap)
    caches.attendSingle(q, out, cache, layer, span, Heads(heads, kvHeads, headDim, window), scale, attending, pageReads, gainOf(sinks))

  override def supportsExpertRouting(routing: ExpertRouting): Boolean = ExpertRouter.supports(routing)
  def expertFfn(x: Buf, n: Int, router: Weight, set: Experts, used: Int, activation: Activation, out: Buf): Unit =
    mixtures(x.ptr, n, router, set, used, activation, out.ptr)
  /** The bounds of a gate are compiled into the kernels. */
  private[cuda] def requireCompiled(activation: Activation): Unit =
    require(activation match { case bent: Activation.Situ => situ.contains(bent); case _ => true }, s"$activation on a backend whose kernels were compiled for ${situ.fold("no such gate")(_.toString)}")
  override def expertFfn(x: Buf, n: Int, router: Weight, set: Experts, used: Int, activation: Activation, routing: ExpertRouting, out: Buf): Unit =
    requireCompiled(activation)
    mixtures(x.ptr, n, router, set, used, activation, out.ptr, routing)

  // A single launch normalizes the rows and gives the router floats and the experts integer
  // codes. The mix goes straight into the residual stream.
  override def expertBlock(x: Buf, gain: Weight, n: Int, dim: Int, eps: Float, via: Buf)(router: Weight, set: Experts, used: Int, activation: Activation, routing: ExpertRouting): Unit =
    val done = mixtures.adding(x.ptr, n, router, set, used, activation, via.ptr, routing)(gainOf(Some(gain)), dim, eps, rowShares(n, dim))
    if !done then super.expertBlock(x, gain, n, dim, eps, via)(router, set, used, activation, routing)

  def close(): Unit = Closing.inOrder(
    arena.checkReady, () => loan.foreach(_.close()), driver.synchronize, target.close, () => Closing.all(powerLimit ++ adaptive ++ meter), expertStore.close,
    () => blas.foreach(_.close()), arena.release, kernels.unload, driver.close)

object CudaBackend:
  // Pressure tests can limit just one arena without filling the device.
  private[cuda] val arenaDriver: ScopedValue[DeviceBlocks => DeviceBlocks] = ScopedValue.newInstance()

  final case class DevBuf(ptr: DevPtr, length: Option[Long] = None)
  final case class DevWeight(ptr: DevPtr, tpe: GgmlType, rows: Int, cols: Int, staged: Boolean = false, rowOnly: Boolean = false)

  /** Keys and values of all layers in one block each; layer `l` starts at byte `offsets(l)`. */
  final case class DevKv(k: DevPtr, v: DevPtr, layout: KvLayout, offsets: IndexedSeq[Long], @unroll paging: Option[CudaKvPages] = None) extends KvWrites:
    // The pool the sequence that owns the cache gave it; set after the cache is made.
    private[cuda] var pool: Option[scallama.backend.KvPool] = None

  extension (activation: Activation)
    /** The activation cases in declaration order are the codes in kernels/common.cu. */
    private[cuda] def code: Int = activation.ordinal
