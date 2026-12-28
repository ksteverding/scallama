package scallama.cuda

import scallama.backend.{Closing, Preparing}
import scallama.cuda.KernelCache.{Input, Prepared}
import scallama.gguf.GgmlType
import scala.collection.mutable

/** The engine's kernels, compiled from `kernels.cu` when a backend starts.
  *
  * @param exact whether quantized weights are multiplied in float (the reference path) instead
  *              of with quantized activations; decides which kernels exist
  * @param kept             where the kernels are kept as compiled, between runs
  * @param stacksEverywhere compile the stacked products of rows_stacked.cu on a card with tiles too, for tests; the engine does not
  * @param scoreCap         the bound a model soft-caps its attention scores to, if it does: the kernels that score keys are
  *                         then compiled with it (`CAPPED` in common.cu), and are kept apart from those without
  * @param situ             the bounds of the gate of a model's experts, where it is Inkling 2's: compiled in likewise
  */
private final class Kernels private(val driver: Driver, val exact: Boolean, kept: Kept, arena: DeviceMemory, stableBatching: Boolean, stacksEverywhere: Boolean, encoder: Boolean, val workspace: Option[DenseWorkspace], val scoreCap: Option[Float], entries: Option[DenseEntries], groups: Option[Set[KernelRows.Added]], situ: Option[scallama.backend.Activation.Situ])(loaded: mutable.ArrayBuffer[driver.Module]):
  import Kernels.*
  type Kernel = driver.Kernel

  // A card that the compiler does not know is served by an older target, and the user hears so
  // once in a process, however many backends it starts.
  CompileTarget.note(driver.computeCapability, driver.target, Nvrtc.version)
    .filter(_ => Told.add(driver.computeCapability))
    .foreach(Console.err.println)

  /** Whether the kernels are made into device code for this card, which the driver loads as
    * it is, or left as PTX, which the driver translates for the card as it loads it: device
    * code where the target is the card's own (`CompileTarget.ownedBy`). `SCALLAMA_KERNEL_CODE=ptx`
    * leaves it PTX everywhere, to compare.
    */
  private val device = driver.target.ownedBy(driver.computeCapability) && !sys.env.get("SCALLAMA_KERNEL_CODE").contains("ptx")

  private def prepare(in: Input): Prepared =
    KernelCache.prepare(in.file, in.defines ++ KernelCache.softCap(in.file, scoreCap) ++ KernelCache.situ(in.file, situ), driver.target, device, kept)

  /** A kernel file as the device takes it, on the thread that has the driver. What was kept
    * may be cut short, or be device code that this driver does not take: then it is made
    * again. Of what is made, device code is given to the driver first and the PTX where the
    * driver refuses that, and what it took is kept. A file costs a millisecond where it is
    * kept as device code, and on a card that gets PTX what the driver takes to translate it,
    * unless that is in the driver's own cache.
    */
  val encoderImages = new EncoderImages
  private def install(prepared: Prepared): driver.Module =
    def installCode(code: KernelCode, ptx: Option[String]): driver.Module =
      val module = driver.loadModule(code, eager = workspace.nonEmpty, declarations = ptx)
      loaded += module
      if encoder then encoderImages.loaded(prepared.file, code)
      module
    val module = prepared.kept.flatMap(code => KernelCode.fallback(workspace.nonEmpty)(installCode(code, None))).getOrElse {
      val compiled = prepared.compiled()
      val (code, module) = firstTaken(compiled.forms, workspace.nonEmpty)(form => installCode(form, Some(compiled.ptx)))
      kept.keep("kernels", prepared.name, code.bytes)
      module
    }
    kept.preparing.advanced(Preparing.Step.Kernels, 1)
    module

  /** A kernel file loaded when it is first needed. */
  private[cuda] def load(input: Input): driver.Module =
    atStart.getOrElse(input, {
      arena.beforeAllocation(s"kernel module ${input.file}")
      install(prepare(input))
    })
  private[cuda] def load(file: String, defines: Map[String, String] = Map.empty): driver.Module = load(Input(file, defines))

  /** The sources used during calibration. Direct paged attention and Q8 have separate module cache keys. */
  val (wideExperts, extendedWide) = (!exact && !encoder && entries.exists(_.wideExperts), !exact && !encoder && entries.exists(_.extendedWide))
  val wideInputs = wideExperts || (!exact && !encoder && entries.exists(_.wide))
  val codeBytes = if wideInputs then 2 else 1
  lazy val sources: String = KernelCache.trialSources(wideInputs)(sourceOf)
  lazy val pagedQ8Sources: String = Kept.key(Seq("kv_q8.cu", "kv_q8_paged.cu", "kv_q8_heads.cu", "kv_pages.cu").map(sourceOf) ++ scoreCap.map(cap => s"cap=$cap")*)

  private val q8ByPosition = Overrides.named("q8_attention", None, Overrides.q8AttentionWays)(identity).contains("positions")

  /** The formats of `KernelRows.Added` whose kernels are compiled: the groups that the model has
    * weights in, and all where nothing is known of the model.
    */
  private val chosenGroups = if encoder then Set.empty[KernelRows.Added] else groups.getOrElse(entries.fold(KernelRows.Added.values.toSet)(_.added))
  val added: Set[GgmlType] = chosenGroups.flatMap(_.formats)
  private def compiled(tpe: GgmlType): Boolean = added(tpe) || !KernelRows.AddedFormats(tpe)

  // Compile the model's page readers alongside the mandatory kernels. An extra
  // build of attention.cu with PAGED_ROWS must never replace the linear one.
  private val formats = chosenGroups.map(_.define -> "1").toMap
  private val main = Input("kernels.cu", if wideInputs then formats.updated("WIDE_INPUT", "1") else formats)
  private val tiles = Input("tensor.cu", formats ++ Option.when(!encoder && entries.forall(_.plainExperts))("Q4_0_EXPERTS" -> "1"))
  // Not where a row's values may not depend on how many rows a pass has: those tiles round otherwise than the integer ones.
  private val expertFiles = if wideExperts && driver.hasAsyncCopies && !stableBatching then entries.fold(Map.empty)(_.experts) else Map.empty
  private val atStart =
    val files = Seq(main) ++ Option.when(!exact && !wideInputs && driver.hasIntegerTensorCores)(tiles) ++
      Option.when(!exact && !wideInputs && (stacksEverywhere || !driver.hasIntegerTensorCores))(Input("rows_stacked.cu")) ++
      Option.when(!exact && driver.hasAsyncCopies)(Input("attention.cu"))
    val cache = entries.toSeq.flatMap(_.modules(exact, driver.hasAsyncCopies, q8KeyHeads))
    val attending = if exact then Nil else entries.toSeq.flatMap(_.loopAttention(driver.hasAsyncCopies))
    KernelCache.start(files ++ expertFiles.values ++ cache ++ entries.toSeq.flatMap(_.layers(wideInputs)) ++ attending, kept.preparing)(prepare)(install)

  private val (module, tensorModule) = (atStart(main), atStart.get(tiles))
  private[cuda] def kernel(name: String): Kernel = module.kernel(name)

  /** A kernel of the tensor-core products by its name, where the device has them. */
  def tensorKernel(name: String): Option[Kernel] = tensorModule.map(_.kernel(name))
  private val stackedModule = atStart.get(Input("rows_stacked.cu"))

  /** One warp computes a stored weight row against one FP32 input row. */
  val matmul: Map[GgmlType, Kernel] =
    scallama.model.DeviceNeeds.nativeFormats.iterator.filter(compiled).map(t => t -> kernel("matmul_" + KernelRows.symbol(t))).toMap

  /** float16 and bfloat16 weights against a few input rows, one weight row read once. */
  val halfRows: IArray[Kernel] = IArray.tabulate(MaxRowsPerPass - 1)(i => kernel(s"matmul_f16_rows_n${i + 2}"))
  val bf16Rows: IArray[Kernel] = IArray.tabulate(MaxRowsPerPass - 1)(i => kernel(s"matmul_bf16_rows_n${i + 2}"))

  private val paired: Map[GgmlType, Kernel] = if exact then Map(GgmlType.MXFP4 -> kernel("matmul_mxfp4_pairs"), GgmlType.Q4_0 -> kernel("matmul_q4_0_pairs"), GgmlType.Q4_K -> kernel("matmul_q4_k_pairs"), GgmlType.Q6_K -> kernel("matmul_q6_k_pairs")) else Map.empty

  val expertPairs: Map[GgmlType, Kernel] = paired.keysIterator.map(t => t -> kernel("expert_pairs_" + KernelRows.symbol(t))).toMap
  lazy val nemoPairs: Kernel = expertPairs.getOrElse(GgmlType.MXFP4, kernel("expert_pairs_mxfp4"))

  /** Two FP32 input rows share the decoded weights for four outputs per warp. Smaller
    * products and formats without this tile use the one-row reduction.
    */
  def floatMatmul(tpe: GgmlType, w: DevPtr, x: DevPtr, out: DevPtr, rows: Int, cols: Int, n: Int, independent: Boolean = false): Unit =
    val pair = if !independent && n >= PairInputs && rows >= PairOutputs then paired.get(tpe) else None
    pair match
      case Some(k) => k.launch(blocks(rows, PairWarps * PairOutputs), blocks(n, PairInputs), PairWarps * Warp)(w, x, out, rows, cols, n)
      case None    => RowMatmul.launch(matmul(tpe), w, x, out, rows, cols, n)

  def halfRowsMatmul(w: DevPtr, x: DevPtr, out: DevPtr, rows: Int, cols: Int, n: Int): Unit =
    require(n >= 2 && n <= MaxRowsPerPass, s"half-row kernel needs 2 to $MaxRowsPerPass rows, got $n")
    halfRows(n - 2).launch(blocks(rows, RowsPerBlock), 1, RowsPerBlock * Warp)(w, x, out, rows, cols)
  def bf16RowsMatmul(w: DevPtr, x: DevPtr, out: DevPtr, rows: Int, cols: Int, n: Int): Unit = RowMatmul.launchStacked(bf16Rows, "bf16-row", w, x, out, rows, cols, n)

  val q4Singleton: Q4Singleton =
    if exact then Q4Singleton.Reference else if stableBatching then Q4Singleton.Canonical
    else if wideInputs then Q4Singleton.Wide else Q4Singleton.Stock

  /** Kernels for one to eight rows. Wide rows store two bytes per activation. */
  val integer: Map[GgmlType, IntegerKernels[Kernel]] =
    if exact then Map.empty
    else if wideInputs then KernelRows.wide(kernel, stableBatching, wideExperts, extendedWide, added)
    else KernelRows.standard(kernel, stackedModule.map(m => m.kernel), q4Singleton, added)

  /** The same for batches, on the tensor cores: the formats that have such a product on this
    * device, each with one kernel for every size of tile in `TileInputs`.
    */
  val tiled: Map[GgmlType, Tiled[Kernel]] =
    tensorModule.fold(Map.empty) { tensor =>
      (KernelRows.TiledFormats ++ added).iterator.map { tpe =>
        val name = s"gemm_${KernelRows.symbol(tpe)}_i8"
        tpe -> Tiled(TileInputs.map(inputs => tensor.kernel(s"${name}_c${inputs / Warp}")))
      }.toMap
    }

  /** And a second time, in larger tiles that take their inputs laid out by `toTiles` (see
    * `tensor.cu`): one kernel for every size of tile in `LaidInputs`.
    */
  val laid: Map[GgmlType, Laid[Kernel]] =
    tensorModule.fold(Map.empty) { tensor =>
      (KernelRows.TiledFormats ++ added).iterator.map { tpe =>
        val name = s"tiled_${KernelRows.symbol(tpe)}"
        tpe -> Laid(LaidInputs.map(inputs => tensor.kernel(s"${name}_j${inputs / Warp}")), tensor.kernel(s"${name}_short"))
      }.toMap
    }

  /** Tiles that bring weights and inputs with cp.async while they multiply (`async_*` in `tensor.cu`, `q8_crew.cuh`). */
  val directTiles = DirectTiles(driver)(tensorModule.filter(_ => driver.hasAsyncCopies).map(tensor => tensor.kernel), compiled)
  export directTiles.asyncTiles

  /** The products of a few rows on the tensor cores, sixteen weight rows to a tile (`few_*`
    * in `tensor.cu` and `kernels.cu`), by how many tiles of eight input rows a warp takes
    * (`TileInputTiles`): of rows in 8-bit form with 4-, 5- and 6-bit weights, of 16-bit
    * integer rows with 4-, 5-, 6- and 8-bit weights, and of rows as float16 with float16
    * weights. (8-bit inputs have no Q8_0 tile: a warp to a row is still bound by reading
    * them with eight input rows, and reads them faster than tiles do. With such a kernel
    * llama3.2:1b generated 1,000 tok/s with eight requests together where it generates
    * 1,361.)
    */
  val few: Map[GgmlType, FewRows[Kernel]] =
    if wideInputs && driver.hasIntegerTensorCores then KernelRows.wideTiles(kernel, extendedWide, added)
    else FewNames.filter((tpe, _) => compiled(tpe)).flatMap((tpe, name) => fewRows(name).map(tpe -> _))
  val fewGrouped: Map[GgmlType, FewRows[Kernel]] =
    if wideExperts && driver.hasIntegerTensorCores then KernelRows.wideGroups(kernel, extendedWide, added)
    else FewNames.filter((tpe, _) => tpe != GgmlType.MXFP4 && compiled(tpe)).flatMap((tpe, name) => fewRows(s"${name}_grouped").map(tpe -> _))
  /** The products of a prompt's rows with their experts in float16. */
  val halfExperts: Map[GgmlType, KernelRows.HalfExperts[Kernel]] = expertFiles.map((tpe, file) => tpe -> KernelRows.halfExperts(atStart(file).kernel))
  def halves(set: DevExperts): Boolean = set.bias.isEmpty && !set.uncapped && Seq(set.gate, set.up, set.down).forall(t => halfExperts.contains(t.tpe))
  val fewHalf: Option[FewRows[Kernel]] = fewRows("few_f16")
  val packedHalf: Option[Kernel] = Option.when(wideInputs && driver.hasAsyncCopies)(kernel("q4_half_tiles"))

  private def fewRows(name: String): Option[FewRows[Kernel]] = tensorModule.map(tensor => KernelRows.few(tensor.kernel, name))

  /** Lays quantized inputs out tile by tile; there where `laid` has kernels. */
  val toTiles: Option[Kernel] = tensorModule.map(_.kernel("to_tiles"))

  /** Decoders of a stored format to float16, for the batched products. F16 needs none. */
  val dequant: Map[GgmlType, Decoder[Kernel]] =
    KernelRows.Decoded.filter((tpe, _) => compiled(tpe)).map { case (tpe, (name, perThread)) => tpe -> Decoder(kernel(name), perThread) }

  val toHalf: Kernel        = kernel("to_half")
  val quantize: Kernel      = kernel(if wideInputs then "quantize_i16" else "quantize_i8")
  val rmsNorm: Kernel       = kernel("rms_norm")
  val layerNorm: Kernel     = kernel("layer_norm")
  val copyFloats: Kernel    = kernel("copy_floats")
  val readWords: Kernel     = kernel("read_words")
  /** The largest few of a row, in three steps (`TopRows`). */
  val topMaxima: Kernel     = kernel("top_maxima")
  val topWinner: Kernel     = kernel("top_winner")
  val topThreshold: Kernel  = kernel("top_threshold")
  val topGather: Kernel     = kernel("top_gather")
  val (rope, scaleQueries)  = (kernel("rope"), kernel("scale_queries"))
  val add: Kernel           = kernel("add")
  val addBias: Kernel       = kernel("add_bias")
  val (bf16QkvBias, bf16BiasResidual) = (kernel("bf16_qkv_bias_row"), kernel("bf16_bias_residual_row"))
  val addQkvBias: Kernel    = kernel("add_qkv_bias_row")
  val scale: Kernel         = kernel("scale")
  val softCap: Kernel       = kernel("soft_cap")
  val clamp: Kernel         = kernel("clamp")
  val gridConv: Kernel      = kernel("grid_conv")
  val halvingConv: Kernel   = kernel("halving_conv")
  val activate: Kernel      = kernel("activate")
  val gated: Kernel         = kernel("gated")
  val softmaxHalf: Kernel   = kernel("causal_softmax_f16")
  val unzip: Kernel         = kernel("unzip")
  val gateBy: Kernel        = kernel("gate_by")
  val columns: Kernel       = kernel("columns")
  val hadamard: Kernel      = kernel("hadamard")
  val rowConv: Kernel       = kernel("row_conv")
  val spectrogram: Kernel   = kernel("spectrogram")
  val byDistance: Kernel    = kernel("attend_by_distance")

  // Steps of a layer fused into one launch each.
  val (normQuantize, normQuantizeKeep, normQuantizeHalf) = (kernel("norm_quantize"), kernel("norm_quantize_keep"), kernel("norm_quantize_half"))
  val (gatedQuantize, normHalf, gatedHalf) = (kernel("gated_quantize"), kernel("norm_half"), kernel("gated_half"))
  val residual: Kernel       = kernel("residual")
  val prepareQueries: Kernel = kernel("prepare_queries")
  /** Keys and values into the cache, in the cache's own precision. */
  val storeKv: Kernel        = kernel(if exact then "store_kv_f32" else "store_kv_f16")
  lazy val storeKvFloat: Kernel = kernel("store_kv_f32")
  /** Queries made ready and keys and values stored, in one launch. */
  val prepareQkv: Kernel     = kernel(if exact then "prepare_qkv_f32" else "prepare_qkv_f16")
  lazy val prepareQkvFloat: Kernel = kernel("prepare_qkv_f32")
  val expertGather: Kernel  = kernel("expert_gather")
  /** A few rows of experts: the experts of a row chosen on the device, the slots put in the
    * order of their experts and the rows' 8-bit forms with them, and the results mixed.
    */
  val (orderedRoute, sigmoidRoute, expertTiles) = (kernel("expert_route_exact"), kernel("expert_route_sigmoid"), kernel("expert_tiles"))
  val expertRoute: Kernel = if exact then orderedRoute else kernel("expert_route")
  val groupedK: Map[GgmlType, Kernel] = tensorModule.fold(Map.empty) { tensor =>
    (added ++ Option.when(tiles.defines.contains("Q4_0_EXPERTS"))(GgmlType.Q4_0) + GgmlType.Q4_K + GgmlType.Q6_K + GgmlType.Q8_0)
      .map(t => t -> tensor.kernel("grouped_" + KernelRows.symbol(t))).toMap
  }
  val groupedMx = tensorModule.filter(_ => driver.hasAsyncCopies).map(_.kernel("grouped_mxfp4"))
  val expertGroups: Kernel      = kernel("expert_groups")
  val expertGatherForms: Kernel = kernel("expert_gather_rows")
  val expertGatedQuantize: Kernel = kernel("expert_gated_quantize")
  val expertGatedBias: Kernel = kernel("expert_gated_bias")
  val expertMixBias: Kernel = kernel("expert_mix_bias")
  val expertMix: Kernel         = kernel("expert_mix")

  /** Attention of a batch of rows in one kernel on the tensor cores (`attention.cu`), by the
    * width of a head: for float16 caches, on devices that copy into shared memory while a
    * kernel computes.
    */
  private[cuda] val attendBatchModule: Option[driver.Module] = atStart.get(Input("attention.cu"))
  val attendBatch: Map[Int, Fused[Kernel]] = attendBatchModule.fold(Map.empty) { fused =>
    val narrow = BatchHeadWidths.map(width => width -> Fused(fused.kernel(s"attend_batch_d$width"), fused.kernel(s"attend_batch_rows_d$width"), wide = false))
    val wide   = WideHeadWidths.map(width => width -> Fused(fused.kernel(s"attend_wide_d$width"), fused.kernel(s"attend_wide_rows_d$width"), wide = true))
    (narrow ++ wide).toMap
  }
  lazy val wideBatch: WideBatch.Entries[Kernel] = WideBatch.entries(this)

  /** The same kernels reading a cache through its table of pages (`attention.cu` compiled
    * with `PAGED_ROWS`): for the rows of one sequence, and for rows that each belong to
    * another. A start without shared pages does not wait for this module.
    */
  lazy val attendBatchPaged: Map[Int, Fused[Kernel]] =
    if attendBatch.isEmpty then Map.empty
    else
      val paged = load("attention.cu", DenseEntries.PagedRows)
      attendBatch.map { (width, fused) =>
        val name = if fused.wide then "attend_wide" else "attend_batch"
        width -> Fused(paged.kernel(s"${name}_paged_d$width"), paged.kernel(s"${name}_paged_rows_d$width"), fused.wide)
      }

  /** Attention for a few rows, one block per query head. */
  val attention: Kernel      = kernel(if exact then "attention" else "attention_f16")
  val attentionMerge: Kernel = kernel("attention_merge")

  /** The same steps for rows that each belong to another sequence; float16 caches only. */
  val prepareQueriesRows: Kernel = kernel("prepare_queries_rows")
  lazy val prepareQueriesPagedRows: Kernel = pageModule.kernel("prepare_queries_paged_rows")
  lazy val storeKvPagedRows: Kernel = pageModule.kernel("store_kv_paged_rows")
  lazy val storeKvPagedQ8: Kernel = pageModule.kernel("store_kv_paged_rows_q8")
  val storeKvRows: Kernel        = kernel("store_kv_rows")

  private val once = mutable.Map.empty[OnceShape, (Kernel, Kernel)]
  private lazy val pagedModule = load("attention_paged.cu")
  private lazy val pagedOnce = mutable.Map.empty[OnceShape, Kernel]

  /** Shape eligibility only. Mixed batches may ask before choosing a cache or attention route. */
  def onceShape(heads: Int, kvHeads: Int, headDim: Int): Option[OnceShape] =
    if exact then None else OnceShape.forHeads(heads, kvHeads, headDim)

  /** The attention kernel that reads keys and values in whole rows, where there is one for
    * these heads. It works on the float16 cache only.
    */
  def attentionOnce(heads: Int, kvHeads: Int, headDim: Int): Option[Once[Kernel]] =
    onceShape(heads, kvHeads, headDim).map { shape =>
      val (plain, rows) = once.getOrElseUpdate(shape, (kernel(s"attention_once_${shape.suffix}"), kernel(s"attention_once_rows_${shape.suffix}")))
      Once(plain, rows, shape.group, heads / kvHeads / shape.group)
    }

  def attentionOncePaged(shape: OnceShape): Kernel =
    pagedOnce.getOrElseUpdate(shape, pagedModule.kernel(s"attention_once_paged_${shape.suffix}"))

  /** A conversion between formats, one thread per element (or per `perThread` elements). */
  def convert(kernel: Kernel, src: DevPtr, dst: DevPtr, elems: Long, perThread: Int = 1): Unit =
    val units = elems / perThread
    if units > 0 then kernel.launch(blocks(units, 256), 1, 256)(src, dst, units)

  private lazy val pageModule = load("kv_pages.cu")
  private[cuda] lazy val pageGather = pageModule.kernel("gather_kv_pages")

  /** Gather logical rows from a device table of page bases, retaining the stored bytes.
    * Each page holds `pageRows` consecutive rows at `planeOffset` for this layer and plane.
    */
  def gatherPages(pages: DevPtr, dst: DevPtr, pageRows: Int, first: Int, rows: Int, rowBytes: Long, planeOffset: Long = 0L): Unit =
    require(pageRows > 0 && first >= 0 && rows >= 0 && rowBytes >= 0L && planeOffset >= 0L)
    if rows > 0 && rowBytes > 0L then
      val skip = first % pageRows
      val table = pages + (first / pageRows) * 8L
      val pageCount = Math.ceilDiv(skip.toLong + rows, pageRows.toLong)
      val longest = Math.multiplyExact(rows.min(pageRows).toLong, rowBytes)
      val threads = 128
      val tiles = Math.ceilDiv(longest, threads * 16L)
      pageGather.launch(tiles.min(65535L).toInt, pageCount.min(MaxGridY.toLong).toInt, threads)(table, dst, pageRows, skip, rows, rowBytes, planeOffset)

  private lazy val poolModule = load("kv_pool.cu", PoolDefines)
  private[cuda] lazy val poolScores = (poolModule.kernel("score_pages_f16"), poolModule.kernel("score_pages_f32"))
  private[cuda] lazy val poolNormalizer = poolModule.kernel("score_normalizer")
  private[cuda] lazy val poolSum = poolModule.kernel("score_sum")

  /** Adds to `worth` what each of `pages` pages, whose fingerprints are at `marks` (half
    * floats, or floats where not `half`), is worth to the queries of `rows` rows at `q`, by
    * the rule of `KvOut.shares` (`kernels/kv_pool.cu`). `est` holds `rows * heads * pages`
    * floats and `z` holds two floats per query head and row. A launch takes the rows whose
    * queries of a key head's group fit in shared memory, or one row for a wider group.
    * The kernel reads unaligned or oversized groups directly.
    */
  def scorePages(q: DevPtr, marks: DevPtr, half: Boolean, est: DevPtr, z: DevPtr, worth: DevPtr,
      rows: Int, heads: Int, kvHeads: Int, headDim: Int, pages: Int, scale: Float): Unit =
    val each = CudaKvOut.scoreRowsPerBlock(heads, kvHeads, headDim)
    require(each > 0, s"pages scored for $heads heads of $headDim")
    if rows > 0 && pages > 0 then
      val perBlock = 32
      for first <- 0 until rows by each do
        val (kernel, n) = (if half then poolScores(0) else poolScores(1), Math.min(each, rows - first))
        kernel.launch(kvHeads, blocks(pages.toLong, perBlock), perBlock * scallama.backend.KvOut.Eighths)(
          q.floats(first.toLong * heads * headDim), marks, est.floats(first.toLong * heads * pages), n, heads, kvHeads, headDim, pages, scale)
      poolNormalizer.launch(rows * heads, 1, 256)(est, z, pages)
      poolSum.launch(blocks(pages.toLong, 256), 1, 256)(est, z, worth, rows * heads, pages)

  private lazy val q8Module = load("kv_q8.cu")
  private[cuda] lazy val q8Store = q8Module.kernel("store_kv_q8")
  private[cuda] lazy val q8StoreHeads = q8Module.kernel("store_kv_heads_q8")
  private[cuda] lazy val q8PrepareQueries = q8Module.kernel("prepare_queries_q8")
  private[cuda] lazy val q8PrepareQkv = q8Module.kernel("prepare_qkv_q8")
  private[cuda] lazy val q8Gather = q8Module.kernel("gather_kv_q8")
  private[cuda] lazy val q8Attention = Q8HeadDims.iterator.map(d => d -> q8Module.kernel(s"attend_kv_q8_d$d")).toMap
  private lazy val q8PagedModule = load("kv_q8_paged.cu")
  private[cuda] lazy val q8PagedAttention = Q8HeadDims.iterator.map(d => d -> q8PagedModule.kernel(s"attend_paged_kv_q8_d$d")).toMap
  private[cuda] lazy val q8PagedMerge = q8PagedModule.kernel("merge_paged_kv_q8")
  def operand(kind: DenseWorkspace.Operand, replace: Boolean = false, yielding: Boolean = false): DeviceMemory#Scratch =
    import DenseWorkspace.Operand.{Axes, DenseRows, PagedRows}
    workspace.fold[DeviceMemory#Scratch](arena.scratch(replace, cached = kind == Axes || kind == DenseRows || kind == PagedRows, yielding))(_(kind))
  private val q8Partials = operand(DenseWorkspace.Operand.Temporary)

  def storeQ8(src: DevPtr, dst: DevPtr, width: Int, rows: Int): Unit =
    require(width >= 0 && rows >= 0)
    if width > 0 && rows > 0 then q8Store.launch(Math.ceilDiv(width, 256), rows.min(MaxGridY), 256)(src, dst, width, rows)

  def gatherQ8(src: DevPtr, dst: DevPtr, width: Int, rows: Int): Unit =
    require(width >= 0 && rows >= 0)
    if width > 0 && rows > 0 then q8Gather.launch(Math.ceilDiv(Math.ceilDiv(width, 8), 256), rows.min(MaxGridY), 256)(src, dst, width, rows)

  /** How the 8-bit cache is read for a shape of heads: the kernel for one sequence and the one
    * for a row of several each, the blocks of a sequence, the positions the kernel takes at a
    * time (no slice is shorter), and the most slices its positions are split into. Heads of
    * 64, 80, 96, 128, 256 and 512 go to `kv_q8_heads.cu`, compiled for the width, which reads a key
    * head's rows once for up to eight of its query heads, in slices that make one wave of
    * blocks on the device by what the driver says a multiprocessor holds (18 on the A4000 for
    * llama3.2:3b); heads of 32, or `SCALLAMA_Q8_ATTENTION=positions`, to the kernel of a block
    * a query head, in slices that make four blocks a multiprocessor. The two entries split
    * alike, so a sequence has the same result read alone and in a batch.
    */
  private val q8Read = Reads[Kernel](loadQ8, driver.multiprocessors, driver.threadsPerSm, q8KeyHeads)
  private val q8HeadModules = mutable.Map.empty[(Int, Int), driver.Module]
  private val q8PagedEntries = Q8PagedEntries[Kernel]()
  /** Whether the 8-bit cache of heads of `headDim` is read by `kv_q8_heads.cu`, a key head's
    * rows once: then pages are read through their tables with nothing to measure, as float16's
    * are (the same kernel, the same bits and, at work, the same time as a cache in one piece;
    * `PagedAttention`). The kernel of a block a query head keeps its measured choice.
    */
  def q8KeyHeads(headDim: Int): Boolean = Q8KeyHeadWidths(headDim) && !q8ByPosition

  private def loadQ8(heads: Int, kvHeads: Int, headDim: Int): Q8Read[Kernel] =
    require(heads > 0 && kvHeads > 0 && heads % kvHeads == 0 && Q8HeadDims(headDim), s"Q8 attention of $heads heads on $kvHeads of $headDim")
    if q8KeyHeads(headDim) then
      val each = q8BlockHeads(heads / kvHeads)
      val module = q8HeadModules.getOrElseUpdate((headDim, each), load("kv_q8_heads.cu", DenseEntries.q8(headDim, each)))
      val single = module.kernel("attend_kv_q8_heads")
      val (blocks, resident) = (heads / each, single.residentBlocks(Q8Geometry.ReadThreads))
      Q8Read(single, q8Paged(module, headDim, each, resident), blocks, q8KeyHeadChunk(headDim), Q8Geometry.mostKeySlices(driver.multiprocessors, blocks, resident))
    else Q8Read(q8Attention(headDim), q8PagedAttention(headDim), heads, Q8PositionChunk, Q8Geometry.mostPositionSlices(driver.multiprocessors, heads))

  /** The paged entry of `kv_q8_heads.cu` for a width and a number of query heads a block,
    * holding the `resident` blocks a multiprocessor that the entry for one sequence holds,
    * for which the slices of a launch are counted. A compiler gives the two different
    * numbers of registers for some targets, and with more of them fewer blocks fit: there
    * the module is compiled once more with that count as the least the paged entry has to
    * hold (`Q8_PAGED_BLOCKS`, its launch bounds), and that one is taken if the driver then
    * counts as many.
    */
  private def q8Paged(module: driver.Module, headDim: Int, each: Int, resident: Int): Kernel =
    val name = "attend_paged_kv_q8_heads"
    q8PagedEntries.entry(headDim, each, resident)(
      module.kernel(name),
      load("kv_q8_heads.cu", DenseEntries.q8(headDim, each).updated("Q8_PAGED_BLOCKS", resident.toString)).kernel(name),
    )(_.residentBlocks(Q8Geometry.ReadThreads))

  def prepareQ8Read(heads: Int, kvHeads: Int, headDim: Int, paged: Boolean): Unit =
    val read = q8Read(heads, kvHeads, headDim)
    if paged then { val _ = read.paged }

  def q8Room(heads: Int, kvHeads: Int, headDim: Int, count: Int, rows: Int): Long =
    q8Read.room(heads, kvHeads, headDim, count, rows)

  private def q8Workspace(read: Q8Read[Kernel], heads: Int, headDim: Int, count: Int, rows: Int = 1): (Int, DevPtr) =
    require(rows > 0 && count > 0)
    require(rows.toLong * heads <= Int.MaxValue / headDim, "Q8 query rows exceed buffer index range")
    val slices = q8Slices(count, read.chunk, read.most)
    if slices <= 1 then (1, DevPtr.Null)
    else
      // One row reserves its full split on first use. Batches grow geometrically with
      // their actual row and slice counts, since scratch retains its outgrown blocks.
      val reserved = if rows == 1 then read.most.toLong else CacheStorage.bucket(rows.toLong * slices)
      (slices, q8Partials(Math.multiplyExact(reserved, heads.toLong * (headDim + 2) * 4L)))

  /** Reserve split-query scratch, and load the kernels, before any sequence overwrites its ring. */
  def prepareAttentionQ8(heads: Int, kvHeads: Int, headDim: Int, count: Int): Unit =
    q8Workspace(q8Read(heads, kvHeads, headDim), heads, headDim, count): Unit

  def preparePagedAttentionQ8(rows: Int, heads: Int, kvHeads: Int, headDim: Int, maxCount: Int): Unit =
    val read = q8Read(heads, kvHeads, headDim)
    val _ = read.paged
    val (slices, _) = q8Workspace(read, heads, headDim, maxCount, rows)
    // Resolve the lazy module and entry points before the batch appends to KV.
    if slices > 1 then
      val _ = q8PagedMerge

  /** Attend to count rows from firstSlot in a packed ring, in slices of
    * the positions that `q8Read` says, joined by `attention_merge`.
    */
  def attentionQ8(q: DevPtr, k: DevPtr, v: DevPtr, out: DevPtr, heads: Int, kvHeads: Int, headDim: Int,
                  firstSlot: Int, count: Int, capacity: Int, scale: Float, sinks: DevPtr = DevPtr.Null): Unit =
    val read = q8Read(heads, kvHeads, headDim)
    require(firstSlot >= 0 && count > 0 && count <= capacity && firstSlot.toLong + count <= 2L * capacity)
    val (slices, partial) = q8Workspace(read, heads, headDim, count)
    read.single.launch(read.blocks, slices, Q8Geometry.ReadThreads)(q, k, v, out, partial, heads, kvHeads, firstSlot, capacity, count, scale, sinks)
    if slices > 1 then
      val stripes = q8MergeStripes(headDim)
      attentionMerge.launch(heads, 1, headDim * stripes)(partial, out, heads, heads, headDim, slices, stripes, sinks)

  /** Reads packed KV directly from the page table of each consecutive query row. Each
    * slot holds a device table address and the absolute token position as two longs.
    * Offsets are in bytes from a page base, and maxCount is the longest visible window.
    */
  def attentionPagedQ8(q: DevPtr, out: DevPtr, slots: DevPtr, rows: Int, heads: Int, kvHeads: Int, headDim: Int,
                       window: Int, maxCount: Int, kOffset: Long, vOffset: Long, scale: Float, sinks: DevPtr = DevPtr.Null): Unit =
    require(kvHeads > 0 && heads % kvHeads == 0 && maxCount <= window && kOffset >= 0 && vOffset >= 0)
    require(q != DevPtr.Null && out != DevPtr.Null && slots != DevPtr.Null)
    val read = q8Read(heads, kvHeads, headDim)
    val (slices, partial) = q8Workspace(read, heads, headDim, maxCount, rows)
    read.paged.launch(rows * read.blocks, slices, Q8Geometry.ReadThreads)(q, out, slots, partial, heads, kvHeads, window, kOffset, vOffset, scale, sinks)
    if slices > 1 then
      val stripes = q8MergeStripes(headDim)
      q8PagedMerge.launch(rows * heads, 1, headDim * stripes)(partial, out, slots, heads, headDim, window, slices, read.chunk, sinks)

  /** The layers that remember, for a model that has such layers. */
  lazy val recurrent: RecurrentKernels[Kernel] =
    val compiled = load(Remembering)
    val tc = Option.when(driver.target.hasAsyncCopies)((compiled.kernel("delta_prep_tc"), compiled.kernel("delta_scan_tc")))
    RecurrentKernels(
      mix = compiled.kernel("delta_mix"),
      ordinary = DeltaKernels(compiled.kernel("delta_window"), DeltaLaneValues.map(per => per * DeltaLanes -> compiled.kernel(s"delta_rule_p$per")).toMap),
      checking = DeltaKernels(compiled.kernel("delta_window_check"), DeltaLaneValues.map(per => per * DeltaLanes -> compiled.kernel(s"delta_check_p$per")).toMap),
      chunked = tc,
      finish = compiled.kernel("delta_finish"),
      shortConv = compiled.kernel("short_conv"),
      shortWindow = compiled.kernel("short_window"),
    )

  def unload(): Unit = unloadAll(loaded)

private object Kernels:
  val Remembering = Input("recurrent.cu")
  /** The operations of a looped model (`CudaLoop`), compiled at the backend's activation code width. */
  def looping(wide: Boolean): Input = Input("loop.cu", if wide then Map("WIDE_INPUT" -> "1") else Map.empty)
  val PoolDefines = Map("POOL_QUERIES" -> CudaKvOut.PoolQueries.toString)

  private def unloadAll(modules: Iterable[Driver#Module]): Unit =
    Closing.inOrder(modules.iterator.map(m => () => m.unload()).toSeq*)

  def apply(driver: Driver, exact: Boolean, kept: Kept, arena: DeviceMemory, stableBatching: Boolean = false, stacksEverywhere: Boolean = false, encoder: Boolean = false, scoreCap: Option[Float] = None, workspace: Option[DenseWorkspace] = None, entries: Option[DenseEntries] = None, groups: Option[Set[KernelRows.Added]] = None, situ: Option[scallama.backend.Activation.Situ] = None): Kernels =
    Closing.constructing { take =>
      val modules = take(mutable.ArrayBuffer.empty[driver.Module])(unloadAll)
      val kernels = new Kernels(driver, exact, kept, arena, stableBatching, stacksEverywhere, encoder, workspace, scoreCap, entries, groups, situ)(modules)
      entries.foreach(_.prepare(kernels))
      kernels
    }

  /** The cards whose compile target was said at the start: it is said once in a process. */
  private val Told = java.util.concurrent.ConcurrentHashMap.newKeySet[(Int, Int)]()

  /** The first of `forms` that `load` takes, with what it made of it; where it takes none,
    * the error it gave for the last.
    */
  def firstTaken[C, M](forms: Seq[C], split: Boolean = false)(load: C => M): (C, M) =
    forms.init.iterator.flatMap(form => KernelCode.fallback(split)(load(form)).map(form -> _)).nextOption().getOrElse(forms.last -> load(forms.last))

  /** Mathematical family of a singleton row. Both canonical layouts share one measured namespace. */
  enum Q4Singleton(val key: String):
    case Stock extends Q4Singleton("stock")
    case Wide extends Q4Singleton("16-bit inputs")
    case Canonical extends Q4Singleton("canonical")
    case Reference extends Q4Singleton("reference")

  export KernelRows.{FewNames, IntegerKernels, LaidColumns, MaxGridY, MaxRowsPerPass}
  export Q8Geometry.{Q8FastHeads, Q8FusedMostWidth, Q8HeadDims, Q8KeyHeadWidths, Q8PagedEntries, Q8PositionChunk, Q8Read, Reads, q8BlockHeads, q8FusedHead, q8KeyHeadChunk, q8MergeStripes, q8Slices}


  /** A kernel file's text, with what the files share in front of it. The files are found
    * where this class was: a backend may be opened on a thread that looks elsewhere.
    */
  export KernelCache.sourceOf

  /** How many blocks of `perBlock` hold `items`. */
  def blocks(items: Long, perBlock: Int): Int = Math.toIntExact((items + perBlock - 1) / perBlock)

  // These mirror the constants in kernels.cu.
  val Warp            = 32
  val RowsPerBlock    = 8
  private[cuda] val PairInputs = 2
  private[cuda] val PairOutputs = 4
  private[cuda] val PairWarps = 2
  inline val MaxBlockThreads = 1024
  /** How many weight rows the stacked Q4_K and Q6_K kernels take at once (I8_STACKED_ENTRY_POINTS in rows_stacked.cu). */
  val StackedRows: Seq[Int] = Seq(2, 4)
  val MaxReach        = 1024 // REACH_MAX in kernels.cu
  val MaxFrame        = 1024 // FRAME_MAX in spectrogram.cuh

  // And these the ones in tensor.cu: the weight rows of a block, and the numbers of input rows
  // a block can take.
  val TileRows                = 128
  val TileInputs: IArray[Int] = IArray(32, 64)

  /** The numbers of inputs a block of the kernels for laid-out inputs can take, and the
    * 32-bit words such a tile of `inputs` inputs has for every 128 columns (TILE_WORDS).
    */
  val LaidInputs: IArray[Int]   = IArray(32, 64, 96, 128)

  /** Widths of a head that the one-kernel attention of a batch is compiled for, and those it
    * has in its form for wide heads.
    */
  val BatchHeadWidths: Seq[Int] = Seq(64, 72, 80, 96, 128)
  val WideHeadWidths: Seq[Int]  = Seq(256, 512)
  def tileWords(inputs: Int): Int = 44 * inputs

  // And these the ones in recurrent.cu: the threads that hold a column of a head's matrix, and
  // how many values each of them can hold.
  val DeltaLanes                = 8
  val DeltaLaneValues: Seq[Int] = Seq(4, 8, 10, 12, 16, 32)

  /** The kernels of linear attention, the rule by the size of a head, and of LFM's convolution. */
  final case class DeltaKernels[K](window: K, rule: Map[Int, K])
  final case class RecurrentKernels[K](mix: K, ordinary: DeltaKernels[K], checking: DeltaKernels[K], chunked: Option[(K, K)], finish: K, shortConv: K, shortWindow: K)

  /** The tensor-core products of one format on laid-out inputs, by `LaidInputs`, and the
    * one for tiles of the most inputs that leaves out what its last tile does not have.
    */
  final case class Laid[K](byInputs: IArray[K], short: K):
    /** The kernel for `n` input rows and how many of them one of its blocks takes: as few
      * tiles as the largest size needs. If the rows shared out evenly fill tiles of some
      * size to the last group of 32, that size; else the largest with the last tile short.
      * (310 rows: three tiles of 128, of which the last has two groups of four, in 1.15 ms
      * where three full ones take 1.29; 280 rows: three tiles of 96.)
      */
    def forRows(n: Int): (K, Int) =
      require(n >= 1, s"laid kernel needs at least one row, got $n")
      val tiles = blocks(n, LaidInputs.last)
      val even  = Option(LaidInputs.indexWhere(_ >= blocks(n, tiles))).filter(_ >= 0).getOrElse(LaidInputs.length - 1)
      if tiles * (LaidInputs(even) / Warp) == blocks(n, Warp) then (byInputs(even), LaidInputs(even)) else (short, LaidInputs.last)

  /** How many tiles of eight input rows a warp of the kernels for a few rows can take, and
    * the most rows that makes in a pass.
    */
  val TileInputTiles: IArray[Int] = IArray(1, 2, 4)
  val MaxTileRows: Int            = KernelRows.FewInputs * TileInputTiles.last

  /** The tensor-core products of a few rows of one format, by `TileInputTiles`. */
  final case class FewRows[K](byTiles: IArray[K]):
    /** The kernel with the fewest tiles of inputs that hold `n` rows. */
    def forRows(n: Int): K =
      require(n >= 1 && n <= MaxTileRows, s"few-row kernel needs 1 to $MaxTileRows rows, got $n")
      byTiles(TileInputTiles.indexWhere(_ * KernelRows.FewInputs >= n))

  /** The tensor-core products of one format, by `TileInputs`. */
  final case class Tiled[K](byInputs: IArray[K]):
    /** The kernel for `n` input rows and how many of them one of its blocks takes: the
      * smallest tile that holds them all, or the largest.
      */
    def forRows(n: Int): (K, Int) =
      require(n >= 1, s"tiled kernel needs at least one row, got $n")
      val i = Option(TileInputs.indexWhere(_ >= n)).filter(_ >= 0).getOrElse(TileInputs.length - 1)
      (byInputs(i), TileInputs(i))

  /** @param perThread weights one thread of the kernel produces */
  final case class Decoder[K](kernel: K, perThread: Int)

  /** The one-kernel attention for heads of one width, and its form for rows that each
    * belong to another sequence.
    *
    * @param wide the form for wide heads: a warp has 8 positions of a head, not 16
    */
  final case class Fused[K](kernel: K, rows: K, wide: Boolean):
    /** Positions of a head that a warp has: a tile. */
    def tile: Int = if wide then 8 else scallama.backend.EncoderSpans.Tile

  /** An attention_once kernel and its forms for rows of different sequences with dense
    * caches. Each block serves `heads` query heads, and `share` blocks together
    * serve those of one key/value head.
    */
  final case class Once[K](kernel: K, rows: K, heads: Int, share: Int)

  /** @param group   query heads per block
    * @param eighths head size in units of 32
    */
  final case class OnceShape(group: Int, eighths: Int):
    def suffix: String = s"g${group}_e$eighths"

  object OnceShape:
    def forHeads(heads: Int, kvHeads: Int, headDim: Int): Option[OnceShape] =
      if kvHeads > 0 && heads > 0 && heads % kvHeads == 0 && headDim % Warp == 0 then sharing(heads / kvHeads, headDim / Warp)
      else None

    /** The largest shape for heads of this size whose blocks divide `group` query heads evenly. */
    def sharing(group: Int, eighths: Int): Option[OnceShape] =
      byWidth.get(eighths).flatMap(_.find(s => group % s.group == 0))

    private lazy val byWidth = OnceShapes.toVector.sortBy(s => -s.group).groupBy(_.eighths)

  /** The shapes the attention_once kernels are instantiated for. */
  val OnceShapes: Set[OnceShape] = Set(
    (1, 2), (2, 2), (3, 2), (4, 2), (1, 3), (2, 3), (3, 3), (4, 3),
    (1, 4), (2, 4), (3, 4), (4, 4), (5, 4), (1, 8), (2, 8), (4, 8), (1, 16), (2, 16), (4, 16),
  ).map(OnceShape(_, _))

  /** Warps per block of attention_once: ONCE_WARPS in attention_once.cuh. */
  val OnceWarps = 4
