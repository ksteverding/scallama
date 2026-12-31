package scallama.cuda

import scallama.cuda.AttentionPlan.Way
import scallama.cuda.KernelCache.Input
import scallama.gguf.{GgmlType, GgufFile, TensorInfo}
import scallama.model.{Architecture, DenseRequest, DeviceNeeds, ModelConfig}

/** Cache layouts and attention shapes that are known before the decoder starts. A draft model can
  * have its own head dimensions, but it never shares the target's pages.
  */
private final class DenseEntries(request: DenseRequest, packed: Boolean, attention: Option[Way], gather: Boolean,
    preparation: Option[PagedAttention.Preparation]):
  import DenseEntries.*

  // The tensors that the card may multiply by. What the other tensors are stored in says nothing
  // about the card's products. A table of n-grams or of per-layer inputs is looked up on the host.
  // The prediction layer that some families have behind the model's own layers counts
  // among them where it may be loaded: for Qwen4 on request, and for a dense Qwen3.5. Published files
  // of Qwen3.5 with experts have Q4_0 experts in that layer, and NVFP4 files of Qwen4 have BF16
  // ones there, and neither format has a reader for 16-bit inputs.
  private val multiplied = request.file.tensors.values.filter(_.name match
    case "per_layer_token_embd.weight" => false
    case s"blk.$block.${_}"            => request.prediction || block.toIntOption.forall(_ < request.config.attention.length)
    case _                             => true)

  /** The format in which the card holds `t`: Q8_0 for down matrices that it writes anew
    * (`DownRewrite`), and for others what they are recoded to at load.
    */
  private def onCard(t: TensorInfo): GgmlType = onCard(request.file)(t)

  private def onCard(file: GgufFile)(t: TensorInfo): GgmlType =
    if DeviceNeeds.rewrittenDown(file)(t) then GgmlType.Q8_0 else DeviceNeeds.layerType(file)(t)

  // The dense blocks and shared expert use ordinary rows. Only the 3-D expert stacks need both
  // routed and grouped readers.
  private def missingReader(extended: Boolean) =
    multiplied.find { t =>
      if t.shape.length == 3 then !KernelRows.wideExpert(onCard(t), extended)
      else if extended then !acceptsExtended(onCard(t)) else !accepts(onCard(t))
    }

  // This model amplifies 8-bit input rounding across its 48 layers. Choose the wider layout only
  // when every quantized matrix has a reader.
  val wide: Boolean =
    val m = request.config
    m.architecture == Architecture.Gemma4 && m.dim == 3840 && m.layers == 48 && m.experts.isEmpty &&
      multiplied.forall(t => accepts(onCard(t)))

  private def shapes(model: ModelConfig) =
    model.attention.iterator.filter(a => a.borrowed.isEmpty && a.kvHeads > 0 && model.heads % a.kvHeads == 0)
      .map(a => (model.heads, a.kvHeads, a.headDim)).toSeq.distinct

  // Files of Gemma 4 and Qwen3.5 often mix Q5_K and Q8_0 into their experts. Gemma 4 also has
  // down matrices that the card writes anew as Q8_0. So these models, and LFM2.5 with
  // experts, also take the readers for those formats. Qwen4 takes them where a file needs them
  // (`extendedWide`). Dense Gemma 4 12B is kept separate until those mixes are measured on it.
  val extendedExperts: Boolean =
    val m = request.config
    Set(Architecture.Gemma4, Architecture.Qwen35Moe, Architecture.Lfm2Moe)(m.architecture) && m.experts.isDefined && request.draft.isEmpty &&
      missingReader(extended = true).isEmpty

  /** Whether experts are stored in Q4_0. The larger tile for it is compiled only then. */
  val plainExperts: Boolean = multiplied.exists(t => t.tpe == GgmlType.Q4_0 && t.shape.length == 3)

  /** The groups of formats that a matrix of the model, or of its draft, is stored in. */
  val added: Set[KernelRows.Added] =
    DenseEntries.added(multiplied ++ request.draft.toSeq.flatMap(_.tensors.values))

  // Only fast kernels ask for this layout. In Flint, 8-bit rounding can change even a clear first
  // choice, so never silently narrow this layout for a draft (which shares the target's kernels)
  // or for an unsupported weight.
  lazy val wideExperts: Boolean =
    val m = request.config
    m.architecture match
      case Architecture.Flint if m.experts.isDefined =>
        require(request.draft.isEmpty, scallama.LoadParts.FlintDraft)
        missingReader(extended = false).foreach { t =>
          throw IllegalArgumentException(s"Fast CUDA has no Flint 16-bit input reader for ${t.name} (${t.tpe}). Use --exact or --backend cpu.")
        }
        true
      case Architecture.Qwen4 => m.experts.isDefined && request.draft.isEmpty && missingReader(extended = true).isEmpty
      case _ => extendedExperts

  /** Whether the kernels for 16-bit inputs are those of all the formats that have them: for the
    * experts of Gemma 4, Qwen3.5 and LFM2.5, and for a Qwen4 file whose Q5_K matrices or Q8_0
    * experts the base set does not read.
    */
  lazy val extendedWide: Boolean =
    extendedExperts || (wideExperts && request.config.architecture == Architecture.Qwen4 && missingReader(extended = false).isDefined)

  private lazy val target = shapes(request.config)
  private lazy val all = (target ++ request.draft.toSeq.flatMap(f => shapes(ModelConfig.fromGguf(f)))).distinct
  private def directQ8 = packed && attention.forall(_ == Way.Rows)

  def modules(exact: Boolean, async: Boolean, keyHeads: Int => Boolean): Seq[Input] =
    val pages = Option.when(request.sharing)(Input("kv_pages.cu")).toSeq
    if exact then pages
    else if packed then
      val readers = if !directQ8 then Nil else all.collect {
        case (heads, kv, dim) if keyHeads(dim) => Input("kv_q8_heads.cu", q8(dim, Kernels.q8BlockHeads(heads / kv)))
      }
      val merge = directQ8 && request.sharing && !gather
      val wideBatch = Option.when(async && all.exists((_, _, dim) => dim == WideBatch.HeadDim))(Input("attention_q8.cu"))
      pages ++ Seq(Input("kv_q8.cu")) ++ wideBatch ++ Option.when(merge)(Input("kv_q8_paged.cu")) ++ readers
    else if request.sharing && !gather then
      val batch = async && (!attention.contains(Way.Rows) || request.media || request.imageRows > 0) &&
        target.exists((_, _, dim) => Kernels.BatchHeadWidths.contains(dim) || Kernels.WideHeadWidths.contains(dim))
      val once = !attention.contains(Way.Products) && target.exists((h, kv, d) => Kernels.OnceShape.forHeads(h, kv, d).isDefined)
      pages ++ Option.when(once)(Input("attention_paged.cu")) ++ Option.when(batch)(Input("attention.cu", PagedRows))
    else pages

  /** The kernel files for a prompt's embeddings, for the model's layers that remember, for its
    * loop, for its several residual streams, for its chosen blocks and for the FP32 products of
    * its experts, which `exact` and NemoChonk have. A start loads them with
    * the other files. When they were compiled only as a request first needed them, the files of
    * the chosen blocks held up the first long prompt, and a loop's files took memory that the
    * plan of the load had not seen.
    */
  def layers(exact: Boolean, wide: Boolean): Seq[Input] =
    val model = request.config
    val recurrent = Option.when(model.remembers)(if model.lightning.isDefined then CudaMamba.File else Kernels.Remembering)
    TableRows.File +: (recurrent.toSeq ++ model.looping.map(_ => Kernels.looping(wide)) ++ CudaStreams.inputs(model, wide) ++
      model.nemo.map(_ => NemoAttention.Source) ++
      (if exact || model.nemo.isDefined then pairs(request.file, multiplied) else Nil) ++
      request.draft.filter(_ => exact && !request.hostDraft).fold(Nil)(f => pairs(f, f.tensors.values))).distinct

  /** The files of the products for expert groups of one or two rows. A layer uses them only when
    * every one of its expert matrices has one.
    */
  private def pairs(file: GgufFile, matrices: Iterable[TensorInfo]): Seq[Input] =
    matrices.filter(_.shape.length == 3).groupMap(_.name.split('.').take(2).toSeq)(onCard(file)).values
      .filter(_.forall(KernelRows.PairFormats.contains)).flatten.toSeq.distinct.map(t => Input("expert_pairs.cu", KernelRows.PairFormats(t)))

  /** The files of the model's experts in float16, by format (`KernelRows.HalfFormats`). */
  def experts: Map[GgmlType, Input] =
    multiplied.filter(_.shape.length == 3).map(_.tpe).toSet
      .flatMap(t => KernelRows.HalfFormats.get(t).map(defines => t -> Input("experts.cu", defines))).toMap

  /** The attention kernels for a looped model's heads on a cache of halves, where kernels exist
    * for such heads (`LoopAttention`). A start loads them with the loop's other operations.
    */
  def loopAttention(async: Boolean): Seq[Input] =
    request.config.looping.toSeq.flatMap(shape => LoopAttention.Heads.of(shape.nHead, shape.nHeadKv, shape.headDim, shape.nRelative).map(_.input(async)))

  /** Ask the driver for Q8 occupancy at load. A paged reader may need a second build to match its
    * contiguous entry. A split plan needs every available entry point resident before the device
    * memory budget is sampled.
    */
  def prepare(k: Kernels): Unit =
    val split = k.workspace.isDefined
    if directQ8 || (packed && split) then
      for (heads, kv, dim) <- all if Kernels.Q8HeadDims(dim) do
        k.prepareQ8Read(heads, kv, dim, paged = request.sharing && (split || !gather) && target.contains((heads, kv, dim)))
    if split then
      // A staged layer can also read a processor cache of 8-bit blocks.
      if !k.exact then
        val _ = k.q8Gather
        val _ = k.q8PrepareQueries
      if request.sharing then
        val _ = k.pageGather
        val _ = k.attendBatchPaged
        if !k.exact && preparation.fold(request.batch > 2)(_ == PagedAttention.Preparation.Batched) then
          val _ = k.prepareQueriesPagedRows
          val _ = if packed then k.storeKvPagedQ8 else k.storeKvPagedRows
        for (heads, kv, dim) <- target; shape <- k.onceShape(heads, kv, dim) do
          val _ = k.attentionOncePaged(shape)
      if packed then
        val _ = k.storeKvFloat
        val _ = k.prepareQkvFloat
        val _ = k.q8Store
        val _ = k.q8StoreHeads
        val _ = k.q8PrepareQkv
        if !k.exact && k.driver.hasAsyncCopies && all.exists((_, _, dim) => dim == WideBatch.HeadDim) then
          val _ = k.wideBatch.q8k
        if request.sharing then { val _ = k.q8PagedMerge }
      for (heads, kv, dim) <- all do
        val _ = k.attentionOnce(heads, kv, dim)

private object DenseEntries:
  /** The groups of formats that at least one tensor in `tensors` is stored in. */
  def added(tensors: Iterable[TensorInfo]): Set[KernelRows.Added] =
    val stored = tensors.map(_.tpe).toSet
    KernelRows.Added.values.filter(_.formats.exists(stored)).toSet

  def accepts(tpe: GgmlType): Boolean = tpe.blockElems == 1 || KernelRows.WideFormats.contains(tpe) || KernelRows.AddedFormats(tpe)
  def acceptsExtended(tpe: GgmlType): Boolean = accepts(tpe) || KernelRows.ExtendedWideFormats.contains(tpe)

  val PagedRows = Map("PAGED_ROWS" -> "1")
  def q8(width: Int, group: Int): Map[String, String] = Map("Q8_WIDTH" -> width.toString, "Q8_HEADS" -> group.toString)
