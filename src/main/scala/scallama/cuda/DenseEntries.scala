package scallama.cuda

import scallama.cuda.AttentionPlan.Way
import scallama.cuda.KernelCache.Input
import scallama.gguf.GgmlType
import scallama.model.{Architecture, DenseRequest, DeviceNeeds, ModelConfig}

/** Cache layouts and attention shapes known before the decoder starts. A draft
  * can have its own head dimensions but never shares the target's pages.
  */
private final class DenseEntries(request: DenseRequest, packed: Boolean, attention: Option[Way], gather: Boolean,
    preparation: Option[PagedAttention.Preparation]):
  import DenseEntries.*

  // This model amplifies 8-bit input rounding across its 48 layers. Only
  // select the wider layout when every quantized matrix has a reader.
  val wide: Boolean =
    val m = request.config
    m.architecture == Architecture.Gemma4 && m.dim == 3840 && m.layers == 48 && m.experts.isEmpty &&
      request.file.tensors.valuesIterator.forall(t => accepts(t.tpe))

  private def shapes(model: ModelConfig) =
    model.attention.iterator.filter(a => a.borrowed.isEmpty && a.kvHeads > 0 && model.heads % a.kvHeads == 0)
      .map(a => (model.heads, a.kvHeads, a.headDim)).toSeq.distinct

  // Gemma 4 with routed experts adds 16-bit Q5_K and Q8_0 readers (including
  // down matrices rewritten to Q8_0 by `RewrittenDown`). Kept separate from
  // Qwen4 and dense Gemma 4 12B until those mixes are measured on real models.
  val wideGemma4Experts: Boolean =
    val m = request.config
    m.architecture == Architecture.Gemma4 && m.experts.isDefined && request.draft.isEmpty &&
      request.file.tensors.valuesIterator.forall { t =>
        if t.shape.length == 3 then
          val down = t.name.endsWith("ffn_down_exps.weight")
          val effective =
            if down && DeviceNeeds.rewrittenDown(t.tpe, request.file.tensors.contains(t.name.stripSuffix("weight") + "scale")) then GgmlType.Q8_0
            else t.tpe
          KernelRows.ExtendedWideExpertFormats.contains(effective)
        else t.name == "per_layer_token_embd.weight" || acceptsExtended(t.tpe)
      }

  // The dense blocks and shared expert use ordinary rows. Only the 3-D
  // expert stacks need both routed and grouped readers. Qwen4's n-gram
  // table is a lookup, never a matrix product.
  private def missingReader =
    request.file.tensors.valuesIterator.find { t =>
      if t.shape.length == 3 then !KernelRows.groupedSingleton(t.tpe)
      else if request.config.architecture == Architecture.Qwen4 && t.name == "per_layer_token_embd.weight" then false
      else !accepts(t.tpe)
    }

  // Only fast kernels ask for this layout. Flint can change even a clear
  // first choice at eight bits, so never silently narrow it for a draft
  // (which shares the target's kernels) or an unsupported weight.
  lazy val wideExperts: Boolean =
    val m = request.config
    m.architecture match
      case Architecture.Flint if m.experts.isDefined =>
        require(request.draft.isEmpty, scallama.LoadParts.FlintDraft)
        missingReader.foreach { t =>
          throw IllegalArgumentException(s"Fast CUDA has no Flint 16-bit input reader for ${t.name} (${t.tpe}). Use --exact or --backend cpu.")
        }
        true
      case Architecture.Qwen4 => m.experts.isDefined && request.draft.isEmpty && missingReader.isEmpty
      case _ => wideGemma4Experts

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
      pages ++ Seq(Input("kv_q8.cu")) ++ Option.when(merge)(Input("kv_q8_paged.cu")) ++ readers
    else if request.sharing && !gather then
      val batch = async && (!attention.contains(Way.Rows) || request.media || request.imageRows > 0) &&
        target.exists((_, _, dim) => Kernels.BatchHeadWidths.contains(dim) || Kernels.WideHeadWidths.contains(dim))
      val once = !attention.contains(Way.Products) && target.exists((h, kv, d) => Kernels.OnceShape.forHeads(h, kv, d).isDefined)
      pages ++ Option.when(once)(Input("attention_paged.cu")) ++ Option.when(batch)(Input("attention.cu", PagedRows))
    else pages

  /** Query Q8 occupancy at load. A paged reader may need a second build to
    * match its contiguous entry. Split plans need all available entry points
    * resident before the device memory budget is sampled.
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
        if request.sharing then { val _ = k.q8PagedMerge }
      for (heads, kv, dim) <- all do
        val _ = k.attentionOnce(heads, kv, dim)

private object DenseEntries:
  def accepts(tpe: GgmlType): Boolean = tpe.blockElems == 1 || KernelRows.WideFormats.contains(tpe)
  def acceptsExtended(tpe: GgmlType): Boolean = tpe.blockElems == 1 || KernelRows.ExtendedWideFormats.contains(tpe)

  val PagedRows = Map("PAGED_ROWS" -> "1")
  def q8(width: Int, group: Int): Map[String, String] = Map("Q8_WIDTH" -> width.toString, "Q8_HEADS" -> group.toString)
