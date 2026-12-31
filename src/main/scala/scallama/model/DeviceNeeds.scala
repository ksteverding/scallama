package scallama.model

import scallama.backend.{Footprint, RelativeHeads}
import scallama.gguf.{GgmlType, GgufFile, Recode, TensorInfo}
import scallama.vision.{ImageInput, PixtralInside, PixtralVision}
import scala.annotation.unroll

/** What a model needs of a device's memory at the least (`Footprint`), from its files alone.
  * It is known before anything is compiled or loaded for the model, so a model that cannot fit
  * is reported at once, not after its kernels have been compiled.
  */
object DeviceNeeds:
  /** @param gguf     the model
    * @param encoders the file of an image or sound encoder that is loaded next to it, if one is
    * @param config   what the model is
    * @param maxBatch the most rows of a pass; the scratch is sized for this number
    * @param context  the context a sequence should have
    * @param imageScratch bytes of permanent image work buffers known before loading
    * @param rowBytes bytes of keys (or of values) in a row of the cache this wide
    */
  def apply(gguf: GgufFile, encoders: Option[GgufFile], config: ModelConfig, maxBatch: Int, context: Int, rowBytes: Int => Long, @unroll imageScratch: Long = 0L): Footprint =
    // The attention indices include separate decision-head blocks and end before prediction blocks.
    val blocks = config.attention.indices.map(i => s"blk.$i.")
    val weights = weightBytes(gguf, encoders, config, blocks)
    val scratch = scratchSize(gguf, config, blocks, maxBatch)
    val layout = SessionCache.layout(config, maxBatch, scratch.maxPass)(Int.MaxValue)
    val cached = layout.layers.map(l => Footprint.Cached(if l.width == 0 then 0L else rowBytes(l.width), l.capacity))
    val live = config.lightning.map { shape =>
      val stage = shape.blocks.indices.collect {
        case i if shape.blocks(i) == LightningBlock.Experts =>
          Seq("up", "down").map(part => expertsOnDevice(gguf)(gguf.tensor(s"blk.$i.ffn_${part}_exps.weight"))).sum
      }.max
      Footprint.Recurrent(config.statePlanes(context), Transformer.MaxMarks, Footprint.ScratchReserve + stage, SessionCache.Small)
    }
    Footprint(weights, scratch.bytes + imageScratch, cached, context, recurrent = live)

  private def weightBytes(gguf: GgufFile, encoders: Option[GgufFile], config: ModelConfig, blocks: Seq[String]): Seq[Long] =
    val layers = gguf.tensors.values.filter(t => !t.name.contains("_exps") && blocks.exists(prefix => t.name.startsWith(prefix)))
    // The output layer, or the token embeddings where they serve as the output layer; otherwise those stay on the host.
    val output  = gguf.tensorOpt("output.weight").orElse(gguf.tensorOpt("token_embd.weight"))
    val norm    = gguf.tensorOpt("output_norm.weight").orElse(gguf.tensorOpt("token_embd_norm.weight"))
    val head    = config.nemo.map(_ => gguf.tensor("hc_head_read.weight"))
    val mixer   = config.streams.toSeq.flatMap(_ => Seq("norm", "down", "up").map(part => gguf.tensor(s"output_hc_$part.weight")))
    val towers = encoders.toSeq.flatMap { file =>
      // Pixtral keeps every weight in the format of its file. The row separator stays on the host.
      if ImageInput.kindOf(file).contains(PixtralVision.Kind) || file.tensors.contains(PixtralInside.Merger) then
        file.tensors.valuesIterator.filter(t => PixtralInside.owns(t.name) && t.name != PixtralVision.Break).map(onDevice)
      else file.tensors.valuesIterator.filter(t => t.name.startsWith("v.blk.") || t.name.startsWith("a.blk."))
        .map(t => Math.min(t.data.byteSize(), 2L * t.elems))
    }
    // LoopWeights supplies a zero bias once per physical layer that lacks one.
    val biases = config.looping.toSeq.flatMap { shape =>
      (0 until shape.nLayer).collect { case i if !gguf.tensors.contains(s"blk.$i.exp_probs_b.bias") => 4L * shape.nExpert }
    }
    (layers ++ output ++ norm ++ head ++ mixer).map(inLayerOnDevice(gguf)).toSeq ++ towers ++ biases

  private final case class Scratch(maxPass: Int, activations: Long, logits: Long):
    def bytes: Long = 4 * (activations + logits)

  private def scratchSize(gguf: GgufFile, config: ModelConfig, blocks: Seq[String], maxBatch: Int): Scratch =
    import config.*
    // The scratch holds the residual stream, what a sub-block puts out, queries, keys, values,
    // the attention output, and the gate and up results. A model of experts may also
    // have dense blocks, next to the expert blocks or in some layers, or a shared expert, which
    // takes the same scratch.
    val dense       = experts.isEmpty || config.sharedExpertWidth.isDefined || blocks.exists(prefix => gguf.tensors.contains(prefix + "ffn_gate.weight"))
    // Experts next to a dense block (Gemma 4 26B) or with a shared expert (Flint, Qwen3.5) write
    // their output into a third row of the model's width.
    val beside      = blocks.exists(prefix => gguf.tensors.contains(prefix + "ffn_gate_up_exps.weight"))
    val routed      = beside || config.sharedExpertWidth.isDefined
    // Queries that come with their gates, separate and side by side; linear attention or a convolution.
    val gated       = attention.indices.exists(i => gguf.tensorOpt(s"blk.$i.attn_q.weight").exists(_.rows == 2L * heads * attention(i).headDim))
    val mixers      = (if gated then 3L * qDim else 0L) + delta.fold(0L)(d => d.mixedDim + 2L * d.valueDim + 2L * d.valueHeads) + conv.fold(0L)(_ => 4L * dim)
    val rotation    = gguf.get[IArray[Int]]("prism.hadamard.sign_widths").flatMap(_.maxOption).getOrElse(0)
    val order       = GroupedValues.permutation(gguf, delta).fold(0)(_.valueHeads)
    val maxPass     = Transformer.passRows(config, maxBatch)
    // A looped model has its own scratch for a batch, state for the rows of a whole pass
    // (`Loop`), and the sums of its attention's slices.
    val looped      = looping.fold(0L)(shape => maxBatch * Loop.scratchRow(shape, dim) + maxPass * Loop.stateRow(shape, dim) + RelativeHeads.SlicedValues)
    val activations = (nemo, lightning) match
      case (Some(shape), _) => nano(config, shape, maxBatch, maxPass)
      case (_, Some(shape)) => lightningScratch(config, shape, maxBatch, maxPass)
      case _ => maxBatch.toLong * ((if routed then 3L else 2L) * dim + 2L * qDim + 2L * kvDim + (if dense then 2L * ffnDim else 0L) + mixers + rotation + order + streamed(gguf, config)) + looped
    val logits      = Transformer.MaxLogitRows.toLong * vocabSize
    // The rows of the last layer, whose streams are mixed for the output, and four placeholders of one value.
    val mixed       = streams.fold(0L)(_ => Transformer.MaxLogitRows.toLong * dim + 4L)
    Scratch(maxPass, activations + mixed, logits)

  /** Bytes that a pass of several batches keeps next to the scratch: the residual stream of its
    * other rows and of the current batch. A load that is short of memory gives them back. A model
    * of several streams takes such passes only where experts are missing.
    */
  private[scallama] def longPass(config: ModelConfig, maxBatch: Int): Long =
    val rows = Transformer.passRows(config, maxBatch).toLong
    if rows > maxBatch && config.streams.isEmpty && config.nemo.isEmpty && config.lightning.isEmpty then 4L * rows * config.dim else 0L

  /** LightningPass reuses the two Mamba buffers in the expert blocks and keeps the residual for
    * the entire pass. Latent models also keep one input and one output buffer at the latent width.
    * The experts' scores and products use the backend's scratch reserve.
    */
  private def lightningScratch(config: ModelConfig, shape: LightningConfig, batch: Int, pass: Int): Long =
    import config.{dim, qDim, kvDim}
    val shared = shape.mamba.projected.max(config.sharedExpertWidth.get).toLong + shape.mamba.inner.max(dim)
    val latent = shape.latent.fold(0L)(2L * _)
    val rows = batch.toLong * (dim + 2L * qDim + 2L * kvDim + shared + latent)
    val slice = if pass > batch then batch.toLong * dim else 1L
    rows + pass.toLong * dim + slice + Transformer.MaxLogitRows.toLong * dim + 1L

  /** Nano keeps three streams and the residual buffer for the whole pass from the start.
    * Attention and recurrence share the three projection buffers of `Layers`. Each recurrent
    * row has one query and three successive updates. Each update has its own key, value and rate.
    */
  private def nano(config: ModelConfig, shape: NemoConfig, batch: Int, pass: Int): Long =
    import config.{dim, qDim, kvDim}
    val delta = config.delta.get
    val index = config.indexer.get
    val projections = qDim.max(delta.keyDim).toLong + kvDim.max(delta.keyDim * delta.updates) + kvDim.max(delta.valueDim * delta.updates)
    val mixer = delta.mixedDim + 2L * delta.valueDim + (1L + delta.updates) * delta.valueHeads
    val selection = (1L + index.heads) * index.headDim + index.budget
    val feed = 2L * dim + index.heads.max(config.experts.get.count) + 2L * shape.latent + config.ffnDim
    val rows = batch.toLong * (dim + projections + qDim + mixer + selection + feed)
    // LayerPass takes a batch slice next to the residual. Inactive branches in Layers share one float.
    val slice = if pass > batch then batch.toLong * dim else 1L
    rows + 4L * pass * dim + slice + Transformer.MaxLogitRows.toLong * dim + 1L

  /** Values one row of a pass takes for the residual streams of Qwen4 (`Streams`), with the
    * shared expert that belongs to them, and for the indexer that chooses what its attention
    * reads (`Indexing`).
    */
  private def streamed(gguf: GgufFile, config: ModelConfig): Long =
    import config.{dim, indexer, ngrams, streams}
    val shared = gguf.tensors.values.filter(_.name.endsWith(".ffn_up_shexp.weight")).map(_.rows.toLong).maxOption.getOrElse(0L)
    streams.fold(0L)(s => (s.count + 2L + ngrams.size) * dim + 2L * shared + s.count + 1L) +
      indexer.fold(0L)(ix => (1L + ix.heads) * ix.headDim + ix.budget / ix.block)

  /** Formats that the CUDA weight loader can leave in their original representation. */
  val nativeFormats = Set(GgmlType.F32, GgmlType.F16, GgmlType.BF16, GgmlType.MXFP4, GgmlType.NVFP4,
    GgmlType.Q4_0, GgmlType.Q8_0, GgmlType.Q2_0, GgmlType.IQ4_NL, GgmlType.IQ4_XS, GgmlType.IQ3_S,
    GgmlType.IQ3_XXS, GgmlType.IQ2_XXS, GgmlType.IQ2_XS, GgmlType.IQ2_S, GgmlType.IQ1_M,
    GgmlType.Q2_K, GgmlType.Q3_K, GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K)

  /** The formats that the card can hold `t` in, where it has products for the formats `products`.
    * Its kernels read a vector (a gain, a bias, taps) as floats, so a vector is always F32.
    */
  def readable(t: TensorInfo, products: GgmlType => Boolean = nativeFormats): GgmlType => Boolean =
    if t.shape.length == 1 then _ == GgmlType.F32 else products

  def onDevice(t: TensorInfo): Long = Recode.storedType(t.tpe, readable(t)).byteSize(t.elems)

  /** The format in which the card holds `t` of `gguf`, which is no matrix of an expert. A router next
    * to a fused gate and up tensor (Gemma 4) has the factors of its input folded in at load. The
    * card holds it as F32 whatever format the file stores it in (`Weights`). `NemoWeights` and
    * `StreamWeights` also have some matrices loaded as F32. The gate of a shared expert is a vector in
    * the file, and is multiplied as a matrix of one row.
    */
  def layerType(gguf: GgufFile)(t: TensorInfo): GgmlType =
    val router = "ffn_gate_inp.weight"
    val folded = t.name.endsWith("." + router) && gguf.tensors.contains(t.name.stripSuffix(router) + "ffn_gate_up_exps.weight")
    val nemo = gguf.get[String]("general.architecture").contains(Architecture.NemoChonk.id) && NemoWeights.floats(t)
    if folded || nemo || StreamWeights.floats(t) then GgmlType.F32
    else Recode.storedType(t.tpe, readable(if t.name.endsWith(".ffn_gate_inp_shexp.weight") then t.asRow else t))

  def inLayerOnDevice(gguf: GgufFile)(t: TensorInfo): Long = layerType(gguf)(t).byteSize(t.elems)

  /** Whether the card writes the down matrices of experts of format `tpe` anew as Q8_0, expert
    * by expert (`cuda.DownRewrite`). It does this where its kernels do not read the format, or
    * where each matrix has a factor of what it puts out (`scaled`), which goes into the Q8_0
    * blocks. An expert slot holds the matrix as stored first, so it takes the larger of the two.
    */
  def rewrittenDown(tpe: GgmlType, scaled: Boolean): Boolean = !nativeFormats(tpe) || scaled

  /** Whether `t` in `gguf` holds down matrices of experts that the card writes anew. */
  def rewrittenDown(gguf: GgufFile)(t: TensorInfo): Boolean =
    t.name.endsWith("ffn_down_exps.weight") && rewrittenDown(t.tpe, gguf.tensors.contains(t.name.stripSuffix("weight") + "scale"))

  /** `onDevice` of a tensor of experts in `gguf`, its down matrices as `rewrittenDown` says. */
  def expertsOnDevice(gguf: GgufFile)(t: TensorInfo): Long =
    if rewrittenDown(gguf)(t) then GgmlType.Q8_0.byteSize(t.elems).max(t.tpe.byteSize(t.elems)) else onDevice(t)
