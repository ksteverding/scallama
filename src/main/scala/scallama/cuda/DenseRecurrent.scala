package scallama.cuda

import scallama.Sizes.aligned
import scallama.backend.DeltaShape
import scallama.gguf.{GgufFile, TensorInfo}
import scallama.model.{Architecture, AttentionShape, CheckStates, GroupedValues, ModelConfig, PredictionLayer, Transformer}

/** Split linear attention keeps the original layer numbers on the card. The processor
  * only keeps the memories of the layers it runs.
  */
private[cuda] object DenseRecurrent:
  def enabled(c: ModelConfig): Boolean =
    c.architecture == Architecture.Qwen35 && c.delta.isDefined && c.experts.isEmpty && c.remembers

  /** Weights prepares one device table per rotary geometry and one for the axes, if any. */
  def rotations(c: ModelConfig, shapes: Seq[AttentionShape], page: Long): Long =
    val turns = shapes.map(_.copy(kvHeads = 0, window = 0, borrowed = None)).distinct
    DenseBudget.buffers(turns.map(a => 8L * (a.headDim / 2)) ++ c.ropeAxes.map(_.length * 4L), page)

  def widths(file: GgufFile, c: ModelConfig): Seq[Long] =
    if !enabled(c) then Nil else c.delta.toSeq.flatMap { d =>
      Seq[Long](d.mixedDim, d.valueDim, d.valueHeads.toLong * d.updates, d.valueHeads, d.valueDim) ++
        GroupedValues.permutation(file, c.delta).map(_.valueHeads.toLong)
    }

  // The live state, every checkpoint, and the new checkpoint before it replaces an old one.
  private def copies(slots: Int): Long = (Transformer.MaxMarks + 2L) * slots

  private def state(c: ModelConfig, page: Long): Long =
    DenseBudget.buffers(c.memory.get.devicePlanes(c.recurrent.count(identity)), page)

  def device(c: ModelConfig, slots: Int, page: Long): Long =
    if enabled(c) then Math.multiplyExact(state(c, page), copies(slots)) else 0L

  def host(c: ModelConfig, prefix: Int, slots: Int): Long =
    if !enabled(c) then 0L else
      val size = c.memory.get
      val layers = c.recurrent.take(prefix).count(identity)
      val bytes = Math.multiplyExact(4L * layers, size.matrices.toLong + size.window)
      Math.multiplyExact(bytes, copies(slots) + CheckStates.Places)

  /** CpuDelta reads the convolution taps as floats and works on one row at a time. */
  def processor(c: ModelConfig, prefix: Int): Long =
    if !enabled(c) then 0L else
      val d = c.delta.get
      val layers = c.recurrent.take(prefix).count(identity)
      if layers == 0 then 0L else 4L * (layers.toLong * d.kernel * d.mixedDim + d.mixedDim + d.valueHeadDim)

  final case class Scratch(mixed: Long, chunks: Long, allRows: Long, shortRows: Long):
    import DenseWorkspace.Operand.*
    def plan: DenseWorkspace.Plan =
      Map(DeltaMix -> mixed, DeltaChunks -> chunks, DeltaRows -> allRows, DeltaShort -> shortRows).filter(_._2 > 0)

  /** The two half-precision matrices, triangular matrix and decays of one strip
    * (`Recurrent.deltaChunked`). The last strip can end inside a chunk.
    */
  private def strip(d: DeltaShape, batch: Int): Long =
    import Recurrent.{ChunkBudgetBytes, ChunkDecayBytes, DeltaChunk}
    val wu = 2L * DeltaChunk * d.headDim
    val a = 2L * DeltaChunk * DeltaChunk
    val perChunk = d.valueHeads * (2 * wu + a + ChunkDecayBytes)
    val limit = (ChunkBudgetBytes / perChunk).max(1L)
    val units = d.valueHeads * limit.min(Math.ceilDiv(batch, DeltaChunk).toLong)
    2 * aligned(units * wu, 256L) + aligned(units * a, 256L) + aligned(units * ChunkDecayBytes, 256L)

  def scratch(c: ModelConfig, batch: Int, slots: Int, exact: Boolean): Scratch =
    if !enabled(c) then Scratch(0, 0, 0, 0) else
      val d = c.delta.get
      val chunked = !exact && d.headDim == Recurrent.ChunkHeadDim && batch >= Recurrent.DeltaChunk
      val rows = CacheStorage.bucket(slots.max(CheckStates.Rows).min(batch)) * 4 * 8
      val short = if chunked && slots > 1 && batch > Recurrent.DeltaChunk then rows else 0L
      Scratch(4L * batch * d.mixedDim, if chunked then strip(d, batch) else 0L, rows, short)

  /** A single prediction layer follows one sequence at a time. Its buffers and weights can
    * be given back together, so even the small weights each take a separate allocation.
    */
  final class Head(file: GgufFile, c: ModelConfig, val shape: AttentionShape, page: Long):
    import PredictionLayer.Rows
    val tensors = file.tensors.valuesIterator.filter(_.name.startsWith(s"blk.${c.layers}.")).toVector
    private val norm = file.tensorOpt("output_norm.weight").getOrElse(file.tensor("token_embd_norm.weight"))
    val heap: Long = 4L * (Rows * (c.dim + 1L) + c.vocabSize)

    def fixed(device: TensorInfo => Long): Long =
      // PredictionBlock converts these gains to float32 at load.
      val gains = Set("enorm", "hnorm", "shared_head_norm").map(name => s"blk.${c.layers}.nextn.$name.weight")
      val weights = DenseBudget.separate((tensors :+ norm).map(t => if gains(t.name) then 4L * t.elems else device(t)), page)
      val q = c.heads.toLong * shape.headDim
      val kv = shape.kvHeads.toLong * shape.headDim
      val layer = Seq[Long](c.dim, q, kv, kv, q, c.ffnDim, c.ffnDim, 2 * q, q)
      val batch = layer ++ Seq(2L * c.dim, c.dim.toLong, c.dim.toLong)
      val floats = batch.map(_ * Rows) ++ Seq(1L, c.dim.toLong, c.vocabSize.toLong)
      weights + DenseBudget.buffers(floats.map(4L * _), page) + CheckStates.Places * state(c, page)

    def cache(n: Int, rowBytes: Int => Long): Long =
      val ring = PredictionLayer.layout(n, shape).layers.head
      2L * aligned(rowBytes(ring.width) * ring.capacity, page)
