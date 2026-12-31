package scallama.cuda

import scallama.Sizes
import scallama.backend.{KvCacheType, KvLayer}
import scala.collection.mutable

/** Only a split binds these operands. Products and attention run in order on the decoder stream.
  * A temporary decoded matrix, scores and slice results have disjoint lifetimes. A gathered cache
  * remains live throughout attention and has its own block.
  */
private[cuda] final class DenseWorkspace(arena: DeviceMemory, val blas: Boolean = true):
  import DenseWorkspace.*
  private val blocks = mutable.Map.empty[Operand, arena.Scratch]
  def apply(kind: Operand): DeviceMemory#Scratch = blocks.getOrElseUpdate(kind, arena.scratch(replace = true))
  def acquire(plan: Plan): Unit = plan.foreach((kind, bytes) => apply(kind)(bytes): Unit)

private[cuda] object DenseWorkspace:
  enum Operand:
    case Temporary, HalfInput, Quantized, Scales, Sums, Tiles, Joined, RawPages, Pointers, DenseRows, PagedRows, Top, Axes, DeltaMix, DeltaChunks, DeltaRows, DeltaShort
  import Operand.*
  type Plan = Map[Operand, Long]

  def combine(plans: Plan*): Plan = plans.iterator.flatMap(_.iterator).toVector.groupMapReduce(_._1)(_._2)(_.max(_))
  def bytes(plan: Plan, granule: Long): Long = DenseBudget.buffers(plan.values.toSeq, granule)
  def aligned(bytes: Long): Long = Sizes.aligned(bytes, 16L)

  def reads(layer: KvLayer, positions: Int, batch: Int, q8: Boolean, shared: Boolean, elem: Long): Plan =
    val width = layer.width.toLong
    val joined = if q8 then CacheStorage.workspaceBytes(width * (2L * layer.capacity).max(4L * batch))
      else if !shared && layer.capacity < positions then CacheStorage.ringBytes(layer.capacity, width * elem) else 0L
    val stride = if q8 then KvCacheType.q8RowBytes(layer.width) else width * elem
    Map(Joined -> joined, RawPages -> (if shared then CacheStorage.workspaceBytes(layer.capacity * stride) else 0L))

  /** Both fused launches reserve room for the largest slice count that their grid can use. A
    * prefill groups row tiles, while simultaneous decodes give each row its own blocks.
    */
  def fused(rows: Int, heads: Int, kvHeads: Int, dim: Int, wide: Boolean, tile: Int, warps: Int, processors: Int): Long =
    def bytes(n: Int, blocks: Int): Long =
      val slices = Attention.fusedSlices(wide, blocks, Int.MaxValue, processors)
      if slices == 1 then 0L else n.toLong * heads * (dim + 2) * 4 * slices
    val single = Attention.fusedBlock(wide, heads / kvHeads, warps, 1, heads, processors)
    (1 to rows).iterator.map { n =>
      val tiles = Math.ceilDiv(n, tile)
      val block = Attention.fusedBlock(wide, heads / kvHeads, warps, tiles, heads, processors)
      bytes(n, Math.ceilDiv(tiles, block.tiles) * (heads / block.share)).max(bytes(n, n * (heads / single.share)))
    }.max

  /** Scores are chunked unless one query row alone exceeds the score budget. */
  def attention(rows: Int, slots: Int, positions: Int, heads: Int, dim: Int, exact: Boolean, once: Boolean,
      blas: Boolean, fusedBytes: Long, q8Partials: Long): Plan =
    val stride = heads * positions.toLong * (if exact then Attention.ExactScoreBytes else 4L)
    val scores = (rows * stride).min(Attention.ScoreBudgetBytes.max(stride))
    val matrix = if exact then CacheStorage.bucket(scores) else if blas then aligned(scores) + scores / 2 else 0L
    val result = heads.toLong * (dim + 2) * 4
    val rowLaunch = rows.min(slots.max(Kernels.MaxRowsPerPass))
    val slices = if once then CacheStorage.bucket(rowLaunch * result * Math.min(Attention.OnceMaxSlices, Math.ceilDiv(positions, Attention.OnceShortestSlice))) else 0L
    val striped = if exact || once then 0L else rowLaunch * stride
    Map(Temporary -> Seq(matrix, slices, fusedBytes, striped, q8Partials).max,
      HalfInput -> (if !blas then 0L else 2L * rows * heads * dim), Pointers -> (if !blas then 0L else 48L * heads))
