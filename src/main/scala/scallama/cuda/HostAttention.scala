package scallama.cuda

import scallama.backend.{Heads, ForeignRows, OverRows, Span}
import scallama.cuda.CudaBackend.{DevBuf, DevWeight}
import java.lang.foreign.Arena
import java.util.concurrent.atomic.LongAdder

/** Attention on the card to keys and values that the processor's cache holds
  * (`Backend.overRows`): how the streamed layers of a split read a prompt. The layer projects
  * on the card, and its queries stay there. The processor keeps the keys and values, decodes
  * from them, and hands the card the rows a batch sees as it stores them. The card turns them
  * into what it attends to with the kernels it has for its own rows: float32 becomes float16,
  * 8-bit blocks are gathered as float16, and an exact backend takes float32 as it is.
  *
  * The copy is kept in the block that attention gathers the rows of an 8-bit cache into.
  * The uploaded rows land in the block that pages are gathered from. A split has both blocks
  * from its start, so the card allocates nothing. The block holds the rows of one layer of
  * one sequence. A batch that follows a batch of the same sequence brings only its own rows,
  * because the earlier rows are still there from the batch before (`CacheStorage.rowCopy`).
  * When two sequences are read together, each batch brings the history of each one again.
  *
  * A layer with a window (Gemma 2 and 3) sees only the last rows. So a batch brings the rows
  * its first row sees and its own rows, `window - 1 + n` at most, to the start of the block.
  * It then attends with its positions shifted by the number of rows that lie before the batch,
  * as the card does over a ring of its own. Then the block does not hold the sequence from
  * its first row on, and says so.
  *
  * @param caps whether the kernels cap scores as a model asks (`Backend.capsScoresAt`)
  * @param gain where a gain weight lies on the card, or nowhere if there is none
  */
private final class HostAttention(driver: Driver, caches: CacheStorage, attention: Attention, exact: Boolean, caps: Option[Float] => Boolean,
    gain: Option[DevWeight] => DevPtr) extends OverRows[DevBuf, DevWeight]:
  import DenseWorkspace.aligned
  import HostAttention.StagingBytes
  import attention.kernels
  private val elem = if exact then 4L else 2L
  // Rows on their way to the card: the keys of a piece and then its values, from a 16-byte aligned offset.
  private lazy val staging = Arena.ofAuto().allocate(StagingBytes, 64L)
  /** Rows that attended here, for tests and reports. */
  val attended = new LongAdder

  def supports(shape: Heads, cap: Option[Float], packed: Boolean): Boolean =
    import shape.{headDim, heads, kvHeads, window}
    caps(cap) && !(exact && packed) && window > 0 && kvHeads > 0 && heads % kvHeads == 0 &&
      2 * aligned(kvHeads.toLong * headDim * 4) <= StagingBytes && attention.takes(shape, Span(0, 2, 0))

  def attend(q: DevBuf, rows: ForeignRows, span: Span, shape: Heads, scale: Float, out: DevBuf, sinks: Option[DevWeight]): Unit =
    import shape.{headDim, heads, kvHeads, window}
    val end = span.pos0 + span.n
    require(span.causal && span.textEnd.isEmpty, s"attention to held rows is causal, not $span")
    require(rows.width == kvHeads * headDim && span.n > 0 && span.pos0 >= 0 && end <= rows.positions, s"$span of ${rows.positions} held rows ${rows.width} wide")
    require(!(exact && rows.packed) && 2 * aligned(rows.rowBytes) <= StagingBytes, "rows the card cannot take as they are stored")
    val row = rows.width * elem
    val lodging = caches.rowCopy(rows.of, rows.positions * row)
    // The first row that the batch sees; it lies at the start of the block.
    val start = if window == Int.MaxValue then 0 else Math.max(0, span.pos0 - (window - 1))
    // What the block holds is still good when this batch follows the one that left it there.
    val present = if start == 0 && lodging.rows == span.pos0 then lodging.rows else start
    val piece = Math.toIntExact((StagingBytes - 16) / (2 * rows.rowBytes))
    for first <- present until end by piece do
      val count = Math.min(piece, end - first)
      val into = (first - start).toLong * row
      val bytes = count * rows.rowBytes
      val values = aligned(bytes)
      rows.copy(first, count, staging.asSlice(0, bytes), staging.asSlice(values, bytes))
      val landing = caches.rowStaging(StagingBytes)
      driver.upload(landing, staging.asSlice(0, values + bytes))
      for (from, to) <- Seq(landing -> lodging.keys, (landing + values) -> lodging.values) do
        if rows.packed then kernels.gatherQ8(from, to + into, rows.width, count)
        else if exact then driver.copy(to + into, from, bytes)
        else kernels.convert(kernels.toHalf, from, to + into, count.toLong * rows.width)
    caches.lodge(rows.of, lodging.keys, if start == 0 then end else 0)
    attended.add(span.n)
    val at = span.row0.toLong * heads * headDim
    // Scores are as wide as the rows the batch sees, in sizes that a growing prompt asks for seldom.
    val reach = Math.min(rows.positions.toLong, CacheStorage.bucket(end - start)).toInt
    attention(shape, Attention.Call(q.ptr.floats(at), out.ptr.floats(at), lodging.keys, lodging.values, rows.width, reach, span.copy(pos0 = span.pos0 - start), heads, kvHeads,
      headDim, scale, window, sinks = gain(sinks)))

private object HostAttention:
  /** The most bytes of rows on their way to the card at once, keys and values together. This is
    * the size of both the host block they are copied into and the card block they land in.
    */
  val StagingBytes: Long = 8L << 20

  /** The block that holds a copy of `positions` rows of `width` (`DenseWorkspace`). */
  def bytes(width: Int, positions: Int, exact: Boolean): Long =
    CacheStorage.workspaceBytes(positions.toLong * width * (if exact then 4L else 2L))
