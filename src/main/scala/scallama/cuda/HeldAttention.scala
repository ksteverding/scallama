package scallama.cuda

import scallama.backend.{Heads, HeldRows, OverRows, Span}
import scallama.cuda.CudaBackend.{DevBuf, DevWeight}
import java.lang.foreign.Arena

/** Attention on the card to keys and values the processor's cache holds (`Backend.overRows`):
  * how a split's streamed layers read a prompt. The layer projects on the card, and its
  * queries stay there; the processor keeps the keys and values, as it decodes from them, and
  * hands the card the rows a batch sees as it stores them. The card makes of them what it
  * attends to with the kernels it has for its own rows: float32 becomes float16, 8-bit
  * blocks are gathered as float16, and an exact backend takes float32 as it is.
  *
  * The copy lies in the block attention gathers the rows of an 8-bit cache into, and the
  * rows land in the block pages are gathered from. A split has both from its start, so the
  * card allocates nothing. The block holds the rows of one layer of one sequence. A batch
  * that follows a batch of the same sequence brings only its own rows: those before it are
  * there from the batch before (`CacheStorage.lodging`). Where two sequences are read
  * together, each batch brings the history of each anew.
  *
  * A layer with a window (Gemma 2 and 3) sees the last rows only, so a batch brings those its
  * first row sees and its own, `window - 1 + n` at most, to the start of the block, and
  * attends with its positions shifted by as many as lie before them, as the card does over
  * a ring of its own. Then the block holds no rows from the first on, and says so.
  *
  * @param caps whether the kernels cap scores as a model asks (`Backend.capsScoresAt`)
  * @param gain where a weight of gains lies on the card, nowhere if there is none
  */
private final class HeldAttention(driver: Driver, caches: CacheStorage, attention: Attention, exact: Boolean, caps: Option[Float] => Boolean,
    gain: Option[DevWeight] => DevPtr) extends OverRows[DevBuf, DevWeight]:
  import HeldAttention.{StagingBytes, aligned}
  import attention.kernels
  private val elem = if exact then 4L else 2L
  // Rows on their way to the card: the keys of a piece and then, from a multiple of 16, its values.
  private lazy val staging = Arena.ofAuto().allocate(StagingBytes, 64L)
  /** Rows that attended here, for tests and reports. */
  val attended = new java.util.concurrent.atomic.LongAdder

  def supports(shape: Heads, cap: Option[Float], packed: Boolean): Boolean =
    import shape.{headDim, heads, kvHeads, window}
    caps(cap) && !(exact && packed) && window > 0 && kvHeads > 0 && heads % kvHeads == 0 &&
      2 * aligned(kvHeads.toLong * headDim * 4) <= StagingBytes && attention.takes(shape, Span(0, 2, 0))

  def attend(q: DevBuf, rows: HeldRows, span: Span, shape: Heads, scale: Float, out: DevBuf, sinks: Option[DevWeight]): Unit =
    import shape.{headDim, heads, kvHeads, window}
    val end = span.pos0 + span.n
    require(span.causal && span.textEnd.isEmpty, s"attention to held rows is causal, not $span")
    require(rows.width == kvHeads * headDim && span.n > 0 && span.pos0 >= 0 && end <= rows.positions, s"$span of ${rows.positions} held rows ${rows.width} wide")
    require(!(exact && rows.packed) && 2 * aligned(rows.rowBytes) <= StagingBytes, "rows the card cannot take as they are stored")
    val row = rows.width * elem
    val lodging = caches.lodging(rows.of, rows.positions * row)
    // The first row the batch sees, which lies at the start of the block.
    val start = if window == Int.MaxValue then 0 else Math.max(0, span.pos0 - (window - 1))
    // What the block holds is good where this batch follows the one that left it there.
    val present = if start == 0 && lodging.rows == span.pos0 then lodging.rows else start
    val piece = Math.toIntExact((StagingBytes - 16) / (2 * rows.rowBytes))
    for first <- present until end by piece do
      val count = Math.min(piece, end - first)
      val into = (first - start).toLong * row
      val bytes = count * rows.rowBytes
      val values = aligned(bytes)
      rows.copy(first, count, staging.asSlice(0, bytes), staging.asSlice(values, bytes))
      val landing = caches.landing(StagingBytes)
      driver.upload(landing, staging.asSlice(0, values + bytes))
      for (from, to) <- Seq(landing -> lodging.keys, (landing + values) -> lodging.values) do
        if rows.packed then kernels.gatherQ8(from, to + into, rows.width, count)
        else if exact then driver.copy(to + into, from, bytes)
        else kernels.convert(kernels.toHalf, from, to + into, count.toLong * rows.width)
    caches.lodge(rows.of, lodging.keys, if start == 0 then end else 0)
    attended.add(span.n)
    val at = span.row0.toLong * heads * headDim
    // Scores are as wide as the rows a batch sees, in sizes a growing prompt asks for seldom.
    val reach = Math.min(rows.positions.toLong, CacheStorage.bucket(end - start)).toInt
    attention(shape, Attention.Call(q.ptr.floats(at), out.ptr.floats(at), lodging.keys, lodging.values, rows.width, reach, span.copy(pos0 = span.pos0 - start), heads, kvHeads,
      headDim, scale, window, sinks = gain(sinks)))

private object HeldAttention:
  /** The most rows on their way to the card at once, keys and values together, in bytes:
    * the host block they are copied into and the card block they land in.
    */
  val StagingBytes: Long = 8L << 20

  private def aligned(bytes: Long): Long = Math.ceilDiv(bytes, 16L) * 16L

  /** The block a copy of `positions` rows of `width` lies in (`DenseWorkspace`). */
  def bytes(width: Int, positions: Int, exact: Boolean): Long =
    CacheStorage.workspaceBytes(positions.toLong * width * (if exact then 4L else 2L))
