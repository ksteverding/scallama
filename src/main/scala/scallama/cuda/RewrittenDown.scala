package scallama.cuda

import java.lang.foreign.{MemorySegment, ValueLayout}
import java.nio.ByteOrder.LITTLE_ENDIAN
import scallama.backend.HostMemory
import scallama.loop
import scallama.gguf.{Dequant, GgmlType, Recode, TensorInfo}

/** The down matrices of a layer's experts where the card cannot take them as the file has
  * them: in a format its kernels do not read, or each with a factor of what it puts out
  * (Gemma 4 26B's are Q5_1, with such a factor). Each expert's is written anew as Q8_0, the
  * factor in it, when its slot is filled (`DevExperts.copyTo`), until `KeptDown` has written
  * them all to the host's memory where that has room.
  *
  * Q8_0 has a scale per block of 32 and no offset, so Q5_1's `d·q + m` is rounded once more:
  * each value by at most 1/254 of the largest in its block, a fraction of Q5_1's own step.
  */
private[cuda] final class RewrittenDown(source: TensorInfo, factors: Option[IArray[Float]], assembly: Option[scallama.cpu.ExpertTeam] = None):
  private val count = source.shape(0)
  private val elems = Math.toIntExact(source.elems / count)
  require(factors.forall(_.length == count), s"${source.name}: one factor per expert")

  /** What the card holds: the source's shape in Q8_0. Its memory is not the matrices: they are
    * made by `copy`.
    */
  val tensor: TensorInfo = TensorInfo(source.name, source.shape, GgmlType.Q8_0, MemorySegment.NULL)

  // Each worker reuses its own tile. The layer lock protects concurrent uploads.
  // Both source and destination have whole blocks in a tile. Only its edges may need
  // copying in part, including a cut through the two bytes of a scale.
  private val tile = elems.min(4096)
  private val bytes = GgmlType.Q8_0.byteSize(tile)
  require(tile > 0 && elems % source.tpe.blockElems == 0 && elems % 32 == 0)
  private val scaled = source.tpe == GgmlType.Q8_0
  private val scratch = bytes + (if scaled then 4L * 32 else 4L * tile + source.tpe.blockElems)
  private val foreground = Thread.currentThread()
  private val team =
    val room = HostMemory.kvRoom()
    require(room(scratch), s"${source.name}: insufficient host memory for $scratch bytes of expert rewrite scratch")
    assembly.filter(workers => room(workers.size * scratch))
  private val width = team.fold(1)(_.size)

  private final class Tile:
    private val values = new Array[Float](if scaled then 32 else tile)
    private val levels = new Array[Byte](if scaled then 0 else source.tpe.blockElems)
    private val out = MemorySegment.ofArray(new Array[Byte](bytes.toInt))

    // The signed levels (including -128) survive even a scale rounding to zero.
    private val half = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(LITTLE_ENDIAN)
    private def rescale(start: Long, n: Int, factor: Float): Unit =
      val from = GgmlType.Q8_0.byteSize(start)
      MemorySegment.copy(source.data, from, out, 0L, GgmlType.Q8_0.byteSize(n))
      loop(n / 32) { block =>
        val at = block.toLong * GgmlType.Q8_0.blockBytes
        val product = java.lang.Float.float16ToFloat(out.get(half, at)) * factor
        if Math.abs(product) <= 65504f then out.set(half, at, java.lang.Float.floatToFloat16(product))
        else
          // A smaller level may still fit after normalizing the block to its peak.
          Dequant.blocks(source, start + block * 32, 32, values, 0, levels)
          Recode.eightBit(values, 32, factor, out, at)
      }

    def write(e: Int, offset: Long, dst: MemorySegment, at: Long, length: Long): Unit =
      val factor = factors match
        case Some(scales) => scales(e)
        case None => 1f
      val first = (offset / bytes).toInt
      val end = offset + length
      loop(Math.ceilDiv(end, bytes).toInt - first) { i =>
        val start = (first + i) * tile
        val n = tile.min(elems - start)
        val position = e.toLong * elems + start
        if scaled then rescale(position, n, factor)
        else
          Dequant.blocks(source, position, n, values, 0, levels)
          Recode.eightBit(values, n, factor, out)
        val from = (first + i) * bytes
        val lo = from.max(offset)
        MemorySegment.copy(out, lo - from, dst, at + (lo - offset), end.min(from + bytes) - lo)
      }

  private val tiles = Array.fill(width)(Tile())
  private val extent = GgmlType.Q8_0.byteSize(elems.toLong)

  // Background copies stay on their own thread so a promotion cannot hold
  // the team while the model thread needs it for another layer.
  // Dispatch only whole matrices. The team joins even on failure, before the
  // destination can be unpinned or the next caller can reuse the job.
  private object Whole extends java.util.function.IntConsumer:
    private var expert = 0
    private var target = MemorySegment.NULL
    private var base = 0L
    def write(workers: scallama.cpu.ExpertTeam, e: Int, dst: MemorySegment, at: Long): Unit =
      expert = e
      target = dst
      base = at
      try workers.run(this)
      finally target = MemorySegment.NULL

    def accept(id: Int): Unit =
      def boundary(i: Int) = (Math.ceilDiv(elems, tile).toLong * i / width * bytes).min(extent)
      val start = boundary(id)
      tiles(id).write(expert, start, target, base + start, boundary(id + 1) - start)

  def copy(e: Int, offset: Long, dst: MemorySegment, at: Long, length: Long): Unit = synchronized {
    team match
      case Some(workers) if length == extent && Thread.currentThread() == foreground && workers.canAccess(dst) && workers.canAccess(source.data) =>
        Whole.write(workers, e, dst, at)
      case _ => tiles(0).write(e, offset, dst, at, length)
  }

  /** Writes whole matrices for one thread, beside others that do the same: expert, memory, and where in it. */
  def writer(): (Int, MemorySegment, Long) => Unit =
    val own = Tile()
    (e, dst, at) => own.write(e, 0L, dst, at, extent)

  /** Brings the file's pages of expert `e` into memory, as for a matrix the card reads as stored. */
  def load(e: Int): Unit =
    if source.data.isMapped then source.data.asSlice(e.toLong * source.tpe.byteSize(elems.toLong), source.tpe.byteSize(elems.toLong)).load()

private[cuda] object RewrittenDown:
  /** Whether the down matrices of `t` have to be written anew to be read on the card. */
  def needed(t: TensorInfo, factors: Option[IArray[Float]]): Boolean = scallama.model.DeviceNeeds.rewrittenDown(t.tpe, factors.isDefined)
