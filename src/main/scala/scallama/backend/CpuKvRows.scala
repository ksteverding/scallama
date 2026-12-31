package scallama.backend

import scallama.backend.CpuBackend.Kv
import java.lang.foreign.{MemorySegment, ValueLayout}

/** Rows of a layer of the CPU backend's KV cache as they are stored, for a device that
  * attends to them (`ForeignRows`): float32, or the 8-bit blocks of a Q8 cache. The device turns
  * them into what it attends to, just as it does with its own rows, so nothing is computed here.
  */
private[scallama] object CpuKvRows:
  private final case class Piece(block: Kv, skip: Int, slot: Int, rows: Int)
  private val ParallelFrom = 16

  /** Bytes of a row of `layer` as `copy` writes it. */
  def rowBytes(cache: Kv, layer: Int, packed: Boolean): Long =
    val width = cache.layout.layers(layer).width
    if packed then KvCacheType.q8RowBytes(width) else width * 4L

  /** Copies rows `first` until `first + count` of `layer`, row after row, with keys into
    * `keys` and values into `values`. For a long range, the pages are copied in parallel on
    * all cores.
    */
  def copy(cache: Kv, layer: Int, first: Int, count: Int, keys: MemorySegment, values: MemorySegment): Unit =
    val storage = cache.layout.layers(layer)
    val width   = storage.width
    val pieces  = Vector.newBuilder[Piece]
    CpuPagedKv.pieces(cache, storage, Span(0, count, first))((block, skip, slot, rows) => pieces += Piece(block, skip, slot, rows))
    val parts = pieces.result()
    val row   = parts.headOption.fold(0L)(p => rowBytes(cache, layer, p.block.packed.nonEmpty))
    require(keys.byteSize() >= count * row && values.byteSize() >= count * row, s"$count rows of $width need ${count * row} bytes a plane")
    def one(i: Int): Unit =
      val Piece(block, skip, slot, rows) = parts(i)
      block.packed match
        case None =>
          MemorySegment.copy(block.k(layer), slot * width, keys, ValueLayout.JAVA_FLOAT_UNALIGNED, skip * row, rows * width)
          MemorySegment.copy(block.v(layer), slot * width, values, ValueLayout.JAVA_FLOAT_UNALIGNED, skip * row, rows * width)
        case Some(packed) =>
          val (from, bytes) = (Math.toIntExact(slot * row), Math.toIntExact(rows * row))
          MemorySegment.copy(packed.k(layer), from, keys, ValueLayout.JAVA_BYTE, skip * row, bytes)
          MemorySegment.copy(packed.v(layer), from, values, ValueLayout.JAVA_BYTE, skip * row, bytes)
    // A few pages are faster to copy directly than to wake the other cores for them.
    if parts.sizeIs > ParallelFrom then CpuBackend.parallel(parts.size)(one) else parts.indices.foreach(one)
