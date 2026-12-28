package scallama.backend

import java.lang.foreign.MemorySegment
import scallama.backend.CpuBackend.Kv
import scallama.backend.StateParking.{Rows, Shape}

/** A parked NemoChonk prefix holds the stored keys and values, including any Q8 scales, and
  * one index key per position for each layer that has an index. Its last partial page is
  * stored together with the recurrent state.
  */
private[backend] final class NemoParking(shape: Shape, format: KvCacheType, requested: Option[Long]) extends StateParking[Kv, DeltaMemory]:
  import KvPages.BlockSize
  require(shape.blocks.forall(_.rows == 1), "NemoChonk indexes individual tokens")
  type Page = MemorySegment
  private def stride(width: Int): Long = if format == KvCacheType.Q8 then KvCacheType.q8RowBytes(width) else width * 4L
  private val rowBytes = 2 * shape.widths.map(stride).sum + shape.blocks.fold(0L)(b => 4L * b.layers * b.dim)
  private val stateBytes = 4L * (shape.remembering * (shape.state.matrices.toLong + shape.state.window) + shape.state.history)
  val pageBytes: Long = Math.multiplyExact(BlockSize.toLong, rowBytes)
  val budget: Long = requested.getOrElse(HeapMemory.live.headroom)
  def pages(position: Int): Int = Math.toIntExact(Math.ceilDiv(stateBytes + position % BlockSize * rowBytes, pageBytes))
  def allocate(): Option[Page] =
    Option.when(HostMemory.kvRoom()(pageBytes))(MemorySegment.ofArray(new Array[Byte](Math.toIntExact(pageBytes))))
  def free(page: Page): Unit = ()
  def short: Long = (pageBytes - HeapMemory.live.headroom).max(0L)
  def finish(): Unit = ()

  private def rows(of: Rows[Kv, DeltaMemory], first: Int, count: Int): Seq[MemorySegment] =
    val cache = of.cache
    def slice(plane: MemorySegment, bytes: Long) = plane.asSlice(first * bytes, count * bytes)
    val kv = for
      (width, l) <- shape.widths.zipWithIndex if width > 0
      plane <- cache.packed match
        case Some(p) => Seq(MemorySegment.ofArray(p.k(l)), MemorySegment.ofArray(p.v(l)))
        case None => Seq(MemorySegment.ofArray(cache.k(l)), MemorySegment.ofArray(cache.v(l)))
    yield slice(plane, stride(width))
    kv ++ shape.blocks.toSeq.flatMap(b => of.index.get.inputs.toSeq.map(keys => slice(MemorySegment.ofArray(keys), 4L * b.dim)))

  private def tail(of: Rows[Kv, DeltaMemory], state: DeltaMemory, position: Int): Seq[MemorySegment] =
    val count = position % BlockSize
    rows(of, position - count, count) ++ state.planes.map(p => MemorySegment.ofArray(p))

  /** Lay the planes out consecutively. A matrix can span many pages. */
  private def copy(planes: Seq[MemorySegment], pages: IndexedSeq[Page], saving: Boolean): Unit =
    val starts = planes.scanLeft(0L)((at, p) => at + p.byteSize())
    require(Math.ceilDiv(starts.last, pageBytes) == pages.length, "wrong number of pages for a parked prefix")
    for
      (plane, start) <- planes.zip(starts) if plane.byteSize() > 0
      end = start + plane.byteSize()
      p <- (start / pageBytes).toInt until Math.ceilDiv(end, pageBytes).toInt
    do
      val from = start.max(p * pageBytes)
      val n = end.min((p + 1) * pageBytes) - from
      val live = plane.asSlice(from - start, n)
      val saved = pages(p).asSlice(from - p * pageBytes, n)
      if saving then saved.copyFrom(live) else live.copyFrom(saved)

  def out(of: Rows[Kv, DeltaMemory], page: Int, to: Page): Unit =
    copy(rows(of, page * BlockSize, BlockSize), IndexedSeq(to), saving = true)
  def in(of: Rows[Kv, DeltaMemory], page: Int, from: Page): Unit =
    copy(rows(of, page * BlockSize, BlockSize), IndexedSeq(from), saving = false)
  def out(of: Rows[Kv, DeltaMemory], state: DeltaMemory, position: Int, to: IndexedSeq[Page]): Unit =
    copy(tail(of, state, position), to, saving = true)
  def in(of: Rows[Kv, DeltaMemory], state: DeltaMemory, position: Int, from: IndexedSeq[Page]): Unit =
    copy(tail(of, state, position), from, saving = false)
