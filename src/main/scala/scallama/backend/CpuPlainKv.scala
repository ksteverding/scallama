package scallama.backend

import scallama.Sizes
import scallama.loop
import scallama.backend.CpuBackend.Kv
import java.lang.reflect.Array as ReflectArray
import java.util.Arrays
import scala.annotation.tailrec

/** Replaces or compacts the planes owned by a plain CPU cache. */
private[backend] object CpuPlainKv:
  /** What came of one layout for a larger cache. */
  private enum Attempt:
    case Made(cache: GrownKv[Kv])
    /** The memory check refused it, or an array cannot be that long. */
    case NoRoom
    /** The memory check allowed it, and the heap refused it. */
    case HeapFull(error: OutOfMemoryError)

  def grow(cache: Kv, wanted: Seq[KvLayout], rows: Int, allocate: KvLayout => Kv, bytes: KvLayout => Long): GrownKv[Kv] =
    require(cache.paging.isEmpty && wanted.nonEmpty, "only a plain cache grows")
    cache.layout.checkRange(0, rows)
    val room = HostMemory.kvRoom()
    def tryLayout(layout: KvLayout): Attempt =
      require(layout.layers.size == cache.layout.layers.size, "a growing cache keeps the same layers")
      val kept = layout.layers.zip(cache.layout.layers).map((now, old) => KvLayout.kept(old, now, rows))
      val addressable = layout.layers.forall(l => cache.rowUnits(l.width).toLong * l.capacity <= Int.MaxValue)
      if !addressable || !room(bytes(layout)) then Attempt.NoRoom
      else
        try
          val grown = allocate(layout)
          for (layer, l) <- layout.layers.zipWithIndex do
            val units = kept(l) * cache.rowUnits(layer.width)
            for (from, to) <- cache.stored(l).zip(grown.stored(l)) do System.arraycopy(from, 0, to, 0, units)
          Attempt.Made(GrownKv(grown, Some(layout)))
        catch case error: OutOfMemoryError => Attempt.HeapFull(error)
    // If the heap refuses a layout, the next smaller one is tried. If no layout is made,
    // the cache stays as it was. If the memory reading predicted the failure, the result
    // has no layout, which gives the sequence a full context. If it did not, the heap's
    // first error is thrown, which the request reports.
    @tailrec def next(layouts: List[KvLayout], heapFull: Option[OutOfMemoryError]): GrownKv[Kv] = layouts match
      case Nil => heapFull.fold(GrownKv(cache, None))(throw _)
      case layout :: smaller => tryLayout(layout) match
        case Attempt.Made(grown)     => grown
        case Attempt.NoRoom          => next(smaller, heapFull)
        case Attempt.HeapFull(error) => next(smaller, heapFull.orElse(Some(error)))
    next(wanted.toList, None)

  private def hasWindow(layer: KvLayer): Boolean = layer.window != Int.MaxValue

  /** Copies the first `rows` rows of every layer of `from` into `to`, which must have room
    * for them too (`Backend.copyKv`). A layer with a window is copied only where both caches
    * hold that many rows in order.
    */
  def copy(from: Kv, to: Kv, rows: Int): Unit =
    def holds(cache: Kv) =
      cache.paging.isEmpty && cache.pool.isEmpty && cache.layout.layers.forall(l => l.capacity >= rows || hasWindow(l))
    require(holds(from) && holds(to), "rows are copied between plain caches that hold them in one stretch")
    for
      (layer, l) <- to.layout.layers.zipWithIndex if rows <= layer.capacity.min(from.layout.layers(l).capacity)
      (source, target) <- from.stored(l).zip(to.stored(l))
    do System.arraycopy(source, 0, target, 0, rows * to.rowUnits(layer.width))

  /** A stored plane of a layer that has a window.
    *
    * @param units the number of elements in a row
    */
  private final case class WindowPlane(plane: AnyRef, layer: KvLayer, units: Int):
    /** How many rows before `end` the layer still reads from there on. */
    def rows(end: Int): Int = Math.min(layer.window - 1, end)

    /** Copies those rows out of the ring into `aside`, in the order of their positions. */
    def save(end: Int, aside: AnyRef): Unit =
      layer.pieces(end - rows(end), rows(end))((skip, slot, count) => System.arraycopy(plane, slot * units, aside, skip * units, count * units))

    def restore(end: Int, aside: AnyRef): Unit =
      layer.pieces(end - rows(end), rows(end))((skip, slot, count) => System.arraycopy(aside, skip * units, plane, slot * units, count * units))

  private def windowed(cache: Kv): Seq[WindowPlane] =
    for
      (layer, l) <- cache.layout.layers.zipWithIndex if layer.width > 0 && hasWindow(layer)
      plane <- cache.stored(l)
    yield WindowPlane(plane, layer, cache.rowUnits(layer.width))

  /** The rows before `end` that layers with a window still read from there on, as they are
    * stored (`Backend.windowRows`). Rows are kept in position order, wherever a ring holds
    * them. Returns None where the heap has no room.
    */
  def window(cache: Kv, end: Int): Option[WindowRows[Kv]] =
    require(cache.paging.isEmpty && cache.pool.isEmpty && end <= cache.layout.positions, s"the rows before $end of a plain cache are kept")
    val planes = windowed(cache)
    val size = planes.map(p => p.rows(end).toLong * p.units).sum * (if cache.packed.isEmpty then 4L else 1L)
    Option.when(HostMemory.kvRoom()(size)) {
      val aside = planes.map { p =>
        val copy = cache.scratch(Sizes.elements(p.rows(end), p.units))
        p.save(end, copy)
        copy
      }
      new WindowRows[Kv]:
        val bytes: Long = size
        def into(to: Kv): Unit =
          require(to.paging.isEmpty && to.pool.isEmpty && end <= to.layout.positions,
            s"the rows before $end go into a plain cache with room for them")
          for (p, copy) <- windowed(to).zip(aside) do p.restore(end, copy)
        def close(): Unit = ()
    }

  /** A wrapped plane saves its first units and appends them after the moved suffix. */
  private final case class Move(plane: AnyRef, from: Int, to: Int, length: Int, prefix: Int = 0):
    def apply(scratch: AnyRef): Unit =
      if prefix > 0 then System.arraycopy(plane, 0, scratch, 0, prefix)
      System.arraycopy(plane, from, plane, to, length)
      if prefix > 0 then System.arraycopy(scratch, 0, plane, length, prefix)

  def cut(cache: Kv, keep: Int, drop: Int, used: Int): Unit =
    require(cache.paging.isEmpty && keep >= 0 && drop > 0 && keep.toLong + drop <= used && used <= cache.layout.positions &&
      cache.pool.forall(keep >= _.until), "only a plain cache is cut, and behind its pool only")
    val moves = for
      (layer, l) <- cache.layout.layers.zipWithIndex if layer.width > 0
      plane <- cache.stored(l)
    yield
      val row = cache.rowUnits(layer.width)
      val size = Math.multiplyExact(row, layer.capacity)
      require(size <= ReflectArray.getLength(plane), s"short KV plane for layer $l")
      if used <= layer.capacity then Move(plane, (keep + drop) * row, keep * row, (used - keep - drop) * row)
      else
        val by = drop % layer.capacity * row
        Move(plane, by, 0, size - by, by)
    // Every fallible allocation precedes the first change to a plane.
    val scratch = cache.scratch(moves.foldLeft(0)((largest, move) => largest.max(move.prefix)))
    loop(moves.size)(i => moves(i)(scratch))

  /** Rotates keys as attention reads them. In the 8-bit cache, keys are read as the scale
    * times the code, rotated, and packed again, which rounds them once more.
    */
  def turn(cache: Kv, layer: Int, row0: Int, rows: Int, kvHeads: Int, headDim: Int, rotation: Rotation, by: Int): Unit =
    val width = kvHeads * headDim
    cache.packed match
      case None =>
        val keys = Arrays.copyOfRange(cache.k(layer), row0 * width, (row0 + rows) * width)
        ApplyRotation(keys, rows, kvHeads, headDim, rotation.frequencies, rotation.pairing, by)
        System.arraycopy(keys, 0, cache.k(layer), row0 * width, keys.length)
      case Some(packed) =>
        val keys = CpuQ8Kv.floats(packed.k(layer), row0, rows, width)
        ApplyRotation(keys, rows, kvHeads, headDim, rotation.frequencies, rotation.pairing, by, packed = true)
        CpuQ8Kv.store(keys, 0, packed.k(layer), row0, rows, width)
