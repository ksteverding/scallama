package scallama.backend

import scallama.loop
import scallama.backend.CpuBackend.Kv

/** Replaces or compacts the planes owned by a plain CPU cache. */
private[backend] object CpuPlainKv:
  def grow(cache: Kv, wanted: Seq[KvLayout], rows: Int, allocate: KvLayout => Kv, bytes: KvLayout => Long): GrownKv[Kv] =
    require(cache.paging.isEmpty && wanted.nonEmpty, "only a plain cache grows")
    cache.layout.checkRange(0, rows)
    val room = HostMemory.kvRoom()
    // Left: this layout was not made, with the heap's own refusal where the reading had let it through.
    def tryLayout(layout: KvLayout): Either[Option[OutOfMemoryError], GrownKv[Kv]] =
      require(layout.layers.size == cache.layout.layers.size, "a growing cache keeps the same layers")
      val kept = layout.layers.zip(cache.layout.layers).map((now, old) => KvLayout.kept(old, now, rows))
      val addressable = layout.layers.forall(l => cache.rowUnits(l.width).toLong * l.capacity <= Int.MaxValue)
      if !addressable || !room(bytes(layout)) then Left(None)
      else
        try
          val grown = allocate(layout)
          for (layer, l) <- layout.layers.zipWithIndex do
            val units = kept(l) * cache.rowUnits(layer.width)
            for (from, to) <- cache.stored(l).zip(grown.stored(l)) do System.arraycopy(from, 0, to, 0, units)
          Right(GrownKv(grown, Some(layout)))
        catch case short: OutOfMemoryError => Left(Some(short))
    // A layout the heap refuses gives way to the next smaller one. Where none is made, the cache
    // is the one it was: with no layout if the reading foresaw it, which is a full context to
    // the sequence, and with the heap's error if it did not, which is the request's to report.
    wanted.foldLeft[Either[Option[OutOfMemoryError], GrownKv[Kv]]](Left(None)) { (made, layout) =>
      made.left.flatMap(short => tryLayout(layout).left.map(later => short.orElse(later)))
    }.fold(_.fold(GrownKv(cache, None))(throw _), identity)

  /** The first `rows` rows of every layer of `from` in `to`, which has room for them too (`Backend.copyKv`): of a
    * layer with a window where both hold so many in order.
    */
  def copy(from: Kv, to: Kv, rows: Int): Unit =
    def whole(layer: KvLayer) = layer.window == Int.MaxValue
    require(Seq(from, to).forall(c => c.paging.isEmpty && c.pool.isEmpty && c.layout.layers.forall(l => l.capacity >= rows || !whole(l))), "rows are copied between plain caches that hold them in one stretch")
    for (layer, l) <- to.layout.layers.zipWithIndex if rows <= layer.capacity.min(from.layout.layers(l).capacity); (source, target) <- from.stored(l).zip(to.stored(l)) do
      System.arraycopy(source, 0, target, 0, rows * to.rowUnits(layer.width))

  /** The planes of the layers of `cache` that have a window, each with its layer and the elements a row takes. */
  private def windowed(cache: Kv): Seq[(AnyRef, KvLayer, Int)] =
    for (layer, l) <- cache.layout.layers.zipWithIndex if layer.width > 0 && layer.window != Int.MaxValue; plane <- cache.stored(l)
    yield (plane, layer, cache.rowUnits(layer.width))

  /** What the layers with a window hold of the positions before `end` that are read from there on (`Backend.windowRows`):
    * as they are stored, in the order of the positions, wherever a ring has them. None where the heap has no room.
    */
  def window(cache: Kv, end: Int): Option[WindowRows[Kv]] =
    require(cache.paging.isEmpty && cache.pool.isEmpty && end <= cache.layout.positions, s"the rows before $end of a plain cache are kept")
    def rows(layer: KvLayer) = Math.min(layer.window - 1, end)
    val size = windowed(cache).map((_, layer, units) => rows(layer).toLong * units).sum * (if cache.packed.isEmpty then 4L else 1L)
    Option.when(HostMemory.kvRoom()(size)) {
      val aside = windowed(cache).map { (plane, layer, units) =>
        val copy = cache.scratch(rows(layer) * units)
        layer.pieces(end - rows(layer), rows(layer))((skip, slot, count) => System.arraycopy(plane, slot * units, copy, skip * units, count * units))
        copy
      }
      new WindowRows[Kv]:
        val bytes: Long = size
        def into(to: Kv): Unit =
          require(to.paging.isEmpty && to.pool.isEmpty && end <= to.layout.positions, s"the rows before $end go into a plain cache with room for them")
          for ((plane, layer, units), copy) <- windowed(to).zip(aside) do
            layer.pieces(end - rows(layer), rows(layer))((skip, slot, count) => System.arraycopy(copy, skip * units, plane, slot * units, count * units))
        def close(): Unit = ()
    }

  /** A wrapped plane saves its leading units and appends them after the moved suffix. */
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
      require(size <= java.lang.reflect.Array.getLength(plane), s"short KV plane for layer $l")
      if used <= layer.capacity then Move(plane, (keep + drop) * row, keep * row, (used - keep - drop) * row)
      else
        val by = drop % layer.capacity * row
        Move(plane, by, 0, size - by, by)
    // Every fallible allocation precedes the first change to a plane.
    val scratch = cache.scratch(moves.foldLeft(0)((largest, move) => largest.max(move.prefix)))
    loop(moves.size)(i => moves(i)(scratch))

  /** Turns keys as attention reads them: the 8-bit cache's are read as scale times code,
    * turned and packed again, which rounds them once more.
    */
  def turn(cache: Kv, layer: Int, row0: Int, rows: Int, kvHeads: Int, headDim: Int, rotation: Rotation, by: Int): Unit =
    val width = kvHeads * headDim
    cache.packed match
      case None =>
        val keys = java.util.Arrays.copyOfRange(cache.k(layer), row0 * width, (row0 + rows) * width)
        RotaryTurn(keys, rows, kvHeads, headDim, rotation.frequencies, rotation.pairing, by)
        System.arraycopy(keys, 0, cache.k(layer), row0 * width, keys.length)
      case Some(packed) =>
        val keys = CpuQ8Kv.floats(packed.k(layer), row0, rows, width)
        RotaryTurn(keys, rows, kvHeads, headDim, rotation.frequencies, rotation.pairing, by, packed = true)
        CpuQ8Kv.store(keys, 0, packed.k(layer), row0, rows, width)
