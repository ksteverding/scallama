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

  /** The first `rows` rows of every layer of `from` in `to`, which has room for them too (`Backend.copyKv`). */
  def copy(from: Kv, to: Kv, rows: Int): Unit =
    require(Seq(from, to).forall(c => c.paging.isEmpty && c.pool.isEmpty && c.layout.layers.forall(_.capacity >= rows)), "rows are copied between plain caches that hold them in one stretch")
    for (layer, l) <- to.layout.layers.zipWithIndex; (source, target) <- from.stored(l).zip(to.stored(l)) do
      System.arraycopy(source, 0, target, 0, rows * to.rowUnits(layer.width))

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
