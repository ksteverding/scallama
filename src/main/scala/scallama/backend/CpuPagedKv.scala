package scallama.backend

import scallama.loop
import scallama.backend.CpuBackend.Kv

/** Each page owns the native K and V planes of all layers for the same 64 positions. */
private[scallama] final class CpuPagedKv(layout: KvLayout, private val format: KvCacheType, allocate: KvLayout => Kv):
  require(!layout.compact, "paged CPU KV needs full-capacity layers")
  private val widths = layout.layers.map(_.width)
  private val block = KvLayout.dense(KvPages.BlockSize, widths)
  val table = KvPages(layout.positions, () => allocate(block), _ => (), CpuPagedKv.copyPage)

  def shareFrom(source: CpuPagedKv, tokens: Int): Unit =
    require(format == source.format && widths == source.widths, "incompatible CPU KV pages")
    table.shareFrom(source.table, tokens)

private[scallama] object CpuPagedKv:
  /** Store the logical span one physical piece at a time, registering each write before copying. */
  def store(cache: Kv, layer: Int, span: Span, k: Array[Float], v: Array[Float]): Unit =
    val storage = cache.layout.layers(layer)
    if span.n > 0 then cache.paging.foreach(_.table.requireWritable(span.pos0, Math.addExact(span.pos0, span.n)))
    pieces(cache, storage, span) { (block, skip, slot, count) =>
      cache.writing(storage, span.pos0 + skip + count)
      val from = (span.row0 + skip) * storage.width
      block.packed match
        case None =>
          System.arraycopy(k, from, block.k(layer), slot * storage.width, count * storage.width)
          System.arraycopy(v, from, block.v(layer), slot * storage.width, count * storage.width)
        case Some(packed) =>
          CpuQ8Kv.store(k, from, packed.k(layer), slot, count, storage.width)
          CpuQ8Kv.store(v, from, packed.v(layer), slot, count, storage.width)
    }

  /** Copy the native planes, including the scale and tail padding of a Q8 row. */
  private def copyPage(source: Kv, target: Kv): Unit =
    (source.packed, target.packed) match
      case (None, None) =>
        loop(source.k.length) { l =>
          System.arraycopy(source.k(l), 0, target.k(l), 0, source.k(l).length)
          System.arraycopy(source.v(l), 0, target.v(l), 0, source.v(l).length)
        }
      case (Some(src), Some(dst)) =>
        loop(src.k.length) { l =>
          System.arraycopy(src.k(l), 0, dst.k(l), 0, src.k(l).length)
          System.arraycopy(src.v(l), 0, dst.v(l), 0, src.v(l).length)
        }
      case _ => throw IllegalArgumentException("incompatible CPU KV page formats")

  inline def row[A](cache: Kv, slot: Int)(inline use: (Kv, Int) => A): A = cache.paging match
    case None        => use(cache, slot)
    case Some(pages) => use(pages.table(slot / KvPages.BlockSize), slot % KvPages.BlockSize)

  def pieces(cache: Kv, storage: KvLayer, span: Span)(use: (Kv, Int, Int, Int) => Unit): Unit = cache.paging match
    case None =>
      cache.layout.checkRange(span.pos0, span.n)
      storage.pieces(span.pos0, span.n)((skip, slot, count) => use(cache, skip, slot, count))
    case Some(pages) =>
      val size = KvPages.BlockSize
      val end = Math.addExact(span.pos0, span.n)
      require(span.pos0 >= 0 && span.n >= 0 && end <= cache.layout.positions, "KV rows outside paged cache")
      if span.n > 0 then
        loop(span.pos0 / size, Math.ceilDiv(end, size), 1) { page =>
          val start = (page * size).max(span.pos0)
          val slot = start % size
          use(pages.table(page), start - span.pos0, slot, (size - slot).min(end - start))
        }
