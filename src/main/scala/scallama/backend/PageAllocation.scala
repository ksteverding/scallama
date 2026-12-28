package scallama.backend

/** Equal-sized KV pages share one allocation across all sequence slots. The last slab is
  * allocated whole, even where only one of its pages is used.
  */
final case class PageAllocation(pageBytes: Long, pagesPerSlab: Long, slabBytes: Long):
  require(pageBytes >= 0 && pagesPerSlab > 0 && slabBytes >= Math.multiplyExact(pageBytes, pagesPerSlab))

  def bytes(pages: Long): Long = Math.multiplyExact(Math.ceilDiv(pages, pagesPerSlab), slabBytes)

  def cache(positions: Int, slots: Int): Long = bytes(Math.ceilDiv(positions, KvPages.BlockSize).toLong * slots)

object PageAllocation:
  private[scallama] inline def slotBytes(pages: Option[PageAllocation], positions: Int, slots: Int)(inline dense: => Long): Long =
    pages.fold(Math.multiplyExact(dense, slots.toLong))(_.cache(positions, slots))

  def single(bytes: Long): PageAllocation = PageAllocation(bytes, 1L, bytes)
