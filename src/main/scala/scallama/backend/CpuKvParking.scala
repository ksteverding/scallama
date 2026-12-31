package scallama.backend

import scallama.backend.CpuBackend.Kv

/** One parked page holds both ranges of a decoder split across two CPU backends.
  * Each cache has zero width outside its own range, so the two copies write
  * different layers of the same page. The store keeps the page once both finish.
  */
private[scallama] final class CpuKvParking(cpu: CpuBackend, widths: Seq[Int], val budget: Long) extends KvParking[Kv]:
  import KvPages.BlockSize
  type Page = Kv
  private val layout = KvLayout.dense(BlockSize, widths)
  val pageBytes: Long = cpu.kvCacheBytes(layout)

  def allocate(): Option[Page] =
    try Option.when(pageBytes <= budget && HostMemory.kvRoom()(pageBytes))(cpu.kvCache(layout))
    catch case _: OutOfMemoryError => None

  def free(page: Page): Unit = ()
  def short: Long = (pageBytes - HeapMemory.live.headroom).max(0L)

  def out(cache: Kv, page: Int, to: Page): Unit = copy(cache, page, to, saving = true)
  def in(cache: Kv, page: Int, from: Page): Unit = copy(cache, page, from, saving = false)

  private def copy(cache: Kv, page: Int, parked: Page, saving: Boolean): Unit =
    val first = Math.multiplyExact(page, BlockSize)
    cache.layout.checkRange(first, BlockSize)
    require(!cache.layout.compact && cache.pool.isEmpty, "a parked cache holds every position in order")
    if !saving then cache.paging.foreach(_.table.requireWritable(first, first + BlockSize))
    CpuPagedKv.row(cache, first) { (block, slot) =>
      val layers = block.layout.layers
      require(block.packed.isDefined == parked.packed.isDefined && layers.length == layout.layers.length &&
        layers.indices.forall(l => layers(l).width == 0 || layers(l).width == layout.layers(l).width), "incompatible CPU KV page")
      for l <- layers.indices if layers(l).width > 0 do
        val row = block.rowUnits(layers(l).width)
        for (live, saved) <- block.stored(l).zip(parked.stored(l)) do
          if saving then System.arraycopy(live, slot * row, saved, 0, BlockSize * row)
          else System.arraycopy(saved, 0, live, slot * row, BlockSize * row)
    }
