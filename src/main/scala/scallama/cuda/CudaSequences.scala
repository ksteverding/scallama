package scallama.cuda

import scallama.backend.{Backend, GrownKv, Heads, KeptAfter, KvLayout, KvOut, KvParking, KvPool, MemorySize, PageAllocation, Rotation, StateParking, Stowed}
import scallama.cuda.CudaBackend.{DevBuf, DevKv}

/** What a card keeps of sequences, as `Backend` asks for it: their keys and values (`CacheStorage`), and what
  * layers that are not attention remember (`Recurrent`).
  */
private[cuda] trait CudaSequences extends Backend:
  type Buf     = DevBuf
  type KvCache = DevKv
  type Memory  = Recurrent.State
  private[cuda] def setup: CudaBackend#Setup
  private def storage = setup.caches
  private def states  = setup.remembering

  override def kvCache(layout: KvLayout): KvCache = storage.allocate(layout)
  override def kvCacheBytes(layout: KvLayout): Long = storage.bytes(layout)
  override def growsKv: Boolean = true
  override def grownKv(cache: KvCache, wanted: Seq[KvLayout], rows: Int): GrownKv[KvCache] = storage.grow(cache, wanted, rows)
  override private[scallama] def copyKv(from: KvCache, to: KvCache, rows: Int): Unit =
    require(Seq(from, to).forall(_.layout.layers.forall(_.capacity >= rows)), s"both caches have room for $rows rows")
    for ((source, size), (target, _)) <- storage.places(from, rows).zip(storage.places(to, rows)) if size > 0 do setup.driver.copy(target, source, size)
  override private[scallama] def stowKv(cache: KvCache, rows: Int): Option[Stowed[KvLayout, KvCache]] = HostRows.stowed(setup.driver, storage, cache, rows)

  override def cutsKv: Boolean = true
  override def cutKv(cache: KvCache, keep: Int, drop: Int, used: Int): Unit = storage.cut(cache, keep, drop, used)
  override def turnKv(cache: KvCache, layer: Int, row0: Int, rows: Int, kvHeads: Int, headDim: Int, rotation: Rotation, by: Int): Unit =
    storage.turn(cache, layer, row0, rows, kvHeads, headDim, rotation, by)
  override def scoresPages(shape: Heads): Boolean = CudaKvOut.scoreRowsPerBlock(shape.heads, shape.kvHeads, shape.headDim) > 0
  override def poolKv(cache: KvCache, pool: Option[KvPool]): Unit = storage.pool(cache, pool)
  override def outKv(layout: KvLayout): KvOut[KvCache, Buf] = storage.out(layout)
  override private[scallama] def outKv(layout: KvLayout, maxPinnedBytes: Long): KvOut[KvCache, Buf] = storage.out(layout, maxPinnedBytes)

  override def supportsPagedKv: Boolean = true
  override def pagedKvCache(layout: KvLayout): KvCache = storage.paged(layout)
  override def prepareKvAppend(cache: KvCache, from: Int, until: Int, optional: Boolean): Unit = storage.prepareAppend(cache, from, until, optional)
  override def truncateKv(cache: KvCache, keep: Int): Unit = cache.paging.foreach(_.table.truncate(keep))
  override def shareKvPrefix(source: KvCache, target: KvCache, tokens: Int): Unit = storage.share(source, target, tokens)
  override def physicalKvBytes(caches: Seq[KvCache]): Long = storage.physical(caches)
  override def pageAllocation(bytes: Long): PageAllocation = setup.arena.pageAllocation(bytes)
  override def kvParking(widths: Seq[Int], budget: Option[Long]): Either[String, KvParking[KvCache]] = CudaKvParking(setup.driver, storage, widths.toIndexedSeq, budget)
  override private[scallama] def stateParking(shape: StateParking.Shape, reading: Long, budget: Option[Long]): Either[String, StateParking[KvCache, Memory]] =
    CudaStateParking(setup.driver, storage, shape, reading, budget)

  def memory(layers: Int, size: MemorySize): Memory = states.state(layers, size)
  override def releaseMemory(memory: Memory): Unit = states.release(memory)
  def clear(memory: Memory): Unit = states.clear(memory)
  def remember(from: Memory, to: Memory): Unit = states.copy(from, to)
  override private[scallama] def remember(from: Memory, to: Memory, part: MemorySize): Unit = states.copy(from, to, part)
  override private[scallama] def stowMemory(memory: Memory, part: MemorySize): Option[Stowed[MemorySize, Memory]] = HostRows.stowed(setup.driver, states, memory, part)
  override private[scallama] def keepsAfter: Boolean = true
  override private[scallama] def keepingAfter(live: Memory, after: Vector[KeptAfter[Memory]]): Memory = live.copy(after = after)
