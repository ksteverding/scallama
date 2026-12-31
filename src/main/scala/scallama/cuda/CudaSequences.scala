package scallama.cuda

import scallama.backend.{AttentionTemperature, Backend, EarlyLaunches, GrownKv, Heads, KeptAfter, KvLayout, KvOut, KvParking, KvPool, MemorySize, PageAllocation, Releasable, Rotation, Span, StateParking, Spilled, WindowRows}
import scallama.cuda.CudaBackend.{DevBuf, DevKv}

/** A card's storage for sequences, as `Backend` asks for it. It holds their keys and values
  * (`CacheStorage`), and what layers that are not attention remember (`Recurrent`).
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
    require(Seq(from, to).forall(_.layout.layers.forall(layer => layer.capacity >= rows || layer.window != Int.MaxValue)), s"both caches have room for $rows rows")
    // The keys and values of each layer lie one behind the other. For a layer with a window,
    // copy them only where both caches hold that many rows in order.
    val inOrder = from.layout.layers.lazyZip(to.layout.layers).map((source, target) => rows <= source.capacity.min(target.capacity))
    for (((source, size), (target, _)), plane) <- storage.places(from, rows).zip(storage.places(to, rows)).zipWithIndex if size > 0 && inOrder(plane / 2) do
      setup.driver.copy(target, source, size)
  override private[scallama] def windowRows(cache: KvCache, end: Int): Option[WindowRows[KvCache]] = HostRows.window(setup.driver, storage, cache, end)
  override private[scallama] def stowKv(cache: KvCache, rows: Int): Option[Spilled[KvLayout, KvCache]] = HostRows.stowed(setup.driver, storage, cache, rows)

  def scaleQueries(q: Buf, span: Span, width: Int, temperature: AttentionTemperature): Unit =
    setup.kernels.scaleQueries.launch(span.n, 1, 256)(q.ptr.floats(span.row0.toLong * width), width, span.pos0, temperature.scale, temperature.originalContext)

  override def cutsKv: Boolean = true
  override def cutKv(cache: KvCache, keep: Int, drop: Int, used: Int): Unit = storage.cut(cache, keep, drop, used)
  override def rotateKv(cache: KvCache, layer: Int, row0: Int, rows: Int, kvHeads: Int, headDim: Int, rotation: Rotation, by: Int): Unit =
    storage.rotateKeys(cache, layer, row0, rows, kvHeads, headDim, rotation, by)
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

  override def allocatingState[A](build: => A): A = setup.arena.allocatingState(build)
  override private[scallama] def releasable[A](build: => A): Releasable[A] = setup.arena.releasable(build)
  def memory(layers: Int, size: MemorySize): Memory = states.state(layers, size)
  override def releaseMemory(memory: Memory): Unit = states.release(memory)
  def clear(memory: Memory): Unit = states.clear(memory)
  def remember(from: Memory, to: Memory): Unit = states.copy(from, to)
  override private[scallama] def remember(from: Memory, to: Memory, part: MemorySize): Unit = states.copy(from, to, part)
  override private[scallama] def stowMemory(memory: Memory, part: MemorySize): Option[Spilled[MemorySize, Memory]] = HostRows.stowed(setup.driver, states, memory, part)
  override private[scallama] def blockIndex(index: Memory, state: Memory): Memory =
    index.copy(history = state.history, historyBytes = state.historyBytes, after = state.after)
  override private[scallama] def keepsAfter: Boolean = true
  override private[scallama] def keepingAfter(live: Memory, after: Vector[KeptAfter[Memory]]): Memory = live.copy(after = after)

  /** How many passes the device was given before the host had walked through them, and how
    * many of those had to be run again. */
  override def foreseenPasses: Option[EarlyLaunches] = Some(setup.driver.foreseenPasses)
