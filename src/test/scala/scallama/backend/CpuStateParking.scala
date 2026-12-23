package scallama.backend

import java.util.concurrent.atomic.AtomicInteger
import scallama.backend.CpuBackend.Kv
import scallama.backend.StateParking.{Rows, Shape}

/** Rows and states of the processor's caches in arrays of their own: what a card's parking is held to (`cuda.CudaStateParking`), and
  * what the scheduler's tests park in without a card. A state takes `statePages` pages. With `early` there is memory for all that is
  * expected by the next pass, which took `price` nanoseconds a page. `taking` is done for each page that somebody waits for.
  */
private[scallama] final class CpuStateParking(shape: Shape, val budget: Long, statePages: Int = 3, early: Boolean = false, price: Long = 0L, taking: () => Unit = () => ()) extends StateParking[Kv, DeltaMemory]:
  final class Page:
    private[CpuStateParking] val parts = scala.collection.mutable.ArrayBuffer.empty[AnyRef]
  import KvPages.BlockSize

  val pageBytes: Long = 1L
  val there = AtomicInteger()
  val copied = AtomicInteger()
  /** Pages somebody waited for. */
  val waited = AtomicInteger()
  private val expected = AtomicInteger()
  def allocate(): Option[Page] = { taking(); waited.incrementAndGet(); there.incrementAndGet(); Some(Page()) }
  override def ahead(pages: Int, share: Double): StateParking.Ahead[Page] =
    val now = expected.getAndSet(if early then pages else 0).min(pages)
    there.addAndGet(now)
    StateParking.Ahead(Seq.fill(now)(Page()), nanos = now * price)
  def free(page: Page): Unit = there.decrementAndGet(): Unit
  def short: Long = 0L
  def pages(position: Int): Int = statePages
  def finish(): Unit = ()

  /** Every stretch of the first `rows` positions of a page, as array, first element and length. */
  private def stretches(of: Rows[Kv, DeltaMemory], page: Int, rows: Int): Seq[(AnyRef, Int, Int)] =
    val kept = for (layer, l) <- of.cache.layout.layers.zipWithIndex; plane <- of.cache.stored(l) yield
      val unit = of.cache.rowUnits(layer.width)
      (plane, page * BlockSize * unit, rows * unit)
    kept ++ blocks(of).flatMap((b, index) => index.inputs.toSeq.map(keys => (keys: AnyRef, page * BlockSize / b.rows * b.dim, rows / b.rows * b.dim)))
  private def blocks(of: Rows[Kv, DeltaMemory]) = shape.blocks.zip(of.index).toSeq
  private def ofState(of: Rows[Kv, DeltaMemory], state: DeltaMemory, position: Int): Seq[(AnyRef, Int, Int)] =
    stretches(of, position / BlockSize, position % BlockSize) ++ state.planes.map(plane => (plane: AnyRef, 0, plane.length)) ++
      blocks(of).flatMap((b, index) => index.maps.toSeq.map(keys => (keys: AnyRef, position / b.rows * b.rows * b.dim, position % b.rows * b.dim)))

  private def save(parts: Seq[(AnyRef, Int, Int)], to: Page): Unit =
    copied.incrementAndGet()
    to.parts.clear()
    to.parts ++= parts.map { (from, at, n) =>
      val copy = java.lang.reflect.Array.newInstance(from.getClass.getComponentType, n)
      System.arraycopy(from, at, copy, 0, n)
      copy
    }
  private def load(parts: Seq[(AnyRef, Int, Int)], from: Page): Unit =
    assert(from.parts.length == parts.length, "a page of something else")
    for ((to, at, n), copy) <- parts.zip(from.parts) do System.arraycopy(copy, 0, to, at, n)

  def out(rows: Rows[Kv, DeltaMemory], page: Int, to: Page): Unit  = save(stretches(rows, page, BlockSize), to)
  def in(rows: Rows[Kv, DeltaMemory], page: Int, from: Page): Unit = load(stretches(rows, page, BlockSize), from)
  def out(rows: Rows[Kv, DeltaMemory], state: DeltaMemory, position: Int, to: IndexedSeq[Page]): Unit =
    assert(to.length == statePages && to.distinct.length == statePages)
    save(ofState(rows, state, position), to.head)
  def in(rows: Rows[Kv, DeltaMemory], state: DeltaMemory, position: Int, from: IndexedSeq[Page]): Unit = load(ofState(rows, state, position), from.head)
