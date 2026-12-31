package scallama.cuda

import scallama.median
import scallama.backend.{Closing, TrialConditions}
import java.lang.foreign.MemorySegment
import java.util.concurrent.{CompletableFuture, CountDownLatch, Executors}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger}
import scala.collection.mutable
import scala.util.Using
import scala.util.control.NonFatal
import scallama.gguf.TensorInfo
import scala.annotation.tailrec

/** Immutable page-locked sources for the layers selected at load. All destinations share one
  * device slot. Only load calibration uses an additional thread.
  */
private[cuda] final class DenseTransfer(io: DenseTransfer.Channel, layers: IndexedSeq[Seq[TensorInfo]]) extends AutoCloseable:
  private val pages = mutable.Map.empty[Int, MemorySegment]
  private val open = AtomicBoolean(true)
  val sizes = layers.map(_.map(t => DenseBudget.aligned(t.data.byteSize())).sum)

  private def releasePages(indices: Seq[Int]): Unit =
    Closing.inOrder(indices.map(i => () => {
      io.free(pages(i))
      pages.remove(i): Unit
    })*)

  private def dropExcept(indices: Set[Int]): Unit =
    val removed = pages.keysIterator.filterNot(indices).toList
    if removed.nonEmpty then
      io.finish()
      releasePages(removed)

  def keep(indices: Set[Int]): Unit =
    require(open.get(), "the dense transfer has closed")
    dropExcept(indices)
    indices.filterNot(pages.contains).foreach { i =>
      val page = io.pin(sizes(i))
      pages(i) = page
      layers(i).foldLeft(0L) { (offset, tensor) =>
        WeightUpload.copy(tensor, page, offset)
        offset + DenseBudget.aligned(tensor.data.byteSize())
      }
    }

  def has(i: Int): Boolean = pages.contains(i)
  def pinned: Long = pages.valuesIterator.map(_.byteSize()).sum

  def start(i: Int): Unit =
    io.follow()
    try
      io.upload(pages(i), independent = false)
      io.depend()
    catch
      case NonFatal(error) =>
        io.finish()
        throw error

  /** Count complete CPU passes while the copy loop is active, and count only copies that begin and
    * end inside the CPU window. Use different matrices for the CPU pass and the copy.
    */
  def rates(i: Int, bytes: Long, read: () => TrialConditions)(cpu: => Unit): TrialConditions.Result[(Double, DenseOverlap.Rates)] =
    val source = pages(i)
    def transfer(): Unit =
      io.upload(source, independent = true)
      io.finish()
    transfer()
    def solo() =
      val begin = System.nanoTime()
      transfer()
      sizes(i).toDouble / (System.nanoTime() - begin).max(1L)
    val isolated = TrialConditions.assessed(read)(Seq.fill(3)(solo()).median)(_ => false)
    Using.resource(Executors.newSingleThreadExecutor()) { worker =>
      def sample() =
        val ready = CountDownLatch(1)
        val running = AtomicBoolean(false)
        val complete = AtomicInteger(0)
        val stop = AtomicBoolean(false)
        val copying = CompletableFuture.supplyAsync(() =>
          @tailrec def copies(nanos: Long): Long =
            val inside = running.get()
            val start = System.nanoTime()
            transfer()
            val took = System.nanoTime() - start
            ready.countDown()
            if stop.get() then nanos
            else if inside then
              complete.incrementAndGet()
              copies(nanos + took)
            else copies(nanos)
          try copies(0L) finally ready.countDown(), worker)
        val rate = try
          ready.await()
          running.set(true)
          val start = System.nanoTime()
          @tailrec def passes(n: Int): Double =
            if copying.isCompletedExceptionally then copying.join(): Unit
            cpu
            if n >= 3 && complete.get() >= 3 then n.toDouble * bytes / (System.nanoTime() - start).max(1L)
            else passes(n + 1)
          passes(1)
        finally
          stop.set(true)
          copying.join(): Unit
        DenseOverlap.Rates(rate, complete.get().toDouble * sizes(i) / copying.join().max(1L))
      val both = TrialConditions.assessed(read)(Seq.fill(3)(sample()).median(using Ordering.by(r => r.cpu + r.link)))(_ => false)
      isolated.basedOn(both).map(_ -> both.value)
    }

  def close(): Unit = Closing.inOrder(
    () => if open.getAndSet(false) then dropExcept(Set.empty),
    () => {
      io.close()
      releasePages(pages.keys.toVector)
    })

private[cuda] object DenseTransfer:
  trait Channel extends AutoCloseable:
    /** A successful close waits for all outstanding uploads to finish, including on a retry after a
      * failed drain.
      */
    def close(): Unit
    def pin(bytes: Long): MemorySegment
    def free(page: MemorySegment): Unit
    def follow(): Unit
    def upload(page: MemorySegment, independent: Boolean): Unit
    def depend(): Unit
    def finish(): Unit

  def apply(driver: Driver, to: DevPtr, layers: IndexedSeq[Seq[TensorInfo]]): DenseTransfer =
    val io = new Channel:
      private val stream = driver.copyStream(1)
      def pin(bytes: Long): MemorySegment = driver.allocPinned(bytes)
      def free(page: MemorySegment): Unit = driver.freePinned(page)
      def follow(): Unit = stream.follow()
      def upload(page: MemorySegment, independent: Boolean): Unit = stream.upload(to, page, independent)
      def depend(): Unit =
        stream.mark(0)
        stream.await(0)
      def finish(): Unit = stream.finish()
      def close(): Unit = stream.close()
    new DenseTransfer(io, layers)
