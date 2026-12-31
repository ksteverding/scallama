package scallama.cuda

import java.lang.foreign.MemorySegment
import java.util.concurrent.atomic.AtomicReference
import scallama.backend.Closing

/** Reads what the card is still computing without stopping the copies that other threads
  * make. A synchronous copy to the host holds the driver for as long as it waits. While one
  * ran, copies of another thread went at 0.5 GB/s instead of 24. Waiting for an event does
  * not hold the driver, so the experts of the next layer and those that arrive in the
  * background continue.
  */
private[cuda] final class AsyncReads(driver: Driver) extends AutoCloseable:
  private val pinned = ExpertCache.PinnedBuffer(driver.allocPinned, driver.freePinned)
  private val made   = AtomicReference(Option.empty[driver.CopyStream])
  private def stream: driver.CopyStream = made.get().getOrElse {
    val fresh = driver.copyStream(1)
    made.set(Some(fresh))
    fresh
  }

  /** Fills `dst` from device memory, after all the work the card was given so far. */
  def apply(src: DevPtr, dst: Array[Float] | Array[Int]): Unit =
    val heap = dst match
      case floats: Array[Float] => MemorySegment.ofArray(floats)
      case ints: Array[Int]     => MemorySegment.ofArray(ints)
    val waiting = pinned(heap.byteSize()).asSlice(0L, heap.byteSize())
    stream.follow()
    stream.download(src, waiting)
    stream.mark(0)
    stream.settle(0)
    heap.copyFrom(waiting): Unit

  def close(): Unit = Closing.inOrder(() => made.get().foreach(_.close()), pinned.close)
