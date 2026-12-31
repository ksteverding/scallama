package scallama.cuda

import scala.annotation.nowarn

/** One pinned buffer and one nonblocking stream. The engine records dependencies
  * before handing the stream to the copy worker, which waits before it reuses the buffer.
  */
private[cuda] trait ExpertTransfer extends AutoCloseable:
  def follow(): Unit
  def awaitIdle(): Unit
  def prepare(set: DevExperts, expert: Int, offset: Long, bytes: Long): Unit
  def upload(to: DevPtr, bytes: Long): Unit
  /** Called when the last bytes of `expert` reach the expert slot `to`, to do what the card still has to do there. */
  def arrived(set: DevExperts, expert: Int, to: DevPtr): Unit
  def copy(set: DevExperts, expert: Int, to: DevPtr, offset: Long, bytes: Long): Unit =
    prepare(set, expert, offset, bytes)
    upload(to + offset, bytes)
    if offset + bytes == set.slotBytes then arrived(set, expert, to)

private[cuda] object ExpertTransfer:
  def apply(driver: Driver, bytes: Long, rewriter: DownRewriter): ExpertTransfer = new ExpertTransfer:
    private val pinned = driver.allocPinned(bytes)
    @nowarn("msg=Catching Throwable") // Release the pinned allocation on construction failure.
    private val stream =
      try driver.copyStream(0)
      catch
        case e: Throwable =>
          driver.freePinned(pinned)
          throw e

    def follow(): Unit = stream.follow()
    def awaitIdle(): Unit = stream.finish()

    def prepare(set: DevExperts, expert: Int, offset: Long, bytes: Long): Unit =
      set.copyTo(expert, offset, pinned.asSlice(0L, bytes))

    def upload(to: DevPtr, bytes: Long): Unit =
      stream.upload(to, pinned.asSlice(0L, bytes), independent = true)
      stream.finish()

    def arrived(set: DevExperts, expert: Int, to: DevPtr): Unit =
      rewriter.arrived(DownRewriter.Streams.Promotions, stream)(set, expert, to)
      stream.finish()

    def close(): Unit =
      try stream.close()
      finally driver.freePinned(pinned)
