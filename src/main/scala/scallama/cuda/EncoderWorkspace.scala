package scallama.cuda

import scallama.backend.Closing
import scallama.{DenseLoading, EmbeddingCancellation, EncoderTiming}
import scallama.backend.EncoderLayout
import scala.util.control.NonFatal
import java.util.concurrent.Semaphore
import java.util.concurrent.atomic.AtomicBoolean
import scala.annotation.nowarn

/** A completed pass has read its output synchronously. Its addresses are kept for the next pass
  * until a decoder needs the space. Failed work always unwinds first.
  */
private[cuda] final class EncoderWorkspace(arena: DeviceMemory, discardOperands: () => Unit, shared: Option[EncoderMemory] = None):
  private val storage = arena.scratch(replace = true)
  // Held through a pass, a calibration and a reading of the budget, and while another thread gives
  // this workspace's memory back. It is not reentrant, so a reclaim from inside an encoder's own
  // pass also finds this workspace busy.
  private val working = Semaphore(1)
  // Another encoder takes no memory from this workspace before this one's first pass: its load,
  // weights and calibration use the driver without the semaphore.
  private val served = AtomicBoolean()
  private def alone[A](work: => A): A =
    working.acquireUninterruptibly()
    try work finally working.release()

  /** `work` with this workspace held, as a calibration needs it. */
  def exclusively[A](work: => A): A = alone(work)
  // An encoder short of memory in its pass takes back the other encoders' idle scratch.
  shared.foreach(others => arena.onShortage(() => others.discardIdle(this)))
  def betweenReclaims[A](work: => A): A = shared.fold(work)(_.pass(work))
  def budget: Long = betweenReclaims(alone {
    val held = storage.capacity
    held.max((arena.free + held) / 2)
  })

  /** Gives the memory back when no pass holds the workspace, without waiting for one. */
  private[cuda] def discardIdle(): Boolean = served.get && working.tryAcquire() && (try discardNow() finally working.release())

  /** Gives the memory back after any reclaim from another encoder has finished. */
  private[cuda] def discard(): Boolean = alone(discardNow())

  private def discardNow(): Boolean =
    val held = storage.capacity > 0
    val pending = arena.hasFailedFrees
    Closing.inOrder(() => arena.retryFrees(), () => arena.afterReadback(Closing.inOrder(() => storage.discard(), discardOperands)))
    held || pending

  def use[A](layout: EncoderLayout)(run: DevPtr => A): A =
    @nowarn("msg=Catching Throwable") // Always unwind a failed pass, including host allocation failure.
    def attempt(): A =
      try
        run(EncoderTiming("workspace", layout.rows)(storage(layout.bytes)))
      catch case error: Throwable =>
        try Closing.inOrder(() => storage.discard(), discardOperands)
        catch case NonFatal(cleanup) =>
          if cleanup ne error then cleanup.addSuppressed(error)
          throw cleanup
        throw error
    def passes(): A =
      try attempt()
      catch case e: RuntimeException if DenseLoading.shortage(e) =>
        EmbeddingCancellation.check()
        attempt()
    try betweenReclaims(alone(passes())) finally served.set(true)
