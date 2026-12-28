package scallama.cuda

import scallama.backend.Closing
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.locks.{Lock, ReentrantReadWriteLock}
import scala.collection.mutable
import scala.jdk.CollectionConverters.*

/** One instance per primary context. Encoders may run concurrently. Decoder admission and shortage
  * recovery hold the write lock through the sizing decision or the final allocation attempt, so
  * an arriving encoder cannot take the loan back early.
  */
private[cuda] final class EncoderMemory:
  private val lock = new ReentrantReadWriteLock(true)
  // Read by an encoder's reclaim inside its pass, which holds only the read hold.
  private val workspaces = java.util.concurrent.ConcurrentHashMap.newKeySet[EncoderWorkspace]()
  private def locked[A](which: Lock)(body: => A): A =
    which.lock()
    try body finally which.unlock()

  def pass[A](body: => A): A =
    val read = lock.readLock()
    if read.tryLock(0, java.util.concurrent.TimeUnit.SECONDS) then
      try body finally read.unlock()
    else locked(read) { scallama.EmbeddingCancellation.check(); body }

  def lend(workspace: EncoderWorkspace): AutoCloseable =
    locked(lock.writeLock())(workspaces.add(workspace))
    () => locked(lock.writeLock()) { workspaces.remove(workspace); () }

  def exclusive[A](body: => A): A = locked(lock.writeLock())(body)

  /** Called under the exclusive hold. A broken workspace cannot hide another loan. */
  def discard(): Boolean =
    val freed = mutable.ArrayBuffer.empty[Boolean]
    Closing.inOrder(workspaces.asScala.toSeq.map(w => () => { freed += w.discard(); () })*)
    freed.contains(true)

  /** Called when an encoder is short of memory, also inside its own pass. Other encoders'
    * workspaces that no pass holds give their memory back. Nothing waits, so two encoders short of
    * memory at the same time each take what the other leaves idle (two embedding models in one
    * server).
    */
  def discardIdle(asking: EncoderWorkspace): Boolean = pass {
    // Under the read hold no loan ends, so no workspace here is released meanwhile.
    val freed = mutable.ArrayBuffer.empty[Boolean]
    Closing.inOrder(workspaces.asScala.toSeq.filterNot(_ eq asking).map(w => () => { freed += w.discardIdle(); () })*)
    freed.contains(true)
  }

private[cuda] object EncoderMemory:
  private val devices = ConcurrentHashMap[Int, EncoderMemory]()
  def on(device: Int): EncoderMemory = devices.computeIfAbsent(device, _ => new EncoderMemory)
