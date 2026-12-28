package scallama.cuda

import scallama.backend.MemoryUse
import scala.util.Using

/** Driver operations used by the arena. Its ownership and shortage paths can run against a finite
  * store of addresses without loading a CUDA library.
  */
private[cuda] trait DeviceBlocks:
  def integrated: Boolean = false
  def memory: MemoryUse
  /** Extent of this allocation where the driver can report it. */
  def allocationBytes(ptr: DevPtr): Option[Long] = None
  /** Records ownership before a free so a reported failure can be checked before a retry. */
  def stillOwned(ptr: DevPtr, quiescent: Boolean): () => Boolean = () => quiescent
  def alloc(bytes: Long): DevPtr
  def free(ptr: DevPtr): Unit
  def synchronize(): Unit
  /** A range within an allocation changes its owner. `alloc` and `free` report this themselves.
    * Anything that keeps addresses from one pass to the next must not use them again.
    */
  def moved(): Unit = ()
  def upload(dst: DevPtr, src: Array[Long] | Array[Int] | Array[Double]): Unit

  /** Trial allocations belong to this scope even if the next allocation, upload or launch fails. */
  def temporary[A](work: (Long => DevPtr) => A): A = Using.Manager { use =>
    work { bytes =>
      val ptr = alloc(bytes)
      val cleanup: AutoCloseable = () => free(ptr)
      use(cleanup)
      ptr
    }
  }.get
