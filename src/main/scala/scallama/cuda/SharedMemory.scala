package scallama.cuda

import scallama.backend.{HostMemory, MemoryUse}

/** A device that shares the host's memory, such as a GB10. Its driver reports as free only
  * memory that nothing holds, and not the file cache that the kernel drops on demand. It
  * does not refuse an allocation while the host has memory left. Past that point, the
  * kernel's OOM killer ends the process. On a GB10 the full suite was killed that way four
  * minutes in, while tests that asked for more than was left took the host's memory to 124
  * of 125 GB (11 Dec). So there the engine reads the host's available memory as free
  * (NVIDIA advises `MemAvailable`:
  * https://docs.nvidia.com/dgx/dgx-spark/known-issues.html). It also refuses, as a card's
  * driver would, an allocation that would leave the host less than it keeps.
  */
private[cuda] object SharedMemory:
  /** What the host keeps: the heap this JVM may still commit, and a sixteenth of the memory. */
  def heapReserve: Long =
    val runtime = Runtime.getRuntime
    runtime.maxMemory - runtime.totalMemory

  def kept(total: Long, heap: Long = heapReserve): Long = heap + total / 16

  def free(reported: MemoryUse, available: Option[Long] = HostMemory.available, heap: Long = heapReserve): MemoryUse =
    reported.sharingHost(available, kept(HostMemory.total.getOrElse(reported.total), heap))

  /** Pinned host buffers and device allocations draw on the same reserve. A refusal keeps
    * the call name, so optional pinned transfers can use their fallback.
    */
  def reserve(call: String, bytes: Long, deviceTotal: => Long): Unit =
    reserve(call, bytes, HostMemory.available, kept(HostMemory.total.getOrElse(deviceTotal)))

  private[cuda] def reserve(call: String, bytes: Long, available: Option[Long], kept: Long): Unit =
    if !allows(bytes, available, kept) then
      val free = (available.getOrElse(0L) - kept).max(0L)
      throw CudaError(f"out of GPU memory: $call needs ${bytes / 1e6}%.0f MB of shared RAM, ${free / 1e6}%.0f MB free after the host reserve.", outOfMemory = true)

  /** Whether `bytes` more leave the host what it keeps; where the host's memory is unknown, yes. */
  def allows(bytes: Long, available: Option[Long], kept: Long): Boolean = available.forall(bytes <= _ - kept)
