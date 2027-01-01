package scallama.cuda

import java.lang.foreign.{Arena, MemorySegment}
import java.lang.foreign.ValueLayout.ADDRESS
import java.lang.invoke.MethodHandle
import scala.util.Using
import java.util.concurrent.ConcurrentHashMap
import scallama.backend.{Backend, MemoryFault}
import scala.collection.mutable
import scala.util.control.NonFatal

sealed case class CudaError(message: String, outOfMemory: Boolean = false, terminal: Boolean = false) extends RuntimeException(message) with MemoryFault:
  override def memory: String = "GPU memory"

object CudaError:
  private[cuda] val OutOfMemory = 2

  /** Automatic embedding placement and exact lens comparisons have their own advice. */
  private[scallama] final class NoDevice(val reason: String) extends CudaError(s"$reason. Use --backend cpu to run on the processor.")

  private[cuda] def name(getName: MethodHandle, code: Int): String = Using(Arena.ofConfined()) { scope =>
    val out = scope.allocate(ADDRESS)
    val rc = getName.invokeExact(code, out): Int
    val text = out.get(ADDRESS, 0)
    if rc == 0 && text != MemorySegment.NULL then text.reinterpret(128).getString(0) else "unknown"
  }.getOrElse("unknown")

  /** Optional capabilities may be absent. A lost context still ends the operation. */
  private[cuda] def optional[A](read: => A): Option[A] =
    try Some(read)
    catch case NonFatal(e) if Terminal.unapply(e).isEmpty => None

  /** An allocation that fails for lack of memory returns None. Any other failure propagates,
    * so its cause can be seen.
    */
  private[cuda] def unlessShort[A](allocate: => A): Option[A] =
    try Some(allocate)
    catch case e: CudaError if MemoryFault.allocationFailed(e) => None

  /** Driver results that invalidate a context or require restarting the process. */
  private val terminalCodes = Set(
    4, 214, 220, 226,                 // driver deinitialized, uncorrectable ECC/NVLink, contained fault
    700, 702, 709, 710,               // illegal address, launch timeout, destroyed context, device assertion
    714, 715, 716, 717, 718, 719, 721, // stack, instruction, address, PC, launch and tensor-memory faults
    810, 911,                          // terminated MPS client, asynchronous external-device fault
  )
  private[scallama] def driver(call: String, name: String, code: Int): CudaError =
    val detail = s"$call failed: $name ($code)"
    if code == 100 then NoDevice(s"$detail. The NVIDIA driver sees no GPU")
    else CudaError(detail, outOfMemory = code == OutOfMemory, terminal = terminalCodes(code))

  /** Backends on the same ordinal share one primary context. A terminal driver result
    * survives closing either backend and requires a process restart.
    */
  private val faults = ConcurrentHashMap[Int, CudaError]()
  private val listeners = mutable.Map.empty[() => Unit, Int]
  private[scallama] def observed(device: Int, error: CudaError): CudaError =
    if error.terminal then listeners.synchronized {
      if Option(faults.putIfAbsent(device, error)).isEmpty then listeners.foreach((wake, ordinal) => if ordinal == device then wake())
    }
    error

  /** Forgets a fault a test injected, so that it does not outlive the engine it was made for. */
  private[scallama] def forget(device: Int): Unit = faults.remove(device): Unit

  private[scallama] def faultOf(backend: Backend): Option[CudaError] = backend.cudaOrdinal.flatMap(i => Option(faults.get(i)))

  /** Subscribe to notifications and check for a stored fault under the same lock as the first notification. */
  private[scallama] def waking[A](backend: Backend, wake: () => Unit)(run: => A): A = backend.cudaOrdinal match
    case None => run
    case Some(device) =>
      listeners.synchronized {
        listeners(wake) = device
        if faults.containsKey(device) then wake()
      }
      try run
      finally listeners.synchronized { listeners.remove(wake): Unit }

  /** A failed allocation can carry the stored terminal fault that synchronization found during cleanup. */
  private[scallama] object Terminal:
    def unapply(error: Throwable): Option[CudaError] = MemoryFault.find(error) {
      case e: CudaError if e.terminal => e
    }
