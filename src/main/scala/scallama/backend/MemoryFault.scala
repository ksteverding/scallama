package scallama.backend

import java.util.{Collections, IdentityHashMap}

/** A failure that can report that a device ran out of memory. Code above a backend, such as
  * the model or the scheduler, can then tell a shortage from any other fault without knowing
  * which backend raised it. The CUDA backend's error is one such failure.
  */
trait MemoryFault:
  def outOfMemory: Boolean

  /** The memory that it is about, in words for a user. */
  def memory: String = "memory"

  /** Whether the device cannot continue after this failure. Nothing above a backend recovers
    * from it.
    */
  def terminal: Boolean

object MemoryFault:
  private[scallama] def find[A](error: Throwable)(select: PartialFunction[Throwable, A]): Option[A] =
    val seen = Collections.newSetFromMap(new IdentityHashMap[Throwable, java.lang.Boolean])
    val matching = select.lift
    @scala.annotation.tailrec
    def visit(pending: List[Throwable]): Option[A] = pending match
      case Nil => None
      case head :: rest if !seen.add(head) => visit(rest)
      case head :: rest => matching(head) match
        case found @ Some(_) => found
        case None => visit(Option(head.getCause).toList ::: head.getSuppressed.toList ::: rest)
    visit(error :: Nil)

  /** A failed release can leave a cache unusable. A terminal fault can be the cause of a
    * failure to report free memory. Neither allows recovery, even under a wrapper.
    */
  private[scallama] def canRecover(error: Throwable): Boolean =
    find(error) {
      case e if e.getSuppressed.nonEmpty => ()
      case e: MemoryFault if e.terminal => ()
    }.isEmpty

  /** The first backend fault in the chain decides. A failed diagnostic can itself be the
    * cause of a genuine shortage. JVM allocation errors have their own handling where the
    * allocation happens.
    */
  private[scallama] def shortage(error: Throwable): Option[Throwable & MemoryFault] =
    find(error) { case fault: (Throwable & MemoryFault) => fault }
      .filter(fault => fault.outOfMemory && canRecover(error))

  /** Retrying in place requires the allocation error itself, not a wrapper. A wrapper such as
    * `KvLost` can mean that the old cache has already been released.
    */
  private[scallama] def allocationFailed(error: Throwable): Boolean = error match
    case _: MemoryFault => shortage(error).isDefined
    case _ => false

  /** Matches a terminal fault on the error itself, in its cause chain, or among its suppressed
    * exceptions. A failed allocation can carry the fault that the clean-up after it found.
    */
  object Terminal:
    def unapply(error: Throwable): Option[Throwable] = find(error) {
      case fault: (Throwable & MemoryFault) if fault.terminal => fault
    }
