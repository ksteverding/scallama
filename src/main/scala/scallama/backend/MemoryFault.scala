package scallama.backend

/** A failure that can say that a device ran out of memory, so that the code above a backend
  * (the model, the scheduler) can tell a shortage from any other fault without knowing which
  * backend raised it. The CUDA backend's error is one.
  */
trait MemoryFault:
  def outOfMemory: Boolean

  /** Whether the device cannot go on after it: nothing above a backend recovers from that. */
  def terminal: Boolean

object MemoryFault:
  private[scallama] def find[A](error: Throwable)(select: PartialFunction[Throwable, A]): Option[A] =
    val seen = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap[Throwable, java.lang.Boolean])
    val matching = select.lift
    @scala.annotation.tailrec
    def visit(pending: List[Throwable]): Option[A] = pending match
      case Nil => None
      case head :: rest if !seen.add(head) => visit(rest)
      case head :: rest => matching(head) match
        case found @ Some(_) => found
        case None => visit(Option(head.getCause).toList ::: head.getSuppressed.toList ::: rest)
    visit(error :: Nil)

  /** A failed release can leave a cache unusable. A terminal fault can be the cause of
    * the failure to report free memory. Neither permits recovery, even under a wrapper.
    */
  private[scallama] def canRecover(error: Throwable): Boolean =
    find(error) {
      case e if e.getSuppressed.nonEmpty => ()
      case e: MemoryFault if e.terminal => ()
    }.isEmpty

  /** The first backend fault decides. A failed diagnostic can itself be the cause of a
    * genuine shortage. JVM allocation errors have their own handling at the allocation site.
    */
  private[scallama] def shortage(error: Throwable): Option[Throwable & MemoryFault] =
    find(error) { case fault: (Throwable & MemoryFault) => fault }
      .filter(fault => fault.outOfMemory && canRecover(error))

  /** Retrying in place requires the allocation error itself. A wrapper such as KvLost
    * can mean that the old cache has already been released.
    */
  private[scallama] def allocationFailed(error: Throwable): Boolean = error match
    case _: MemoryFault => shortage(error).isDefined
    case _ => false

  /** A terminal fault, on the error itself, under it as its cause, or among what it suppressed
    * (a failed allocation can carry the fault that the clean-up after it found).
    */
  object Terminal:
    def unapply(error: Throwable): Option[Throwable] = find(error) {
      case fault: (Throwable & MemoryFault) if fault.terminal => fault
    }
