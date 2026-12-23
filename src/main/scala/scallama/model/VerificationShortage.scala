package scallama.model

import scallama.backend.{Backend, KvWrites, MemoryFault, StablePass}

/** A verification ran out of scratch before its inputs were committed. */
private[scallama] final class VerificationShortage(cause: Throwable) extends RuntimeException(cause)

private[scallama] object VerificationShortage:
  def allocationFailed(error: Throwable): Boolean = error match
    case e: MemoryFault => e.outOfMemory && error.getSuppressed.isEmpty && MemoryFault.Terminal.unapply(error).isEmpty
    case _              => false

  /** A check of several rows of a sequence that remembers: each is a step of its text and has the numbers of one.
    *
    * @param apart     whether every row reads the weights for itself
    * @param retryable whether a check that finds no memory leaves the sequence as it was, for a plain step
    */
  private[model] def check[A](backend: Backend, session: Transformer#Session, rows: Int, mark: Int, apart: Boolean, retryable: Boolean)(run: => A): A =
    def checked = backend.expertPass(true, steps = rows)(backend.stablePass(if apart then StablePass.Prediction else StablePass.Check)(run))
    if retryable then replaying(session, mark)(checked) else checked

  /** A check can overwrite live recurrent state before any of its tokens
    * is committed. Save the already committed suffix only on failure.
    * Replay its known tokens one at a time, without drawing or emitting them.
    * The rows of the check have no place in the history yet.
    */
  private def replaying[A](session: Transformer#Session, mark: Int)(run: => A): A =
    try run
    catch case e if allocationFailed(e) =>
      val suffix = Array.tabulate(session.position - mark)(i => session.history(mark + i).fold(identity)((_, _) => throw e))
      try
        session.rewindToMark()
        for token <- suffix do session.evalEachTop(Array(token), 1, decode = true): Unit
      catch case scala.util.control.NonFatal(failed) =>
        if failed ne e then failed.addSuppressed(e)
        throw failed
      throw VerificationShortage(e)

  /** Every lane already owns its mandatory KV row. Keep that reservation for the
    * retry, release any later pages and account for old keys overwritten in a ring.
    * The caller can replay from the current position because no history was committed.
    */
  def attempt[A](model: Transformer)(parts: Seq[(model.Session, Array[Input])])(run: => A): A =
    require(model.config.memory.isEmpty, "retryable verification requires rewindable KV")
    require(parts.forall((s, inputs) => s.history.takesBack(inputs.length, keepNew = 0)), "verification cannot retry from the committed prefix")
    KvWrites.track {
      try model.backend.passScratch(run)
      catch case e if allocationFailed(e) =>
        parts.foreach((session, inputs) => session.capacity.retryVerification(inputs.length))
        throw VerificationShortage(e)
    }
