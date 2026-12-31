package scallama.model

import scallama.backend.{Backend, KvWrites, MemoryFault, StablePass}
import scala.util.control.NonFatal

/** A verification ran out of scratch before its inputs were committed. */
private[scallama] final class VerificationShortage(cause: Throwable) extends RuntimeException(cause)

private[scallama] object VerificationShortage:
  /** A check of several rows of a sequence that remembers. Each row is a step of the
    * sequence's text and has the numbers of one.
    *
    * @param apart     whether every row reads the weights for itself
    * @param retryable whether a check that finds no memory leaves the sequence as it was,
    *                  so that a plain step can follow
    */
  private[model] def check[A](backend: Backend, session: Transformer#Session, rows: Int, mark: Int, apart: Boolean, retryable: Boolean)(run: => A): A =
    def checked = backend.expertPass(true, steps = rows)(backend.stablePass(if apart then StablePass.Prediction else StablePass.Check)(run))
    if retryable then replaying(session, mark, apart)(checked) else checked

  /** A check can overwrite the current recurrent state before any of its tokens is
    * committed. Only on failure, save the suffix that was already committed. Replay its
    * known tokens one at a time, without drawing or emitting them. The rows of the check
    * are not in the history yet.
    */
  private def replaying[A](session: Transformer#Session, mark: Int, apart: Boolean)(run: => A): A =
    try run
    catch case e if MemoryFault.allocationFailed(e) =>
      val suffix = Array.tabulate(session.position - mark)(i => session.history(mark + i).fold(identity)((_, _) => throw e))
      try
        session.rewindToMark()
        for token <- suffix do session.evalEachTop(Array(token), 1, decode = apart): Unit
      catch case NonFatal(failed) =>
        if failed ne e then failed.addSuppressed(e)
        throw failed
      throw VerificationShortage(e)

  /** Every sequence already owns its mandatory KV row. Keep that reservation for the retry,
    * release any later pages, and account for old keys overwritten in a ring. The caller can
    * replay from the current position because no history was committed.
    */
  def attempt[A](model: Transformer)(parts: Seq[(model.Session, Array[Input])])(run: => A): A =
    require(model.config.memory.isEmpty, "retryable verification requires rewindable KV")
    require(parts.forall((s, inputs) => s.history.takesBack(inputs.length, keepNew = 0)), "verification cannot retry from the committed prefix")
    KvWrites.track {
      try model.backend.passScratch(run)
      catch case e if MemoryFault.allocationFailed(e) =>
        parts.foreach((session, inputs) => session.capacity.retryVerification(inputs.length))
        throw VerificationShortage(e)
    }
