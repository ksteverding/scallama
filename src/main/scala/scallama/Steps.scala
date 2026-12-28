package scallama

import scallama.model.{Input, Transformer}
import scala.annotation.tailrec
import scala.collection.mutable
import scala.util.control.NonFatal

/** A step failed, and the sequence could not be returned to a usable position. The session
  * must not be offered again.
  */
private[scallama] final class StepRepairFailed(cause: Throwable, repair: Throwable)
    extends RuntimeException("the sequence could not be rewound after a failed step", cause):
  if repair ne cause then addSuppressed(repair)

/** Takes the step of a request's answer after a pass. The step is one token taken from the
  * logits the pass made, or several tokens when the pass checked drafted tokens, or the end
  * of the answer when it has come. The scheduler owns this and calls it on its own thread.
  *
  * @param speaking the answers that are being spoken, which the scheduler keeps
  */
private final class Steps(stopTokens: Set[Int], speaking: mutable.Map[Job, Talk], noteDraft: (Int, Boolean) => Unit):
  private def fatal(error: Throwable): Boolean = error match
    case _: VirtualMachineError => true
    case scallama.cuda.CudaError.Terminal(_) => true
    case _ => false

  private def end(job: Job, session: Transformer#Session, reason: FinishReason, flush: Boolean, stoppedBy: Option[Int] = None): Boolean =
    if flush then job.flush()
    speaking.remove(job).filter(_ => !job.ended).foreach(_.close())
    job.finish(reason, leftOut = session.cutAway, held = session.reservedPositions, stoppedBy = stoppedBy)
    true

  private def exhausted(job: Job) = job.completionTokens >= job.request.maxTokens

  /** Ends the answer of `job` where it is now, as a full context does: there is no memory for
    * its sequence to continue.
    */
  def cut(job: Job, session: Transformer#Session): Unit = end(job, session, FinishReason.Context, flush = true): Unit

  /** Continues with `token`, which the model wrote, unless the answer ends with it. */
  private def written(job: Job, session: Transformer#Session, token: Int, logits: Array[Float] | Top, inThought: Boolean = false): Boolean =
    if job.accept(token, logits, inThought) then end(job, session, FinishReason.Stop, flush = false)
    else if job.constrained.exists(_.closed) then end(job, session, FinishReason.Stop, flush = true)
    else if exhausted(job) then end(job, session, FinishReason.Length, flush = true)
    else
      job.pending = Array(Input.token(token))
      false

  /** The same as `written` for a token of the text. This ends the answer if the token is one
    * of those that end it.
    */
  private def said(job: Job, session: Transformer#Session, token: Int, logits: Array[Float] | Top, inThought: Boolean = false): Boolean =
    if stopTokens(token) && !job.request.pastEnd then end(job, session, FinishReason.Stop, flush = true, stoppedBy = Some(token)) else written(job, session, token, logits, inThought)

  /** Takes the next step of `job`. The step is a token sampled from `logits` (all of them,
    * or the largest few where the sampler needs no more), or, in a spoken answer, perhaps a
    * frame of speech made from the model's `state`. Returns true when the job has ended.
    * When the model's `own` token is known already, that token is taken and nothing is
    * sampled. It is the token the model wrote in place of a drafted token that it did not
    * keep.
    */
  def advance(job: Job, session: Transformer#Session, logits: Array[Float] | Top,
      state: Int => Array[Float] = _ => throw IllegalStateException("a saved text prompt has no speech state"), row: Int = 0, own: Option[Int] = None): Boolean =
    // A job whose text could not be handed to the client while the pass was computed has
    // already failed there.
    // A job that has ended has no sound left to send, so retirement must not write to a client.
    if job.ended then
      speaking.remove(job): Unit
      true
    else if exhausted(job) then end(job, session, FinishReason.Length, flush = true)
    else if !session.capacity.roomForNext then
      val held = session.position - session.cutAway
      if held < session.contextSize then job.noCapacity(held)(cut(job, session))
      else cut(job, session)
      true
    else
      speaking.get(job) match
        case None =>
          // Sampling the last token of a thought advances the grammar to the call header.
          val inThought = job.constrained.exists(_.inForcedThought)
          val token = own match
            case Some(id) => id
            case None => logits match
              case largest: Top => job.sampler.sample(largest)
              case all: Array[Float] => job.constrained match
                case None => job.sampler.sample(all)
                case Some(sampler) => sampler.sample(all, job.sampler)
          said(job, session, token, logits, inThought)
        case Some(talk) =>
          val all = logits match
            case all: Array[Float] => all
            case _: Top            => throw IllegalStateException("a spoken answer needs all logits of a step")
          talk.next(all, () => state(row)) match
            case Talk.Step.Over(token) => end(job, session, FinishReason.Stop, flush = true, stoppedBy = token)
            case Talk.Step.Word(token) if talk.speechMarker(token) => written(job, session, token, logits)
            case Talk.Step.Word(token) => said(job, session, token, logits)
            case Talk.Step.Frame(heard) =>
              job.spoke()
              // The model reads what the voice made of the frame, in place of a token.
              job.sourceRows = Map(Talk.Fed -> scallama.model.Rows(heard))
              job.pending = Array(Input.row(Talk.Fed, 0))
              false

  /** Takes the steps of `job` after a pass that checked its drafted tokens. `rows(i)` is what
    * follows the `i`-th input of the pass: the job's pending token first, then the drafted
    * tokens. The tokens the model keeps become part of the answer as if the model had
    * written them one by one, up to where the answer ends. The session is taken back to the
    * last kept token, because a drafted token that was not kept, and what followed it, was
    * read for nothing. The step after the kept tokens is the model's own: its token in place
    * of the one it did not keep, or one sampled after the last kept token where it kept them
    * all. A session that remembers may go back further, to a state that the pass kept. Then
    * the tokens from there on are pending again, before the new token. Returns true when the
    * job has ended.
    */
  def checked(job: Job, session: Transformer#Session, rows: IndexedSeq[Array[Float] | Top], verdict: Drafting.Verdict): Boolean =
    import verdict.{kept, known}
    val pending = session.position - rows.length + 1 + known
    def rewind(went: Int): Int =
      val left = session.truncate(pending + went)
      require(left >= pending && left <= pending + went, s"the cache went back to $left where ${pending + went} positions were to be kept")
      left - pending
    @tailrec def write(i: Int): Int =
      if job.ended || i == kept.length then i
      else
        // A terminal token counts as accepted, even when `finish`, called inside `said`,
        // publishes the counters.
        job.drafts.accepted += 1
        noteDraft(i, true)
        if said(job, session, kept(i), rows(known + i)) then i else write(i + 1)
    try
      val went = write(0)
      val stayed = rewind(went)
      job.ended || {
        verdict.correction.foreach(_ => noteDraft(went, false))
        advance(job, session, rows(known + went), own = verdict.correction) || {
          if stayed < went then job.pending = Input.tokens(kept.slice(stayed, went).toArray) ++ job.pending
          false
        }
      }
    catch
      case terminal if fatal(terminal) => throw terminal
      case NonFatal(e) =>
        // A callback that finishes the job may throw before `write` can report the prefix it
        // consumed.
        try rewind(0): Unit
        catch
          case terminal if fatal(terminal) => throw terminal
          case NonFatal(repair) => throw StepRepairFailed(e, repair)
        throw e
