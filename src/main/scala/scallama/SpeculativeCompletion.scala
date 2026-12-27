package scallama

import scallama.model.{ContextOverflow, NativeDraft, NativeSpeculation, SpeculativeGenerator, Transformer}
import scala.util.{Failure, Success, Try}
import scala.annotation.tailrec

private object SpeculativeCompletion:
  def kept(job: Job, session: Transformer#Session, vocabulary: Int): Boolean =
    job.ordinaryText && session.splitDraft.isDefined && session.promptOutput(job.prompt.inputs, vocabulary).isDefined

  /** Runs `job` to its end with speculative decoding, alone on the engine. */
  def run(
      job: Job,
      session: Transformer#Session,
      proposer: Either[Transformer#Session, NativeDraft],
      options: EngineOptions,
      stopTokens: Set[Int],
      closing: () => Boolean,
  ): Unit =
    val drafts = job.drafts
    val prompt = job.prompt.inputs.flatMap(_.fold(Option(_))((_, _) => None))
    val stop = if job.request.pastEnd then Set.empty[Int] else stopTokens
    def bursts = proposer match
      case Right(native) => NativeSpeculation.bursts(
        session, native, prompt, job.sampler, job.request.maxTokens, stop, options.draftLength, options.assistantMinConfidence, drafts,
      )
      case Left(draft) =>
        val split = session.splitDraft.isDefined
        val width = if split then options.splitDraftWidth else options.draftLength
        val confidence = if split then options.splitDraftConfidence else options.draftMinConfidence
        SpeculativeGenerator.bursts(session, draft, prompt, job.sampler, job.request.maxTokens, stop, width, confidence, drafts)

    def retainConsumed(): Unit =
      val consumed = prompt.length + job.completionTokens
      if session.position > consumed then session.truncate(consumed): Unit

    def end(reason: FinishReason, flush: Boolean = true, token: Option[Int] = None): Unit =
      if !job.ended then
        retainConsumed()
        if flush then job.flush()
        job.finish(reason, stoppedBy = token)

    def full(held: Int): Unit =
      if held < session.contextSize then job.noCapacity(held)(end(FinishReason.Context))
      else end(FinishReason.Context)

    @tailrec def deliver(tokens: Iterator[Int]): Unit =
      if closing() then
        retainConsumed()
        job.abandon(Rejection.Closed)
      else if job.ended then retainConsumed()
      else
        Try(Option.when(tokens.hasNext)(tokens.next())) match
          case Failure(error: ContextOverflow) => full(error.available)
          case Failure(other)              => throw other
          case Success(None) =>
            if job.completionTokens >= job.request.maxTokens then end(FinishReason.Length)
            else full(prompt.length + job.completionTokens)
          case Success(Some(id)) if stop(id) => end(FinishReason.Stop, token = Some(id))
          case Success(Some(id)) =>
            val ends = job.accept(id)
            job.deliver()
            if ends then end(FinishReason.Stop, flush = false) else deliver(tokens)
    // Both proposers read the target prompt before handing back the iterator.
    Try(bursts) match
      case Failure(error: ContextOverflow) if error.available < session.contextSize => full(error.available)
      case Failure(other) => throw other
      case Success(rounds) =>
        job.promptDone(): Unit
        deliver(rounds.flatMap(_.delivering(drafts)))
