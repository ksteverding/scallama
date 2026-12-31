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

    // Check cancellation before asking the iterator for another round. The generator
    // has already drawn any bonus by the time the reader sees the first proposal.
    def interrupted(retain: => Unit): Boolean =
      if closing() then
        retain
        job.abandon(Rejection.Closed)
        true
      else if job.ended then
        retain
        true
      else false

    def end(reason: FinishReason, flush: Boolean = true, token: Option[Int] = None)(retain: => Unit): Unit =
      if !job.ended then
        retain
        if flush then job.flush()
        job.finish(reason, stoppedBy = token)

    def full(held: Int): Unit =
      def finish() = end(FinishReason.Context) {
        val through = prompt.length + job.completionTokens
        if session.position > through then session.truncate(through): Unit
      }
      if held < session.contextSize then job.noCapacity(held)(finish()) else finish()

    def consume(round: SpeculativeGenerator.RoundTokens): Boolean =
      val before = prompt.length + job.completionTokens
      def retain(taken: Int): Unit =
        val keep = before + round.decision.stopped(taken).retained
        if session.position > keep then session.truncate(keep): Unit

      @tailrec def write(i: Int): Boolean =
        if i == round.ids.length then true
        else if i > 0 && interrupted(retain(i)) then false
        else
          val id = round.ids(i)
          if i < round.decision.accepted then drafts.accepted += 1
          if stop(id) then
            end(FinishReason.Stop, token = Some(id))(retain(i + 1))
            false
          else
            val ends = job.accept(id)
            job.deliver()
            if ends then
              end(FinishReason.Stop, flush = false)(retain(i + 1))
              false
            else write(i + 1)
      write(0)

    @tailrec def deliver(rounds: Iterator[SpeculativeGenerator.RoundTokens]): Unit =
      if !interrupted(()) then
        Try(rounds.find(_.ids.nonEmpty)) match
          case Failure(error: ContextOverflow) => full(error.available)
          case Failure(other) => throw other
          case Success(None) =>
            if job.completionTokens >= job.request.maxTokens then end(FinishReason.Length)(())
            else full(prompt.length + job.completionTokens)
          case Success(Some(round)) => if consume(round) then deliver(rounds)
    // Both proposers read the target prompt before handing back the iterator.
    Try(bursts) match
      case Failure(error: ContextOverflow) if error.available < session.contextSize => full(error.available)
      case Failure(other) => throw other
      case Success(rounds) =>
        job.promptDone(): Unit
        deliver(rounds)
