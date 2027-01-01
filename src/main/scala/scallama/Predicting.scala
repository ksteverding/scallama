package scallama

import scallama.backend.MemoryFault
import scallama.model.{Fork, Input, NextToken, Transformer, VerificationShortage}
import scala.annotation.tailrec

/** A request that runs alone can check the pending token and a Qwen4 proposal in one pass. The target's next
  * token always wins. On a miss, the first row still counts. Discard the second and use the
  * target's token as the next pending input.
  */
private final class Predicting(model: Transformer, draft: NextToken[?], metrics: Metrics, closing: () => Boolean, options: EngineOptions,
    asked: () => Boolean = () => false, copies: (Job, Transformer#Session) => Boolean = (_, _) => false, clock: () => Long = () => System.nanoTime()):
  private def id(input: Input) = input.fold(identity)((_, _) => throw IllegalStateException("a prediction needs only tokens"))

  // Only the scheduler thread advances this cache, one prompt pass at a time.
  private final case class Cache(owner: Transformer#Session, through: Option[Int], prefixes: Map[Int, Int], saved: Option[Int] = None,
      paused: Option[Int] = None)
  private var cache = Option.empty[Cache]
  // A different shortlist or a seeded answer can take another target path.
  private val measurements = scala.collection.mutable.Map.empty[(Int, Boolean), DraftLength]
  private def times(job: Job): Option[DraftLength] =
    job.few.filter(_ => options.adapting && options.assistantAsComes && options.assistantModel.isEmpty).map { width =>
      measurements.getOrElseUpdate((width, job.request.sampling.seed.isDefined), DraftLength())
    }
  private val work = DraftLength.Work(1, 0, dense = false)

  /** Whether the layer can draft now. It rests while conversations have the place of experts,
    * as its own experts and its cache would keep more of the target's away. It then gives its
    * cache back, and drafts again for a prompt that begins once all experts are on the card.
    */
  private def awake: Boolean = draft.available && {
    val rests = model.backend.expertsBorrow && !model.backend.expertsLentWhole
    if rests then
      cache = cache.map(prior => Cache(prior.owner, None, Map.empty))
      draft.rest()
    !rests
  }

  /** After a pause the scheduler takes one ordinary step, then offers this session again. */
  def paused(session: Transformer#Session): Boolean = cache.exists(prior => prior.paused.isDefined && (prior.owner eq session))

  // A failed pair must be able to replay from the prompt end. Replaying batched prompt
  // rows as single steps could change the answer.
  def ready(session: Transformer#Session, first: Boolean): Boolean =
    if first then Fork.unmarked(session) == 0 else paused(session)

  private def eligible(job: Job): Boolean =
    val request = job.request
    // Leave room after the first check for trials of both lengths, even on misses.
    job.ordinaryText && job.few.isDefined && !options.keepsWidth(request.sampling) && request.maxTokens >= 3 &&
      times(job).forall(t => request.maxTokens >= 3 + 2 * DraftLength.Trials && t.tryPair(work))

  /** A target prefix of length p certifies only p-1 shifted inputs. Remember the extra token at
    * the positions where the target keeps a checkpoint.
    */
  def begin(session: Transformer#Session, generating: Option[Job], from: Int): Unit =
    val own = cache.exists(_.owner eq session)
    val prefixes = cache.fold(Map.empty[Int, Int]) { prior =>
      val same = shared(prior.owner, session, generating).min(from)
      prior.prefixes.filter((at, _) => at <= same)
    }
    // The head read the last of these rows together with the token that followed it then. Another
    // may follow now. That row stays as it is, since the target checks whatever the head proposes.
    val usable = awake && generating.exists(job => eligible(job) && (from == 0 || (from < job.prompt.inputs.length && prefixes.contains(from))))
    // A request that is not drafted for leaves what the head read of another slot's text.
    cache =
      if usable || own || cache.isEmpty then Some(Cache(session, Option.when(usable)(from), prefixes))
      else cache.map(prior => Cache(prior.owner, None, prior.prefixes))

  /** How many of the first rows that the head read for `owner` hold for the prompt in `session` too.
    * Parking can replace a slot's history without replacing the session. Only its unchanged rows
    * can still certify a shifted prefix. A slot that took the beginning of its prompt from
    * another slot goes on from the head's rows of that beginning, if both have one salt.
    */
  private def shared(owner: Transformer#Session, session: Transformer#Session, generating: Option[Job]): Int =
    val stayed = owner.history.stayed
    if owner eq session then stayed
    else if owner.history.cacheSalt != session.history.cacheSalt then 0
    else generating.fold(0)(job => stayed.min(owner.history.boundPrefix(job.prompt.inputs, session.history.sourceKeys)))

  private def shifted(job: Job, start: Int, rows: Int): Array[Int] =
    val prompt = job.prompt.inputs
    Array.tabulate(rows) { i =>
      val at = start + i + 1
      id(if at < prompt.length then prompt(at) else job.pending.head)
    }

  // The head only reads target state. A failed proposal can leave the head partway through a
  // prefix, so forget every saved prediction when memory is short. A failed check can signal
  // a retry once it has restored the committed prefix.
  private def predict(job: Job, next: Array[Int], start: Int, ask: Boolean): Option[Int] =
    try job.drafts.proposing(draft.advance(next, start, ask, options.assistantMinConfidence))
    catch case error if MemoryFault.allocationFailed(error) => throw VerificationShortage(error)

  private def optional[A](fallback: A)(run: => A): A =
    try run
    catch case _: VerificationShortage =>
      cache = None
      draft.close()
      fallback

  /** Consume a partial prompt before the next target pass reuses its streams. */
  def prepare(job: Job, session: Transformer#Session, rows: Int): Unit = optional(()) {
    val end = session.position
    val start = end - rows
    for prior <- cache if awake && (prior.owner eq session) && prior.through.contains(start) && end < job.prompt.inputs.length do
      val next = shifted(job, start, rows)
      predict(job, next, start, ask = false)
      session.history.noted()
      // Another prompt can go on from here only where the target has a mark.
      val saved = if Fork.unmarked(session) == 0 then prior.prefixes.updated(end, next.last) else prior.prefixes
      cache = Some(Cache(session, Some(end), saved))
  }

  /** Called just after the ordinary scheduler has emitted the first token. Returns false to
    * continue with ordinary decode, and true if the job is done.
    */
  def continue(job: Job, session: Transformer#Session, rows: Int, steps: Steps): Boolean = optional(false) {
    val request = job.request
    val stats = job.drafts
    val width = job.few.getOrElse(model.config.vocabSize)

    val timing = times(job)
    val start = session.position - rows
    val resumed = rows > 0 && cache.exists(_.paused.contains(start))
    def room = awake && request.maxTokens - job.completionTokens >= 2 && session.contextSize - session.position > 2

    def record(start: Long, n: Int): Unit =
      val elapsed = System.nanoTime() - start
      metrics.passed(1, n, elapsed)
      model.backend.passed(1, n, elapsed)
      if n == 2 then
        stats.verifyPasses += 1
        stats.verifyNanos += elapsed

    def check(pending: Int, guess: Option[Int]): Option[Array[Int]] =
      val began = System.nanoTime()
      guess match
        case None =>
          val one = session.evalEachTop(Array(pending), width).head
          record(began, 1)
          Option.unless(steps.advance(job, session, one))(Array(id(job.pending.head)))
        case Some(token) =>
          session.checkPair(Array(pending, token), width, decode = false) { pair =>
            stats.drafted += 1
            record(began, 2)
            val result = Drafting.check(job.sampler, pair, count = 1, known = 0)(_ => token, _ => None)
            val decision = steps.checked(job, session, pair, result)
            Option.unless(decision.ended) {
              // Shift each retained row by the token that followed it. The last
              // successor is the target's sampled correction or bonus.
              val next = id(job.pending.head)
              if decision.retained == 1 then Array(token, next) else Array(next)
            }
          }

    // Use the same single-row profile as the ordinary scheduler, including during replay.
    def verify(pending: Int, guess: Option[Int]): Option[Array[Int]] =
      if request.sampling.seed.isEmpty then model.backend.unseededStep(check(pending, guess))
      else check(pending, guess)

    // The scheduler reads its inbox, relieves the host and publishes occupancy only between
    // steps. Hand the step back when a command waits or after a bounded run. The head has read
    // through `position`, so the proposal is dropped and the next ordinary row re-enters there.
    // A repeated prompt still needs the position and proposal saved at the end of the prompt.
    def pause(position: Int, rounds: Int, held: Boolean): Boolean =
      val due = !held || asked() || rounds >= Predicting.RoundsPerStep
      if due then cache = cache.map(_.copy(paused = Some(position)))
      due

    @tailrec def round(next: Array[Int], start: Int, repeat: Boolean = false, rounds: Int = 0): Boolean =
      job.deliver()
      if job.ended then true
      else if !room || closing() || timing.exists(_.prefersPlain(work)) then false
      else
        val position = session.position
        val prompt = position == job.prompt.inputs.length
        // A pair crossing the first sparse row would change the reduction of the row before it.
        // Growing CUDA KV can release the old allocation. Only the next mandatory
        // step may risk that, never a proposal.
        val held = model.backend.cudaOrdinal.isEmpty || session.reservedPositions - position >= 2
        val pair = session.canCheckPair && held
        // A prompt and a forced single row give no comparable decode time. In a plain
        // trial finish the proposal before starting the clock to keep the cache current
        // without charging the target for work it would never do on its own.
        val trial = timing.filter(_ => !prompt && pair)
        val length = trial.fold(1)(_.choosePair(work))
        val began = if trial.nonEmpty && length == 1 then clock() else 0L
        val proposal = if repeat then cache.flatMap(_.saved).filter(_ => pair)
          else predict(job, next, start, pair)
        val guess = if length == 1 then proposal else None
        if prompt && !repeat then
          session.history.noted()
          cache = cache.map(prior => Cache(session, Some(position), prior.prefixes.updated(position, next.last), guess))
        if job.ended then true
        // The target has already admitted the pending token. If only that row fits, return it
        // untouched to the ordinary scheduler.
        // The head cannot come back to an answer once a pass has checked copies.
        else if closing() || (!prompt && copies(job, session)) || pause(position, rounds, held) || (guess.isDefined && !session.capacity.reserveOptional(2)) then false
        else
          val since = if length == 0 then clock() else began
          verify(next.last, guess) match
            case None => true
            case Some(tokens) =>
              for measure <- trial do
                measure.passed(DraftLength.Round(work, length), clock() - since)
                if length == 1 then measure.checked(0, tokens.length == 2)
              round(tokens, position, rounds = rounds + 1)

    cache = cache.map(_.copy(paused = None))
    // The layer's steps return a shortlist. A grammar or a request for probabilities needs every score.
    room && job.ordinaryText && job.few.isDefined && cache.exists { prior =>
      (prior.owner eq session) && (resumed || prior.through.contains(start)) && {
        if rows > 0 then round(shifted(job, start, rows), start)
        else
          // A complete hit reuses the target's scores. The head also read the first emitted
          // token, so require it to agree before reusing KV.
          val pending = id(job.pending.head)
          eligible(job) && session.history.stayed >= start && prior.prefixes.get(start).contains(pending) && round(Array(pending), start, repeat = true)
      }
    }
  }

private object Predicting:
  /** Rounds one scheduler step may run before the loop sees its inbox again. */
  val RoundsPerStep = 32
