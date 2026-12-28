package scallama

import scallama.backend.MemoryFault
import scallama.model.{Input, NextToken, Transformer, VerificationShortage}
import scala.annotation.tailrec

/** One sequence can check the pending token and a Qwen4 proposal in one pass. The target's next
  * token always wins. On a miss, the first row still counts. Discard the second and use the
  * target's token as the next pending input.
  */
private final class Predicting(model: Transformer, draft: NextToken[?], metrics: Metrics, closing: () => Boolean, options: EngineOptions,
    asked: () => Boolean = () => false):
  private def id(input: Input) = input.fold(identity)((_, _) => throw IllegalStateException("a prediction needs only tokens"))

  // Only the scheduler thread advances this cache, one prompt pass at a time.
  private final case class Cache(owner: Transformer#Session, through: Option[Int], prefixes: Map[Int, Int], saved: Option[Int] = None,
      paused: Option[Int] = None)
  private var cache = Option.empty[Cache]

  /** After a pause the scheduler takes one ordinary step, then offers this session again. */
  def paused(session: Transformer#Session): Boolean = cache.exists(prior => prior.paused.isDefined && (prior.owner eq session))

  private def eligible(job: Job): Boolean =
    val request = job.request
    job.ordinaryText && job.few.isDefined && !options.keepsWidth(request.sampling) && request.maxTokens >= 3

  /** A target prefix of length p certifies only p-1 shifted inputs. Remember the extra token at
    * turn boundaries, where the target keeps a checkpoint.
    */
  def begin(session: Transformer#Session, generating: Option[Job], from: Int): Unit =
    val prefixes = cache.filter(_.owner eq session).fold(Map.empty[Int, Int])(_.prefixes.filter((at, _) => at <= from))
    val usable = generating.exists { job =>
      eligible(job) && (from == 0 || (from < job.prompt.inputs.length && prefixes.get(from).contains(id(job.prompt.inputs(from)))))
    }
    cache = Some(Cache(session, Option.when(usable)(from), prefixes))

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
      fallback

  /** Consume a partial prompt before the next target pass reuses its streams. */
  def prepare(job: Job, session: Transformer#Session, rows: Int): Unit = optional(()) {
    val end = session.position
    val start = end - rows
    for prior <- cache if prior.through.contains(start) && end < job.prompt.inputs.length do
      val next = shifted(job, start, rows)
      predict(job, next, start, ask = false)
      val saved = if job.restsAt(end) then prior.prefixes.updated(end, next.last) else prior.prefixes
      cache = Some(Cache(session, Some(end), saved))
  }

  /** Called just after the ordinary scheduler has emitted the first token. Returns false to
    * continue with ordinary decode, and true if the job is done.
    */
  def continue(job: Job, session: Transformer#Session, rows: Int, steps: Steps): Boolean = optional(false) {
    val request = job.request
    val stats = job.drafts
    val width = job.few.getOrElse(model.config.vocabSize)

    def room = request.maxTokens - job.completionTokens >= 2 && session.contextSize - session.position > 2

    def record(start: Long, n: Int): Unit =
      val elapsed = System.nanoTime() - start
      metrics.passed(1, n, elapsed)
      model.backend.passed(1, n, elapsed)
      if n == 2 then
        stats.verifyPasses += 1
        stats.verifyNanos += elapsed

    def verify(pending: Int, guess: Option[Int]): Option[Array[Int]] =
      val began = System.nanoTime()
      guess match
        case None =>
          val one = session.evalEachTop(Array(pending), width, decode = true).head
          record(began, 1)
          Option.unless(steps.advance(job, session, one))(Array(id(job.pending.head)))
        case Some(token) =>
          session.checkPair(Array(pending, token), width) { pair =>
            stats.drafted += 1
            record(began, 2)
            // Draw only from the target, in the order of ordinary decode.
            // On a hit, `checked` draws the bonus. The token it samples, which
            // need not be the likeliest of its row, also shifts the prediction layer.
            val actual = job.sampler.sample(pair.head)
            val accepted = token == actual
            val verdict = if accepted then Drafting.Verdict(Vector(token), None) else Drafting.Verdict(Vector.empty, Some(actual))
            if steps.checked(job, session, pair, verdict) then None
            else if accepted then Some(Array(actual, id(job.pending.head)))
            else Some(Array(actual))
          }

    // The scheduler reads its inbox, relieves the host and publishes occupancy only between
    // steps. Hand the step back when a command waits or after a bounded run. The head has read
    // through `position`, so the proposal is dropped and the next ordinary row re-enters there.
    // A repeated prompt still needs the position and proposal saved at the end of the prompt.
    def pause(position: Int, rounds: Int): Boolean =
      val due = asked() || rounds >= Predicting.RoundsPerStep
      if due then cache = cache.map(_.copy(paused = Some(position)))
      due

    @tailrec def round(next: Array[Int], start: Int, repeat: Boolean = false, rounds: Int = 0): Boolean =
      job.deliver()
      if job.ended then true
      else if !room || closing() then false
      else
        val position = session.position
        // At the first sparse row, a pair would make its dense predecessor use a different
        // reduction. Advance both caches by just that row.
        val guess = if repeat then cache.flatMap(_.saved)
          else predict(job, next, start, session.canCheckPair)
        if position == job.prompt.inputs.length && !repeat then
          cache = cache.map { prior =>
            val turns = prior.prefixes.filter((at, _) => job.restsAt(at))
            Cache(session, Some(position), turns.updated(position, next.last), guess)
          }
        if job.ended then true
        // The target has already admitted the pending token. If only that row fits, return it
        // untouched to the ordinary scheduler.
        else if closing() || pause(position, rounds) || (guess.isDefined && !session.capacity.reserveOptional(2)) then false
        else verify(next.last, guess) match
          case None => true
          case Some(tokens) => round(tokens, position, rounds = rounds + 1)

    val start = session.position - rows
    val resumed = cache.exists(_.paused.contains(start))
    cache = cache.map(_.copy(paused = None))
    room && cache.exists { prior =>
      (prior.owner eq session) && (resumed || prior.through.contains(start)) && {
        if rows > 0 then round(shifted(job, start, rows), start)
        else
          // A complete hit reuses the target's scores. The head also read the first emitted
          // token, so require it to agree before reusing KV.
          val pending = id(job.pending.head)
          eligible(job) && prior.prefixes.get(start).contains(pending) && round(Array(pending), start, repeat = true)
      }
    }
  }

private object Predicting:
  /** Rounds one scheduler step may run before the loop sees its inbox again. */
  val RoundsPerStep = 32
