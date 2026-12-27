package scallama

import scallama.model.{CheckStates, Input, LogitRows, Transformer, VerificationShortage}
import scala.annotation.tailrec
import scala.collection.mutable

/** The lookup pass is prepared after admission, prompt sharing and mandatory page reservation.
  * A request's index follows its committed session history plus the inputs about to
  * be evaluated. Rejected proposals therefore never enter it.
  *
  * A model that remembers can go back only to a state that a pass kept, and passes keep states for a
  * sequence they read alone (`CheckStates`): it is drafted for while one request runs. Such a check has the
  * numbers of plain steps. It may begin with tokens that are already the answer's and that the pass before
  * read beyond the place it went back to (`Steps.checked`).
  */
private final class LookupDrafting[M <: Transformer & Singleton](val model: M, options: EngineOptions, most: Int = Int.MaxValue):
  import LookupDrafting.*

  private type Batch = Seq[(Job, model.Session, Array[Input])]
  private val texts = mutable.Map.empty[Job, PromptLookup.Index]
  private val bursts = mutable.Map.empty[Job, Burst]
  /** The requests of a check that found no memory. They are drafted for no more. */
  private val refused = mutable.Set.empty[Job]
  private val timings = mutable.Map.empty[Shape, DraftLength.Timing].withDefaultValue(DraftLength.Timing())
  /** One for each class of proposals. What such proposals were worth to one request holds for the next. */
  private val gates = Vector.fill(PromptLookup.Trusts)(LookupGate())

  private val remembers = model.config.remembers
  private val lanes = if remembers then 1 else most
  private val rows = Transformer.MaxLogitRows.min(model.maxPass).min(if remembers then CheckStates.Rows else Int.MaxValue)
  if remembers then model.backend.onKvShortage(() => CheckStates.giveBack(model), last = true)

  def invalidate(): Unit = timings.clear()

  def forget(job: Job): Unit =
    gates.foreach(_.begun())
    texts.remove(job): Unit
    bursts.remove(job): Unit
    refused.remove(job): Unit

  /** The rows of a pass whose logits its checks need. */
  def asked(batch: Batch): LogitRows =
    val checks = batch.map((job, _, _) => bursts.get(job))
    LogitRows(checks.map(_.fold(1)(_.rows)), known = checks.flatten.map(_.known).sum)

  private def decode(job: Job): Boolean = job.completionTokens > 0 && job.pendingCount == 0

  private def eligible(job: Job): Boolean =
    job.constrained.isEmpty && job.aloud.isEmpty && job.prompt.sources.isEmpty && job.request.logProbs.isEmpty && !refused(job)

  // The top-k projection clips its output to the model vocabulary.
  private def output(few: Option[Int]): Option[Int] = few.map(_.min(model.config.vocabSize))

  /** Each timing describes the requests actually stepped, the projected scores per row and
    * the number of additional rows. Mixed prefill/decode passes supply no samples.
    */
  def timed(batch: Batch, rows: Int, few: Option[Int], nanos: Long): Unit =
    if nanos > 0 && batch.forall((job, _, _) => decode(job)) then
      val shape = Shape(batch.size, output(few), rows - batch.size)
      timings(shape) = timings(shape).observe(nanos, now = timings.valuesIterator.map(_.count).sum)

  /** Only evaluation can signal a recoverable shortage. No verdict or sampled token
    * has been published. The model rolled back its KV writes, or read the answer again from
    * its last mark, which a long answer does not do twice.
    */
  def run(batch: Batch)(compute: Batch => Unit): Unit =
    try compute(prepare(batch))
    catch case _: VerificationShortage =>
      bursts.clear()
      refused ++= batch.map(_._1)
      compute(batch)

  /** The most rows a pass can check from `position`: attention that chooses blocks begins at one place of a
    * text, and the rows before it and behind it are computed in different ways.
    */
  private def alike(position: Int): Int =
    model.config.indexer.map(_.exactUntil - position).filter(_ > 0).getOrElse(Int.MaxValue)

  def prepare(batch: Batch): Batch =
    val plain = batch.size
    val known = batch.map(_._3.length - 1).sum
    if plain > lanes || !batch.forall((job, _, _) => decode(job)) || known > 0 && !remembers ||
        !remembers && !model.backend.widthIndependent && batch.exists(lane => options.keepsWidth(lane._1.request.sampling)) then batch
    else
      val few = output(Option.when(batch.forall(_._1.few.isDefined))(batch.flatMap(_._1.few).max))
      def timing(extra: Int) = timings(Shape(plain, few, extra))
      // Classes can alternate trials. Give a new shape a plain sample after a widened one
      // even when a proposal of a different class would otherwise take the next trial.
      val baseline = timing(0)
      if known == 0 && baseline.count < DraftLength.Trials && timing(1).count > baseline.count then
        gates.foreach(_.plainTurn())
        batch
      else
        val planned = batch.scanLeft(Plan(known, plain.toDouble, None)) { case (previous, (job, session, now)) =>
          val used = previous.rows
          // A sequence that may go on past its context drafts only into the rows its cache holds
          // now: room made for a burst could take rows out of it sooner than the answer would. So does one
          // that remembers: a cache that grows can take the memory of what a check goes back to.
          // Growing a contiguous CUDA cache can release it before the replacement is allocated.
          // A paged cache reserves the full context and still takes pages on demand.
          val held = if session.goesOn || remembers || model.backend.cudaOrdinal.isDefined then session.reservedPositions - session.position - now.length else Int.MaxValue
          val limit = List(PromptLookup.Most, rows - plain - used, job.request.maxTokens - job.completionTokens,
            session.contextSize - session.position - now.length, held, alike(session.position) - now.length).min
          val room = (limit to 1 by -1).find(k => session.history.takesBack(now.length + k, keepNew = 0)).getOrElse(0)
          val base = timing(used).measured
          def cost(k: Int) = for before <- base; after <- timing(used + k).measured yield after / before - 1
          // One unknown increment per pass. A second lane can spend the measured cost of
          // the rows already selected, including what those rows are expected to produce.
          // Once rows were taken out of its cache, a sequence is drafted for no more.
          if room == 0 || !eligible(job) || session.cutAway > 0 || used > 0 && base.isEmpty then previous.withoutBurst
          else
            val burst = for
              found <- matching(job, session, now, room)
              gate = gates(found.trust)
              k <- gate.burst(found.tokens.length, previous.tokens, cost)
              if (!remembers || CheckStates.ready(model, session.contextSize)) && session.capacity.reserveOptional(now.length + k)
            yield
              val ids = found.tokens.take(k)
              Plan(used + k, previous.tokens + gate.expected(k), Some(Burst(now.length - 1, ids, found.trust)))
            burst.getOrElse(previous.withoutBurst)
        }
        batch.lazyZip(planned.tail).map { case (part @ (job, session, now), plan) =>
          // Known tokens are read as a check is, each with the numbers of a plain step, though nothing is proposed.
          val check = plan.burst.orElse(Option.when(now.length > 1)(Burst(now.length - 1, Array.emptyIntArray, 0)))
          check.foreach(bursts(job) = _)
          check.fold(part)(burst => (job, session, now ++ Input.tokens(burst.ids)))
        }

  private def matching(job: Job, session: model.Session, now: Array[Input], limit: Int): Option[PromptLookup.Proposal] =
    val text = texts.getOrElseUpdate(job, PromptLookup.Index(Array.emptyIntArray))
    val fresh = (text.length until session.position).iterator.map(session.history.apply) ++ now
    text.add(fresh.map(_.fold(identity)((_, _) => throw IllegalStateException("lookup requires a text history"))))
    text.draft(limit)

  /** What the model says of the tokens proposed for `job`. It draws after each token as in plain steps, and a
    * proposal stays where it is the token drawn: so the answer has the model's distribution, and with a seed the
    * draws of plain steps.
    */
  def verdict(job: Job, rows: IndexedSeq[Array[Float] | Top], nanos: => Long): Option[Drafting.Verdict] =
    bursts.remove(job).map { burst =>
      import burst.{ids, known}
      require(rows.length == burst.rows)
      @tailrec def check(i: Int): Drafting.Verdict =
        if i == ids.length then Drafting.Verdict(ids.toVector, None, known)
        else
          val token = job.sampler.draw(rows(known + i) match
            case top: Top          => job.sampler.distribution(top)
            case all: Array[Float] => job.sampler.distribution(all))
          if token == ids(i) then check(i + 1) else Drafting.Verdict(ids.take(i).toVector, Some(token), known)
      job.drafts.drafted += ids.length
      job.drafts.verifyNanos += nanos
      val verdict = check(0)
      if ids.nonEmpty then gates(burst.trust).note(ids.length, verdict.kept.length)
      verdict
    }

private object LookupDrafting:
  private case class Shape(requests: Int, few: Option[Int], extra: Int)

  private case class Plan(rows: Int, tokens: Double, burst: Option[Burst]):
    def withoutBurst: Plan = copy(burst = None)

  /** What a pass checks for a request: `ids`, proposals of the class `trust`, behind `known` tokens of its answer that
    * are read again and its pending one.
    */
  private case class Burst(known: Int, ids: Array[Int], trust: Int):
    def rows: Int = known + 1 + ids.length
