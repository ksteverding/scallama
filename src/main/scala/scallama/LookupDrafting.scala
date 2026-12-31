package scallama

import scallama.model.{CheckStates, Fork, Input, LogitRows, Transformer, VerificationShortage}
import scala.collection.mutable

/** The lookup pass is prepared after admission, prompt sharing and the mandatory page
  * reservation. A request's index follows its committed session history plus the inputs about
  * to be evaluated. Rejected proposals therefore never enter it.
  *
  * A model that remembers can go back only to a state that a pass kept. Passes keep states for
  * a sequence they read alone (`CheckStates`), so lookup drafts for such a model while one request
  * runs. Such a check has the numbers of plain steps. It may begin with tokens that are already
  * the answer's and that the pass before read beyond the position it went back to (`Steps.checked`).
  */
private final class LookupDrafting[M <: Transformer & Singleton](val model: M, options: EngineOptions, most: Int = Int.MaxValue):
  import LookupDrafting.*

  private type Batch = Seq[BatchEntry[model.Session]]

  // Only the scheduler thread writes these tables. A request keeps its index and any
  // refusal until retirement. The next check consumes its proposals. Timings and the
  // estimates in the gates serve later requests too.
  private val texts = mutable.Map.empty[Job, PromptLookup.Index]
  private val bursts = mutable.Map.empty[Job, LookupDraft]
  /** The requests whose check found no memory. They are not drafted for again. */
  private val refused = mutable.Set.empty[Job]
  private val timings = mutable.Map.empty[Shape, DraftLength.Timing].withDefaultValue(DraftLength.Timing())
  /** One gate for each class of proposals. The value of such proposals to one request carries over to the next. */
  private val gates = Vector.fill(PromptLookup.Trusts)(LookupGate())

  private val remembers = model.config.remembers
  private val lanes = if remembers then 1 else most
  private val rows = Transformer.MaxLogitRows.min(model.maxPass).min(if remembers then CheckStates.Rows else Int.MaxValue)
  if remembers then model.backend.onKvShortage(() => CheckStates.giveBack(model), last = true)

  def forget(job: Job): Unit =
    gates.foreach(_.begun())
    texts.remove(job): Unit
    bursts.remove(job): Unit
    refused.remove(job): Unit

  /** The rows of a pass for which its checks need logits. */
  def asked(batch: Batch): LogitRows =
    val checks = batch.map(part => bursts.get(part.job))
    LogitRows(checks.map(_.fold(1)(_.rows)), known = checks.flatten.map(_.known).sum)

  private def decode(job: Job): Boolean = job.completionTokens > 0 && job.pendingCount == 0

  private def eligible(job: Job): Boolean =
    job.constrained.isEmpty && job.aloud.isEmpty && job.request.logProbs.isEmpty && !refused(job)

  /** Whether a check that finds no memory can be undone. A model that remembers then reads again what
    * came behind its last mark, which it can do with tokens, but not with the rows of an image.
    */
  private def undoable(job: Job, session: model.Session): Boolean =
    !remembers || Fork.unmarked(session) <= session.position - job.prompt.mediaEnd

  // The top-k projection clips its output to the model vocabulary.
  private def output(few: Option[Int]): Option[Int] = few.map(_.min(model.config.vocabSize))

  /** Each timing records the requests actually stepped, the number of projected scores per row
    * and the number of additional rows. Mixed prefill/decode passes give no samples.
    */
  def timed(batch: Batch, rows: Int, few: Option[Int], nanos: Long): Unit =
    if nanos > 0 && batch.forall(part => decode(part.job)) then
      val shape = Shape(batch.size, output(few), rows - batch.size)
      timings(shape) = timings(shape).observe(nanos, now = timings.valuesIterator.map(_.count).sum)

  /** Only evaluation can signal a recoverable shortage. No result or sampled token has been
    * published yet. The model rolled back its KV writes, or read the answer again from its last
    * mark, which a long answer does not do twice.
    */
  def run(batch: Batch)(compute: Batch => Unit): Unit =
    try compute(prepare(batch))
    catch case _: VerificationShortage =>
      bursts.clear()
      refused ++= batch.map(_.job)
      compute(batch)

  /** The most rows a pass can check from `position`. Attention that chooses blocks begins at one
    * position of a text, and rows before and after that position are computed in different ways.
    */
  private def alike(position: Int): Int =
    model.config.indexer.map(_.exactUntil - position).filter(_ > 0).getOrElse(Int.MaxValue)

  private def timing(plain: Int, few: Option[Int], extra: Int) = timings(Shape(plain, few, extra))

  def prepare(batch: Batch): Batch =
    val plain = batch.size
    val known = batch.map(_.inputs.length - 1).sum
    if plain > lanes || !batch.forall(part => decode(part.job)) || known > 0 && !remembers ||
        !remembers && !model.backend.widthIndependent && batch.exists(part => options.keepsWidth(part.job.request.sampling)) then batch
    else
      val few = output(Option.when(batch.forall(_.job.few.isDefined))(batch.flatMap(_.job.few).max))
      // Proposal classes can alternate trials. Give a new shape a plain sample after a trial
      // with extra rows, even when a proposal of another class would otherwise take the next trial.
      val baseline = timing(plain, few, 0)
      if known == 0 && baseline.count < DraftLength.Trials && timing(plain, few, 1).count > baseline.count then
        gates.foreach(_.plainTurn())
        batch
      else
        val planned = batch.scanLeft(Plan(known, plain.toDouble, None)) { (previous, part) =>
          propose(part, previous, plain, few)
        }
        batch.lazyZip(planned.tail).map((part, plan) => append(part, plan))

  private def propose(part: BatchEntry[model.Session], previous: Plan, plain: Int,
      few: Option[Int]): Plan =
    val job = part.job
    val session = part.session
    val now = part.inputs
    val used = previous.rows
    // A sequence that may continue past its context drafts only into the rows its cache holds
    // now. Room made for a draft could take rows out of the cache sooner than the answer would.
    // The same holds for one that remembers: a growing cache can take the memory of what a
    // check goes back to. Growing a contiguous CUDA cache can release the old cache before
    // the replacement is allocated. A paged cache reserves the full context and still takes pages on demand.
    val held = if session.slides || remembers || model.backend.cudaOrdinal.isDefined then session.reservedPositions - session.position - now.length else Int.MaxValue
    val limit = List(PromptLookup.Most, rows - plain - used, job.request.maxTokens - job.completionTokens,
      session.contextSize - session.position - now.length, held, alike(session.position) - now.length).min
    val room = (limit to 1 by -1).find(k => session.history.takesBack(now.length + k, keepNew = 0)).getOrElse(0)
    val base = timing(plain, few, used).measured
    def cost(k: Int) = for before <- base; after <- timing(plain, few, used + k).measured yield after / before - 1
    // One unknown increment per pass. A second sequence can spend the measured cost of the
    // rows already selected, including what those rows are expected to produce. Once rows
    // were removed from its cache, a sequence is not drafted for again.
    if room == 0 || !eligible(job) || !undoable(job, session) || session.cutAway > 0 || used > 0 && base.isEmpty then previous.withoutBurst
    else
      val burst = for
        found <- matching(job, session, now, room)
        gate = gates(found.trust)
        k <- gate.draftRows(found.tokens.length, previous.tokens, cost)
        if (!remembers || CheckStates.ready(model, session.contextSize)) && session.capacity.reserveOptional(now.length + k)
      yield
        val ids = found.tokens.take(k)
        Plan(used + k, previous.tokens + gate.expected(k), Some(LookupDraft(now.length - 1, ids, found.trust)))
      burst.getOrElse(previous.withoutBurst)

  // Even without a proposal, known tokens use the same arithmetic as single steps.
  private def append(part: BatchEntry[model.Session], plan: Plan): BatchEntry[model.Session] =
    val now = part.inputs
    val check = plan.burst.orElse(Option.when(now.length > 1)(LookupDraft(now.length - 1, Array.emptyIntArray, 0)))
    check match
      case Some(burst) =>
        val job = part.job
        bursts(job) = burst
        new BatchEntry(job, part.session, now ++ Input.tokens(burst.ids))
      case None => part

  private def matching(job: Job, session: model.Session, now: Array[Input], limit: Int): Option[PromptLookup.Proposal] =
    read(job, session, now).draft(limit)

  /** The text of `job` up to `now`, the inputs that the next pass reads. */
  private def read(job: Job, session: Transformer#Session, now: Array[Input]): PromptLookup.Index =
    val text = texts.getOrElseUpdate(job, PromptLookup.Index(Array.emptyIntArray))
    // A head can ask at a position whose inputs the text has already.
    val fresh = (text.length until session.position).iterator.map(session.history.apply) ++ now.iterator.drop(text.length - session.position)
    text.add(fresh.map(_.number))
    text

  /** Whether the answer of `job` copies its text, so that checks of several tokens pay more than a head's one. */
  def copies(job: Job, session: Transformer#Session): Boolean = eligible(job) && read(job, session, job.pending).copies

  /** What the model says about the tokens proposed for `job`. It draws after each token as in
    * plain steps, and a proposal is kept when it is the token drawn. So the answer has the
    * model's distribution, and with a seed it has the draws of plain steps.
    */
  def checkDraft(job: Job, rows: IndexedSeq[Array[Float] | Top], nanos: => Long): Option[Drafting.CheckResult] =
    bursts.remove(job).map { burst =>
      import burst.{ids, known}
      require(rows.length == burst.rows)
      job.drafts.drafted += ids.length
      job.drafts.verifyNanos += nanos
      val result = Drafting.check(job.sampler, rows, ids.length, known)(ids.apply, _ => None)
      if ids.nonEmpty then gates(burst.trust).note(ids.length, result.kept.length)
      result
    }

private object LookupDrafting:
  private case class Shape(requests: Int, few: Option[Int], extra: Int)

  private case class Plan(rows: Int, tokens: Double, burst: Option[LookupDraft]):
    def withoutBurst: Plan = copy(burst = None)

  /** What a pass checks for a request: `ids`, proposals of class `trust`, after `known` tokens of
    * its answer that are read again, and after its pending token.
    */
  private case class LookupDraft(known: Int, ids: Array[Int], trust: Int):
    def rows: Int = known + 1 + ids.length
