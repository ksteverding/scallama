package scallama

import scallama.backend.{KvLost, MemoryFault}
import scallama.model.{DraftRound, Input, Proposer, SpeculativeGenerator, Transformer}
import scallama.sampling.{Distribution, Sampler, SamplingParams}
import scala.collection.mutable

/** Speculative decoding in the passes of the scheduler, with a `Proposer`: the assistant of a Gemma 4 or
  * a small model for the requests of several slots, the prediction layer of a dense Qwen for a request
  * that is alone, Inkling 2 Mini's DSpark draft for a request that is alone, or Muse Glimmer's
  * DFlash2 draft for any number of them. After a pass
  * the proposer drafts a few tokens for every request that continues with text, all of them in step.
  * The next pass reads each request's token and the drafted tokens after it, and says after every one
  * of them what the model would write there.
  * A draft is kept by speculative sampling, as `SpeculativeGenerator` has it: a token `x` is
  * kept with probability `min(1, p(x) / q(x))`, and the first token that is not kept is drawn
  * anew from the excess of `p` over `q`. This gives the target's answer under the arithmetic
  * of the checking pass. A pass then gives a request more than one token, since each row
  * costs less than a pass.
  *
  * A request is drafted for while its answer is plain text (`eligible`); one that is not
  * continues in the same passes with one row. The draft length is chosen while serving
  * (`DraftLength`), up to the length the options give. Drafting belongs to the scheduler and
  * runs on its thread.
  */
private final class Drafting[M <: Transformer & Singleton](val assisting: Proposer[M], options: EngineOptions, stopTokens: Set[Int], length: DraftLength = DraftLength(),
    copying: Option[Copying] = None):
  import Drafting.*

  /** What was drafted for a job and waits for the pass that checks it. */
  private val bursts = mutable.Map.empty[Job, Draft]
  /** The jobs that continue from the pass just made. */
  private val seeds = mutable.ArrayBuffer.empty[Seed]
  private val attemptedJobs = mutable.ArrayBuffer.empty[Job]
  export length.invalidate

  /** The model kept the token at `place` of a draft or not (`Steps`). */
  def checked(place: Int, wasKept: Boolean): Unit = if !copying.exists(_.settles) then length.checked(place, wasKept)

  /** The jobs the last proposal attempt touched; a failed draft belongs to them alone. */
  def attempted: Seq[Job] = attemptedJobs.toSeq

  // A checking pass with more rows can use different arithmetic. It can break a near tie at
  // temperature zero and change the answer compared with a run without drafting. A seeded
  // greedy request, or any greedy one under stable batching, keeps the pass from widening. A
  // pass whose rows are for one sequence alone produces the same numbers as plain steps.
  private def canWiden(jobs: Seq[Job]): Boolean =
    assisting.alone || assisting.model.backend.widthIndependent || assisting.model.placement.fold(
      !jobs.exists(job => options.keepsWidth(job.request.sampling))) { split =>
      // A shared prefill and a wider verification can choose different CUDA reductions.
      // When plain steps run separately we can use the same decode kernels for every row.
      split.singleSteps(jobs.size) || jobs.forall(job => !repeats(job) && job.request.sampling.temperature > 0)
    }

  /** Whether the answer must be the one of plain steps: a seed fixes the draws, one for each token. Then only
    * the model draws, and a proposal is kept if it is the token drawn.
    */
  private def repeats(job: Job): Boolean = job.request.sampling.seed.isDefined
  private val likeliest = Sampler(SamplingParams.Greedy)

  /** The least share of its likeliest token with which a draft goes on. */
  private val sure = assisting.minConfidence.getOrElse(options.assistantMinConfidence)

  /** Whether the passes of `jobs` may check proposals: a proposer that works on one request
    * alone rests while there is more than one.
    */
  private def checks(jobs: Seq[Job]): Boolean = assisting.most > 0 && (!assisting.alone || jobs.sizeIs <= 1) && canWiden(jobs)

  /** Work of the proposer that finds no device memory ends drafting, not the request, if the
    * proposer can give its memory back.
    */
  private def spared(work: => Unit): Unit =
    try work
    catch case error if MemoryFault.allocationFailed(error) && assisting.giveBack() => ()

  /** Whether `job` is drafted for now. Its answer is text that nothing constrains and for
    * which no probabilities are asked. Its prompt has words alone, unless the proposer can go on
    * behind an image (`Proposer.takesMedia`). Its sequence has all its rows and ends
    * where its cache does: one that continues takes rows out to make room, and the assistant
    * reads the cache by position.
    */
  private def eligible(job: Job, session: assisting.model.Session): Boolean =
    job.constrained.isEmpty && job.aloud.isEmpty && (assisting.takesMedia || job.prompt.sources.isEmpty) && job.request.logProbs.isEmpty &&
      !session.slides && session.cutAway == 0

  /** The inputs that follow `job`'s pending token in the next pass: what was drafted for it. */
  def proposed(job: Job): Array[Input] = bursts.get(job).fold(Array.empty[Input])(draft => Input.tokens(draft.tokens.map(_.token).toArray))

  /** The rows that the drafts add to the next pass. `jobs` take part in that pass, and it
    * returns logits for `room` rows in addition to one row for each of them. Requests that
    * arrived after the drafts were made take rows too, so a draft can be too long for what is
    * left. Then its first tokens are checked, as many as fit. To drop all of it would favour
    * short drafts, and with them the tokens that end a draft: how long it became depends on
    * what was drawn for it. A draft that was made can be checked even after the proposer gave its
    * memory back, unless the check needs states that went with it (`Proposer.alone`).
    */
  def fit(jobs: Seq[Job], room: Int): Int =
    val prompt = assisting.model.placement.nonEmpty && jobs.exists(!_.hasDecodeRow)
    val available = if !prompt && canWiden(jobs) && (!assisting.alone || checks(jobs)) then room else 0
    available - jobs.foldLeft(available) { (left, job) =>
      bursts.get(job).fold(left) { draft =>
        val kept = draft.tokens.take(left)
        if kept.isEmpty then forget(job)
        else if kept.length < draft.tokens.length then
          bursts(job) = draft.copy(tokens = kept, unsure = false)
          invalidate()
        left - kept.length
      }
    }

  /** A job that has ended leaves nothing behind. No round is timed across its end: the
    * scheduler may have slept there, or a pass may have failed.
    */
  def forget(job: Job): Unit =
    bursts.remove(job): Unit
    seeds.filterInPlace(_.job ne job): Unit
    attemptedJobs.filterInPlace(_ ne job): Unit
    copying.foreach(_.forget(job))
    if assisting.alone && assisting.whole then length.endBlockText()
    invalidate()

  /** What the model keeps of the tokens drafted for `job`, if the pass just made checked
    * any of them. `rows(i)` is what follows the `i`-th input of the pass, and `nanos` is the
    * job's share of the time the pass took.
    */
  def checkDraft(job: Job, rows: IndexedSeq[Array[Float] | Top], nanos: Long): Option[CheckResult] =
    bursts.remove(job).map { draft =>
      val proposals = draft.tokens
      require(rows.length == proposals.length + 1, s"${proposals.length} drafted tokens were checked by a pass with ${rows.length} rows")
      job.drafts.verifyNanos += nanos
      val result = check(job.sampler, rows, proposals.length, known = 0)(i => proposals(i).token,
        i => proposals(i).from.filter(_ => !repeats(job)))
      copying.foreach(_.checked(draft.copied, result.kept.length))
      if draft.unsure && result.kept.length == proposals.length then unsureAt(proposals.length)
      result
    }

  /** The draft got as far as `place` and ended there, not sure enough of the token. */
  private def unsureAt(place: Int): Unit = length.checked(place, wasKept = false)

  /** Shows the proposer what a pass read of `job`: a part of its prompt, a step or a check. These
    * rows begin at row `first` of the pass, and the first `kept` of them stay. The rows of the
    * last pass count too, as the next request of a conversation goes on behind them. A proposer
    * that was not shown some pass begins a new history behind it.
    *
    * @param alone whether the pass had this sequence alone
    */
  def follow(job: Job, session: assisting.model.Session, kept: Int, first: Int, alone: Boolean): Unit =
    if (alone || !assisting.alone) && eligible(job, session) && checks(Seq(job)) then
      val writes = !job.ended && job.request.maxTokens - job.completionTokens > 1
      val next   = if writes then job.nextPending.flatMap(_.fold(Option(_))((_, _) => None)) else None
      spared(assisting.follow(session, kept, next, first))

  /** Notes that `job` continues from the pass just made. The state behind its last kept
    * input is row `row` among the rows the pass returned logits for.
    */
  def seed(job: Job, session: assisting.model.Session, row: Int): Unit =
    if eligible(job, session) && job.pendingCount == 1 && job.pending.head.isToken then seeds += Seed(job, session, row)

  /** Drafts for the jobs noted since the pass, before anything else is evaluated: for the
    * next pass, in which the active jobs take part. A draft's length is at most what the
    * option and the proposer allow, and what the rows a pass returns logits for allow. It is
    * also the length `DraftLength` says pays. Passes with a prompt are not timed as rounds,
    * so in such a pass it is the length that pays without that timing. For each job the
    * draft is no longer than its answer may still be, than its context has room for, or
    * than its cache can take back.
    */
  def propose(active: Seq[Job], rows: Int, steps: Boolean, dense: Boolean): Unit =
    val boundary = System.nanoTime()
    if steps && assisting.whole && assisting.alone && active.sizeIs == 1 && active.head.pendingCount > 1 then
      length.replay(rows, dense, boundary, active.head.pendingCount)
    else length.finish(rows, dense, boundary, steps)
    copying.foreach(_.finish(boundary, whole = steps))
    val noted = if checks(active) then seeds.iterator.filter(seed => !seed.job.ended && assisting.follows(seed.session)).toVector else Vector.empty
    seeds.clear()
    attemptedJobs.clear()
    attemptedJobs ++= noted.map(_.job)
    val decoding = active.filter(_.pendingCount == 1)
    val work = DraftLength.Work(noted.length, decoding.length - noted.length, decoding.exists(_.few.isEmpty))
    val spare = Transformer.MaxLogitRows.min(assisting.model.maxPass) - active.length
    val asked = if assisting.whole then options.splitDraftWidth else options.draftLength
    def unwritten(seed: Seed): Int = seed.job.request.maxTokens - seed.job.completionTokens
    // A length that no answer has room for would never be timed, and then be asked for again and again.
    val room = if noted.isEmpty then 0 else asked.min(assisting.most).min(spare / noted.length).min(noted.map(unwritten).max)
    val copied = noted.headOption.filter(_ => noted.sizeIs == 1).exists(copies(_, work, spare, unwritten, boundary))
    val most = if copied then 0 else length.choose(work, room, assisting.whole)
    val lanes = noted.flatMap { seed =>
      val left = most.min(unwritten(seed))
      val room = seed.session.capacity.draftRoom
      fitting(left, seed.job.fail)(k => room(1 + k) && seed.session.history.takesBack(1 + k)).map(DraftJob(seed, _))
    }
    if lanes.nonEmpty then
      val least  = if sure > 0 then Weighed else 1
      val few    = Option.when(lanes.forall(_.job.sampler.few.isDefined))(lanes.flatMap(_.job.sampler.few).max.max(least))
      val unsure = mutable.Set.empty[DraftJob]
      val began  = System.nanoTime()
      spared {
        assisting.draftBatch(lanes.map(lane => assisting.Start(lane.session, lane.seed.row, lane.first)), lanes.map(_.most).max, few) { (i, row) =>
          val lane = lanes(i)
          val sampler = if repeats(lane.job) then likeliest else lane.job.sampler
          Option.when(!lane.job.ended && lane.drafted.length < lane.most)(row).flatMap { scores =>
            try
              val proposal = SpeculativeGenerator.proposal(scores, sampler, sure).map((token, from) => Drafted(token, Some(from)))
              if proposal.isEmpty then unsure += lane
              proposal
            catch case e: IllegalArgumentException =>
              lane.job.fail(e)
              None
          }.flatMap { proposal =>
            lane.drafted += proposal
            // A token that ends the answer is the last one in its draft, and nobody asks what follows the last one that fits.
            val ends = stopTokens(proposal.token) && !lane.job.request.pastEnd
            Option.unless(ends || lane.drafted.length == lane.most)(proposal.token)
          }
        }
      }
      val nanos = (System.nanoTime() - began) / lanes.length
      for lane <- lanes do
        lane.job.drafts.draftNanos += nanos
        lane.job.drafts.drafted += lane.drafted.length
        if lane.drafted.isEmpty then { if unsure(lane) then unsureAt(0) }
        else if !lane.job.ended then bursts(lane.job) = Draft(lane.drafted.toVector, unsure(lane))
    // Only compare complete decode rounds for the workload whose next pass we sized.
    val sized = most == 0 || lanes.size == noted.size && lanes.forall(_.most == most)
    // A lone block can follow a replay or the end of a prompt. Its clock starts here,
    // after the extra rows, and stops only when the next check has been consumed.
    if (steps || assisting.alone && assisting.whole) && sized && !copied && noted.nonEmpty && decoding.length == active.length then
      length.await(DraftLength.Round(work, most), rows = active.length + lanes.map(_.drafted.length).sum, boundary)

  /** Whether the round of `seed`, which no other request takes part in, checks a copy from its own text. */
  private def copies(seed: Seed, work: DraftLength.Work, spare: Int, unwritten: Seed => Int, start: Long): Boolean =
    val copy = for
      own  <- copying if work.lanes == 1 && work.others == 0
      fits  = seed.session.capacity.draftRoom
      room <- fitting(Copying.MostCopied.min(spare).min(unwritten(seed)), seed.job.fail)(k => fits(1 + k) && seed.session.history.takesBack(1 + k))
      copy <- own.choose(seed.job, seed.session, room, start, length.best(work))
    yield
      seed.job.drafts.drafted += copy.tokens.length
      bursts(seed.job) = Draft(copy.tokens.map(Drafted(_, None)), unsure = false, copied = Some(copy))
    copy.isDefined

  /** A job that continues from a pass: its session, and the row of the pass (among those
    * the pass returned logits for) whose state the assistant starts from.
    */
  private final case class Seed(job: Job, session: assisting.model.Session, row: Int)

  /** A job in a draft, with the most tokens that may be drafted for it and those drafted so far. */
  private final case class DraftJob(seed: Seed, most: Int):
    export seed.{job, session}
    val drafted = mutable.ArrayBuffer.empty[Drafted]
    def first: Int = job.pending.head.fold(identity)((_, _) => throw IllegalStateException("a draft follows a token"))

private object Drafting:
  /** Growing one speculative suffix can lose that slot's cache. The other sequences can still run. */
  def fitting(limit: Int, lost: KvLost => Unit)(fits: Int => Boolean): Option[Int] =
    try (limit to 1 by -1).find(fits)
    catch case e: KvLost =>
      lost(e)
      None

  /** A drafted token and the distribution the assistant drew it from. A copied one has none. */
  final case class Drafted(token: Int, from: Option[Distribution])

  /** What was drafted for a job. `unsure` says that the draft ended early, where the proposer was
    * not sure enough of a token. `copied` is what `Copying` proposed, if it was not the assistant.
    */
  private final case class Draft(tokens: Vector[Drafted], unsure: Boolean, copied: Option[Copying.Copy] = None)

  /** How many of the likeliest tokens tell how sure a draft is. Where the first of them is likely
    * enough to go on, the rest of the vocabulary has next to nothing. A card finds as many
    * without giving out every logit (`TopRows`).
    */
  private val Weighed = 64

  export DraftRound.{Decision, CheckResult}

  def check(sampler: Sampler, rows: IndexedSeq[Array[Float] | Top], count: Int, known: Int)
      (token: Int => Int, from: Int => Option[Distribution]): CheckResult =
    def at(i: Int) = rows(known + i) match
      case top: Top          => sampler.distribution(top)
      case all: Array[Float] => sampler.distribution(all)
    DraftRound.check(sampler, count, at, known)(token, from)
