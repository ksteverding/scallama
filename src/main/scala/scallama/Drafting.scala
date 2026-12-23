package scallama

import scallama.backend.KvLost
import scallama.model.{Input, Proposer, SpeculativeGenerator, Transformer, VerificationShortage}
import scallama.sampling.{Distribution, Sampler, SamplingParams}
import scala.annotation.tailrec
import scala.collection.mutable

/** Speculative decoding in the passes of the scheduler, with what the model comes with (`Proposer`): the
  * assistant of a Gemma 4 for the requests of several slots, or the prediction layer of a dense Qwen
  * for a request that is alone. After a pass the proposer drafts a few tokens for every request that goes on
  * with text, all of them in step, and the next pass reads each request's token and what was
  * drafted behind it and says after every one of them what the model would write there.
  * What the model keeps of a draft (speculative sampling, as `SpeculativeGenerator` has it:
  * a token `x` with probability `min(1, p(x) / q(x))`, and the first that is not kept drawn
  * anew from what `p` has over `q`) gives the target's answer for the arithmetic of the
  * checking pass. A pass then gives a request more than one token, for rows that cost less
  * than a pass each.
  *
  * A request is drafted for while its answer is plain text (`eligible`); one that is not goes
  * on in the same passes with one row. How long the bursts are is chosen at work
  * (`DraftLength`), up to the length the options give. The scheduler's, on its thread.
  */
private final class Drafting[M <: Transformer & Singleton](val assisting: Proposer[M], options: EngineOptions, stopTokens: Set[Int]):
  import Drafting.*

  /** What was drafted for a job and waits for the pass that checks it. */
  private val bursts = mutable.Map.empty[Job, Vector[Drafted]]
  /** The jobs that go on from the pass just made. */
  private val seeds = mutable.ArrayBuffer.empty[Seed]
  private val attemptedJobs = mutable.ArrayBuffer.empty[Job]
  private val length = DraftLength()
  export length.{checked, invalidate}

  /** The jobs the last proposal attempt touched; a failed burst belongs to them alone. */
  def attempted: Seq[Job] = attemptedJobs.toSeq

  // A wider checking pass can use different arithmetic and turn a near tie at temperature
  // zero, changing the answer compared with a run without drafting. A seeded greedy request,
  // or any greedy one under stable batching, keeps the pass at its width. The rows of a pass
  // for one sequence alone have the numbers of plain steps.
  private def canWiden(jobs: Seq[Job]): Boolean =
    assisting.alone || assisting.model.backend.widthIndependent || !jobs.exists(job => options.keepsWidth(job.request.sampling))

  /** Whether the answer has to be the one of plain steps: a seed names the draws, one for each token. Then only the
    * model draws, and a proposal is kept where it is the token drawn.
    */
  private def repeats(job: Job): Boolean = assisting.alone && job.request.sampling.seed.isDefined
  private val likeliest = Sampler(SamplingParams.Greedy)

  /** Whether the passes of `jobs` may check proposals: a proposer for a request alone rests while there are more. */
  private def checks(jobs: Seq[Job]): Boolean = assisting.most > 0 && (!assisting.alone || jobs.sizeIs <= 1) && canWiden(jobs)

  /** Work of the proposer that finds no device memory ends the drafting, where that gives memory back, and not the request. */
  private def spared(work: => Unit): Unit =
    try work
    catch case error if VerificationShortage.allocationFailed(error) && assisting.giveBack() => ()

  /** Whether `job` is drafted for now: its answer is text that nothing constrains and of
    * which no probabilities are asked, its prompt had words alone (an image has positions of
    * its own, which the assistant does not know), and its sequence has all its rows and ends
    * where its cache does (one that goes on takes rows out to make room, and the assistant
    * reads the cache by position).
    */
  private def eligible(job: Job, session: assisting.model.Session): Boolean =
    job.constrained.isEmpty && job.aloud.isEmpty && job.prompt.sources.isEmpty && job.request.logProbs.isEmpty && !session.goesOn && session.cutAway == 0

  /** The inputs that follow `job`'s pending token in the next pass: what was drafted for it. */
  def proposed(job: Job): Array[Input] = bursts.get(job).fold(Array.empty[Input])(burst => Input.tokens(burst.map(_.token).toArray))

  /** The rows that the drafts add to the next pass, in which `jobs` take part and which
    * returns the logits of `room` rows beside one for each of them. A burst that would not
    * fit is dropped, and its job takes a step as without one: requests that came since the
    * bursts were drafted take rows too.
    */
  def fit(jobs: Seq[Job], room: Int): Int =
    val available = if checks(jobs) then room else 0
    available - jobs.foldLeft(available) { (left, job) =>
      bursts.get(job).fold(left) { burst =>
        if burst.length <= left then left - burst.length
        else
          forget(job)
          left
      }
    }

  /** A job that has ended leaves nothing behind, and no round is timed across its end: the
    * scheduler may have slept there, or a pass have failed.
    */
  def forget(job: Job): Unit =
    bursts.remove(job): Unit
    seeds.filterInPlace(_.job ne job): Unit
    attemptedJobs.filterInPlace(_ ne job): Unit
    invalidate()

  /** What the model keeps of the tokens drafted for `job`, where the pass just made checked
    * any: `rows(i)` is what follows the `i`-th input of the pass, and `nanos` the job's share
    * of the time the pass took.
    */
  def verdict(job: Job, rows: IndexedSeq[Array[Float] | Top], nanos: Long): Option[Verdict] =
    bursts.remove(job).map { proposals =>
      require(rows.length == proposals.length + 1, s"${proposals.length} drafted tokens were checked by a pass with ${rows.length} rows")
      @tailrec def check(i: Int): Verdict =
        if i == proposals.length then Verdict(proposals.map(_.token), None)
        else
          val Drafted(token, q) = proposals(i)
          val p = distribution(job.sampler, rows(i))
          def kept = proposals.take(i).map(_.token)
          if repeats(job) then
            val own = job.sampler.draw(p)
            if own == token then check(i + 1) else Verdict(kept, Some(own))
          else if job.sampler.uniform() * q.prob(token) < p.prob(token) then check(i + 1)
          else Verdict(kept, Some(job.sampler.drawExcess(p, q)))
      job.drafts.verifyNanos += nanos
      check(0)
    }

  /** Shows the proposer a pass that read `job` alone, a part of its prompt or a step, and of whose rows the first `kept` stay. */
  def follow(job: Job, session: assisting.model.Session, kept: Int): Unit =
    if !job.ended && eligible(job, session) && checks(Seq(job)) && job.request.maxTokens - job.completionTokens > 1 then
      job.nextPending.flatMap(_.fold(Option(_))((_, _) => None)).foreach(next => spared(assisting.follow(session, kept, next)))

  /** Notes that `job` goes on from the pass just made, in which the state behind its last
    * kept input is row `row` of those the pass returned logits for.
    */
  def seed(job: Job, session: assisting.model.Session, row: Int): Unit =
    if eligible(job, session) && job.pendingCount == 1 && job.pending.head.isToken then seeds += Seed(job, session, row)

  /** Drafts for the jobs noted since the pass, before anything else is evaluated: for the
    * next pass, in which the active jobs take part. A burst
    * is at most as long as the option and the proposer say and as the rows a pass returns logits for allow,
    * as long as pays (`DraftLength`; beside a prompt, whose passes are not timed as rounds,
    * as long as pays without it), and for each job no longer than its answer may still be,
    * than its context has room for, and than its cache takes back.
    */
  def propose(active: Seq[Job], rows: Int, steps: Boolean, dense: Boolean): Unit =
    val boundary = System.nanoTime()
    if steps then length.finish(rows, dense, boundary) else invalidate()
    val noted = if checks(active) then seeds.iterator.filter(seed => !seed.job.ended && assisting.follows(seed.session)).toVector else Vector.empty
    seeds.clear()
    attemptedJobs.clear()
    attemptedJobs ++= noted.map(_.job)
    val decoding = active.filter(_.pendingCount == 1)
    val work = DraftLength.Work(noted.length, decoding.length - noted.length, decoding.exists(_.few.isEmpty))
    val spare = Transformer.MaxLogitRows.min(assisting.model.maxPass) - active.length
    val room = if noted.isEmpty then 0 else options.draftLength.min(assisting.most).min(spare / noted.length)
    val most = length.choose(work, room)
    val lanes = noted.flatMap { seed =>
      val left = Math.min(most, seed.job.request.maxTokens - seed.job.completionTokens)
      val room = seed.session.capacity.draftRoom
      fitting(left, seed.job.fail)(k => room(1 + k) && seed.session.history.takesBack(1 + k)).map(Lane(seed, _))
    }
    if lanes.nonEmpty then
      val few   = Option.when(options.assistantMinConfidence <= 0 && lanes.forall(_.job.sampler.few.isDefined))(lanes.flatMap(_.job.sampler.few).max)
      val began = System.nanoTime()
      spared {
        assisting.burst(lanes.map(lane => assisting.Start(lane.session, lane.seed.row, lane.first)), lanes.map(_.most).max, few) { (i, row) =>
          val lane = lanes(i)
          val sampler = if repeats(lane.job) then likeliest else lane.job.sampler
          Option.when(!lane.job.ended && lane.drafted.length < lane.most)(row).flatMap { scores =>
            try scores match
              case top: Top =>
                val q = sampler.distribution(top)
                Some(Drafted(sampler.draw(q), q))
              case all: Array[Float] => SpeculativeGenerator.proposal(all, sampler, options.assistantMinConfidence).map(Drafted(_, _))
            catch case e: IllegalArgumentException =>
              lane.job.fail(e)
              None
          }.flatMap { proposal =>
            lane.drafted += proposal
            // A token that ends the answer is the last of its burst.
            Option.unless(stopTokens(proposal.token) && !lane.job.request.pastEnd)(proposal.token)
          }
        }
      }
      val nanos = (System.nanoTime() - began) / lanes.length
      for lane <- lanes do
        lane.job.drafts.draftNanos += nanos
        lane.job.drafts.drafted += lane.drafted.length
        if lane.drafted.nonEmpty && !lane.job.ended then bursts(lane.job) = lane.drafted.toVector
    val round = DraftLength.Round(work, most)
    val full = most == 0 || lanes.size == noted.size && lanes.forall(_.drafted.size == most)
    if lanes.nonEmpty && lanes.size == noted.size && lanes.forall(_.most == most) then length.attempted(round, full)
    // Only compare complete decode rounds for the workload whose next pass we sized.
    if steps && full && noted.nonEmpty && decoding.length == active.length then length.await(round, boundary)

  /** A job that goes on from a pass: its session, and the row of the pass (of those it returned logits for) whose state the assistant starts from. */
  private final case class Seed(job: Job, session: assisting.model.Session, row: Int)

  /** A job in a burst, with the most tokens drafted for it and those drafted so far. */
  private final case class Lane(seed: Seed, most: Int):
    export seed.{job, session}
    val drafted = mutable.ArrayBuffer.empty[Drafted]
    def first: Int = job.pending.head.fold(identity)((_, _) => throw IllegalStateException("a draft follows a token"))

private object Drafting:
  /** Growing one speculative suffix can lose that slot's cache. The other lanes can still run. */
  def fitting(limit: Int, lost: KvLost => Unit)(fits: Int => Boolean): Option[Int] =
    try (limit to 1 by -1).find(fits)
    catch case e: KvLost =>
      lost(e)
      None

  /** A drafted token and the distribution the assistant drew it from. */
  final case class Drafted(token: Int, from: Distribution)

  /** What a pass said of a burst: the drafted tokens the model keeps, and its own token in
    * place of the first it does not keep (none where it keeps them all). The pass began with
    * `known` tokens of the answer, before the pending one.
    */
  final case class Verdict(kept: Vector[Int], correction: Option[Int], known: Int = 0)

  private def distribution(sampler: Sampler, row: Array[Float] | Top): Distribution = row match
    case top: Top          => sampler.distribution(top)
    case all: Array[Float] => sampler.distribution(all)
