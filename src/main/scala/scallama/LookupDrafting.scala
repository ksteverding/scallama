package scallama

import scallama.model.{Input, Transformer, VerificationShortage}
import scallama.sampling.Distribution
import scala.annotation.tailrec
import scala.collection.mutable

/** The lookup pass is prepared after admission, prompt sharing and mandatory page reservation.
  * A request's index follows its committed session history plus the single input about to
  * be evaluated. Rejected proposals therefore never enter it.
  */
private final class LookupDrafting[M <: Transformer & Singleton](val model: M, options: EngineOptions, most: Int = Int.MaxValue):
  import LookupDrafting.*

  private type Batch = Seq[(Job, model.Session, Array[Input])]
  private val requests = mutable.Map.empty[Job, Request]
  private val bursts = mutable.Map.empty[Job, Array[Int]]
  private val timings = mutable.Map.empty[Shape, Timing].withDefaultValue(Timing())

  def invalidate(): Unit = timings.clear()

  def forget(job: Job): Unit =
    requests.remove(job): Unit
    bursts.remove(job): Unit

  def asked(job: Job): Int = 1 + bursts.get(job).fold(0)(_.length)

  private def decode(job: Job): Boolean = job.completionTokens > 0 && job.pendingCount == 0

  private def eligible(job: Job): Boolean =
    job.constrained.isEmpty && job.aloud.isEmpty && job.prompt.sources.isEmpty && job.request.logProbs.isEmpty

  // The top-k projection clips its output to the model vocabulary.
  private def output(few: Option[Int]): Option[Int] = few.map(_.min(model.config.vocabSize))

  /** Each timing describes the requests actually stepped, the projected scores per row and
    * the number of additional verified rows. Mixed prefill/decode passes supply no samples.
    */
  def timed(batch: Batch, rows: Int, few: Option[Int], nanos: Long): Unit =
    if nanos > 0 && batch.forall((job, _, _) => decode(job)) then
      val shape = Shape(batch.size, output(few), rows - batch.size)
      timings(shape) = timings(shape).observe(nanos)

  /** Only evaluation can signal a recoverable shortage. No verdict or sampled token
    * has been published. The model rolled back its KV writes. Discard the proposals.
    */
  def run(batch: Batch)(compute: Batch => Unit): Unit =
    try compute(prepare(batch))
    catch case _: VerificationShortage =>
      bursts.clear()
      compute(batch)

  def prepare(batch: Batch): Batch =
    val plain = batch.size
    if plain > most || !batch.forall((job, _, now) => decode(job) && now.length == 1) ||
        !model.backend.widthIndependent && batch.exists(lane => options.keepsWidth(lane._1.request.sampling)) then batch
    else
      val few = output(Option.when(batch.forall(_._1.few.isDefined))(batch.flatMap(_._1.few).max))
      def timing(extra: Int) = timings(Shape(plain, few, extra))
      // Lanes can alternate trials. Give a new shape a plain sample after a widened one
      // even when a different request would otherwise take the next trial.
      val baseline = timing(0)
      if baseline.count < DraftLength.Trials && timing(1).count > baseline.count then
        batch.foreach((job, _, _) => requests.get(job).foreach(_.gate.plainTurn()))
        batch
      else
        val spare = Transformer.MaxLogitRows.min(model.maxPass) - plain
        val planned = batch.scanLeft(Plan(0, plain.toDouble, Array.empty[Int])) { case (previous, (job, session, now)) =>
          val used = previous.rows
          // A sequence that may go on past its context drafts only into the rows its cache holds
          // now: room made for a burst could take rows out of it sooner than the answer would.
          val held = if session.goesOn then session.reservedPositions - session.position - 1 else Int.MaxValue
          val limit = List(PromptLookup.Most, spare - used, job.request.maxTokens - job.completionTokens,
            session.contextSize - session.position - 1, held).min
          val room = (limit to 1 by -1).find(k => session.history.takesBack(1 + k, keepNew = 0)).getOrElse(0)
          val base = timing(used).measured
          def cost(k: Int) = for before <- base; after <- timing(used + k).measured yield after / before - 1
          // One unknown increment per pass. A second lane can spend the measured cost of
          // the rows already selected, including what those rows are expected to produce.
          // Once rows were taken out of its cache, a sequence is drafted for no more.
          if room == 0 || !eligible(job) || session.cutAway > 0 || used > 0 && base.isEmpty then previous.withoutBurst
          else
            val state = requests.getOrElseUpdate(job, Request())
            val burst = for
              allowed <- state.gate.burst(room, previous.tokens, cost)
              matched <- state.matching(session, now.head, allowed)
              // A short match can have a different price from the burst we looked for.
              k <- if matched.length == allowed then Some(allowed) else state.gate.choose(matched.length, previous.tokens, cost)
              if session.capacity.reserveOptional(1 + k)
            yield matched.take(k)
            burst.fold(previous.withoutBurst) { ids =>
              bursts(job) = ids
              Plan(used + ids.length, previous.tokens + state.gate.expected(ids.length), ids)
            }
        }
        batch.lazyZip(planned.tail).map { case (part @ (job, session, now), plan) =>
          if plan.burst.isEmpty then part else (job, session, now ++ Input.tokens(plan.burst))
        }

  def verdict(job: Job, rows: IndexedSeq[Array[Float] | Top], nanos: => Long): Option[Drafting.Verdict] =
    bursts.remove(job).map { ids =>
      require(rows.length == ids.length + 1)
      @tailrec def check(i: Int): Drafting.Verdict =
        if i == ids.length then Drafting.Verdict(ids.toVector, None)
        else
          val p = rows(i) match
            case top: Top          => job.sampler.distribution(top)
            case all: Array[Float] => job.sampler.distribution(all)
          val token = ids(i)
          if job.sampler.uniform() < p.prob(token) then check(i + 1)
          else
            val q = Distribution(Array(token), Array(1.0))
            Drafting.Verdict(ids.take(i).toVector, Some(job.sampler.drawExcess(p, q)))
      job.drafts.drafted += ids.length
      job.drafts.verifyNanos += nanos
      val verdict = check(0)
      requests(job).gate.note(ids.length, verdict.kept.length)
      verdict
    }

private object LookupDrafting:
  private case class Shape(requests: Int, few: Option[Int], extra: Int)

  private case class Timing(count: Int = 0, nanos: Double = 0):
    def observe(elapsed: Long): Timing =
      Timing(count + 1, nanos + (elapsed - nanos) * DraftLength.Latest.max(1.0 / (count + 1)))
    def measured: Option[Double] = Option.when(count >= DraftLength.Trials)(nanos)

  private case class Plan(rows: Int, tokens: Double, burst: Array[Int]):
    def withoutBurst: Plan = copy(burst = Array.emptyIntArray)

  private class Request:
    val gate = LookupGate()
    private lazy val index = PromptLookup.Index(Array.emptyIntArray)

    def matching(session: Transformer#Session, pending: Input, limit: Int): Option[Array[Int]] =
      val fresh = (index.length until session.position).iterator.map(session.history.apply) ++ Iterator.single(pending)
      index.add(fresh.map(_.fold(identity)((_, _) => throw IllegalStateException("lookup requires a text history"))))
      index.draft(limit)
