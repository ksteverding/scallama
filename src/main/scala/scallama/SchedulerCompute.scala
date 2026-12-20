package scallama

import scallama.model.{Input, LogitRows}
import scala.collection.mutable
import scala.util.{Failure, Success, Try}
import scala.util.control.NonFatal

/** The forward pass and the accounting around it, apart from the scheduler's queue and
  * slot bookkeeping. The scheduler supplies the state this reads and the operations it calls.
  */
private trait SchedulerCompute:
  self: Scheduler =>
  import SharedPass.*

  protected type Batch = Seq[(Job, model.Session, Array[Input])]
  private lazy val stateAt: Int => Array[Float] = model.stateOf
  protected final case class Running(job: Job, session: model.Session)

  /** The first fatal cleanup error seen; acted on at the loop boundary, after bookkeeping. */
  private val fatalCleanup = mutable.ArrayBuffer.empty[Throwable]

  protected def fatalOf(error: Throwable): Boolean = error match
    case _: VirtualMachineError => true
    case scallama.cuda.CudaError.Terminal(_) => true
    case _ => false

  protected def recordFatal(error: Throwable): Unit = if fatalCleanup.isEmpty then fatalCleanup += error

  protected enum Recovery:
    case Committed, Reset, Discard

  protected def fatalPending: Boolean = fatalCleanup.nonEmpty
  protected def checkFatal(): Unit = if fatalPending then throw fatalCleanup.head

  protected def attempt(step: => Unit): Boolean =
    try { step; true }
    catch
      case fatal if fatalOf(fatal) => recordFatal(fatal); false
      case NonFatal(_) => false

  /** Repairs a slot after a failed step; false where the repair did not work, so it is not
    * offered again.
    */
  protected def repair(session: model.Session): Boolean =
    attempt(session.failedPass()) && session.usable

  /** An in-place edit can have overwritten rows even though its history did not advance. */
  protected def reset(session: model.Session): Boolean =
    attempt { session.failedPass(); session.truncate(0): Unit } && session.usable

  protected def hostRoom(bytes: Long): Boolean =
    model.backend.deviceMemory.isDefined || scallama.backend.HostMemory.kvRoom()(bytes)

  protected def expectedShortage(error: Throwable): Boolean = error match
    case e: scallama.cuda.CudaError => e.outOfMemory
    case _: scallama.model.ContextOverflow => true
    case _ => false

  /** Select the pass implementation once. Ordinary and assistant passes keep their own
    * preparation, timing and verdict, including the assistant's timed proposal loop.
    */
  protected class Passes:
    def run(batch: Batch, mode: Pass): Unit = compute(batch, mode, None, failed(batch))
    def forget(job: Job): Unit = drafting.foreach(_.forget(job))
    def aside(changesTuning: Boolean): Unit = drafting.foreach(_.invalidate())

  protected final class LookupPasses(lookupRequests: Int) extends Passes:
    metrics.enableLookup()
    private val ahead = LookupDrafting[model.type](model, options, lookupRequests)
    override def run(batch: Batch, mode: Pass): Unit =
      try ahead.run(batch)(taking => compute(taking, mode, Some(ahead), e => throw e))
      catch case NonFatal(error) => failed(batch)(error)
    override def forget(job: Job): Unit = ahead.forget(job)
    override def aside(changesTuning: Boolean): Unit = if changesTuning then ahead.invalidate()

  private def requestedRows(taking: Batch, lookup: Option[LookupDrafting[model.type]]): LogitRows = lookup match
    case Some(ahead) => LogitRows(taking.map((job, _, _) => ahead.asked(job)))
    case None => drafting match
      case Some(ahead) => LogitRows(taking.map((job, _, _) => 1 + ahead.proposed(job).length))
      case None => LogitRows.last(taking.length)

  /** Specialize the two passes at their call sites so the ordinary sampling loop and
    * the shared assistant's timed rounds execute only their own code.
    */
  protected inline def compute(taking: Batch, mode: Pass, inline lookup: Option[LookupDrafting[model.type]], inline onFailure: Throwable => Unit): Unit =
    val started = System.nanoTime()
    // The sequences that take a step after this pass sample it from its logits. If the
    // largest few are all any of them needs, those are all that is asked for: the rest then
    // stays on the device. (A spoken answer looks at all of them, and so does a sampler
    // without top-k.)
    val stepping = taking.collect { case (job, _, _) if job.pendingCount == 0 => job }
    val few      = Option.when(stepping.forall(_.few.isDefined))(stepping.flatMap(_.few).maxOption.getOrElse(1))
    val parts    = taking.map((_, session, now) => session -> now)
    val meanwhile = () => settle()
    // A sequence whose drafted tokens the pass checks is asked after every one of its rows.
    val outputs = requestedRows(taking, lookup)
    val firsts = outputs.offsets
    def evaluate =
      val retryable = inline lookup match
        case Some(_) => true
        case None => false
      if outputs.checking then metrics.verifyPasses.increment()
      // The scheduler admitted the mandatory rows. A verifier can have widened them since.
      // Two requests can use the same source number for different clips after rollover.
      def forward = model.evalRows(parts, i => taking(i)._1.sourceRows, outputs, few, meanwhile, retryable, decode = mode == Pass.Decode, scheduled = true)
      val generation = taking match
        case Seq((job, _, inputs)) => inputs.length == 1 && job.completionTokens > 0 && job.request.sampling.seed.isEmpty
        case _ => false
      if generation && mode == Pass.Normal && !outputs.checking then model.backend.unseededStep(forward)
      else forward
    Try {
      mode match
        case Pass.Prefill(rows) => model.evalPromptBlock(parts, rows, few, meanwhile, scheduled = true).map(IndexedSeq(_))
        case Pass.Decode | Pass.Normal => evaluate
    } match
      case Failure(e) => onFailure(e)
      case Success(logits) =>
        mode match
          case Pass.Prefill(_) =>
            for (_, session, inputs) <- taking do
              val start = session.position - inputs.length
              if session.fixedPrefix == start && inputs.length == blocks.block(start) then session.certifyPrefix(session.position)
          case Pass.Normal if naturalPasses =>
            for
              (job, session, inputs) <- taking
              if job.retainPromptOutput && job.completionTokens == 0 && inputs.length >= model.maxPass
              start = session.position - inputs.length
              if start == session.fixedPrefix && start % model.maxPass == 0
            do session.certifyPrefix(start + inputs.length / model.maxPass * model.maxPass)
          case _ => ()
        val nanos = System.nanoTime() - started
        val rows = taking.map(_(2).length).sum
        metrics.passed(taking.length, rows, nanos)
        model.backend.passed(taking.length, rows, nanos)
        inline lookup match
          case Some(ahead) => ahead.timed(taking, rows, few, nanos)
          case None => ()
        if rows >= RatedPassRows then promptRate = Some(smoothed(promptRate, rows / (nanos / 1e9)))
        parked.foreach(_.read(taking.view.map(_(2).length), nanos))
        // A checkpoint that cannot be allocated ends its request, not the scheduler that
        // keeps every sequence of the pass.
        for (job, session, _) <- taking if job.rests.contains(session.position) do
          try session.mark()
          catch
            case fatal if fatalOf(fatal) => throw fatal
            case NonFatal(error) => job.fail(error)
        loop(taking.length) { index =>
          val (job, session, inputs) = taking(index)
          if job.pendingCount > 0 && !job.ended then
            predictions.foreach { ahead =>
              try ahead.prepare(job, session, inputs.length)
              catch case NonFatal(error) => failedStep(Running(job, session), error); checkFatal()
            }
          else
            val rows = logits(index)
            // How many rows lead to the next draft seed. A finished lane has none.
            val consumed = Try {
              val first = !job.ended && job.promptDone()
              if first then session.mark()
              val scores = if first && job.retainPromptOutput then session.savePromptOutput(rows.last, width(job)) else rows.last
              val checked = inline lookup match
                case Some(ahead) => ahead.verdict(job, rows, nanos / taking.length)
                case None => drafting match
                  case Some(ahead) => ahead.verdict(job, rows, nanos / taking.length)
                  case None => None
              checked match
                case Some(verdict) => if steps.checked(job, session, rows, verdict) then 0 else verdict.kept.length + 1
                case None =>
                  val done = steps.advance(job, session, scores, stateAt, firsts(index + 1) - 1)
                  if done || (predictions.exists(p => (first || p.paused(session)) && p.continue(job, session, inputs.length, steps))) then 0 else rows.length
            }
            consumed match
              case Failure(error) => failedStep(Running(job, session), error); checkFatal()
              case Success(0) => retire(Running(job, session)); checkFatal()
              case Success(n) => drafting.foreach(_.seed(job, session, firsts(index) + n - 1))
        }
        // A burst that fails is a device that fails, as a pass is.
        drafting.foreach { ahead =>
          checkFatal()
          try ahead.propose(active.iterator.map(_.job).toVector, rows, steps = rows == firsts.last, dense = few.isEmpty)
          catch case NonFatal(error) => failAll(error)
        }

  protected def failedStep(r: Running, error: Throwable): Unit =
    if fatalOf(error) then throw error
    r.job.fail(error)
    retire(r, error match
      case _: StepRepairFailed => Recovery.Discard
      // A cut can move KV before it throws, even if cancellation already settled the job.
      case _ if r.session.goesOn => Recovery.Reset
      case _ => Recovery.Committed)

  /** A failed page acquisition belongs to this reader. Prepare the others before batching. */
  protected def withSlot(r: Running)(op: => Boolean): Boolean =
    try op
    catch
      case fatal if fatalOf(fatal) =>
        throw fatal
      case NonFatal(error) =>
        r.job.fail(error)
        retire(r, Recovery.Reset)
        false

  // A failed pass may have overwritten KV. Split slots keep their admitted storage.
  private def passRecovery = if model.placement.isDefined then Recovery.Reset else Recovery.Discard

  /** A pass that failed ends the requests it carried. */
  protected def failed(batch: Batch)(error: Throwable): Unit =
    if fatalOf(error) then throw error
    batch.foreach { (job, session, _) =>
      checkFatal()
      job.fail(error)
      retire(Running(job, session), passRecovery)
    }

  /** A failure shared by the lanes the assistant was drafting for. */
  protected def failAll(error: Throwable): Unit =
    if fatalOf(error) then throw error
    drafting.foreach(_.attempted.foreach { job =>
      checkFatal()
      job.fail(error)
      active.find(_.job eq job).foreach(retire(_, passRecovery))
    })
