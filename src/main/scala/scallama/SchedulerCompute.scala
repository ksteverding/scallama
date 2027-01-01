package scallama

import scallama.backend.MemoryFault
import scallama.cuda.CudaError
import scallama.model.{Input, LayerReader, LogitRows, Transformer}
import scala.collection.mutable
import scala.util.{Failure, Success, Try}
import scala.util.control.NonFatal

/** The inputs of one request in a pass. The session belongs to the model running that pass. */
private final case class BatchEntry[+S <: Transformer#Session](job: Job, session: S, inputs: Array[Input])

/** The forward pass and the accounting around it, separate from the scheduler's queue and
  * slot bookkeeping. Only the scheduler thread prepares a pass, handles its results and records cleanup errors.
  */
private trait SchedulerCompute:
  self: Scheduler =>
  import SharedPass.*

  protected type Batch = Seq[BatchEntry[model.Session]]
  private lazy val stateAt: Int => Array[Float] = model.stateOf
  private lazy val idleMemory = IdleMemory[model.type](model, shared = sharing)(parked.map(_.idle))
  protected final case class Running(job: Job, session: model.Session)

  /** The first fatal cleanup error seen; acted on at the loop boundary, after bookkeeping. */
  private val fatalCleanup = mutable.ArrayBuffer.empty[Throwable]

  protected def fatalOf(error: Throwable): Boolean = error match
    case _: VirtualMachineError => true
    case CudaError.Terminal(_) => true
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

  /** Repairs a slot after a failed step. Returns false if the repair did not work, so the
    * slot is not offered again.
    */
  protected def repair(session: model.Session): Boolean =
    attempt(session.failedPass()) && session.usable

  /** An in-place edit can have overwritten rows even though its history did not advance. */
  protected def reset(session: model.Session): Boolean =
    attempt { session.failedPass(); session.truncate(0): Unit } && session.usable

  protected def hostRoom(bytes: Long): Boolean =
    model.backend.deviceMemory.isDefined || scallama.backend.HostMemory.kvRoom()(bytes)

  /** Whether there is memory now for the rest of every prompt that is being read. This is
    * asked before a pass takes its rows. It is only a check: if the memory were reserved in
    * advance, it would be missing for a request that needs it first. Memory held by idle
    * histories counts, because a shortage takes it back. Slots that share one memory let a
    * request in only when its prompt fits too (`SchedulerPool.enters`).
    */
  protected def promptsFit: Boolean = pool.isDefined || {
    val wanted = active.iterator.map(r => r.session.capacity.lacking(r.job.pendingCount)).sum
    model.placement match
      case Some(split) => split.readHostRoom(wanted)
      case None =>
        def reclaimable = if sharing then model.physicalKvBytes(all.toSeq) - model.physicalKvBytes(active.map(_.session).toSeq) else 0L
        hostRoom(wanted) && model.backend.freeForKv.forall(_ + reclaimable >= wanted)
  }

  /** A streamed answer sends its status when its prompt begins to be read. A refusal after
    * that point has no status to send. So this is called after the pass has its rows and their
    * pages. Where the memory for the whole prompt is not there yet, the status waits. A
    * sequence that continues past what it can hold is not refused for lack of memory.
    */
  protected def openStream(job: Job, session: model.Session, rows: Int, fit: Boolean): Unit =
    if job.opens && (rows == job.pendingCount || session.slides || fit) then job.opened()

  /** A prompt that waits for the pages of another reader is also started, although it is not
    * in a pass yet. Its stream sends its status when the memory for every prompt is there.
    */
  protected def openHeld(held: Seq[Running]): Unit =
    val silent = held.filter(r => !r.job.ended && r.job.opens)
    if silent.nonEmpty && promptsFit then silent.foreach(_.job.opened())

  protected def width(job: Job): Int = job.few.fold(model.config.vocabSize)(_.min(model.config.vocabSize))

  protected def runBatch(ready: Seq[Running], takes: Seq[Int], mode: Pass): Unit = passes.profile(ready):
    checkFatal()
    CudaError.faultOf(model.backend).foreach(throw _)
    val fit = ready.exists(_.job.opens) && promptsFit
    val taking = ready.zip(takes).flatMap((r, take) => takeRows(r, take, fit = fit))
    checkFatal()
    if taking.nonEmpty then passes.run(taking, mode)

  /** Chooses the pass implementation once. Ordinary passes and assistant passes keep their
    * own preparation, timing and result, including the assistant's timed proposal loop.
    */
  protected class Passes:
    inline def profile(ready: Seq[Running])(inline run: Unit): Unit =
      if ready.sizeIs == 1 && ready.head.job.completionTokens == 0 then
        val session = ready.head.session
        model.backend.profilePrompt(session.position, session.reservedPositions)(run)
      else run

    // Probes and other commands evaluated at admission never seed a draft.
    def start[A](command: Command)(work: => A): A =
      if command.generating.isEmpty && drafting.exists(_.assisting.alone) then LayerReader.withoutSolo(work) else work

    def fit(ready: Vector[Running]): Int = drafting.fold(0) { ahead =>
      val room = if ahead.assisting.alone && active.size > 1 then 0 else Math.min(Transformer.MaxLogitRows, model.maxPass) - ready.length
      ahead.fit(ready.map(_.job), room)
    }
    def run(batch: Batch, mode: Pass): Unit =
      def pass() = compute(batch, mode, None, failed(batch))
      if (active.size > 1 || batch.head.job.reading.isDefined) && drafting.exists(_.assisting.alone) then LayerReader.withoutSolo(pass())
      else pass()
    def forget(job: Job): Unit = drafting.foreach(_.forget(job))
    /** Whether prompt lookup should draft for the rest of the answer of `job` (`LookupDrafting.copies`). */
    def copies(job: Job, session: Transformer#Session): Boolean = false

  protected final class LookupPasses(lookupRequests: Int) extends Passes:
    private val ahead = LookupDrafting[model.type](model, options, lookupRequests)
    override def run(batch: Batch, mode: Pass): Unit =
      // A paused prediction needs precisely one ordinary row before it can resume.
      if batch.head.job.reading.isDefined || predicting.exists(_.paused(batch.head.session)) then super.run(batch, mode)
      else
        try ahead.run(batch)(taking => compute(taking, mode, Some(ahead), e => throw e))
        catch case NonFatal(error) => failed(batch)(error)
    override def forget(job: Job): Unit = ahead.forget(job)
    override def copies(job: Job, session: Transformer#Session): Boolean = ahead.copies(job, session)

  private def requestedRows(taking: Batch, lookup: Option[LookupDrafting[model.type]]): LogitRows = lookup match
    case Some(ahead) => ahead.asked(taking)
    case None => drafting.filter(ahead => !ahead.assisting.alone || active.size == 1) match
      case Some(ahead) => LogitRows(taking.map(part => 1 + ahead.proposed(part.job).length))
      case None => LogitRows.last(taking.length)

  /** Specializes the two passes at their call sites, so the ordinary sampling loop and the
    * shared assistant's timed rounds execute only their own code.
    */
  protected inline def compute(taking: Batch, mode: Pass, inline lookup: Option[LookupDrafting[model.type]], inline onFailure: Throwable => Unit): Unit =
    val started = System.nanoTime()
    // Count active requests before results can retire any of them.
    val reading = taking.head.job.reading
    val proposing = drafting.filter(ahead => reading.isEmpty && (!ahead.assisting.alone || active.size == 1))
    // The sequences that take a step after this pass sample it from the pass's logits. If the
    // largest few logits are all that any of them needs, only those are requested. The rest
    // then stays on the device. (A spoken answer looks at all of them, and so does a sampler
    // without top-k.)
    val stepping = taking.collect { case part if part.job.pendingCount == 0 => part.job }
    val few      = Option.when(stepping.forall(_.few.isDefined))(stepping.flatMap(_.few).maxOption.getOrElse(1))
    val tap      = reading.filter(_ => stepping.nonEmpty).map(_.capture(taking.head.inputs.length - 1))
    val parts    = taking.map(part => part.session -> part.inputs)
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
      val separate = outputs.checking && !model.config.remembers && drafting.nonEmpty && model.placement.exists(_.singleSteps(taking.size))
      def forward = model.evalRows(parts, i => taking(i).job.sourceRows, outputs, few, meanwhile, retryable, decode = mode == Pass.Decode || separate, scheduled = true, tap = tap,
        coming = taking.collect { case part if part.job.pendingCount > Transformer.MaxLogitRows => part.job.coming(model.maxPass) })
      val alone = outputs.checking && model.config.remembers
      val generation = taking match
        case Seq(part) =>
          val job = part.job
          (alone || part.inputs.length == 1) && job.completionTokens > 0 && job.request.sampling.seed.isEmpty
        case _ => false
      if generation && mode != Pass.Decode && (alone || !outputs.checking) then model.backend.unseededStep(forward)
      else forward
    Try {
      mode match
        case Pass.Prefill(rows) => model.evalPromptBlock(parts, rows, few, meanwhile, scheduled = true, tap = tap).map(IndexedSeq(_))
        case Pass.Decode | Pass.Normal | Pass.PairFirst | Pass.PairLast => evaluate
    } match
      case Failure(e) => onFailure(e)
      case Success(logits) =>
        certifyPrefixes(taking, mode)
        val nanos = System.nanoTime() - started
        val rows = taking.map(_.inputs.length).sum
        metrics.passed(taking.length, rows, nanos)
        model.backend.passed(taking.length, rows, nanos)
        // Who is not in this pass waits for it: for its turn, or for the pages of a common prefix.
        active.foreach(_.job.progressed())
        inline lookup match
          case Some(ahead) => ahead.timed(taking, rows, few, nanos)
          case None => ()
        if rows >= RatedPassRows then promptRate = Some(smoothed(promptRate, rows / (nanos / 1e9)))
        parked.foreach(_.read(taking.view.map(_.inputs.length), nanos))
        val answering = taking.exists(_.job.completionTokens > 0)
        attempt(idleMemory.passed(idle, rows, nanos, promptRate)): Unit
        markPrompts(taking)
        val predictor = predicting.filter(_ => reading.isEmpty && taking.length == 1)
        loop(taking.length) { index =>
          val part = taking(index)
          val job = part.job
          val session = part.session
          val inputs = part.inputs
          // A proposer with a history of its own is shown the rows that remain from a pass.
          def follow(kept: Int): Unit =
            proposing.foreach(_.follow(job, session, kept, first = taking.iterator.take(index).map(_.inputs.length).sum, alone = taking.length == 1))
          if job.pendingCount > 0 && !job.ended then
            try
              predictor.foreach(_.prepare(job, session, inputs.length))
              follow(inputs.length)
            catch case NonFatal(error) => failedStep(Running(job, session), error); checkFatal()
          else
            val rows = logits(index)
            // How many rows lead to the next draft seed. A finished sequence has none.
            val retained = Try {
              val first = !job.ended && job.promptDone()
              if first then leaveMark(session)
              val scores = if first && ordinary(job) then session.savePromptOutput(rows.last, width(job)) else rows.last
              val checked = inline lookup match
                case Some(ahead) => ahead.checkDraft(job, rows, nanos / taking.length)
                case None => proposing match
                  case Some(ahead) => ahead.checkDraft(job, rows, nanos / taking.length)
                  case None => None
              checked match
                case Some(result) =>
                  val decision = steps.checked(job, session, rows, result)
                  follow(decision.retainedRows)
                  if decision.ended then 0 else decision.retainedRows
                case None =>
                  val done = steps.advance(job, session, scores, stateAt, firsts(index + 1) - 1)
                  follow(inputs.length)
                  if done || predictor.exists(p => p.ready(session, first) && p.continue(job, session, inputs.length, steps)) then 0
                  else rows.length
            }
            retained match
              case Failure(error) => failedStep(Running(job, session), error); checkFatal()
              case Success(0) => retire(Running(job, session)); checkFatal()
              case Success(n) => proposing.foreach(_.seed(job, session, firsts(index) + n - 1))
        }
        // Every sequence has its position again, including those with proposals. While a
        // slot is free, no conversation loses its own slot.
        parked.foreach(_.expects(if all.length == slots && all.forall(_.position > 0) then all else Nil, share = if answering then IdleMemory.Share else Parking.ReservedShare))
        // A failed draft means the device failed, just as a failed pass does.
        proposing.foreach { ahead =>
          checkFatal()
          try
            if mode != Pass.PairFirst then
              val jobs = active.iterator.map(_.job).toVector
              if mode == Pass.PairLast then ahead.propose(jobs, 2, steps = jobs.size == 2, dense = jobs.exists(_.few.isEmpty))
              else ahead.propose(jobs, rows, steps = rows == firsts.last, dense = few.isEmpty)
          catch case NonFatal(error) => failAll(error)
        }

  private def certifyPrefixes(taking: Batch, mode: Pass): Unit = mode match
    case Pass.Prefill(_) =>
      for part <- taking do
        val session = part.session
        val inputs = part.inputs
        val start = session.position - inputs.length
        if session.fixedPrefix == start && inputs.length == blocks.block(start) then session.certifyPrefix(session.position)
    case Pass.Normal if naturalPasses =>
      for
        part <- taking
        if part.job.completionTokens == 0 && part.inputs.length >= model.maxPass && ordinary(part.job)
        start = part.session.position - part.inputs.length
        if start == part.session.fixedPrefix && start % model.maxPass == 0
      do part.session.certifyPrefix(start + part.inputs.length / model.maxPass * model.maxPass)
    case _ => ()

  /** A failed checkpoint ends only its request. */
  private def markPrompts(taking: Batch): Unit =
    for part <- taking do
      val job = part.job
      val session = part.session
      if job.restsAt(session.position) then
        try leaveMark(session)
        catch
          case fatal if fatalOf(fatal) => throw fatal
          case NonFatal(error) => job.fail(error)

  /** A mark to come back to that finds no memory is skipped. The request continues, and
    * what comes back to its prompt reads on from the mark before it.
    */
  private def leaveMark(session: model.Session): Unit =
    try session.mark()
    catch case error if MemoryFault.allocationFailed(error) => ()

  protected def failedStep(r: Running, error: Throwable): Unit =
    if fatalOf(error) then throw error
    r.job.fail(error)
    retire(r, error match
      case _: StepRepairFailed => Recovery.Discard
      // A cut can move KV before it throws, even if cancellation already settled the job.
      case _ if r.session.slides => Recovery.Reset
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
    batch.foreach { part =>
      checkFatal()
      part.job.fail(error)
      retire(Running(part.job, part.session), passRecovery)
    }

  /** A failure shared by the sequences the assistant was drafting for. */
  protected def failAll(error: Throwable): Unit =
    if fatalOf(error) then throw error
    drafting.foreach(_.attempted.foreach { job =>
      checkFatal()
      job.fail(error)
      active.find(_.job eq job).foreach(retire(_, passRecovery))
    })
