package scallama

import scallama.audio.SoundEncoder
import scallama.decision.Ask
import scallama.model.{Assisting, Input, NextToken, PredictionLayer, SessionCache, SessionRoom, Transformer}
import scallama.sampling.Sampler
import scallama.vision.ImageEncoder
import java.util.concurrent.BlockingQueue
import scala.annotation.tailrec
import scala.collection.mutable
import scala.util.{Failure, Success, Try}
import scala.util.control.NonFatal

/** The state of the engine thread: which sequence slot serves which request, and what the
  * next forward pass computes. Only that one thread touches everything here, which is why
  * the state may be mutable.
  *
  * @param draft a session of the small model, for speculative decoding
  * @param eyes  the image encoder, for models that take images
  * @param ears  the same encoder, for sound
  * @param weights what says which weights the model has, for the keys of parked conversations
  */
private final class Scheduler(
    protected val model: Transformer,
    draft: Option[Transformer#Session],
    eyes: Option[ImageEncoder],
    ears: Option[SoundEncoder],
    talker: Option[(Voice, SpeechTokens)],
    protected val options: EngineOptions,
    protected val sharing: Boolean,
    protected val metrics: Metrics,
    stopTokens: Set[Int],
    inbox: BlockingQueue[Command],
    assisting: Option[Assisting[model.type]] = None,
    closing: () => Boolean = () => false,
    weights: String = "",
    /** Prompt lookup, and the most requests of a pass it drafts for (`PromptLookup.chosen`). */
    lookup: Boolean = false, lookupRequests: Int = Int.MaxValue,
    /** Runs before a retired request's session is given back. A test uses it to make a
      * cleanup step fail.
      */
    retirement: Job => Unit = _ => (),
    /** Runs in place of a discarded slot's release, so that a test can make it fail. */
    releasing: Transformer#Session => Unit = (session: Transformer#Session) => session.release(),
    /** Called before the loop's teardown when the worker cannot continue. */
    onFatal: (Throwable, Rejection) => Unit = (_, _) => (),
    predictor: Option[NextToken[model.backend.type]] = None,
    ahead: Option[PredictionLayer[model.type]] = None,
    firstPositions: Option[Int] = None,
    /** The memory all slots share, where they do (`SlotPool`). */
    protected val pool: Option[SlotPool] = None,
) extends SchedulerCompute with SchedulerPool:
  import SharedPass.*

  // With one slot, the assistant answers one request at a time to its end, using drafts
  // (`SpeculativeCompletion`). With several slots, requests take their drafts in the passes
  // they share (`Drafting`). A request alone among several slots does the same with the
  // model's prediction layer.
  private val assistant = assisting.filter(_ => options.parallel == 1).map(alone => alone.bind(_))
  protected val predictions = predictor.map(Predicting(model, _, metrics, closing, options, () => !inbox.isEmpty))
  protected val drafting  = ahead.orElse(assisting.filter(_ => options.parallel > 1)).map(Drafting[model.type](_, options, stopTokens))
  protected val blocks = PromptBlocks(model.maxBatch)
  protected val stableBatching = options.stableText(model.config, sharing) && draft.isEmpty && assistant.isEmpty
  val promptLookup = lookup && model.config.causal && draft.isEmpty && assisting.isEmpty && !stableBatching &&
    (!model.config.remembers || model.backend.keepsAfter && predictor.isEmpty && ahead.isEmpty)
  protected val naturalPasses = !sharing && options.naturalPasses(model.config, stableBatching, draft.nonEmpty || assistant.nonEmpty)
  private val pageHostBytes = SessionCache.hostBytes / options.parallel
  private def newSlot(first: Int = model.firstPositions) = bounded((bound, drafts) => model.newSession(options.contextSize, sharing, if model.placement.isDefined then options.contextSize else first,
    cuts = options.pastContext && draft.isEmpty && assistant.isEmpty, pages = options.pagesOut.getOrElse(SessionCache.PagesOut), hostFirst = model.firstPositions, pageHostBytes = pageHostBytes, bound = bound, drafts = drafts))
  protected val idle = LoadParts.slots(model, options.contextSize, options.parallel, sharing)(newSlot(firstPositions.getOrElse(model.firstPositions)))
  /** Whether a prompt can begin with a copy of what another slot has read. */
  val forks: Boolean = !sharing && draft.isEmpty && assistant.isEmpty && PrefixForks.chosen(model, options)
  private def beginsAnew(slot: Transformer#Session): Unit = drafting.foreach(_.assisting.beginsAnew(slot))
  protected val prefixes: Prefixes[model.type] = if sharing then PrefixReuse[model.type](model) else if forks then PrefixForks[model.type](model)(idle, beginsAnew) else Prefixes.Apart[model.type](model)
  val goesOn: Boolean = idle.head.goesOn
  val initialCacheBytes = if sharing then 0L else idle.iterator.map(s => model.cacheBytes(s.reservedPositions)).sum
  protected val all   = mutable.ArrayBuffer.from(idle) // every session, idle or busy
  // Made when first asked for, once the experts are where they stay: its budget depends on
  // what the host still reads for them.
  private lazy val parking = Parking.of[model.type](model, options, weights, drafting = draft.isDefined || assistant.isDefined, sharing = sharing, beginsAnew = beginsAnew)
  private[scallama] lazy val parked: Option[Parking[model.type]] = parking.flatMap(_.toOption)
  def parkedIn: Option[Either[String, Long]] = parking.map(_.map(_.budget))
  private final class Waiting(val entry: Command):
    // A waiting request tries for an extra slot once, even across many decode passes.
    lazy val extraSlot = create()
  private val waiting = mutable.ArrayDeque.empty[Waiting]

  protected val active  = mutable.ArrayBuffer.empty[Running]
  /** Commands taken from the inbox whose setup has not finished yet. */
  private val inFlight = mutable.Set.empty[Command]
  /** The answer that is being spoken. The voice has one memory, so there is one at a time.
    * Requests that are answered in writing continue while it speaks.
    */
  private val speaking = mutable.Map.empty[Job, Talk]
  protected val steps    = Steps(stopTokens, speaking, (place, kept) => drafting.foreach(_.checked(place, kept)))
  // How many sequence slots the scheduler may hold; a shortage can give one back.
  protected var slots = options.parallel
  private val shortage = SlotShortage()
  /** Rows per second at which the passes large enough to tell were evaluated. */
  protected var promptRate = Option.empty[Double]
  // Cleared to stop the scheduler loop.
  private var running = true
  private val passes = if promptLookup then LookupPasses(lookupRequests) else Passes()

  if sharing && model.placement.isEmpty then model.backend.onKvShortage(() => reclaimIdle())

  // A pass that finds no memory for its scratch takes the memory of a slot that nobody is
  // using, the one with the least in its cache. The scheduler continues with the slots that
  // are left: slots are made as requests come, until memory ends, and a long prompt needs its
  // scratch later.
  if !sharing && model.placement.isEmpty then model.backend.onKvShortage { () =>
    // Where the slots share one memory, the cache of one nobody is using waits in host memory and the slot stays.
    if pool.isDefined then reclaimIdle()
    else
      // A slot whose rows wait in host memory has little memory here, and has any only where
      // the model remembers in a state. So only such a model gives that slot up.
      val spare = idle.filter(s => model.config.remembers || s.reservedPositions > 0).minByOption(s => (s.reservedPositions == 0, s.position)).filter(_ => all.length > 1)
      spare.foreach { session => if session.reservedPositions > 0 then parked.foreach(_.park(session)); idle -= session; all -= session; slots = all.length; session.release() }
      spare.foreach(_ => Console.err.println(s"no memory for a pass: gave back an unused sequence slot, continuing with ${all.length}"))
      spare.nonEmpty
  }

  /** Schedules until shutdown. A failure that ends the loop is reported to the engine before
    * anything here is torn down, so that readers see the engine turn work away before the
    * replies are answered.
    */
  def run(): Unit = scala.util.Using.resource[AutoCloseable, Unit](() => releaseSlots())(_ => schedule())

  // Every failure of the loop, out of memory included, fails the waiting requests before it continues.
  @scala.annotation.nowarn("msg=Catching Throwable") def schedule(): Unit =
    try
      scallama.cuda.CudaError.waking(model.backend, () => { inbox.offer(Command.Fault); () })(turns())
      // A sticky fault that woke a shutdown is still a failure, not a normal end.
      scallama.cuda.CudaError.faultOf(model.backend).foreach(throw _)
    catch case fatal: Throwable =>
      val reason = fatal match
        case oom: OutOfMemoryError => Rejection.OutOfMemory(Messages.outOfMemory(oom, Runtime.getRuntime.maxMemory))
        case _ => Rejection.Closed
      try onFatal(fatal, reason)
      finally abandon(reason)
      throw fatal
    abandon(Rejection.Closed)

  /** Settle every caller before releasing slots, including a command whose setup was under way. */
  private def abandon(reason: Rejection): Unit =
    waiting.foreach(_.entry.abandon(reason))
    active.foreach { r => r.job.releaseOutput(); r.job.abandon(reason) }
    inFlight.foreach { command => command.generating.foreach(_.releaseOutput()); command.abandon(reason) }
    Iterator.continually(Option(inbox.poll())).takeWhile(_.isDefined).flatten.foreach(_.abandon(reason))

  def releaseSlots(includeDraft: Boolean = true): Unit =
    try IdleHistories.release(all.toVector ++ draft.filter(_ => includeDraft), () => parked.foreach(_.close()))
    finally Seq(all, idle, active, waiting, speaking, inFlight).foreach(_.clear())

  @tailrec private def turns(): Unit =
    scallama.cuda.CudaError.faultOf(model.backend).foreach(throw _)
    // What the host is short of, the store of parked conversations gives back first.
    parked.foreach(_.relieve())
    // When there is nothing to compute and nobody waits for a slot, sleep until a command
    // arrives. An engine whose store holds memory wakes to look at what the host has left.
    if active.isEmpty && waiting.isEmpty then
      publish()
      parked.fold(Some(inbox.take()))(_.next(inbox)).foreach(receive)
    // Queries such as tunables can keep arriving while we answer them. Leave new arrivals for the next turn.
    Iterator.fill(inbox.size())(if running then Option(inbox.poll()) else None).takeWhile(_.isDefined).flatten.foreach(receive)
    checkFatal()
    if running then
      if waiting.nonEmpty then waiting.filterInPlace(!_.entry.abandonIfCancelled()): Unit
      admit()
      if active.nonEmpty then step() else publish()
      checkFatal()
      turns()
    else checkFatal()

  /** What a pass does not wait for: the text of earlier steps handed to its callers, and the
    * occupancy made visible. The model runs this at the beginning of a pass. That is while
    * the device works on a pass that was launched early, before the host reaches it; a small
    * model's token would otherwise wait a tenth longer for a caller that prints.
    */
  protected def settle(): Unit =
    active.foreach(_.job.handOn())
    publish()

  /** Makes the current occupancy visible to readers of the metrics. */
  private def publish(): Unit =
    val bytes = if sharing then model.physicalKvBytes(all.toSeq) else all.iterator.map(s => model.cacheBytes(s.reservedPositions)).sum
    metrics.occupancy = Occupancy(
      active = active.length, waiting = waiting.length, slots = slots, slotsCreated = all.length,
      cachedPositions = all.iterator.map(_.position.toLong).sum, cachePositions = all.iterator.map(_.contextSize.toLong).sum,
      cacheBytes = bytes, deviceMemory = metrics.sampleMemory(active.length, bytes, System.nanoTime())(model.backend.deviceMemory),
      expertCache = model.backend.expertCache, pagedAttention = model.backend.pagedAttentionUsage, parked = parked.fold(ParkedUse())(_.use), stowedBytes = all.iterator.map(_.capacity.stowedBytes).sum,
    )

  /** The scheduler keeps ownership of the command through any operation that throws. Only a
    * successful handoff removes the command. On a worker failure, run() can still settle its
    * reply.
    */
  private def owning(command: Command)(work: => Unit): Unit =
    inFlight += command
    work
    inFlight -= command

  private def receive(command: Command): Unit = owning(command) {
    // A wake for a sticky fault is a barrier: nothing queued before it is served either.
    scallama.cuda.CudaError.faultOf(model.backend).foreach(throw _)
    checkFatal()
    command match
      case Command.Fault             => ()
      case Command.Shutdown          => running = false
      case command: Command.BetweenPasses => command.perform(fatalOf) { changed =>
        passes.aside(changed)
        if changed then
          all.foreach(_.history.invalidatePrompt())
          active.foreach(_.job.retainPromptOutput = false)
          parked.foreach(_.unfix())
      }
      case other                     => waiting.append(Waiting(other)): Unit
  }

  private def ordinary(job: Job): Boolean = model.config.causal && draft.isEmpty && assistant.isEmpty && job.ordinaryText
  private def canWiden(job: Job): Boolean = model.backend.widthIndependent || !options.keepsWidth(job.request.sampling)

  private def saved(command: Command, session: model.Session): Option[(Job, Array[Float] | Top)] = command match
    case Command.Generate(job) if ordinary(job) =>
      val prompt = job.prompt.inputs
      val needed = if job.request.maxTokens <= 0 || (prompt.length == session.contextSize && !session.goesOn) then 0 else width(job)
      session.promptOutput(prompt, needed).map(job -> _)
    case _ => None

  private val choice = SlotChoice[model.type](model)(idle, saved(_, _).isDefined, forks)
  private def acquire(command: Command, waiter: Waiting): Either[Rejection, Option[model.Session]] = choice.take(command) {
    if all.isEmpty then create() else Right(Option.when(all.length < slots)(waiter.extraSlot).flatMap(_.toOption).flatten)
  }

  /** Makes a new session while slots remain and the device has the memory. An allocation
    * that cannot be made is a capacity refusal. That refusal is not a reason to stop making
    * slots: the next request may find the memory again.
    */
  private def create(): Either[Rejection, Option[model.Session]] =
    if slots == 0 then Left(Rejection.NoCapacity("no usable sequence slot remains"))
    else if all.length >= slots then Right(None)
    else
      require(model.placement.isEmpty, "a split must acquire every sequence slot before serving")
      val bytes = model.cacheBytes(options.contextSize.min(model.firstPositions))
      if !sharing && !hostRoom(bytes) then Left(Rejection.NoCapacity("no host memory for another sequence slot"))
      else
        Try(newSlot()) match
          case Success(session) =>
            all += session
            shortage.made(all.length)
            Right(Some(session))
          case Failure(error) if SessionRoom.refused(error) => Left(shortage.refused(all.length, error))
          case Failure(error) => throw error

  /** Gives waiting commands a session each, in order, while sessions are available. A request
    * for a spoken answer waits while another answer is being spoken, and lets other requests
    * pass it.
    */
  @tailrec private def admit(): Unit =
    checkFatal()
    if waiting.nonEmpty then scallama.cuda.CudaError.faultOf(model.backend).foreach(throw _)
    val next = waiting.indexWhere(waiter => speaking.isEmpty || !waiter.entry.aloud)
    waiting.lift(next) match
      case None => ()
      case Some(waiter) =>
        val entry = waiter.entry
        val progress = entry.beforeAcquisition match
          case None => waiting.remove(next); true
          case Some(command) if !enters(command) => false
          case Some(command) => Try(tooLong(command).fold(acquire(command, waiter))(Left(_))) match
            case Failure(error) if fatalOf(error) => throw error
            case Success(Right(None)) => false
            case acquired =>
              try owning(command) {
                waiting.remove(next): Unit
                if entry.activate() then acquired match
                  case Success(Right(Some(session))) =>
                    drafting.foreach(_.invalidate())
                    try command.withProbeCancellation(begin(command, session)).foreach(idle += _)
                    catch
                      case failed: SourceRows.EncodingFailure =>
                        command.fail(failed.error)
                        giveBack(session, reset(session))
                      case fatal if fatalOf(fatal) => throw fatal
                      case NonFatal(error) => command.failedStart(error, session.contextSize); giveBack(session, reset(session))
                  case Success(Left(reason)) => command.reject(reason)
                  case Failure(error) => command.fail(error)
                  case _ => ()
                else acquired match
                  case Success(Right(Some(session))) => idle += session
                  case _ => ()
                command.generating.filterNot(job => active.exists(_.job eq job)).foreach(_.releaseOutput())
              } finally command.releaseEmbedding()
              true
        if progress then admit()

  // The rows of images and sounds, encoded as passes need them.
  private val mediaRows = SourceRows(eyes, ears)

  /** Starts `command` on `session`. Returns the session again when the slot is free, and None
    * when the request keeps it or it was discarded.
    */
  private def begin(command: Command, session: model.Session): Option[model.Session] =
    val prompt = command.inputs
    val media  = command.hasMedia
    val refusal =
      if prompt.isEmpty then Some(Rejection.EmptyPrompt)
      // A sequence that continues beyond its context takes a prompt of any length.
      else if prompt.length > holds(session) && !session.goesOn then Some(Rejection.ContextOverflow(prompt.length, holds(session)))
      else if media && command.generating.isDefined && draft.isDefined && options.draftModel.isDefined then Some(Rejection.Unsupported("images and sound cannot be combined with a draft model"))
      else if command.aloud && talker.isEmpty then Some(Rejection.Unsupported("this model does not speak"))
      else if command.aloud && draft.isDefined && options.draftModel.isDefined then Some(Rejection.Unsupported("a spoken answer cannot be combined with a draft model"))
      else None
    refusal match
      case Some(reason) =>
        command.reject(reason)
        Some(session)
      case None =>
        // Remember which salt this slot's history now belongs to. Compute it before the slot
        // is overwritten, so that a later start can tell whether the slot's history is
        // reusable. A refused request leaves the slot and its salt as they were.
        let(command, session)
        val salt   = CacheSalt.saltOf(command)
        val reusable = CacheSalt.usable(session, salt)
        val held   = session.history.cacheSalt
        session.history.cacheSalt = salt
        // Before the slot's history is parked or lost: this prompt may be what it comes back as.
        if command.continues then parked.foreach(_.arrives(salt, prompt))
        command match
          case Command.Generate(job) => job.start()
          case _ => ()
        (if reusable then saved(command, session) else None).filter(_ => rewind(session, held, prompt.length) == prompt.length) match
          case Some((job, scores)) =>
            job.cached = prompt.length
            job.promptDone(): Unit
            activate(job, session)(steps.advance(job, session, scores) || predictions.exists(_.continue(job, session, 0, steps)))
            None
          case None =>
            val savedPrompt = reusable && draft.nonEmpty && command.generating.filter(canWiden).exists(SpeculativeCompletion.kept(_, session, model.config.vocabSize))
            if !savedPrompt then session.forgetPromptOutput()
            val busy = start(command, session, prompt, media, reusable, held, savedPrompt)
            // A generated request is released by `activate`; the other commands never keep it.
            Option.unless(busy || command.generating.isDefined)(session)

  /** Parks whole pages before a rewind, including the answer behind a saved prompt row.
    * Nothing is parked for a conversation that continues in its slot where the model keeps
    * marks behind its turns: what it loses is not needed again, and the whole conversation
    * would be copied for the sake of its last answer.
    */
  private def rewind(session: model.Session, held: String, keep: Int, continues: Boolean = true): Int =
    val left = if continues then keep else 0
    if left / ParkedStore.Rows < session.position / ParkedStore.Rows && !choice.goesOn(session, left) then parked.foreach(_.park(session, held))
    session.truncate(keep)

  /** Without a usable final row, evaluates at least the last input under the current plan.
    * `held` is the salt of what the slot holds; that is what is parked where whole pages of
    * it are lost. A prompt that begins with more parked pages than the slot holds of it gets
    * those back first. After that, the slot is as if it had held them (`Parking`).
    */
  private def start(command: Command, session: model.Session, prompt: Array[Input], media: Boolean, reusable: Boolean, held: String, savedPrompt: Boolean): Boolean =
    import Parking.Take
    val take = command.generating.filter(ordinary) match
      case Some(_) if stableBatching => Take.Fixed(blocks.boundary)
      case Some(job) if naturalPasses =>
        def pass(n: Int) = n / model.maxPass * model.maxPass
        if job.request.sampling.seed.isDefined then Take.Fixed(pass) else Take.FixedFrom(model.maxPass, pass)
      case _ => Take.All
    val common = if savedPrompt then prompt.length else (if reusable then session.history.boundPrefix(prompt, command.sourceKeys) else 0).min(prompt.length - 1)
    val certified = common.min(session.fixedPrefix)
    val cut = take.boundary(certified, common < session.position).fold(common)(_(certified))
    val back = if media then None else parked.flatMap(_.bringBack(session, command, held, cut, take, prefixes.offers(session, prompt, all)))
    val kept = back.getOrElse(rewind(session, held, cut, command.continues))
    parked.foreach(_.begins(session, goesOn = back.isDefined || choice.goesOn(session, kept)))
    session.history.bindSources(command.sourceKeys, command.videoSources)
    choice.begins(command, session)
    val shared = command match
      case _: Command.Embed | _: Command.Lens => kept
      case _ if sharing && (media || command.aloud) => kept
      case _ => prefixes.borrow(session, prompt, kept, all)
    val from = GoingOn.begin(session, prompt, shared, plain = !media && !command.aloud)
    predictions.foreach(_.begin(session, command.generating, from))
    command match
      case Command.Generate(job) =>
        job.retainPromptOutput = ordinary(job)
        job.cached = shared
        job.resumePrompt(from)
        prefixes.begins(job, session, all)
        if media then job.sourceRows = mediaRows.of(job.prompt.sources, job.pending, job.cancelled, () => job.progressed())
        for (speaker, marks) <- talker; aloud <- job.aloud do
          val ordered = aloud.copy(onSound = samples => { job.deliver(); if !job.ended then aloud.onSound(samples) })
          speaking(job) = Talk(speaker, marks, prompt.last, ordered, job.sampler, job.request.sampling.seed)
        // A draft model that was not named with --draft is not used for media and speech,
        // just as an assistant is not used.
        val proposer = draft.filter(_ => options.draftModel.isDefined || (!media && !command.aloud)).map(Left(_)).orElse(assistant.filter(_ => !media && !command.aloud).map(bind => Right(bind(session))))
        activate(job, session) {
          proposer match
            case Some(small) if job.constrained.isEmpty && canWiden(job) =>
              publish()
              if promptsFit then job.opened()
              EmbeddingCancellation.during(() => job.cancelled, () => job.progressed())(SpeculativeCompletion.run(job, session, small, options, stopTokens, closing))
              true
            case _ => false
        }
      case Command.Probe(encoded, k, reply) =>
        val rest = prompt.drop(from)
        reply.complete(Right(Sampler.topLogProbs(session.eval(rest, mediaRows.of(encoded.sources, rest, reply.isCancelled)), k)))
        false
      case Command.Embed(tokens, pooling, reply, _, _, _) =>
        // The states of all tokens are needed, so nothing is taken from the cache.
        session.truncate(0): Unit
        EmbeddingRequests.deliver(command, reply, tokens.length)(session.embedding(tokens, pooling))
        false
      case Command.Lens(inputs, taps, top, reply) =>
        // The state after each layer is read in the pass, so nothing is taken from the cache.
        session.truncate(0): Unit
        val refusal = if inputs.length > model.maxPass then Some(Rejection.PassOverflow(inputs.length, model.maxPass))
          else session.overflow(inputs.length).map(Command.refusal(_, session.contextSize))
        reply.complete(refusal.toLeft(scallama.model.Lens.read(model)(session, inputs, taps, top)))
        false
      case Command.Decide(asks, sources, reply, _) =>
        val rows = mediaRows.of(sources, asks.head.media, command.cancelled, () => command.progressed())
        reply.complete(Right(EmbeddingCancellation.during(() => command.cancelled, () => command.progressed())(Ask.scores(session, asks, whole = !model.config.causal, rows))))
        false
      case Command.Reserved(_) | _: Command.BetweenPasses | Command.Encode(_, _, _, _, _, _) | Command.Fault | Command.Shutdown => false

  /** A first step can finish at once and call user code. The job is registered first, so
    * that even a fatal worker exit releases its caller in the scheduler's cleanup. A job that
    * is done detaches before its cleanup. A session whose cleanup failed is not reused.
    */
  private def activate(job: Job, session: model.Session)(finished: => Boolean): Boolean =
    val r = Running(job, session)
    active += r
    Try(finished) match
      case Success(false) => true
      case Success(true) => retire(r); false
      case Failure(error) => failedStep(r, error); false

  /** One forward pass for all active sequences. While any sequence is generating, passes are
    * kept short so that its stream does not stall behind a long prompt.
    */
  private def step(): Unit =
    active.filter(_.job.ended).foreach(r => retire(r))
    val live       = served()
    val ready      = live.zipWithIndex.collect {
      case (r, i) if withSlot(r)(prefixes.ready(r.job, r.session, live.iterator.take(i).map(_.job), all)) => r
    }
    openHeld(live.diff(ready))
    val limit = ready match
      case Vector(r) if !stableBatching && r.job.pendingCount > model.maxPass && r.job.prompt.sources.isEmpty =>
        val rows = r.job.pendingCount
        // Replay after a certified prefix can leave just one row, which uses the single-row route.
        model.promptRows(if naturalPasses && rows % model.maxPass == 1 then rows - 1 else rows)
      case _ => model.maxPass
    val batch = if live.exists(_.job.hasDecodeRow) then sharedBatch(promptRate, model.maxPass) else limit
    // The rows that were drafted go behind their sequences' tokens, whatever else the pass holds.
    val drafted    = drafting.fold(0)(_.fit(ready.map(_.job), Math.min(Transformer.MaxLogitRows, model.maxPass) - ready.length))
    def normal(group: Vector[Running]): Unit =
      runBatch(group, shares(group.map(_.job), Math.max(group.length, batch - drafted), limit - drafted), Pass.Normal)
    if !stableBatching then
      val separate = drafted == 0 && ready.size == 2 && ready.forall(_.job.hasDecodeRow) && model.placement.exists(_.separatePair)
      if separate then ready.foreach(r => normal(Vector(r))) else normal(ready)
    else
      val (eligible, other) = ready.partition(r => ordinary(r.job) && (r.job.retainPromptOutput || r.job.completionTokens > 0))
      val (prompts, decode) = eligible.partition(_.job.completionTokens == 0)
      normal(other)
      runBatch(decode, Vector.fill(decode.length)(1), Pass.Decode)
      for pack <- blocks.packs(prompts)(r => r.session.position -> r.job.pendingCount) do
        runBatch(pack.map(_.job), pack.map(_.take), Pass.Prefill(pack.head.rows))
    relieve()

  private def runBatch(ready: Seq[Running], takes: Seq[Int], mode: Pass): Unit =
    checkFatal()
    scallama.cuda.CudaError.faultOf(model.backend).foreach(throw _)
    val fit = ready.exists(_.job.opens) && promptsFit
    val taking = ready.zip(takes).flatMap { (r, take) =>
      val Running(job, session) = r
      if take <= 0 || job.ended then None
      else
        try
          val limit = job.upTo(session.position, take)
          val admitted = if roomed(r, limit) then session.capacity.admit(job.pendingCount, limit)(job.passLength) else Right(0)
          // A prompt that the available memory cannot hold is turned away here, on its own:
          // in the pass it would fail every sequence in that pass. A cache that was lost while
          // its sequence grew also fails here, and only its request fails, not the scheduler
          // that runs all of them.
          admitted.left.foreach { full =>
            if full.available < session.contextSize then job.noCapacity(full.available)(steps.cut(job, session))
            else job.fail(full.copy(needed = session.position + job.pendingCount))
          }
          admitted.toOption.filter(n => n > 0 && !job.ended && paged(r, n)).map { n =>
            openStream(job, session, n, fit)
            val now = job.takePending(n)
            (job, session, if job.pendingCount == 0 && now.nonEmpty && drafting.nonEmpty then now ++ drafting.get.proposed(job) else now)
          }
        catch
          case fatal if fatalOf(fatal) => throw fatal
          case NonFatal(error) =>
            r.job.fail(error)
            retire(r, Recovery.Reset)
            None
    }
    checkFatal()
    if taking.nonEmpty then passes.run(taking, mode)

  /** Takes a request out of the scheduler. It is detached first, so that a second call does
    * nothing and a cleanup that fails cannot leave it running. Each step runs on its own. A
    * session whose cleanup failed is given back to the device and not offered again.
    */
  // The job is answered whatever failed, before the error is passed on.
  @scala.annotation.nowarn("msg=Catching Throwable") protected def retire(r: Running, recovery: Recovery = Recovery.Committed): Unit =
    if active.contains(r) then
      active -= r
      try
        val valid = !fatalPending && (recovery match
          case Recovery.Discard   => false
          case Recovery.Reset     => reset(r.session)
          case Recovery.Committed if !r.job.result.isCompletedExceptionally => true
          case Recovery.Committed => attempt(prefixes.leaves(r.job, r.session)); repair(r.session))
        val clean = attempt(passes.forget(r.job)) & attempt(retirement(r.job))
        // Retirement writes nothing: a spoken answer whose client is gone has no tail to send.
        speaking.remove(r.job): Unit
        giveBack(r.session, valid && clean)
        r.job.retired()
      catch case error: Throwable =>
        // The detached job still needs the worker's rejection once failure is published.
        if fatalOf(error) then inFlight += Command.Generate(r.job)
        else { r.job.releaseOutput(); r.job.abandon(Rejection.Closed) }
        throw error

  private def giveBack(session: model.Session, valid: Boolean): Unit =
    checkFatal()
    if valid then idle += session else
      discard(session)
      checkFatal()

  /** A split can serve only with the reservations that remain. */
  protected def discard(session: model.Session): Unit =
    all -= session
    if model.placement.isDefined then slots = all.length
    try releasing(session)
    catch
      case fatal if fatalOf(fatal) => recordFatal(fatal)
      case NonFatal(error) => Console.err.println(s"giving back a sequence slot failed: ${error.getMessage}")
