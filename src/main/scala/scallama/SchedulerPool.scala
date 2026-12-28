package scallama

import scala.annotation.tailrec
import scala.collection.mutable
import scallama.backend.{KvLayout, KvPages, MemoryFault}
import scallama.model.SessionCache
import scala.util.control.NonFatal

/** The door and the waiting of a scheduler whose slots share one memory (`SlotPool`). Without a
  * pool every request enters as it comes and takes its memory as it reads, until the driver
  * refuses it (`reserved`). The scheduler's thread owns all of it.
  *
  * What it holds to: a request that was let in gets the pages of its grant, whoever else
  * runs, and its answer does not end for memory; who came first is served first, at the door
  * and where requests wait in place; and nobody waits for ever, because a step in which nobody
  * ran puts a request aside, the newest that has more than a share of the pool, and the others
  * go on with what it held (`relieve`). The oldest of those that run gets what is free, and one
  * conversation alone always fits, so it ends; a request that was put aside then comes back.
  *
  * The pool counts in pages of `KvPages.BlockSize` positions. Caches in shared pages hold whole
  * pages, one that several share counted once. A cache in one piece is counted by the bytes it
  * has memory for, in the same unit, and while its rows wait in host memory it holds nothing. It
  * grows in steps of its own, at places the scheduler does not pass through, and takes rows out
  * of a sequence that is refused growth. So its request is promised a size (`promised`): that
  * counts as held from then on, and the cache is never refused within it (`bounded`).
  */
private trait SchedulerPool:
  self: Scheduler =>

  /** Who asked for the memory of its rows in the step at hand, and whether the pool had it. */
  private val asked = mutable.LinkedHashMap.empty[Running, Boolean]
  /** Who found none in the last step, and waits in place for a request to end. */
  private val inPlace = mutable.ArrayBuffer.empty[Running]
  /** Positions the cache in one piece of a slot may be made for while it serves a request: the grant, and what was cleared beyond it. */
  private val promised = mutable.Map.empty[model.Session, Int]
  /** The requests that were put aside, which are in no pass and have nothing of the pool, and when each was, in nanoseconds. */
  private val aside = mutable.LinkedHashMap.empty[Running, Long]
  /** Those that were aside for longer than the pool's patience: nobody enters until they have ended. */
  private val late = mutable.Set.empty[Running]
  /** The shared pages of a request that came back, which it reads again: its grant from then on. */
  private val regranted = mutable.Map.empty[Running, Long]

  private lazy val pageBytes = model.cacheBytes(KvPages.BlockSize)
  // The shared pages take none beyond the pool's, whoever asks: what the door and the gate do not see (a parked
  // conversation that comes back, a prompt read at once, a copy) has an idle conversation give way too, or is refused.
  if sharing then pool.foreach(shared => model.backend.capKvPages(pageBytes, shared.pages + shared.spare, () => reclaimIdle()))

  /** Pages that the cache of a sequence of `positions` positions takes. */
  private def cost(positions: Long): Long =
    if sharing then SlotPool.pagesOf(positions)
    else if positions <= 0 then 0L
    else Math.ceilDiv(model.cacheBytes(Math.min(positions, options.contextSize.toLong).toInt), pageBytes)

  /** The size a cache in one piece is promised for a sequence of `positions`: no less than a cache
    * begins with, and with what a cache is enlarged by at the least, so that it can always be made.
    */
  private def aim(positions: Long): Int =
    (Math.max(positions, Math.min(model.firstPositions, options.contextSize).toLong) + SessionCache.Least).min(options.contextSize.toLong).toInt

  private def promise(session: model.Session): Int = if idle.contains(session) then 0 else promised.getOrElse(session, 0)

  /** Pages of the pool that `session` has: those up to where it stands, or what its cache in one piece has memory for and was promised. */
  private def has(session: model.Session): Long =
    if sharing then SlotPool.pagesOf(session.position) else cost(Math.max(session.reservedPositions, promise(session)))

  /** Pages of the pool that `sessions` hold. */
  private def held(sessions: Iterable[model.Session]): Long =
    if sharing then Math.ceilDiv(model.physicalKvBytes(sessions.toSeq), pageBytes) else sessions.iterator.map(has).sum

  /** What the slots hold that serve a request: nobody gives that back before its request ends. */
  private def running: Long = held(if sharing then active.map(_.session) else all.filterNot(idle.contains))

  /** Positions one conversation can have while the others hold nothing. */
  private lazy val reach: Long = pool.fold(options.contextSize.toLong) { shared =>
    @tailrec def most(low: Int, high: Int): Int =
      if low == high then low
      else
        val middle = high - (high - low) / 2
        if cost(aim(middle)) <= shared.pages then most(middle, high) else most(low, middle - 1)
    if sharing then shared.positions else most(0, options.contextSize).toLong
  }

  /** Positions a sequence of `session` can reach: its context, or what the pool holds where that is less. */
  protected def holds(session: model.Session): Int = Math.min(session.contextSize.toLong, reach).toInt

  /** Has an idle conversation give its memory back, the one idle longest first; false where none holds any.
    * Shared pages are parked first where that pays (`Parking.park`). A cache in one piece waits in host
    * memory beside its slot, which stays (`stowed`). A slot that fails at it, its cache lost on the way, is
    * given up with what it holds, and the next slot is made when a request needs one: the request that asked
    * for memory, or drafted, is not the one that failure concerns.
    */
  protected def reclaimIdle(): Boolean =
    def gives(session: model.Session): Boolean =
      try if sharing then { parked.foreach(_.park(session)); IdleHistories.reclaimOne(Seq(session)) } else stowed(session)
      catch
        case fatal if fatalOf(fatal) => throw fatal
        case NonFatal(error) =>
          Console.err.println(s"an idle conversation could not give its memory back, its slot is given up: ${error.getMessage}")
          idle -= session
          discard(session)
          true
    // The allocator asks once. Removing a mapping releases no page while another slot still holds it.
    def bytes = model.physicalKvBytes(all.toSeq)
    val before = if sharing && idle.nonEmpty then bytes else 0L
    idle.toVector.iterator.filter(session => if sharing then session.position > 0 else session.reservedPositions > 0)
      .exists(session => gives(session) && (!sharing || bytes < before))

  /** Whether the cache in one piece of an idle `session` holds less afterwards: its rows wait in host memory,
    * to the byte, where there is room for them; else they are parked or given up, and the empty cache goes.
    */
  private def stowed(session: model.Session): Boolean =
    val before = session.reservedPositions
    if !session.capacity.stow() then
      parked.foreach(_.park(session))
      session.truncate(0): Unit
      session.capacity.stow(): Unit
    session.reservedPositions < before

  /** The pages of a request's grant: those of its prompt and of the allowance of its answer, or all it read again when it came back. */
  private def grant(r: Running): Long = regranted.getOrElse(r, pool.fold(0L)(wanted(_, r.job.prompt.inputs.length, r.job.request.maxTokens)))
  private def wanted(shared: SlotPool, prompt: Int, maxTokens: Int): Long =
    if sharing then shared.grant(prompt, maxTokens, options.contextSize) else cost(granted(shared, prompt, maxTokens))
  // One row behind the prompt at the least: the gate asks for the row of the next token with the last rows of a prompt.
  private def granted(shared: SlotPool, prompt: Int, maxTokens: Int): Int = aim(shared.granted(prompt, Math.max(maxTokens, 1), options.contextSize).min(reach))

  /** Pages the running requests, all `but` one, may still take of their grants. One that was put aside is owed nothing until it comes back. */
  private def owed(but: Option[Running] = None): Long =
    active.iterator.filterNot(r => but.contains(r) || aside.contains(r)).map(r => (grant(r) - has(r.session)).max(0L)).sum

  /** The door: whether `command` may have a slot now. Its grant has to be there beside what
    * the running requests hold and may still take of theirs; what idle conversations hold
    * counts as free. While a running request waits in place nobody enters, so that it is served
    * before those who came after it. A request the door holds back stays in its queue, in order.
    */
  protected def enters(command: Command): Boolean = pool.forall { shared =>
    val prompt = command.inputs.length
    // Without a slot to give there is nothing to count; a prompt the pool never holds is refused before it has one (`tooLong`).
    (idle.isEmpty && all.length >= slots) || prompt > Math.min(options.contextSize.toLong, reach) ||
      (!closed(shared) && wanted(shared, prompt, command.generating.fold(0)(_.request.maxTokens)) <= shared.pages - running - owed())
  }

  /** The refusal of a prompt that the pool never holds, given before the request has a slot: a slot made
    * for it would take its first cache beside the pool, with nothing asked of the pool.
    */
  protected def tooLong(command: Command): Option[Rejection] =
    val most = Math.min(options.contextSize.toLong, reach).toInt
    Option.when(pool.isDefined && !goesOn && command.inputs.length > most)(Rejection.ContextOverflow(command.inputs.length, most))

  /** Whether nobody enters now. A request that was put aside lets others in for the pool's patience: they take of
    * the memory it waits for, and what is short lived is served meanwhile. After that, and once it has come back,
    * nobody enters until it has ended, so that it does not wait for ever.
    */
  private def closed(shared: SlotPool): Boolean =
    val now = System.nanoTime()
    late ++= aside.iterator.collect { case (r, since) if (now - since) / 1e9 >= shared.patience => r }
    late.filterInPlace(active.contains)
    late.nonEmpty || inPlace.exists(active.contains)

  /** `command` begins on `session`, which the door let it have: its cache in one piece is promised
    * the grant, and idle conversations give way until the pool has that.
    */
  protected def let(command: Command, session: model.Session): Unit = if !sharing then pool.foreach { shared =>
    promised.filterInPlace((slot, _) => all.contains(slot))
    promised(session) = granted(shared, command.inputs.length, command.generating.fold(0)(_.request.maxTokens))
    vacate(shared, 0L)
  }

  /** Has `r` take the shared pages of its next `n` rows; false where it is not in this pass: it waits
    * in place for pages the pool does not have for it now, or it ended because the card had none.
    */
  protected def paged(r: Running, n: Int): Boolean = !sharing || {
    val end = SlotPool.pagesOf(r.session.position.toLong + n)
    val counted = pool.forall(shared => end == SlotPool.pagesOf(r.session.position) || spared(shared, r, end))
    // One that the card turned away gave its pages back: the step moved, as with one that ran.
    waits(r, !counted)
    counted && reserved(r, n)
  }

  /** Whether the cache in one piece of `r` may hold `take` more rows and the row of the token behind
    * them; false where the request waits in place, out of this pass. Beyond what it was promised a
    * request takes only what no other was, and its promise grows by that, with idle conversations
    * giving way. Asked before the cache is, so that a cache which has to grow before the next
    * pass finds its size promised.
    */
  protected def roomed(r: Running, take: Int): Boolean = sharing || pool.forall { shared =>
    val got = afforded(shared, r.session, take)
    waits(r, !got)
    got
  }

  private def afforded(shared: SlotPool, session: model.Session, rows: Int): Boolean =
    val need = aim(Math.min(session.position.toLong + rows + 1, holds(session).toLong))
    // Within the pages it has or was promised nothing is taken, whatever the others hold.
    val got  = cost(need) <= has(session) || cost(need) - has(session) <= shared.pages - running
    if got && need > promise(session) then
      promised(session) = need
      vacate(shared, 0L)
    got

  /** Whether `session` may hold `n` rows behind where it stands of which some are a draft's, asked before it
    * takes them (`SessionRoom`). The pool counts them as it counts the rows a request has to write: no draft
    * takes a page that the gate would not give, and a cache in one piece is promised the row behind what the
    * model keeps of a draft, as it is behind every token. A draft that is refused is left out; nobody waits for it.
    */
  private def drafted(shared: SlotPool, session: model.Session, n: Int): Boolean =
    if !sharing then afforded(shared, session, n)
    else
      val end = SlotPool.pagesOf(session.position.toLong + n)
      end == SlotPool.pagesOf(session.position) || active.find(_.session eq session).forall(spared(shared, _, end))

  // Said once for each time a request begins to wait: the operator sees a shortage that nobody failed of.
  // Without a pool nobody waits in place, and nothing is kept of a step.
  private def waits(r: Running, waiting: Boolean): Unit = if pool.isDefined then
    if waiting && !inPlace.contains(r) && !asked.get(r).contains(false) then
      Console.err.println(s"no memory for the next rows of a request beside the ${active.length - 1} others that run: it waits in place")
    asked(r) = !waiting

  /** Whether `r` may have the shared pages up to `end` that it does not hold yet; idle conversations
    * give way for them. Within its grant a request takes what the door counted for it, and of
    * what the pool spares where a page nobody could count was taken. Beyond its grant it takes
    * only what no grant counts on, and nothing while the grants and what is held are more
    * than the pool.
    */
  private def spared(shared: SlotPool, r: Running, end: Long): Boolean =
    val fresh  = (end - held(Seq(r.session))).max(0L)
    val within = end <= grant(r)
    // Counted only where a page is taken: a draft asks for every burst, and most of them stay on the pages there are.
    def free   = if within then shared.pages + shared.spare - running - fresh else shared.pages - running - fresh - owed(but = Some(r))
    val may    = fresh == 0 || free >= 0
    if may then vacate(shared, fresh)
    may

  /** Has idle conversations give their memory, the one idle longest first, until `fresh` pages of the pool's
    * are free or none holds any; for caches in one piece, until the pool has what was promised.
    */
  @tailrec private def vacate(shared: SlotPool, fresh: Long): Unit =
    val over = if sharing then held(all) + fresh > shared.pages else held(all) > shared.pages + shared.spare
    if over && reclaimIdle() then vacate(shared, fresh)

  /** A new slot from `make`. With a pool its cache in one piece asks, before it is made larger or comes
    * back from host memory, whether it may have each size: any within the pages it has or its request
    * was promised, and beyond them only what nobody holds or was promised, so that a cache which takes
    * more than it needs, to be enlarged less often, takes it from nobody. And every slot asks before it
    * takes the rows of a draft (`drafted`).
    */
  protected def bounded(make: (Option[KvLayout => Boolean], Option[Int => Boolean]) => model.Session): model.Session = pool.fold(make(None, None)) { shared =>
    val slot = java.util.concurrent.atomic.AtomicReference(Option.empty[model.Session])
    // The first cache of a slot is what the slot is: it is counted once it is there.
    val bound = Option.unless(sharing)((layout: KvLayout) => slot.get.forall(s => cost(layout.positions) <= has(s) || cost(layout.positions) - has(s) <= shared.pages - held(all)))
    val session = make(bound, Some(n => slot.get.forall(drafted(shared, _, n))))
    slot.set(Some(session))
    session
  }

  /** The pages from the driver. Where it has none the card is full, whatever was counted, and the
    * request ends here and gives back what it holds. One that waited in place there kept the card
    * full, its idle scratch went to the pages of the others, and the pass it came back into found
    * none: every request of that pass failed (measured, three of three, where one fails so).
    * Before its first token the request is turned away as short of memory. After it, the answer
    * ends as at a full context where a pool counts, and with the driver's error as ever without one.
    */
  private def reserved(r: Running, n: Int): Boolean =
    try { r.session.capacity.reserveCardPages(n); true }
    catch case error if MemoryFault.allocationFailed(error) && (pool.isDefined || r.job.completionTokens == 0) =>
      ended(r, Recovery.Reset)
      false

  /** Ends `r` for want of memory: an answer that has begun as at a full context, a prompt that was not read with a
    * refusal. The last text goes to its client here, and a client that fails with it fails its own request, as in a pass.
    */
  private def ended(r: Running, recovery: Recovery): Unit =
    val told = withSlot(r) {
      if r.job.completionTokens > 0 then
        Console.err.println(s"no memory for every answer at once: one ends after ${r.job.completionTokens} tokens")
        steps.cut(r.job, r.session)
      else r.job.reject(Rejection.NoCapacity("no memory to read this prompt beside the requests that run"))
      true
    }
    if told then retire(r, recovery)

  /** Ends a step. Who found no memory waits in place. If nobody ran in the step, no request will end and
    * give any: then one that runs is put aside (`putAside`) and the others go on with what it held. That is the
    * newest with more than a share of the pool, which is what each slot had for itself without a pool: a
    * request within its share is not put aside while another has more. Where none has more, every one that
    * waits asks for more than a share, and the newest of them goes. A request the pool holds no more of
    * even alone ends where it stands, as at a full context, and so does the newest of those that wait
    * where none can be put aside. Nobody goes where a request ended in the step otherwise, with its client
    * gone or its time over: what that held comes back as the next step begins.
    */
  protected def relieve(): Unit = if pool.isDefined && asked.nonEmpty then
    val waits = asked.iterator.collect { case (r, false) if active.contains(r) && !r.job.ended => r }.toVector
    val stuck = waits.nonEmpty && !asked.valuesIterator.contains(true) && !active.exists(_.job.ended)
    asked.clear()
    inPlace.clear()
    inPlace ++= waits
    if stuck then pool.foreach { shared =>
      val newest = active.reverseIterator.filterNot(aside.contains).toList
      @tailrec def give(order: List[Running]): Unit = order match
        case r :: _ if beyond(shared, r) => ended(r, Recovery.Committed)
        case r :: rest => if !putAside(r) && active.contains(r) then give(rest)
        // The door let it in with its prompt and its allowance, so it has an answer to end.
        case Nil => newest.find(waits.contains).foreach(ended(_, Recovery.Committed))
      give((newest.filter(r => has(r.session) > shared.pages / options.parallel) ++ newest.filter(waits.contains)).distinct)
      inPlace.filterInPlace(r => active.contains(r) && !aside.contains(r))
    }

  /** Whether the pool holds no more of `r` whoever gives way: its shared pages and the row it is to write are more than the pool has. */
  private def beyond(shared: SlotPool, r: Running): Boolean = sharing && SlotPool.pagesOf(r.session.position.toLong + r.job.pendingCount) > shared.pages

  /** Whether `r` goes on from its own text read again as from the rows it had: its text is plain, no model drafts
    * behind it, and no order of passes is promised to repeat (`--stable-batching`), which reading again would not keep.
    * A draft looked up in the text is no hindrance: what it keeps of a request is its text.
    */
  private def rereads(r: Running): Boolean =
    !stableBatching && drafting.isEmpty && predictions.isEmpty && r.job.prompt.sources.isEmpty && r.job.aloud.isEmpty

  /** Takes `r` out of the passes and leaves it nothing of the pool; false where that cannot be done. The rows of a
    * cache in one piece wait in host memory, to the byte, and the request is as it was. Where the host has no
    * room for them, and with shared pages, the request gets its own text to read when it comes back: the whole
    * pages of it go to the store of parked conversations first, as far as that takes them.
    */
  private def putAside(r: Running): Boolean = withSlot(r) {
    val (job, session) = (r.job, r.session)
    val waits = !sharing && session.capacity.stow()
    val goes  = waits || rereads(r)
    if goes then
      if !waits then
        val text = Array.tabulate(session.position)(session.history(_))
        if sharing then parked.foreach(_.idle.parkMore(session, session.position / KvPages.BlockSize): Unit)
        session.truncate(0): Unit
        if !sharing then session.capacity.stow(): Unit
        job.pending = text ++ job.pending
      promised.remove(session): Unit
      aside(r) = System.nanoTime()
      Console.err.println(s"no memory for every answer at once: one is put aside after ${job.completionTokens} tokens until another has ended")
    goes
  }

  /** The requests of a step. One that was put aside is among them again once the pool has what it held and its
    * next row beside what the others hold: the oldest first, and none before one that came before it.
    */
  protected def served(): Vector[Running] =
    aside.filterInPlace((r, _) => active.contains(r))
    regranted.filterInPlace((r, _) => active.contains(r))
    pool.foreach(shared => active.toVector.filter(aside.contains).forall(back(shared, _)): Unit)
    // Nobody runs, and the oldest of those put aside has not its memory even so: no request will end and give it any.
    if active.nonEmpty && active.forall(aside.contains) then ended(active.head, Recovery.Committed)
    active.iterator.filterNot(aside.contains).toVector

  private def back(shared: SlotPool, r: Running): Boolean = withSlot(r) {
    val came = if sharing then reread(shared, r) else returned(shared, r)
    if came then
      val seconds = aside.remove(r).fold(0.0)(since => (System.nanoTime() - since) / 1e9)
      // Who came back is not left behind again by who comes after it: the door stays closed until it has ended. Else
      // a long request could be put aside again and again for less than the patience each time, and never end.
      late += r
      if active.contains(r) then Console.err.println(f"a request that was put aside goes on after $seconds%.1f s")
    came
  }

  /** Whether the cache in one piece of `r` has its memory again: the size its rows and its next one take is
    * promised as at the gate (`roomed`), and the rows are back from host memory before a pass counts on the
    * size the cache had. Where they do not come back, the cache begins anew and the request reads its own
    * text again, or ends as at a full context where that would not repeat (`rereads`).
    */
  private def returned(shared: SlotPool, r: Running): Boolean =
    val (job, session) = (r.job, r.session)
    val need = aim(Math.min(session.position.toLong + job.pendingCount + 1, holds(session).toLong))
    val fits = cost(need) <= has(session) || cost(need) - has(session) <= shared.pages - running
    if fits then
      promised(session) = need
      vacate(shared, 0L)
      val text = Array.tabulate(session.position)(session.history(_))
      if session.truncate(text.length) < text.length then
        if rereads(r) then job.pending = text ++ job.pending else ended(r, Recovery.Reset)
    fits

  /** Whether `r` has shared pages for all of its text again, which is its grant from then on. The text is counted
    * in full, as at the door, also where another slot holds its beginning: what it shares of that takes no page,
    * the store of parked conversations brings back the whole pages it has, and the request reads the rest.
    */
  private def reread(shared: SlotPool, r: Running): Boolean =
    val (job, session) = (r.job, r.session)
    val text  = job.pending
    val whole = SlotPool.pagesOf(text.length)
    val fits  = whole <= shared.pages - running - owed()
    if fits then
      regranted(r) = whole
      prefixes.borrow(session, text, 0, all): Unit
      vacate(shared, whole - SlotPool.pagesOf(session.position))
      parked.foreach(_.returns(session, text))
      job.takePending(session.position): Unit
    fits
