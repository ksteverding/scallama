package scallama

import scala.annotation.tailrec
import scala.collection.mutable
import scallama.backend.{KvLayout, KvPages, MemoryFault}
import scallama.model.SessionCache
import scala.util.control.NonFatal
import java.util.concurrent.atomic.AtomicReference

/** Admission (the door) and waiting for a scheduler whose slots share one memory (`SlotPool`).
  * Without a pool, every request enters as it arrives and takes memory as it reads, until the
  * driver refuses it (`reserved`). The scheduler's thread owns all of this state.
  *
  * This code keeps these promises. A request that was let in gets the pages of its grant,
  * whoever else runs, and its answer does not end because of memory. Requests are served in
  * the order they came, at the door and where requests wait in place. Nobody waits forever:
  * when a step runs no request, the newest request that holds more than a share of the pool
  * is paused, and the others continue with what it held (`relieve`). The oldest of the
  * requests that run gets what is free. One conversation alone always fits, so it ends, and
  * a request that was paused then comes back.
  *
  * The pool counts in pages of `KvPages.BlockSize` positions. A cache in shared pages holds
  * whole pages, and a page that several requests share is counted once. A cache in one piece
  * is counted by the bytes it has memory for, in the same unit. While its rows wait in host
  * memory, it holds nothing. The cache grows in steps of its own, at points the scheduler
  * does not pass through, and it takes rows out of a sequence whose growth is refused. So its
  * request is promised a size (`promised`). That size counts as held from then on, and the
  * cache is never refused within it (`bounded`).
  */
private trait SchedulerPool:
  self: Scheduler =>

  import SchedulerPool.Allocation

  /** Who asked for memory for its rows in the current step, and whether the pool had it. */
  private val asked = mutable.LinkedHashMap.empty[Running, Allocation]
  /** Who found no memory in the last step and waits in place for a request to end. */
  private val inPlace = mutable.ArrayBuffer.empty[Running]
  /** Positions the cache in one piece of a slot may be made for while it serves a request:
    * the grant, and what was cleared beyond it.
    */
  private val promised = mutable.Map.empty[model.Session, Int]
  /** The requests that were paused: they are in no pass and hold nothing from the pool.
    * The value is when each was paused, in nanoseconds.
    */
  private val aside = mutable.LinkedHashMap.empty[Running, Long]
  /** Those that were paused for longer than the pool's patience: nobody enters until they have ended. */
  private val late = mutable.Set.empty[Running]
  /** The shared pages of a request that came back and reads its text again: its grant from then on. */
  private val regranted = mutable.Map.empty[Running, Long]

  private lazy val pageBytes = model.cacheBytes(KvPages.BlockSize)
  // Shared pages never take more than the pool has, whoever asks. The door and the gate do not
  // see some cases: a parked conversation that comes back, a prompt read at once, a copy.
  // In those cases, an idle conversation also frees its memory, or the allocation is refused.
  if sharing then pool.foreach(shared => model.backend.capKvPages(pageBytes, shared.pages + shared.spare, () => reclaimIdle()))

  /** Pages that the cache of a sequence of `positions` positions takes. */
  private def cost(positions: Long): Long =
    if sharing then SlotPool.pagesOf(positions)
    else if positions <= 0 then 0L
    else Math.ceilDiv(model.cacheBytes(Math.min(positions, options.contextSize.toLong).toInt), pageBytes)

  /** The size promised to a cache in one piece for a sequence of `positions`: those positions,
    * or what a cache begins with if that is more, plus the smallest amount by which a cache is
    * enlarged, up to the context of a slot. So the cache can always be made.
    */
  private def aim(positions: Long): Int =
    (Math.max(positions, Math.min(model.firstPositions, options.contextSize).toLong) + SessionCache.Least).min(options.contextSize.toLong).toInt

  private def promise(session: model.Session): Int = if idle.contains(session) then 0 else promised.getOrElse(session, 0)

  /** Pages of the pool that `session` has: with shared pages, those up to its
    * current position; with a cache in one piece, what it has memory for or was promised,
    * whichever is more.
    */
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

  /** Makes an idle conversation give its memory back, starting with the one that has been
    * idle longest. It returns false when none holds any. Shared pages are parked first where that
    * pays (`Parking.park`). A cache in one piece waits in host memory while its slot stays
    * (`stowed`). A slot that fails at this, with its cache lost on the way, is given up
    * together with what it holds. The next slot is made when a request needs one. The request
    * that asked for memory, or that asked for draft rows, is not the one this failure concerns.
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

  /** Whether the cache in one piece of an idle `session` holds less memory afterwards. Its
    * rows wait in host memory, to the byte, where there is room for them. Otherwise they are
    * parked or given up, and the empty cache gives its memory back.
    */
  private def stowed(session: model.Session): Boolean =
    val before = session.reservedPositions
    if !session.capacity.stow() then
      parked.foreach(_.park(session))
      session.truncate(0): Unit
      session.capacity.stow(): Unit
    session.reservedPositions < before

  /** The pages of a request's grant: the pages of its prompt and of the allowance for its
    * answer, or all the pages it read again when it came back.
    */
  private def grant(r: Running): Long = regranted.getOrElse(r, pool.fold(0L)(wanted(_, r.job.prompt.inputs.length, r.job.request.maxTokens)))
  private def wanted(shared: SlotPool, prompt: Int, maxTokens: Int): Long =
    if sharing then shared.grant(prompt, maxTokens, options.contextSize) else cost(granted(shared, prompt, maxTokens))
  // There is at least one row behind the prompt: the gate asks for the row of the next token
  // together with the last rows of a prompt.
  private def granted(shared: SlotPool, prompt: Int, maxTokens: Int): Int = aim(shared.granted(prompt, Math.max(maxTokens, 1), options.contextSize).min(reach))

  /** Pages that the running requests, except the one in `but`, may still take from their
    * grants. A request that was paused is owed nothing until it comes back.
    */
  private def owed(but: Option[Running] = None): Long =
    active.iterator.filterNot(r => but.contains(r) || aside.contains(r)).map(r => (grant(r) - has(r.session)).max(0L)).sum

  /** The door: whether `command` may have a slot now. Its grant must be available in addition
    * to what the running requests hold and may still take from their grants. What idle
    * conversations hold counts as free. While a running request waits in place, nobody enters,
    * so that it is served before requests that came after it. A request that the door holds
    * back stays in its queue, in order.
    */
  protected def enters(command: Command): Boolean = pool.forall { shared =>
    val prompt = command.inputs.length
    // Without a slot to give there is nothing to count; a prompt the pool never holds is
    // refused before it has one (`tooLong`).
    (idle.isEmpty && all.length >= slots) || prompt > Math.min(options.contextSize.toLong, reach) ||
      (!closed(shared) && wanted(shared, prompt, command.generating.fold(0)(_.request.maxTokens)) <= shared.pages - running - owed())
  }

  /** The refusal of a prompt that the pool can never hold. It is given before the request
    * has a slot, because a slot made for it would take its first cache in addition to the
    * pool, without asking the pool for memory.
    */
  protected def tooLong(command: Command): Option[Rejection] =
    val most = Math.min(options.contextSize.toLong, reach).toInt
    Option.when(pool.isDefined && !beyondContext && command.inputs.length > most)(Rejection.ContextOverflow(command.inputs.length, most))

  /** Whether nobody enters now. For as long as the pool's patience lasts, a paused request
    * lets others in: they take some of the memory it waits for, and short-lived requests are
    * served meanwhile. After that, and once it has come back, nobody enters until it has
    * ended, so that it does not wait forever.
    */
  private def closed(shared: SlotPool): Boolean =
    val now = System.nanoTime()
    late ++= aside.iterator.collect { case (r, since) if (now - since) / 1e9 >= shared.patience => r }
    late.filterInPlace(active.contains)
    late.nonEmpty || inPlace.exists(active.contains)

  /** `command` begins on `session`, which the door let it have. Its cache in one piece is
    * promised the grant, and idle conversations free their memory until the pool has that
    * memory.
    */
  protected def let(command: Command, session: model.Session): Unit = if !sharing then pool.foreach { shared =>
    promised.filterInPlace((slot, _) => all.contains(slot))
    promised(session) = granted(shared, command.inputs.length, command.generating.fold(0)(_.request.maxTokens))
    vacate(shared, 0L)
  }

  /** Reserve the mandatory rows before adding drafts. A prompt that does not fit fails
    * here, before it can fail the whole pass.
    */
  protected def takeRows(r: Running, take: Int, fit: Boolean): Option[BatchEntry[model.Session]] =
    val job = r.job
    val session = r.session
    if take <= 0 || job.ended then None
    else
      try
        val limit = job.upTo(session.position, take)
        val admitted = if roomed(r, limit) then session.capacity.admit(job.pendingCount, limit)(job.passLength) else Right(0)
        admitted match
          case Left(full) =>
            if full.available < session.contextSize then job.noCapacity(full.available)(steps.cut(job, session))
            else job.fail(full.copy(needed = session.position + job.pendingCount))
            None
          case Right(n) if n > 0 && !job.ended && paged(r, n) =>
            openStream(job, session, n, fit = fit)
            val now = job.takePending(n)
            val inputs = if job.pendingCount == 0 && now.nonEmpty then
              drafting match
                case Some(ahead) => now ++ ahead.proposed(job)
                case None => now
            else now
            Some(new BatchEntry(job, session, inputs))
          case _ => None
      catch
        case fatal if fatalOf(fatal) => throw fatal
        case NonFatal(error) =>
          job.fail(error)
          retire(r, Recovery.Reset)
          None

  /** Has `r` take the shared pages for its next `n` rows. Returns false when `r` is not in this
    * pass: it waits in place for pages that the pool does not have for it now, or it ended
    * because the card had no memory.
    */
  private def paged(r: Running, n: Int): Boolean = !sharing || {
    val end = SlotPool.pagesOf(r.session.position.toLong + n)
    val counted = pool.forall(shared => end == SlotPool.pagesOf(r.session.position) || spared(shared, r, end))
    // A request that the card turned away gave its pages back. That counts as progress in this
    // step, just as a request that ran does.
    record(r, counted)
    counted && reserved(r, n)
  }

  /** Whether the cache in one piece of `r` may hold `take` more rows and the row of the token
    * behind them. It returns false when the request waits in place, out of this pass. Beyond
    * what it was promised, a request takes only memory that no other request was promised,
    * and its promise grows by that amount, with idle conversations freeing their memory. The
    * scheduler asks this before it asks the cache, so that a cache that must grow before the
    * next pass finds its size promised.
    */
  private def roomed(r: Running, take: Int): Boolean = sharing || pool.forall { shared =>
    val granted = afforded(shared, r.session, take)
    record(r, granted)
    granted
  }

  // Only growth needs a count of the pages in use.
  private def fits(shared: SlotPool, session: model.Session, positions: Int): Boolean =
    cost(positions) <= has(session) || cost(positions) - has(session) <= shared.pages - running

  private def afforded(shared: SlotPool, session: model.Session, rows: Int): Boolean =
    val need = aim(Math.min(session.position.toLong + rows + 1, holds(session).toLong))
    val got = fits(shared, session, need)
    if got && need > promise(session) then
      promised(session) = need
      vacate(shared, 0L)
    got

  /** Whether `session` may hold `n` rows after its current position, some of which belong to
    * a draft. This is asked before the session takes them (`SessionRoom`). The pool counts
    * them as it counts the rows that a request has to write: no draft takes a page that the
    * gate would not give. A cache in one piece is promised the row behind what the model
    * keeps of a draft, as it is promised the row behind every token. A draft that is refused
    * is left out; nobody waits for it.
    */
  private def drafted(shared: SlotPool, session: model.Session, n: Int): Boolean =
    if !sharing then afforded(shared, session, n)
    else
      val end = SlotPool.pagesOf(session.position.toLong + n)
      end == SlotPool.pagesOf(session.position) || active.find(_.session eq session).forall(spared(shared, _, end))

  // This is said once each time a request begins to wait, so the operator sees a shortage
  // that caused no failure. Without a pool, nobody waits in place and nothing is kept of a
  // step.
  private def record(r: Running, granted: Boolean): Unit =
    if pool.isDefined then
      if !granted && !inPlace.contains(r) && !asked.get(r).contains(Allocation.Waiting) then
        Console.err.println(s"no memory for the next rows of a request beside the ${active.length - 1} others that run: it waits in place")
      asked(r) = if granted then Allocation.Granted else Allocation.Waiting

  /** Whether `r` may have the shared pages up to `end` that it does not hold yet. Idle
    * conversations free their memory for them. Within its grant, a request takes the pages
    * that the door counted for it. It may also take from the pages that the pool spares when
    * a page nobody could count was taken. Beyond its grant, it takes only memory that no grant
    * counts on, and it takes nothing while the grants and what is held are more than the pool.
    */
  private def spared(shared: SlotPool, r: Running, end: Long): Boolean =
    val fresh  = (end - held(Seq(r.session))).max(0L)
    val within = end <= grant(r)
    // Evaluated only when a page is taken: each draft asks for its draft length, and most
    // drafts stay on the pages that already exist.
    def free   = if within then shared.pages + shared.spare - running - fresh else shared.pages - running - fresh - owed(but = Some(r))
    val may    = fresh == 0 || free >= 0
    if may then vacate(shared, fresh)
    may

  /** Makes idle conversations give their memory back, starting with the one that has been
    * idle longest. It stops when `fresh` pages of the pool are free or when no idle
    * conversation holds any memory. For caches in one piece, it stops when the pool holds what
    * was promised.
    */
  @tailrec private def vacate(shared: SlotPool, fresh: Long): Unit =
    val over = if sharing then held(all) + fresh > shared.pages else held(all) > shared.pages + shared.spare
    if over && reclaimIdle() then vacate(shared, fresh)

  /** A new slot from `make`. With a pool, a cache in one piece asks whether it may have each
    * size. It asks before it is made larger or comes back from host memory. It may have any
    * size within the pages it has or its request was promised. Beyond those pages, it may
    * have only what nobody holds or was promised, so that a cache that takes more than it
    * needs, to be enlarged less often, takes it from nobody. Every slot also asks before it
    * takes the rows of a draft (`drafted`).
    */
  protected def bounded(make: (Option[KvLayout => Boolean], Option[Int => Boolean]) => model.Session): model.Session = pool.fold(make(None, None)) { shared =>
    val slot = AtomicReference(Option.empty[model.Session])
    // The first cache of a slot is part of making the slot: it is counted once it is there.
    val bound = Option.unless(sharing)((layout: KvLayout) => slot.get.forall(s => cost(layout.positions) <= has(s) || cost(layout.positions) - has(s) <= shared.pages - held(all)))
    val session = make(bound, Some(n => slot.get.forall(drafted(shared, _, n))))
    slot.set(Some(session))
    session
  }

  /** The pages from the driver. If the driver has none, the card is full, whatever was counted,
    * and the request ends here and gives back what it holds. A request that waited in place
    * there kept the card full, its idle scratch went to the pages of the others, and the pass
    * that it came back into found none: every request of that pass failed (measured, three of
    * three, when one fails this way). Before its first token, the request is turned away as
    * short of memory. After it, the answer ends as at a full context where a pool counts, and
    * with the driver's error, as always without a pool.
    */
  private def reserved(r: Running, n: Int): Boolean =
    try { r.session.capacity.reserveCardPages(n); true }
    catch case error if MemoryFault.allocationFailed(error) && (pool.isDefined || r.job.completionTokens == 0) =>
      ended(r, Recovery.Reset)
      false

  /** Ends `r` for want of memory. An answer that has begun ends as at a full context. A
    * prompt that was not read gets a refusal. The last text goes to its client here, and a
    * client that fails with it fails its own request, as in a pass.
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

  /** Ends a step. A request that found no memory waits in place. If nobody ran in the step,
    * no request will end and give memory back. Then one running request is paused
    * (`putAside`), and the others continue with what it held. That request is the newest one
    * with more than a share of the pool, which is what each slot had for itself without a
    * pool. A request within its share is not paused while another request has more. Where no
    * request has more, every waiting request asks for more than a share, and the newest of
    * them is paused. A request that the pool cannot hold even alone ends where it stands, as
    * at a full context. So does the newest of those that wait when none can be paused. If a
    * request ended in the step for another reason, with its client gone or its time over,
    * nobody is paused or ended for memory: what that request held comes back as the next step
    * begins.
    */
  protected def relieve(): Unit = if pool.isDefined && asked.nonEmpty then
    val waits = asked.iterator.collect {
      case (r, allocation) if (allocation eq Allocation.Waiting) && active.contains(r) && !r.job.ended => r
    }.toVector
    val stuck = waits.nonEmpty && !asked.valuesIterator.contains(Allocation.Granted) && !active.exists(_.job.ended)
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

  /** Whether the pool cannot hold `r` even if others free their memory: its shared pages
    * and the row it is to write are more than the pool has.
    */
  private def beyond(shared: SlotPool, r: Running): Boolean = sharing && SlotPool.pagesOf(r.session.position.toLong + r.job.pendingCount) > shared.pages

  /** Whether `r` can continue from its own text read again, as it did from the rows it had.
    * Its text is plain, no model drafts behind it, and no order of passes is promised to
    * repeat (`--stable-batching`); reading the text again would not keep that order. A draft
    * looked up in the text is no hindrance: what it keeps of a request is its text.
    */
  private def rereads(r: Running): Boolean =
    !stableBatching && drafting.isEmpty && predictions.isEmpty && r.job.prompt.sources.isEmpty && r.job.aloud.isEmpty

  /** Takes `r` out of the passes and leaves it holding nothing from the pool. Returns false
    * when that cannot be done. The rows of a cache in one piece wait in host memory, to the
    * byte, and the request is as it was. Where the host has no room for them, and with shared
    * pages, the request gets its own text to read when it comes back. The whole pages of that
    * text go to the store of parked conversations first, as far as that takes them.
    */
  private def putAside(r: Running): Boolean = withSlot(r) {
    val job = r.job
    val session = r.session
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

  /** The requests of a step. A request that was paused is among them again once the pool has
    * memory for what it held and for its next row, in addition to what the others hold. The
    * oldest comes first, and none comes back before a request that came earlier.
    */
  protected def served(): Vector[Running] =
    aside.filterInPlace((r, _) => active.contains(r))
    regranted.filterInPlace((r, _) => active.contains(r))
    pool.foreach(shared => active.toVector.filter(aside.contains).forall(back(shared, _)): Unit)
    // Nobody runs, and the oldest paused request still does not have its memory: no request
    // will end and give it any.
    if active.nonEmpty && active.forall(aside.contains) then ended(active.head, Recovery.Committed)
    active.iterator.filterNot(aside.contains).toVector

  private def back(shared: SlotPool, r: Running): Boolean = withSlot(r) {
    val came = if sharing then reread(shared, r) else returned(shared, r)
    if came then
      val seconds = aside.remove(r).fold(0.0)(since => (System.nanoTime() - since) / 1e9)
      // A request that came back is not delayed again by requests that come after it: the door
      // stays closed until it has ended. Otherwise a long request could be paused again and
      // again, each time for less than the patience, and never end.
      late += r
      if active.contains(r) then Console.err.println(f"a request that was put aside goes on after $seconds%.1f s")
    came
  }

  /** Whether the cache in one piece of `r` has its memory again. The size that its rows and
    * its next row take is promised as at the gate (`roomed`), and the rows are back from host
    * memory before a pass counts on the size that the cache had. Where they do not come back,
    * the cache begins anew. The request then reads its own text again, or ends as at a full
    * context where reading the text again would not repeat the same answer (`rereads`).
    */
  private def returned(shared: SlotPool, r: Running): Boolean =
    val job = r.job
    val session = r.session
    val need = aim(Math.min(session.position.toLong + job.pendingCount + 1, holds(session).toLong))
    val available = fits(shared, session, need)
    if available then
      promised(session) = need
      vacate(shared, 0L)
      val text = Array.tabulate(session.position)(session.history(_))
      if session.truncate(text.length) < text.length then
        if rereads(r) then job.pending = text ++ job.pending else ended(r, Recovery.Reset)
    available

  /** Whether `r` can have shared pages for all of its text again, which is its grant from then
    * on. The text is counted in full, as at the door, even where another slot holds its
    * beginning. What `r` shares of that beginning takes no page. The store of parked
    * conversations brings back the whole pages that it has, and the request reads the rest.
    */
  private def reread(shared: SlotPool, r: Running): Boolean =
    val job = r.job
    val session = r.session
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

private object SchedulerPool:
  private enum Allocation:
    case Granted, Waiting
