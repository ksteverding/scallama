package scallama.model

import scallama.backend.{Backend, KvWrites, MemoryFault}

/** Capacity for a pass belongs to its session. The card cache can grow or cut rows,
  * and a split model acquires its host pages while the scheduler considers this lane.
  *
  * @param drafts where the sequences share one memory: asked before rows are taken that the sequence can do
  *               without, those of a draft, whether it may hold so many rows behind where it stands
  */
private[scallama] final class SessionRoom private[model](keys: SessionCache[?], host: Option[DenseState], history: SessionHistory, contextSize: Int, paged: Boolean, drafts: Option[Int => Boolean] = None):
  private def position = history.length
  private def spared(n: Int): Boolean = drafts.forall(_(n))

  /** A successful room check already owns the split model's writable host pages. `optional`:
    * the rows beyond those the sequence must write are a draft's, which it can do without.
    */
  def reserveCardPages(n: Int, optional: Boolean = false): Unit =
    if paged then keys.backend.prepareKvAppend(keys.cache, position, position + n, optional)

  def reserveAppend(n: Int): Unit =
    host.foreach(_.prepare(position, position + n))
    reserveCardPages(n)

  /** Whether the sequence, which nobody continues now, gave its device memory back (`SessionCache.stow`). */
  def stow(): Boolean = host.isEmpty && keys.stow(position)
  def stowedBytes: Long = keys.stowedBytes

  /** The caller already admitted the mandatory input. A refused extension leaves it usable. */
  def reserveOptional(n: Int): Boolean = optional(1) {
    if spared(n) && room(n) then
      reserveCardPages(n, optional = true)
      true
    else false
  }

  /** A refusal is the extension's alone. The processor's heap can refuse a larger cache that
    * the reading of free memory let through. Its growth then keeps the cache it had, and its
    * pages drop what they took, so the lane goes on with its mandatory row.
    */
  private def optional(mandatory: Int)(reserve: => Boolean): Boolean =
    val reserved =
      try reserve
      catch
        case e if SessionRoom.refused(e) => false
        case heap: OutOfMemoryError if MemoryFault.canRecover(heap) => false
    if !reserved then host.foreach(_.truncate(position + mandatory))
    reserved

  /** Reserve the pending input first, then the longest verifiable proposal prefix. */
  def proposalRoom(pending: Int, limit: Int): Int =
    if pending > 0 then
      overflow(pending).foreach(throw _)
      reserveAppend(pending)
    val fits = draftRoom
    (limit to 1 by -1).find { k =>
      val rows = pending + k
      optional(pending) {
        spared(rows) && fits(rows) && {
          reserveCardPages(rows, optional = true)
          true
        }
      }
    }.getOrElse(0)

  /** Confidence and the cost gate may shorten a burst after admission. */
  def keepReserved(n: Int): Unit =
    host.foreach(_.truncate(position + n))
    if paged then keys.backend.truncateKv(keys.cache, position + n)

  /** Ring stores use physical row numbers. The history uses the full transcript. */
  def retryVerification(rows: Int): Unit =
    val planned = keys.row(position) + rows
    val card = KvWrites.end(keys.cache, planned)
    val written = host.fold(card)(s => card.max(KvWrites.end(s.cache, planned)))
    if written > 0 then history.wroteThrough(written + keys.cutAway)
    keepReserved(1)

  def room(n: Int): Boolean = room(n, grow = true, want = n)

  private def room(n: Int, grow: Boolean, want: Int = 0): Boolean =
    val written = position
    val end = written.toLong + n
    keys.room(end, written, grow = grow, want = written.toLong + want.max(n)) && (host match
      case None => true
      case Some(state) => state.room(end, written))

  /** Several candidate draft lengths share one reading of host headroom. */
  def draftRoom: Int => Boolean =
    val written = position
    val checkHost = host.map(_.room)
    n =>
      val end = written.toLong + n
      spared(n) && keys.room(end, written) && checkHost.forall(_(end, written))

  /** Within a plain reservation sampling needs no further cache work. At a boundary,
    * grow or cut before emitting the token. A pool can recall pages scored by this pass.
    */
  def roomForNext: Boolean =
    if host.isEmpty && keys.hasNext(position) then true
    else (position < contextSize || keys.goesOn) && room(1)

  /** A continuing cache has already tried growth for the selected pass before sizing its cut. */
  def admit(pendingCount: Int, limit: Int)(passLength: Int => Int): Either[ContextOverflow, Int] =
    val n = keys.selectPass(position, pendingCount, room => passLength(limit.min(room)))
    Either.cond(n > 0 && room(n, grow = !keys.goesOn, want = pendingCount), n, full(n.max(1)))

  /** Bytes that are still to be had before the sequence holds `n` more rows: host memory for a
    * split model, whose part on the card was given at load.
    */
  def lacking(n: Int): Long =
    val end = position.toLong + n
    host.fold(keys.lacking(end, position))(_.lacking(end, position))

  def overflow(n: Int): Option[ContextOverflow] = Option.unless(room(n))(full(n))

  private def full(n: Int): ContextOverflow =
    val end = position.toLong + n
    ContextOverflow((end - keys.cutAway).toInt, keys.reach(end).min(host.fold(contextSize)(_.reach(end))))

private[scallama] object SessionRoom:
  /** The least that a cache is not doubled any more but grows by, or by an eighth, while all experts of a
    * model are on the card in part by memory that conversations have not needed: the empty positions of a
    * doubled cache would send some away.
    */
  val BorrowStep = 2048

  /** While all experts are on the card a cache takes little more than it needs. */
  def step(backend: Backend): Int = if backend.expertsLentWhole then BorrowStep else Int.MaxValue

  /** The size after `size`: twice of it, but no more than `step` positions or an eighth on. */
  private def next(size: Long, step: Int): Long = size + size.min((size / 8).max(step))

  /** The size a cache of `rows` rows has that began with `first` and grew so. */
  def fitting(rows: Int, first: Int, context: Int, step: Int = Int.MaxValue): Int =
    Iterator.iterate(first.toLong)(next(_, step)).find(_ >= rows).get.min(context).toInt

  /** A cache reservation can exceed its context or run out of memory. */
  def refused(error: Throwable): Boolean = error match
    case _: ContextOverflow => true
    case _ => MemoryFault.allocationFailed(error)

  /** A refused allocation leaves the rows on the host. If the index already came back,
    * give it up too, so that both can come back without the extra rows for growth.
    */
  private[model] def restore(preferred: Int, least: Int, rows: Int, beside: SessionCache.Beside)(load: Int => Unit): Unit =
    val saved = beside.stowedBytes > 0
    def attempt(size: Int): Unit =
      try load(size)
      catch case error if refused(error) =>
        if saved then beside.stow(rows)
        if size > least then attempt(least) else throw error
    attempt(preferred)

  /** Candidate sizes for growing a cache of `reserved` positions to hold at least `end` (and
    * ideally `want`, such as a whole prompt), in descending order of ambition.
    */
  def growthSizes(reserved: Int, end: Long, want: Long, context: Int, first: Int, step: Int = Int.MaxValue, written: Int = 0): Seq[Int] =
    def candidates(need: Long): Seq[Int] =
      val floor = Math.min(need, context.toLong)
      val usual = fitting(floor.toInt, first, context, step).toLong
      def growing(from: Int): Seq[Int] =
        val larger = next(from, step)
        val cap = Math.min(Math.max(larger, usual), context.toLong)
        val extra = Math.min(need + SessionCache.Least, cap)
        val raw =
          if need <= larger then Seq(cap, from + (cap - from) / 2L, from + (cap - from) / 4L, extra)
          else Seq(cap, (floor + cap) / 2, floor + (cap - floor) / 4, extra, floor)
        raw.map(size => Math.min(Math.max(size, floor), cap).toInt)
      // Keeping a prefix should still allow the smaller choices a fresh slot would have.
      // Omit an exact fit for a single token, or the whole cache could move on every step.
      val fresh = if reserved > first then growing(first).filter(_ > written + 1L) else Nil
      growing(reserved) ++ fresh
    val goal = Math.min(Math.max(want, end), context.toLong)
    val sizes = if goal > end then candidates(goal) ++ candidates(end) else candidates(end)
    sizes.distinct.sortBy(-_)
