package scallama.model

import scallama.backend.KvWrites

/** Capacity for a pass belongs to its session. The card cache can grow or cut rows,
  * and a split model acquires its host pages while the scheduler considers this lane.
  */
private[scallama] final class SessionRoom private[model](keys: SessionCache[?], host: Option[DenseState], history: SessionHistory, contextSize: Int, paged: Boolean):
  private def position = history.length

  /** A successful room check already owns the split model's writable host pages. `optional`:
    * the rows beyond those the sequence must write are a draft's, which it can do without.
    */
  def reserveCardPages(n: Int, optional: Boolean = false): Unit =
    if paged then keys.backend.prepareKvAppend(keys.cache, position, position + n, optional)

  def reserveAppend(n: Int): Unit =
    host.foreach(_.prepare(position, position + n))
    reserveCardPages(n)

  /** The caller already admitted the mandatory input. A refused extension leaves it usable. */
  def reserveOptional(n: Int): Boolean = optional(1) {
    if room(n) then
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
        case _: ContextOverflow => false
        case e if VerificationShortage.allocationFailed(e) => false
        case _: OutOfMemoryError => false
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
        fits(rows) && {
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

  def room(n: Int): Boolean = room(n, grow = true)

  private def room(n: Int, grow: Boolean): Boolean =
    val written = position
    val end = written.toLong + n
    keys.room(end, written, grow = grow) && (host match
      case None => true
      case Some(state) => state.room(end, written))

  /** Several candidate draft lengths share one reading of host headroom. */
  def draftRoom: Int => Boolean =
    val written = position
    val checkHost = host.map(_.room)
    n =>
      val end = written.toLong + n
      keys.room(end, written) && checkHost.forall(_(end, written))

  /** Within a plain reservation sampling needs no further cache work. At a boundary,
    * grow or cut before emitting the token. A pool can recall pages scored by this pass.
    */
  def roomForNext: Boolean =
    if host.isEmpty && keys.hasNext(position) then true
    else (position < contextSize || keys.goesOn) && room(1)

  /** A continuing cache has already tried growth for the selected pass before sizing its cut. */
  def admit(pendingCount: Int, limit: Int)(passLength: Int => Int): Either[ContextOverflow, Int] =
    val n = keys.selectPass(position, pendingCount, room => passLength(limit.min(room)))
    Either.cond(n > 0 && room(n, grow = !keys.goesOn), n, full(n.max(1)))

  def overflow(n: Int): Option[ContextOverflow] = Option.unless(room(n))(full(n))

  private def full(n: Int): ContextOverflow =
    val end = position.toLong + n
    ContextOverflow((end - keys.cutAway).toInt, keys.reach(end).min(host.fold(contextSize)(_.reach(end))))
