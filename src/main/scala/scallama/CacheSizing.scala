package scallama

import scallama.backend.{KvPages, PageAllocation}
import scallama.model.SessionCache
import scala.annotation.tailrec

private[scallama] object CacheSizing:
  /** How far each of `options.parallel` sequences may grow. A context the user asked for is
    * used as asked. Where the engine chooses, one sequence has all the context the model was
    * trained for, as far as the device's memory allows. Several sequences share the longest
    * context that all of them can fill at once in what is free once the weights are loaded,
    * less the scratch (`SlotFit`). So one long request does not leave the others without
    * memory, and no sequence gets fewer than `SessionCache.First` positions if the model has
    * that many. Where a device does not report what is free (the processor's backend), the
    * engine chooses no more than that. Slots
    * that share one memory (`pool`) each get the context that one conversation could have
    * in that memory alone.
    *
    * @param free       bytes free on the device, where it reports them
    * @param cacheBytes bytes of the keys and values of a sequence of so many positions
    */
  private[scallama] def slotContext(contextSize: Int, options: EngineOptions, free: Option[Long], cacheBytes: Int => Long, pages: Option[PageAllocation] = None, pool: Option[SlotPool] = None): Int =
    val least = Math.min(contextSize, SessionCache.First)
    if !options.contextAsFits then contextSize
    else free.fold(least) { bytes =>
      if options.parallel == 1 then contextSize
      else pool.fold(SlotFit.longest(contextSize, options.parallel, SlotFit.room(bytes))((n, slots) => PageAllocation.slotBytes(pages, n, slots)(cacheBytes(n)))) { shared =>
        // Shared pages are whole. A cache in one piece is counted in bytes and converted to pages of that byte size.
        pages.fold(shared.alone(contextSize, n => Math.ceilDiv(cacheBytes(n), cacheBytes(KvPages.BlockSize))))(_ => shared.alone(contextSize))
      }
    }

  /** The full resident payload has priority over an unrequested extension of the first KV
    * allocation. When even the initial allocation does not fit, use the ordinary context
    * (`fallback`, where it is less) and partial placement.
    * Cache sizes are monotone: they can stay flat at window sizes and whole page slabs, but
    * never shrink as the context grows.
    */
  private[scallama] def residentContext(limit: Int, slots: Int, room: Long, cacheBytes: Int => Long, pages: Option[PageAllocation], growth: Int => Long = _ => 0L,
      fallback: Int = Int.MaxValue): Int =
    def fits(n: Int) = PageAllocation.slotBytes(pages, n, slots)(cacheBytes(n)) <= room - growth(n)
    fittingContext(limit, fallback)(fits)

  /** The largest context whose cache fits, from the initial cache size up. When even the
    * initial allocation would exceed the allowance, it returns the caller's fallback, or
    * `limit` where that is less.
    */
  private[scallama] def fittingContext(limit: Int, fallback: Int)(fits: Int => Boolean): Int =
    @tailrec def largest(low: Int, high: Int): Int =
      if low == high then low
      else
        val mid = high - (high - low) / 2
        if fits(mid) then largest(mid, high) else largest(low, mid - 1)
    val first = limit.min(SessionCache.First)
    if fits(limit) then limit else if !fits(first) then limit.min(fallback) else largest(first, limit - 1)

  /** The bytes reserved for ordinary growth, the bytes beyond that reservation that experts
    * must leave free, and the part of the reservation that decoded weights leave free
    * (`lending`).
    */
  private[scallama] final case class CacheBudget(reserved: Long, more: Long, lending: Long)

  /** Calibration reserves at most half of the free memory. Expert placement also counts the
    * outstanding KV beyond that reservation, including the last whole slab across shared
    * slots. The caller deducts the first target slot once it exists. The draft's initial KV
    * is included in `allocated`.
    *
    * Decoded weights give their memory back when memory is short, so for them shared pages
    * reserve the growth beyond the first slot's beginning. Count the slabs of all slots
    * together because slots with one layout can fill each other's slabs.
    */
  private[scallama] def cacheBudget(each: Int, parallel: Int, free: Option[Long], cacheBytes: Int => Long, pages: Option[PageAllocation] = None, allocated: Long = 0L, grows: Boolean = true, first: Int = SessionCache.First): CacheBudget =
    def bytes(positions: Int, slots: Int) = PageAllocation.slotBytes(pages, positions, slots)(cacheBytes(positions))
    val full = bytes(each, parallel)
    val growth = full - bytes(if grows then Math.min(each, first) else each, 1)
    def capped(amount: Long) = free.fold(amount)(f => Math.min(amount, f / 2))
    val reserved = capped(if pages.isDefined then full else growth)
    CacheBudget(reserved, full - allocated - reserved, capped(growth))
