package scallama

import scallama.backend.{Footprint, PageAllocation}
import scallama.model.SessionCache

private[scallama] object CacheSizing:
  private def slotBytes(positions: Int, slots: Int, cacheBytes: Int => Long, pages: Option[PageAllocation]): Long =
    pages.fold(Math.multiplyExact(cacheBytes(positions), slots.toLong))(_.cache(positions, slots))

  /** How far each of `options.parallel` sequences may grow. A context that was asked for is
    * that context. Where the engine chooses, one sequence has all the model was trained
    * for, as far as the device's memory takes it; several share half of what is free once
    * the weights are loaded, so that one long request does not leave the others without
    * memory, and none has less than a context had before the engine chose. Where a device
    * does not say what is free (the processor's backend), the engine chooses no more than
    * that either.
    *
    * @param free       bytes free on the device, where it says
    * @param cacheBytes bytes of the keys and values of a sequence of so many positions
    */
  private[scallama] def slotContext(contextSize: Int, options: EngineOptions, free: Option[Long], cacheBytes: Int => Long, pages: Option[PageAllocation] = None): Int =
    val least = Math.min(contextSize, SessionCache.First)
    if !options.contextAsFits then contextSize
    else free.fold(least) { bytes =>
      if options.parallel == 1 then contextSize
      else
        def fits(n: Int) = slotBytes(n, options.parallel, cacheBytes, pages) <= bytes / 2
        (contextSize / Footprint.Step * Footprint.Step to least by -Footprint.Step).find(fits).getOrElse(least)
    }

  /** The full resident payload gets priority over an unrequested extension of the first
    * KV allocation. Below that floor use the ordinary context (`fallback`, where it is less)
    * and partial placement.
    * Cache sizes are monotone, including plateaus at windows and whole page slabs.
    */
  private[scallama] def residentContext(limit: Int, slots: Int, room: Long, cacheBytes: Int => Long, pages: Option[PageAllocation], growth: Int => Long = _ => 0L,
      fallback: Int = Int.MaxValue): Int =
    def fits(n: Int) = slotBytes(n, slots, cacheBytes, pages) <= room - growth(n)
    fittingContext(limit, fallback)(fits)

  /** Largest fitting extension of the initial cache, or the caller's fallback
    * when even the initial allocation would exceed the allowance.
    */
  private[scallama] def fittingContext(limit: Int, fallback: Int)(fits: Int => Boolean): Int =
    @scala.annotation.tailrec def largest(low: Int, high: Int): Int =
      if low == high then low
      else
        val mid = high - (high - low) / 2
        if fits(mid) then largest(mid, high) else largest(low, mid - 1)
    val first = limit.min(SessionCache.First)
    if fits(limit) then limit else if !fits(first) then limit.min(fallback) else largest(first, limit - 1)

  /** The ordinary growth reservation, the bytes beyond it that experts must leave free,
    * and the part of the reservation that decoded weights leave free (`lending`).
    */
  private[scallama] final case class CacheBudget(reserved: Long, more: Long, lending: Long)

  /** Calibration reserves at most half the free memory. Expert placement also counts the
    * outstanding KV beyond it, including the last whole slab across shared slots. The caller
    * deducts the first target slot once it exists. The draft's initial KV is in `allocated`.
    *
    * Decoded weights give their memory back at a shortage, so for them shared pages reserve
    * the growth beyond the first slot's beginning. Count the slabs of every slot together
    * because slots of one layout can fill each other's slabs.
    */
  private[scallama] def cacheBudget(each: Int, parallel: Int, free: Option[Long], cacheBytes: Int => Long, pages: Option[PageAllocation] = None, allocated: Long = 0L, grows: Boolean = true, first: Int = SessionCache.First): CacheBudget =
    def bytes(positions: Int, slots: Int) = slotBytes(positions, slots, cacheBytes, pages)
    val full = bytes(each, parallel)
    val growth = full - bytes(if grows then Math.min(each, first) else each, 1)
    def capped(amount: Long) = free.fold(amount)(f => Math.min(amount, f / 2))
    val reserved = capped(if pages.isDefined then full else growth)
    CacheBudget(reserved, full - allocated - reserved, capped(growth))
