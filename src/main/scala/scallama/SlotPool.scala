package scallama

import scallama.backend.{KvPages, PageAllocation}
import scallama.model.SessionCache

/** One memory for the caches of all slots: no slot has a part of its own. One conversation may
  * have what the others do not use, up to its context. A conversation that nobody continues
  * frees its memory for one that grows.
  *
  * The pool counts memory in pages of `KvPages.BlockSize` positions. A cache in one piece is
  * counted by its bytes, converted to pages (`SchedulerPool`). A request is admitted at the door
  * (`SchedulerPool.enters`) when its grant is available: the pages of its prompt and of an
  * allowance for its answer, together with what the running requests hold and may still take
  * of their grants. Within its grant, a request never waits for memory. Beyond its grant, it
  * takes pages that no grant counts on. Where there are none, it waits in place until another
  * request ends (`SchedulerPool.paged`). Where every running request waits in this way, the
  * newest request that has more than a share of the pool is paused. It takes part in no passes
  * and holds nothing of the pool. It continues from where it stopped once the others free the
  * memory it waits for (`SchedulerPool.relieve`).
  *
  * @param pages     the pages the door counts: what requests may hold and be granted together
  * @param spare     pages beyond them for what nobody can count before it is taken
  *                  (`SlotPool.Margin`), which only a request within its grant takes
  * @param allowance tokens of an answer that a request is admitted with, unless it asks for
  *                  fewer
  * @param patience  seconds during which a request that was paused lets others in at the door;
  *                  they take memory that the request is waiting for. After those seconds, and
  *                  once the request has come back, the door is closed until it has ended
  */
private[scallama] final case class SlotPool(pages: Long, spare: Long = 0L, allowance: Int = SlotPool.Allowance, patience: Double = SlotPool.Patience):
  require(pages > 0 && spare >= 0 && allowance >= 0 && patience >= 0, "a pool holds a page at least")

  /** The positions one conversation can have while the others hold nothing. */
  def positions: Long = Math.multiplyExact(pages, KvPages.BlockSize.toLong)

  /** The positions a request is admitted with: its `prompt` plus the allowance for its answer,
    * with that allowance capped at `maxTokens`, and no more than the `context` of a slot.
    */
  def granted(prompt: Int, maxTokens: Int, context: Int): Long = (prompt.toLong + Math.clamp(maxTokens.toLong, 0, allowance)).min(context)

  /** The pages of a request's grant when caches are in shared pages, capped at what the pool holds. */
  def grant(prompt: Int, maxTokens: Int, context: Int): Long = SlotPool.pagesOf(granted(prompt, maxTokens, context).min(positions))

  /** The context of a slot where the engine chooses it, up to the `trained` one. This is what one
    * conversation may have on its own, as `SlotFit.longest` counts it for one slot. `cost` gives
    * the pages a cache of so many positions takes: whole pages, or for a cache in one piece its
    * bytes, converted to pages.
    */
  def alone(trained: Int, cost: Int => Long = SlotPool.pagesOf(_)): Int = SlotFit.longest(trained, 1, pages)((positions, _) => cost(positions))

private[scallama] object SlotPool:
  /** The default allowance for a pool that is not given another one. With this many tokens of its
    * answer, a request never waits for memory. Beyond that many tokens, it waits only while every
    * page is taken.
    */
  val Allowance = 2048

  /** Pages per slot that are kept back from what the caches may take, for what the door cannot
    * predict: the copy a request makes of a page it shares before it writes into it, and the page
    * where drafted rows begin.
    */
  val Margin = 2

  /** The default patience for a pool that is not given another one: half a minute, a stated
    * default. A request that was paused waits for a running request to end, which takes from
    * seconds to minutes. For that long, short requests continue to be served while it waits,
    * and none of them holds it up for longer than that.
    */
  val Patience = 30.0

  def pagesOf(positions: Long): Long = Math.ceilDiv(positions, KvPages.BlockSize.toLong)

  /** The pool for `slots` slots whose caches take at most `room` bytes, in whole slabs of `plan`;
    * none when that does not hold the least a `context` has for one conversation.
    */
  def within(room: Long, plan: PageAllocation, slots: Int, context: Int): Option[SlotPool] =
    val spare = Margin.toLong * slots
    val pages = room / plan.slabBytes * plan.pagesPerSlab - spare
    Option.when(pages * KvPages.BlockSize >= Math.min(context, SessionCache.First))(SlotPool(pages, spare))

  /** The same for caches in one piece, which take no slabs: `cost` gives the pages a cache of so
    * many positions takes, where a page is `pageBytes`; none where a cache of the least a `context`
    * has does not fit.
    */
  def whole(room: Long, pageBytes: Long, slots: Int, context: Int)(cost: Int => Long): Option[SlotPool] =
    val spare = Margin.toLong * slots
    val pages = room / pageBytes - spare
    Option.when(pages > 0 && cost(Math.min(context, SessionCache.First + SessionCache.Least)) <= pages)(SlotPool(pages, spare))

  /** Whether the slots of a model share one memory. A model is `eligible` when the card holds it
    * whole, it has no experts, there are several slots, and its caches are in shared pages or in
    * one piece with nothing else that takes memory for a sequence. The engine does not choose
    * this by itself yet; `TODO.md` says what is missing. `SCALLAMA_SLOT_POOL=1` turns it on for
    * tests. Callers that build a scheduler themselves give it the pool.
    */
  def chosen(eligible: Boolean, setting: Option[String] = sys.env.get(Messages.SlotPoolVariable)): Boolean =
    eligible && setting.contains("1")
