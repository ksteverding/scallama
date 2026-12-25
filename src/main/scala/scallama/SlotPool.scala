package scallama

import scallama.backend.{KvPages, PageAllocation}
import scallama.model.SessionCache

/** One memory for the caches of all slots: no slot has a part of its own. One conversation may have what the others do not use, up to its context;
  * a conversation nobody continues gives way to one that grows.
  *
  * The pool counts pages of `KvPages.BlockSize` positions; a cache in one piece is counted by its
  * bytes in that unit (`SchedulerPool`). A request is let in (the door,
  * `SchedulerPool.enters`) when its grant is there: the pages of its prompt and of an
  * allowance for its answer, beside what the running requests hold and may still take of
  * their grants. Within its grant a request never waits for memory. Beyond it, it takes what
  * no grant counts on, and where there is none it waits in place until another request ends
  * (`SchedulerPool.paged`). Where every running request waits so, the newest that has more than a
  * share of the pool is put aside: it is out of the passes with nothing of the pool, and goes on
  * where it stood once the others leave it the memory (`SchedulerPool.relieve`).
  *
  * @param pages     the pages the door counts with: what requests may hold and be granted together
  * @param spare     pages beyond them for what nobody can count before it is taken (`SlotPool.Margin`),
  *                  which only a request within its grant takes
  * @param allowance tokens of an answer that a request is let in with, where it does not ask for fewer
  * @param patience  seconds for which a request that was put aside lets others in at the door, who take
  *                  of the memory it waits for; after them, and once it has come back, the door is closed
  *                  until it has ended
  */
private[scallama] final case class SlotPool(pages: Long, spare: Long = 0L, allowance: Int = SlotPool.Allowance, patience: Double = SlotPool.Patience):
  require(pages > 0 && spare >= 0 && allowance >= 0 && patience >= 0, "a pool holds a page at least")

  /** Positions one conversation can have while the others hold nothing. */
  def positions: Long = Math.multiplyExact(pages, KvPages.BlockSize.toLong)

  /** The positions a request is let in with: its `prompt` and the allowance of an answer that
    * ends at `maxTokens`, as far as the `context` of a slot goes.
    */
  def granted(prompt: Int, maxTokens: Int, context: Int): Long = (prompt.toLong + Math.clamp(maxTokens.toLong, 0, allowance)).min(context)

  /** The pages of a request's grant where the caches are in shared pages, as far as the pool goes. */
  def grant(prompt: Int, maxTokens: Int, context: Int): Long = SlotPool.pagesOf(granted(prompt, maxTokens, context).min(positions))

  /** The context of a slot where the engine chooses it, up to the `trained` one: what one
    * conversation may have alone, as `SlotFit.longest` counts it for one slot. `cost` says the
    * pages a cache of so many positions takes: whole pages, or the bytes of a cache in one piece.
    */
  def alone(trained: Int, cost: Int => Long = SlotPool.pagesOf(_)): Int = SlotFit.longest(trained, 1, pages)((positions, _) => cost(positions))

private[scallama] object SlotPool:
  /** The allowance of a pool that is not given another: with so many tokens of its answer a
    * request never waits for memory, and beyond them only while every page is taken.
    */
  val Allowance = 2048

  /** Pages a slot that are spared of what the caches may take, for what the door cannot
    * foresee: the copy a request makes of a page it shares before it writes into it, and the
    * page that drafted rows begin.
    */
  val Margin = 2

  /** The patience of a pool that is not given another: half a minute, a stated default. A request that
    * was put aside waits for a running one to end, which takes from seconds to minutes; for so long
    * short requests go on being served beside it, and none of them holds it up for longer.
    */
  val Patience = 30.0

  def pagesOf(positions: Long): Long = Math.ceilDiv(positions, KvPages.BlockSize.toLong)

  /** The pool of `slots` slots whose caches take `room` bytes at most, in whole slabs of `plan`;
    * none where that does not hold the least a `context` has for one conversation.
    */
  def within(room: Long, plan: PageAllocation, slots: Int, context: Int): Option[SlotPool] =
    val spare = Margin.toLong * slots
    val pages = room / plan.slabBytes * plan.pagesPerSlab - spare
    Option.when(pages * KvPages.BlockSize >= Math.min(context, SessionCache.First))(SlotPool(pages, spare))

  /** The same for caches in one piece, which take no slabs: `cost` says the pages one of so many positions takes,
    * a page being `pageBytes`; none where a cache of the least a `context` has does not fit.
    */
  def whole(room: Long, pageBytes: Long, slots: Int, context: Int)(cost: Int => Long): Option[SlotPool] =
    val spare = Margin.toLong * slots
    val pages = room / pageBytes - spare
    Option.when(pages > 0 && cost(Math.min(context, SessionCache.First + SessionCache.Least)) <= pages)(SlotPool(pages, spare))

  /** Whether the slots of a model that is `eligible` share one memory: one whose caches are in
    * shared pages on a card that holds it whole, without experts, for several slots. Not yet by
    * the engine's choice, which waits for caches in one piece to join and for a running request
    * that can be put aside (`TODO.md`); `SCALLAMA_SLOT_POOL=1` turns it on for tests. Callers
    * that build a scheduler themselves give it the pool.
    */
  def chosen(eligible: Boolean, setting: Option[String] = sys.env.get(Messages.SlotPoolVariable)): Boolean =
    eligible && setting.contains("1")
