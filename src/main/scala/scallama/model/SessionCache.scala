package scallama.model

import scallama.backend.{Backend, Closing, Heads, HostMemory, HostPageBlocks, KvLayout, KvLost, KvOut, KvPages, KvPool, MemoryFault, Stowed}

/** The keys and values of one sequence.
  *
  * A cache begins with room for `first` positions and grows with the sequence up to `context`.
  * Each time it grows, it doubles its size, or grows by smaller steps where experts use the
  * memory that conversations do not need yet. A short conversation therefore costs the memory
  * and has the speed of a small context, whatever context the cache could grow to. A paged
  * cache takes pages as it grows anyway. A backend that cannot enlarge a cache has all of it
  * from the beginning.
  *
  * A sequence that continues beyond what is held has rows taken out behind its first rows.
  * From then on, a row of the cache is not its position (`row`). A layer holds these rows in
  * one of several ways:
  *  - A layer that holds every position (and a ring that has not wrapped yet) holds the first
  *    rows in place and the rest behind them, moved down: row `r` is at `r`.
  *  - A ring holds the newest rows, with row `r` at `r` modulo its size. Its rows move on
  *    with the positions they stand for, so each row is at the index that its position gives
  *    now. Once it has wrapped, it does not hold the first rows, and it need not: what is
  *    left behind them is at least the window, so no row from then on sees that far
  *    (`wrapped`, `reach`).
  *  - A layer that borrows another's keys holds nothing and sees what the other holds.
  *
  * Without a pool, the first rows' keys are rotated where they are held (`Layers.turnFirst`),
  * so they come right before what is left, as they would if the sequence had begun there.
  * Under a pool, no row is rotated within what the model was trained for: every row keeps
  * the position it was written at, so a page that comes back is at its true distance from
  * everything.
  *
  * A sequence that continues can make a pool of the pages between its first rows and the
  * newest rows it has written (`makePool`, docs/design.md, "Pages that come back"). Nothing
  * is out yet, so the pool is made in place, and every page of it gets its fingerprint. When
  * the cache is full, the oldest pages of the newest rows behind it are paged into the pool's
  * slots. The pages the pool held in those slots leave for host memory (`paging`), and the
  * sequence continues with nothing lost. From then on, its passes score the pages
  * (`scoring`). The out pages worth the most come back in place of the pool pages worth the
  * least, each layer its own (`PageWorth`). This happens while a prompt is read, inside the
  * pass, before each layer attends (`choosing`), and after a token of an answer, before the
  * next pass.
  *
  * Where `pooling` is set, the sequence makes that pool by itself when its cache is full and
  * it would otherwise forget (`poolMade`). A page farther back than what the model was
  * trained for (`trained`) cannot come back at its true distance. The pages farther behind
  * the pass than that are let go, and the first rows are rotated to come right before the
  * oldest page that can still come back (`horizon`).
  *
  * @param layout  what a cache of so many positions looks like for this model
  * @param pooling whether a sequence that continues keeps what it cannot hold in a pool of pages
  * @param trained the positions the model was trained for, at least `context`
  * @param host    the host memory its out pages may take (`heldBack`)
  * @param mayAllocate asked for every size before a cache in one piece of it is made, the
  *                    largest first
  * @param gives   whether the sequence shares one memory with others, so that a cache that
  *                is used again for less goes back to the size that fits, as where experts
  *                borrow
  * @param beside  what the sequence keeps on the device that is as long as its cache
  */
private[model] final class SessionCache[B <: Backend & Singleton](
    val backend: B, layout: Int => KvLayout, context: Int, paged: Boolean, first: Int, pooling: Boolean = false, trained: Int = Int.MaxValue,
    host: Long = SessionCache.hostBytes, mayAllocate: Option[KvLayout => Boolean] = None, gives: Boolean = false, shapes: Seq[Heads] = Nil, blockBoundary: Int => Boolean = _ => true, beside: () => SessionCache.Beside = () => SessionCache.Alone,
)(turnFirst: Option[(backend.KvCache, KvLayout, Int, Int, Int) => Unit]):
  require(first > 0, "a cache begins with room for a position at least")
  private val grows    = !paged && backend.growsKv
  private var reserved = if grows then Math.min(context, first) else context
  private var owned: Option[backend.KvCache] = Some {
    if paged then backend.pagedKvCache(layout(context)) else
      val firstLayout = layout(reserved)
      if !mayAllocate.forall(_(firstLayout)) then throw ContextOverflow(reserved, 0)
      backend.kvCache(firstLayout)
  }
  private def held: backend.KvCache = owned.getOrElse(throw IllegalStateException("the cache has been released"))
  private final case class Damage(message: String, released: Boolean)
  private var damage: Option[Damage] = None
  /** The rows in host memory and their number, while the sequence has no cache (`stow`). */
  private var away = Option.empty[(Int, Stowed[KvLayout, backend.KvCache])]
  private def released: Boolean = damage.exists(_.released)
  /** Rows at the beginning that stay when the sequence outgrows the cache, because they hold its task. */
  private var head = 0
  /** Positions behind them that were taken out, in total. */
  private var gone = 0
  /** The pool of pages between the first rows and the newest rows, where the sequence has one,
    * and the pages it holds out of the cache. The two belong together, because a page that is
    * out comes back only into a slot of the pool. The pool's tables belong to the sequence.
    * The out pages are closed when the pool is given up.
    */
  private final case class Paged(pool: KvPool, out: KvOut[backend.KvCache, backend.Buf], worth: PageWorth)
      extends PoolPages[backend.KvCache, backend.Buf]:
    def pools(layer: Int): Boolean = pool.pooled(layer)
    def choose(layer: Int): Unit   = chooseNow(this, layer)
  private var pooled: Option[Paged] = None
  /** How far back the widest ring of the whole context sees, behind the row it writes. */
  private val reach = wrapped(layout(context), context)

  private lazy val acceptsPool = backend.poolsKv && shapes.forall(s => s.window != ModelConfig.Unlimited || backend.scoresPages(s))

  /** Whether the sequence makes a pool by itself when it would otherwise forget. It does so
    * when pooling is requested, the sequence continues, the backend supports a pool, the
    * model has a layer to pool, and the context is within what the model was trained for.
    */
  private val pools = pooling && goesOn && acceptsPool && trained >= context &&
    layout(context).layers.indices.exists(layout(context).pooled)

  /** The cache, if it was not lost. If it was lost, the sequence cannot continue. */
  def cache: backend.KvCache =
    checkUsable
    if away.nonEmpty then comeBack()
    held

  /** Gives the device memory back while nobody continues the sequence. `written` positions
    * have been written. Those of them that the cache still holds are copied to host memory
    * where there is room. They come back when the sequence is wound back to where it
    * continues, or when its cache is asked for.
    */
  def stow(written: Int): Boolean = stowing:
    val rows = written - gone
    grows && usable && away.isEmpty && pooled.isEmpty && backend.stowKv(held, rows).exists: host =>
      owned = None
      away = Some(rows -> host)
      beside().stow(rows)
      true

  private def stowing[A](work: => A): A =
    try work catch case lost: KvLost => { discard(lost.getMessage); throw lost }

  private def discard(message: String): Unit =
    val host = away
    owned = None
    away = None
    damage = Some(Damage(message, released = true))
    host.foreach(_._2.close())

  /** Host memory that the stowed rows take. */
  def stowedBytes: Long = away.fold(0L)(_._2.bytes) + beside().stowedBytes

  private def floor: Int = if backend.expertsBorrow then first.min(SessionCache.Small) else first

  /** The size a cache of `rows` rows has when it began with `floor` and grew the way this cache does. */
  private def fitting(rows: Int): Int = SessionRoom.fitting(rows, floor, context, SessionRoom.step(backend))

  private def comeBack(smaller: Boolean = false): Unit = for (rows, host) <- away do
    // A cache being trimmed already has permission for the smaller size.
    stowing:
      SessionRoom.restore(fitting(rows), rows.max(floor), rows, beside()): size =>
        if (!smaller && !mayAllocate.forall(_(layout(size)))) || !beside().room(size) then throw ContextOverflow(size, 0)
        owned = Some(host.back(layout(size)))
        away = None
        reserved = size

  private def freshEmpty(size: Int): Boolean =
    beside().stow(0)
    beside().room(size) && {
      owned = Some(backend.kvCache(layout(size)))
      pooled.foreach(_.out.close())
      pooled = None
      reserved = size
      damage = None
      true
    }

  /** Replaces the current cache with an empty one of the first size. Nothing of the old
    * cache is left.
    */
  private def beginAnew(): Unit =
    val before = owned
    Closing.inOrder(() => discard("no memory for the sequence's cache"), () => before.foreach(backend.releaseKv))
    if !freshEmpty(fitting(0)) then throw ContextOverflow(fitting(0), 0)

  /** Where experts or other sequences use the memory a sequence does not, a cache with less
    * than a quarter of its capacity in use goes back to the size that fits. A sequence wound
    * back a little keeps its size.
    */
  private def trim(rows: Int): Unit =
    if grows && pooled.isEmpty && 4L * rows < reserved && fitting(rows) < reserved && (backend.expertsBorrow || gives) then
      if rows == 0 then beginAnew()
      // Until the rewind succeeds the history still includes the discarded suffix.
      else try { if stow(rows + gone) then comeBack(smaller = true) }
      catch case error if away.nonEmpty => Closing.inOrder(() => throw error, () => discard(error.getMessage))
  private def checkUsable: Unit = damage.foreach(d => throw IllegalStateException(d.message))

  def pool: Option[KvPool] = pooled.map(_.pool)

  /** The pages the pool holds out of the cache, if it holds any: their host copies and
    * fingerprints. They are closed when the pool is given up. For tests.
    */
  def out: Option[KvOut[backend.KvCache, backend.Buf]] = pooled.map(_.out)

  /** Where the queries of a pass score the pages of the pool, if any pages are out of it. A
    * choice is possible only then.
    */
  def scoring: Option[KvOut[backend.KvCache, backend.Buf]] = pooled.filter(_ => gone > 0).map(_.out)

  /** Where a pass scores the pages of the pool and chooses them inside it, layer by layer,
    * while a prompt is read. It is set when pages are out of the pool, as for `scoring`.
    */
  def choosing: Option[PoolPages[backend.KvCache, backend.Buf]] = pooled.filter(_ => gone > 0)

  /** Brings the out pages in `tables` into the slots the tables give them, where the pool
    * does not hold them already. `tables` has one table for each pooled layer, and each table
    * has a page for every slot. Each page must be out and must not be in another slot.
    * Nothing is scored or chosen. For tests.
    */
  private[model] def place(tables: Seq[Seq[Int]]): Unit = pooled.foreach { pages =>
    val layers = (0 until pages.pool.layers).filter(pages.pool.pooled)
    require(tables.length == layers.length && tables.forall(_.length == pages.pool.pages), "a page for every slot of every pooled layer")
    for (l, table) <- layers.zip(tables) do
      swapped(pages, l, table.zipWithIndex.collect { case (page, slot) if pages.pool.page(l, slot) != page => PageWorth.Swap(page, slot) })
  }

  /** What the pages of the pool are worth so far, if there is a pool. For tests. */
  private[model] def worth: Option[PageWorth] = pooled.map(_.worth)

  /** Positions that there is memory for at this moment. */
  def positions: Int = if away.isEmpty then reserved else 0

  def hasNext(written: Int): Boolean = pooled.isEmpty && written - gone < reserved

  /** Whether the sequence continues beyond what its cache holds by taking rows out of it.
    * It is set when the sequence was asked to continue, and all of the model's layers see
    * every position on one axis.
    */
  def goesOn: Boolean = turnFirst.isDefined

  /** Makes a pool from the `pages` pages behind the first rows, with each page in the slot it
    * was written to. The cache gets the pool together with the pages the sequence will hold
    * out of it. Nothing is paged out yet, so a pool made in place and a sequence with a pool
    * compute the same as without one.
    */
  def makePool(pages: Int, written: Int): Unit = makePool(head, pages, written)

  private def makePool(from: Int, pages: Int, written: Int): Unit =
    checkUsable
    require(goesOn, "a pool is made only where the sequence goes on")
    require(acceptsPool, "a pool requires a backend that can score all its pooled layers")
    require(gone == 0, "a pool is made only before any rows were taken out")
    require(pooled.isEmpty, "a pool is made only where there is none yet")
    val made = KvPool.inPlace(layout(context), from, pages)
    require(made.until <= written, "a pool is made only over rows that are there")
    Closing.constructing { take =>
      val out = take(backend.outKv(layout(context), host)) { acquired =>
        // Until both releases succeed, a reset cannot trust the pool attached to this cache.
        damage = Some(Damage("pool setup cleanup failed", released = false))
        Closing.inOrder(() => backend.poolKv(held, None), () => acquired.close())
        damage = None
      }
      backend.poolKv(held, Some(made))
      for l <- 0 until made.layers if made.pooled(l); slot <- 0 until pages do out.mark(held, l, slot)
      pooled = Some(Paged(made, out, PageWorth(made.layers)))
      head = from
    }

  /** For a sequence of `length` positions that begins anew and is longer than what is held:
    * how many of its first positions to read, and from where to read on. The middle is left
    * unread. There is no split where the prompt is read whole. What is read behind the first
    * rows leaves a quarter of the room for what follows.
    */
  def plan(length: Int): Option[SessionCache.PromptEnds] =
    val first = Math.min(length, context / 4)
    val from  = length - Math.max(1, (context - first) / 4 * 3)
    // A sequence that keeps its pages reads the whole prompt: what is not held is kept.
    Option.when(goesOn && !pools && gone == 0 && length > context && from > first)(SessionCache.PromptEnds(first, from))

  /** Leaves `n` positions unread behind the `used` rows the cache holds. Those rows are the
    * first rows of the sequence and what stays of it from here on.
    */
  def skip(n: Int, used: Int): Unit = turnFirst.foreach { turn =>
    require(gone == 0, "positions are left unread only before any were taken out")
    require(pooled.isEmpty, "positions are left unread only where there is no pool")
    head = used
    if head > 0 then turn(held, layout(reserved), head, n, used)
    gone += n
  }

  /** The most rows a pass may add to such a sequence, given that `written` positions are
    * there and `pending` rows of the current prompt or answer are still to be read, so room
    * can be made for them. Where there is a pool, room is made behind its end, because the
    * newest rows are paged there. A pass then stays within the cache the sequence has, and
    * takes at most `SessionCache.PagingPass` rows while pages are out. Where the
    * sequence is to make a pool, a pass fills the context to its end and the next pass goes
    * an eighth past it. So the pool is made of a full cache at its size, not cut short to
    * make room for a long pass (the newest rows keep a quarter). While pages are out, the
    * last `SessionCache.PromptTail` rows of a prompt are read in a pass of their own. The
    * pages a pass chooses serve all of its rows. The last rows of a prompt are the question
    * that the answer follows. Those last rows choose the pages better alone than among
    * hundreds of rows before them. If growth is refused, a cut must cover what the free rows
    * cannot.
    */
  def passRoom(written: Int, pending: Int): Int = selectPass(written, pending, identity)

  /** The rows of the next pass within the scheduler's share, in whole input blocks. The cache
    * grows for them where it can. Zero means no pass fits.
    */
  private[model] def selectPass(written: Int, pending: Int, take: Int => Int): Int =
    if !goesOn then take(Int.MaxValue)
    else
      checkUsable
      val used = written - gone
      val wanted = take(pending.min(cutRoom(written, pending)))
      if fits(used.toLong + wanted, used, mayAllocate, want = used.toLong + pending) then wanted
      else
        val reclaim = pooled.fold(rowsToCut(cutHead, used))(pages => pagesToCut(pages.pool, used) * KvPool.Rows)
        val limit = (reserved - used + reclaim).min(wanted)
        val n = if limit > 0 then take(limit) else 0
        if n <= limit then n else 0

  private def cutRoom(written: Int, pending: Int): Int =
    val (first, end) = pooled.fold((Math.min(head, context / 4), context))(pages => (pages.pool.until, Math.min(context, reserved)))
    val paging = pooled.isDefined && gone > 0
    val most =
      if paging then Math.min(SessionCache.PagingPass, if pending > SessionCache.PromptTail then pending - SessionCache.PromptTail else pending)
      else if pools && pooled.isEmpty && gone == 0 then (if written < context then context - written else context / 8)
      else Int.MaxValue
    // Behind a pool, rows are paged in whole pages. The rows that a ring looks at stay in the cache.
    val beside = if pooled.isDefined then (end - first - reach) / KvPool.Rows * KvPool.Rows else end - first - reach
    // The lookback limits how many rows a cut can move. A pass that already fits needs none.
    if written.toLong - gone + pending <= reserved then Math.min(pending, most)
    else most.min((end - first) / 2).min(beside).max(1)

  private def cutHead: Int =
    if gone == 0 then (Math.min(head, reserved / 4) to 0 by -1).find(blockBoundary).get else head

  private def rowsToCut(first: Int, used: Int): Int =
    val limit = used - first - wrapped(layout(reserved), used)
    (limit to 1 by -1).find(n => blockBoundary(first + gone + n)).getOrElse(0)

  /** Positions that were taken out so that the sequence could continue. */
  def cutAway: Int = gone

  /** The first `rows` positions are the ones that stay when rows are taken out. They are set
    * when a sequence begins, and limited to a quarter of the cache when rows are taken out.
    */
  def keep(rows: Int): Unit = if gone == 0 && pooled.isEmpty then head = Math.max(0, rows)

  /** The row of the cache that `position` lies in. */
  def row(position: Int): Int = if position < head then position else position - gone

  /** Whether the sequence can be wound back to `position`. It cannot go into what was taken
    * out, or before it, because what came after was computed with those rows there. It
    * cannot go where a ring would see back to the first rows, which the ring does not hold.
    * It cannot go before the end of a pool with pages out: the rows before that end were
    * moved into the pool or out of it, so they are not behind the pool's end. A pool in
    * place is allowed, because a wind back into it gives up the pool without loss
    * (`windBack`).
    */
  private def reaches(position: Int): Boolean =
    pooled.forall { pages =>
      if gone > 0 then position >= pages.pool.until + gone + reach
      else position >= pages.pool.until || pages.pool.inPlace
    } && (gone == 0 || position >= head + gone + reach)

  /** Where a wind back to `position` leads: `position` where the sequence can reach it. On
    * the way, a pool in place whose end lies behind `position` is given up without loss,
    * since every page is where it was written. Where the sequence cannot reach `position`, it
    * begins anew (`rewound`).
    */
  def windBack(position: Int): Int =
    if damage.isDefined then
      if released && remade() then rewound() else 0
    else if away.nonEmpty && !returned(position) then rewound()
    else
      val left =
        if reaches(position) then
          pooled.foreach { pages => if pages.pool.inPlace && pages.pool.until > position then unpool() }
          position
        else rewound()
      trim(left - gone)
      left

  /** Whether rows that waited in host memory are back for a sequence that continues from
    * `position`. Where none of them is wanted, or there is no memory for them now, the cache
    * begins anew.
    */
  private def returned(position: Int): Boolean =
    val back = position > 0 && reaches(position) && {
      try { comeBack(); true }
      catch case error if SessionRoom.refused(error) => false
    }
    if !back then beginAnew()
    back

  /** Whether the cache is usable, including after a repair that had to make it anew. */
  private[model] def usable: Boolean = (owned.nonEmpty || away.nonEmpty) && damage.isEmpty

  /** A lost cache is made anew and empty when the memory for it is there again. The sequence
    * has to begin anew, and another may use the session. Where the memory is not there, the
    * cache stays lost.
    */
  private def remade(): Boolean =
    try freshEmpty(if grows then fitting(0) else reserved)
    catch
      case scallama.backend.MemoryFault.Terminal(error) => throw error
      case scala.util.control.NonFatal(_) => false

  /** The sequence begins anew, so no rows are taken out of the empty cache. */
  def rewound(): Int =
    unpool()
    gone = 0
    0

  /** Takes the pool away from the cache and the sequence, and closes the pages it held out.
    * No row moves. The pages that were out are lost, together with their host copies.
    */
  private def unpool(): Unit =
    pooled.foreach { pages => backend.poolKv(held, None); pages.out.close() }
    pooled = None

  /** Whether the sequence can reach `end`, given that `written` positions of it are there.
    * It can reach `end` within the context and with memory for it. The cache is enlarged here
    * when it has to be. Where neither is available, it reaches `end` with room made by taking rows out
    * behind the first rows when there is no pool, or behind the pool by paging when there is
    * one. Where that cannot be done, a sequence ends where its cache does. Where its cache
    * was lost, what is left of the sequence fails here. This is asked before every pass, so
    * that where a pool has pages out, the pages the passes since the last choice scored
    * highest come back first (`choose`).
    */
  def room(end: Long, written: Int, affordable: Option[KvLayout => Boolean] = mayAllocate, grow: Boolean = true, want: Long = 0L): Boolean =
    checkUsable
    choose()
    val rows = end - gone
    val used = written - gone
    val ready = fits(rows, used, affordable, grow, Math.max(rows, want - gone)) || cut(rows, used)
    if ready then horizon(end, written - gone)
    ready

  private def fits(rows: Long, used: Int, affordable: Option[KvLayout => Boolean], grow: Boolean = true, want: Long = 0L): Boolean =
    rows <= reserved || (grow && rows <= context && enlarged(rows, used, affordable, want))

  /** Bytes the backend still has to give before a sequence with `written` positions can hold
    * `end`. These are whole pages, or a larger cache in addition to the one it has until its
    * rows are moved.
    */
  def lacking(end: Long, written: Int): Long =
    val rows = (end - gone).min(context).toInt
    if paged then (Math.ceilDiv(rows, KvPages.BlockSize) - Math.ceilDiv(written - gone, KvPages.BlockSize)) * backend.kvCacheBytes(layout(KvPages.BlockSize))
    else if rows <= reserved then 0L
    else backend.kvCacheBytes(layout(rows))

  /** Takes out the rows needed, and at least a quarter of what lies behind them, so this is
    * not done for every token. It never takes so many rows that a ring which has wrapped
    * would look back past what is left. Where the sequence has a pool, or makes one now
    * (`poolMade`), the newest rows behind it are paged into its slots instead (`paging`),
    * and nothing is rotated. Without a pool, the first rows are rotated to come before what
    * is left, as they would if the sequence had begun there.
    */
  private def cut(rows: Long, used: Int): Boolean =
    if pooled.isEmpty && pools && gone == 0 then poolMade(rows, used): Unit
    pooled match
      case Some(pages) => paging(rows, used, pages)
      case None =>
        turnFirst.exists { turn =>
          head = cutHead
          val now    = layout(reserved)
          val behind = used - head
          val limit  = rowsToCut(head, used)
          val drop   = Math.min(Math.max(rows - reserved, behind / 4L), limit)
          drop >= rows - reserved && (drop.toInt to limit).find(n => blockBoundary(head + gone + n)).exists { n =>
            backend.cutKv(held, head, n, used)
            if head > 0 then turn(held, now, head, n, used)
            gone += n
            true
          }
        }

  /** Makes a pool by itself when the cache is full and nothing has been taken out yet, so
    * that what the sequence cannot hold is kept. The pool holds the pages between the first
    * rows and the newest rows. The first rows are a sixteenth of the cache at most. Anything
    * else of the first prompt that is looked at comes back as pages. A quarter kept, as a
    * cut keeps, would make a pool too small to find the facts of a long document in
    * (`docs/performance.md`, "Pages that come back, at work"). The newest rows keep a quarter
    * of the cache, or what the pass needs and the widest ring looks at when that is more.
    * Where not one page, or too few for the pass, would be in the pool, or the pool cannot
    * be made (no device memory for its fingerprints), none is made and the sequence forgets,
    * as without.
    */
  private def poolMade(rows: Long, used: Int): Boolean =
    // A pool keeps fewer first rows than a cut keeps. They belong to the pool only if it is
    // made. A sequence that forgets after all keeps what it kept before.
    val from = Math.min(head, reserved / SessionCache.PoolHead)
    val needed = rows - reserved
    val newest = Math.max(reserved / 4L, needed + wrapped(layout(reserved), used))
    val paged  = scallama.Sizes.aligned(newest, KvPool.Rows)
    val pages  = Math.max(0L, (used - from - paged) / KvPool.Rows).toInt
    val incoming = Math.ceilDiv(needed, KvPool.Rows.toLong).toInt
    pages > 0 && pages.toLong * KvPool.Rows >= needed &&
      (0 to (pages + incoming)).forall(p => blockBoundary(from + p * KvPool.Rows)) && {
        try { makePool(from, pages, used); true }
        catch
          case MemoryFault.Terminal(error) => throw error
          case error if usable && MemoryFault.allocationFailed(error) => false
      }

  /** The horizon beyond what the model was trained for. A pass that ends at `end` may see
    * the first rows or a page farther behind the pass than `trained`. Then the pages from the
    * first one that would be too far back are let go in every layer (`KvOut.letGo`). A slot
    * that holds one of those pages takes the page worth the most among those that are out
    * and near enough. The first rows are rotated by the number of pages let go, so they come right
    * before the oldest page that can still come back. There are always enough such pages,
    * because the cache holds no more than `trained`. Host pressure may advance the same
    * horizon earlier.
    */
  private def horizon(end: Long, used: Int): Unit = pooled.foreach { pages =>
    val trainedFloor = Math.max(0L, (end - trained + KvPool.Rows - 1) / KvPool.Rows).toInt
    forget(pages, Math.max(trainedFloor, Math.min(heldBack(pages), gone / KvPool.Rows)), used)
  }

  private def forget(pages: Paged, far: Int, used: Int): Unit =
    if far > pages.out.kept then
      val pool = pages.pool
      for l <- 0 until pool.layers if pool.pooled(l) do
        val stale  = (0 until pool.pages).filter(pool.page(l, _) < far)
        val coming = (far until pages.out.marked(l)).filter(p => pool.slotOf(l, p).isEmpty && pages.out.out(l, p)).sortBy(p => (-pages.worth(l, p), p))
        require(coming.length >= stale.length, s"layer $l has ${coming.length} pages within the horizon for ${stale.length} slots")
        for (slot, page) <- stale.zip(coming) do pages.out.pageIn(held, l, page, slot, discardBefore = far)
      letGo(pages, far, used)

  private def letGo(pages: Paged, far: Int, used: Int): Unit =
    val drop = far - pages.out.kept
    pages.out.letGo(far)
    turnFirst.foreach(turn => if head > 0 then turn(held, layout(reserved), head, drop * KvPool.Rows, used))

  /** The first page to keep within the host memory that the out pages may take. When they
    * take more than `host`, an eighth more of the oldest pages that can still come back are
    * let go, as beyond the horizon. A block store counts the blocks that the pending
    * page-outs would reserve, including the space left in its last block.
    */
  private def heldBack(pages: Paged, writes: Iterator[(Int, Int)] = Iterator.empty): Int =
    val kept = pages.out.kept
    val bytes = pages.out match
      case blocks: HostPageBlocks =>
        Option.when(writes.hasNext) {
          blocks.reservedAfter(writes.collect { case (l, slot) if !pages.out.out(l, pages.pool.page(l, slot)) => l })
        }
      case out => Option.when(!writes.hasNext)(out.hostBytes) // The payload is charged after the cut
    if bytes.forall(_ <= host) then kept
    else
      val entered = pages.pool.pages + gone / KvPool.Rows
      kept + Math.max(1, (entered - kept) / 8)

  /** Makes the choice between passes. When the passes since the last choice have scored the
    * pages, their scores are added to what the pages were worth. In every pooled layer, the
    * out pages worth the most come back into the slots of the pool pages worth the least
    * (`PageWorth.swaps`). Each slot's page is written out first if it is not out yet. Each
    * layer has its own table, so a failure leaves every layer with whole pages where they
    * are recorded.
    */
  private def choose(): Unit = pooled.foreach { pages =>
    pages.out.scored().foreach { scored =>
      pages.worth.add(scored)
      for l <- 0 until pages.pool.layers if pages.pool.pooled(l) do
        chooseLayer(pages, l, PageWorth.Moves)
    }
  }

  /** Makes the choice inside a pass while a prompt is read, for pooled layer `layer` before
    * it attends. What the pass's queries scored there (`KvOut.scored(layer)`) is added to
    * what the layer's pages were worth. The out pages worth the most come back into the slots
    * of the pool pages worth the least while they are worth more, at most
    * `PageWorth.MovesReading` moves. Where the layer was not scored, nothing changes.
    */
  private def chooseNow(pages: Paged, layer: Int): Unit =
    pages.out.scored(layer).foreach { scored =>
      pages.worth.add(layer, scored)
      chooseLayer(pages, layer, PageWorth.MovesReading)
    }

  private def chooseLayer(pages: Paged, layer: Int, moves: Int): Unit =
    val swaps = pages.worth.swaps(pages.pool, layer, pages.out.marked(layer), pages.out.out(layer, _), moves, kept = pages.out.kept)
    // A scoring swap is optional. Defer it if it would need another block beyond the share.
    if swaps.nonEmpty && heldBack(pages, swaps.iterator.map(s => layer -> s.slot)) == pages.out.kept then swapped(pages, layer, swaps)

  /** Brings the pages of `swaps` back into their slots of layer `layer`. Every slot's page
    * leaves first. It is written out first if it is not out yet. Only then is any slot
    * written over. Leaving changes nothing in the cache, so a failure there (no pinned
    * memory left) leaves the layer as it was.
    */
  private def swapped(pages: Paged, layer: Int, swaps: Seq[PageWorth.Swap]): Unit =
    for PageWorth.Swap(_, slot) <- swaps do pages.out.pageOut(held, layer, slot)
    for PageWorth.Swap(page, slot) <- swaps do pages.out.pageIn(held, layer, page, slot)

  private def pagesToCut(pool: KvPool, used: Int): Int =
    val rows = Math.max(0, used - pool.until - wrapped(layout(reserved), used))
    (1 to Math.min(rows / KvPool.Rows, pool.pages)).iterator.takeWhile(p => blockBoundary(pool.until + gone + p * KvPool.Rows)).size

  /** Puts `k` whole pages of the newest rows behind the pool into the pool's slots, and
    * moves the rows behind them down. `k` covers the rows needed, and at least a quarter of
    * the newest rows. It is never more than the pool has slots, and never so many that a ring
    * which has wrapped would look back past what is left. In every pooled layer, the `k`
    * slots that hold the pages worth the least (`PageWorth.leaving`: the oldest where nothing
    * was scored) give them up to host memory (`KvOut.pageOut`). The oldest `k` pages of the
    * newest rows take their places (`KvOut.pageDown`). The rows behind them move down by
    * `64k` (`Backend.cutKv` at the pool's end), and their positions move with them (`gone`).
    * No page is taken when not even the rows needed would fit: the sequence ends, as without
    * a pool.
    */
  private def paging(rows: Long, used: Int, pages: Paged): Boolean =
    val pool    = pages.pool
    val behind  = used - pool.until
    val most    = pagesToCut(pool, used).toLong
    val quarter = (behind + 4 * KvPool.Rows - 1).toLong / (4 * KvPool.Rows)
    val needed  = (rows - reserved + KvPool.Rows - 1) / KvPool.Rows
    val k        = math.max(math.min(math.max(needed, quarter), most), 0L)
    if k < 1 || k * KvPool.Rows < rows - reserved then false
    else
      pageSlots(pages, k.toInt, used)
      backend.cutKv(held, pool.until, k.toInt * KvPool.Rows, used)
      gone += k.toInt * KvPool.Rows
      true

  @scala.annotation.tailrec
  private def pageSlots(pages: Paged, k: Int, used: Int): Unit =
    val pool = pages.pool
    val layers = (0 until pool.layers).filter(pool.pooled)
    val leaving = layers.map(l => l -> pages.worth.leaving(pool, l, k))
    val far = heldBack(pages, leaving.iterator.flatMap((layer, slots) => slots.iterator.map(layer -> _)))
    val oldest = gone / KvPool.Rows // first page if every surviving page is in the pool
    if far > pages.out.kept && pages.out.kept < oldest then
      forget(pages, Math.min(far, oldest), used)
      pageSlots(pages, k, used)
    else
      // If this cut alone cannot fit, every surviving page is resident. The arriving pages
      // replace the oldest k pages in each layer directly.
      val discard = far > pages.out.kept
      val slots = if discard then layers.map(l => l -> (oldest until oldest + k).map(page => pool.slotOf(l, page).get)) else leaving
      if !discard then
        for (l, chosen) <- slots; slot <- chosen do pages.out.pageOut(held, l, slot)
      // Finish all fallible host copies and fingerprints before overwriting any slot.
      for l <- layers; i <- 0 until k do
        val row = pool.until + i * KvPool.Rows
        pages.out.markRows(held, l, row, (row + gone - pool.from) / KvPool.Rows)
      val firstPage = (pool.until + gone - pool.from) / KvPool.Rows
      if discard then
        pages.out.discardSlots(held, pool, slots, firstPage, oldest + k)
        letGo(pages, oldest + k, used)
      else Closing.constructing { undo =>
        for (l, chosen) <- slots; (slot, i) <- chosen.zipWithIndex do
          undo(pool.page(l, slot)) { original =>
            // The incoming rows still exist behind the pool, even after a partial copy.
            pool.place(l, slot, original)
            pages.out.pageIn(held, l, original, slot)
          }: Unit
          pages.out.pageDown(held, l, pool.until + i * KvPool.Rows, slot, firstPage + i)
      }

  /** How many rows behind the row it writes the widest ring of `now` looks at. Only rings
    * that have wrapped when `used` rows are written count. The result is none when no ring
    * has wrapped.
    */
  private def wrapped(now: KvLayout, used: Int): Int =
    now.layers.iterator.filter(l => l.width > 0 && l.capacity < used).map(_.window - 1).maxOption.getOrElse(0)

  /** Grows the cache to twice its size where the device has memory for that, else by half,
    * by a quarter, or by what is needed now and a little more. It grows by at least
    * `SessionCache.Least`, so that a cache at the border of memory is not made anew for every
    * token. When the cache is lost on the way, the error is rethrown and not handled: the
    * memory it had is gone, and so are the pages the pool held out.
    */
  private def enlarged(end: Long, written: Int, affordable: Option[KvLayout => Boolean], want: Long = 0L): Boolean =
    val sizes = SessionRoom.growthSizes(reserved, end, want, context, floor, SessionRoom.step(backend), written)
    // What is kept next to the cache grows first, while the old cache is still the smaller
    // one. It is smaller than the cache, so when the larger cache fits in the end, both
    // copies fit now.
    val choices = sizes.filter(size => affordable.forall(_(layout(size)))).dropWhile(size => !beside().room(size)).map(layout)
    val grown =
      try if choices.nonEmpty then backend.grownKv(held, choices, written) else scallama.backend.GrownKv(held, None)
      catch
        case taken: KvLost =>
          damage = Some(Damage(taken.getMessage, released = true))
          pooled.foreach(_.out.close()) // the pages out belonged to the cache that was given back
          pooled = None
          throw taken
    owned = Some(grown.cache)
    // The larger cache holds the same rows, so it is given the pool again.
    pooled.foreach(pages => backend.poolKv(held, Some(pages.pool)))
    grown.layout.foreach(now => reserved = now.positions)
    grown.layout.isDefined

  /** What a sequence that cannot reach `end` is limited to: the context, or the memory that is there. */
  def reach(end: Long): Int = if end - gone > context then context else reserved

  /** Gives the memory back and closes the pages the pool holds out. The cache is not used
    * again. When it was lost, its memory was taken already, so there is nothing to give
    * back. Each step runs even when an earlier one fails.
    */
  def release(): Unit =
    val cache = owned.filterNot(_ => released)
    val pages = pooled
    val host = away
    owned = None
    pooled = None
    away = None
    scallama.backend.Closing.inOrder(
      () => host.foreach(_._2.close()),
      () => cache.foreach(backend.truncateKv(_, 0)),
      () => cache.foreach(backend.releaseKv),
      () => pages.foreach(_.out.close()))

/** The pool of a sequence that has pages out, as the layers of a pass see it. The pass's
  * queries score the pages with `out`. A layer chooses its pages inside the pass (`choose`),
  * before the layer attends, from what the pass has scored in that layer.
  */
private[model] trait PoolPages[C, Q]:
  def out: KvOut[C, Q]
  /** Whether `layer` has a pool of pages: the others have nothing to choose. */
  def pools(layer: Int): Boolean
  def choose(layer: Int): Unit

private[scallama] object SessionCache:
  /** The ends of a prompt longer than what is held: the first `lead` positions, then the rest from `resume`. */
  final case class PromptEnds(lead: Int, resume: Int)

  def layout(config: ModelConfig, maxBatch: Int, maxPass: Int): Int => KvLayout =
    import config.*
    // A borrower may attend to the first chunk after its producer finished the whole pass.
    // Size the producer for every reader and for all rows that can have been written before
    // they are read.
    val borrowers = attention.iterator.flatMap(a => a.borrowed.map(_ -> a.window)).toSeq.groupMapReduce(_(0))(_(1))(Math.max)
    val cacheWidths = kvWidths.toIndexedSeq
    val cacheWindows = attention.indices.map { l =>
      // Decision heads go back over marked prefixes. Recurrent checkpoints rewind in their own
      // way: the iterations of a looped model that see a window keep a ring; a mark it returns
      // to keeps what the ring held (`LayerMemory`).
      if !causal || decision.isDefined then ModelConfig.Unlimited
      else if memory.isDefined then looping.fold(ModelConfig.Unlimited)(_.windowOf(l))
      else Math.max(attention(l).window, borrowers.getOrElse(l, 0))
    }
    positions => KvLayout.windowed(positions, cacheWidths, cacheWindows)(l => if borrowers.contains(l) then maxPass else maxBatch)

  /** Something a sequence keeps next to its cache. It needs room for the same number of
    * positions as the cache.
    */
  trait Beside:
    /** Whether it has room for `positions`, or gets it now. */
    def room(positions: Int): Boolean
    /** Gives its device memory back until `room` is asked for again. The part that belongs
      * to the first `rows` rows is kept in host memory, where there is room for it.
      */
    def stow(rows: Int): Unit
    def stowedBytes: Long
  object Alone extends Beside:
    def room(positions: Int): Boolean = true
    def stow(rows: Int): Unit = ()
    def stowedBytes: Long = 0L

  /** The smallest number of positions by which a cache is enlarged. */
  val Least = 256

  /** Whether a sequence that continues keeps what it cannot hold in a pool of pages out of
    * the card, when nothing else says (`EngineOptions.pagesOut`). It does. With half a text
    * held, it found two to three times the facts that forgetting found, near what the whole
    * text finds. Its answers were 10 to 40% slower than forgetting's once the context is
    * full (`docs/performance.md`, "Pages that come back, at work"). `--at-context-end forget`
    * forgets.
    */
  val PagesOut = true

  /** The most first rows a pool keeps, as a part of the cache: a sixteenth. The research
    * note's experiment kept 128 of 2,048 (`research/context-paging.md`).
    * `SCALLAMA_PAGE_HEAD` sets another value, for comparisons.
    */
  val PoolHead: Int = sys.env.get("SCALLAMA_PAGE_HEAD").flatMap(_.toIntOption).filter(_ > 0).getOrElse(16)

  /** The last rows of a prompt, read in a pass of their own while pages are out (`passRoom`).
    * Its default matches how many rows can score the pages inside a pass
    * (`KvOut.ChoosingDefault`), so that every one of them chooses. `SCALLAMA_PAGE_TAIL` sets
    * another value (0: none), for comparisons.
    */
  val PromptTail: Int = sys.env.get("SCALLAMA_PAGE_TAIL").flatMap(_.toIntOption).filter(_ >= 0).getOrElse(KvOut.ChoosingDefault)

  /** The host memory that the engine's out pages may take: a quarter of what is available,
    * because they lie in pinned memory, which the system cannot page out.
    * `SCALLAMA_PAGE_HOST_MB` sets another value, for tests and comparisons.
    */
  def hostBytes: Long = sys.env.get("SCALLAMA_PAGE_HOST_MB").flatMap(_.toLongOption).filter(_ > 0).map(_ << 20)
    .getOrElse(HostMemory.available.getOrElse(java.lang.management.ManagementFactory.getPlatformMXBean(classOf[com.sun.management.OperatingSystemMXBean]).getFreeMemorySize) / 4)

  /** The most rows of a pass while pages are out. The pages chosen inside the pass serve all
    * of its rows. There is no limit except what the pool leaves (`passRoom`), unless
    * `SCALLAMA_PAGE_PASS` sets one, for comparisons.
    */
  val PagingPass: Int = sys.env.get("SCALLAMA_PAGE_PASS").flatMap(_.toIntOption).filter(_ > 0).getOrElse(Int.MaxValue)

  /** Positions a cache has memory for at first, when a backend can enlarge it. This is the
    * context every sequence had before the engine chose one, so that a short conversation
    * stays what it was. `SCALLAMA_FIRST_POSITIONS` sets another value, for tests and
    * comparisons.
    */
  private val asked = sys.env.get("SCALLAMA_FIRST_POSITIONS").flatMap(_.toIntOption).filter(_ > 0)
  def initial(rows: Int): Int = asked.getOrElse(rows)
  val First: Int = initial(4096)
  /** Initial cache size when experts borrow unused conversation memory (`Backend.expertsBorrow`). */
  val Small: Int = initial(512)
