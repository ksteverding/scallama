package scallama.model

import scallama.backend.{Backend, Closing, Heads, HostMemory, HostPageBlocks, KvLayout, KvLost, KvOut, KvPages, KvPool, MemoryFault, Stowed}

/** The keys and values of one sequence. They begin with room for `first` positions and are
  * enlarged as the sequence grows, to twice their size each time, up to `context`: a short
  * conversation then costs the memory and has the speed of a small context, whatever the
  * context it could grow to. A paged cache takes its pages as it grows anyway, and a backend
  * that cannot enlarge a cache has all of it from the beginning.
  *
  * A sequence that goes on beyond what is held of it has rows taken out of it behind its
  * first ones, and from then on a row of the cache is not its position (`row`). What a
  * layer holds then, by kind:
  *  - a layer that holds every position (and a ring that has not gone round yet) holds the
  *    first rows in place and behind them the rest, moved down: row `r` is at `r`;
  *  - a ring holds the newest rows, row `r` at `r` modulo its size, the rows it held moved on
  *    with the rows they are, so that each is where its new row says. The first rows are not
  *    in it once it has gone round, and they need not be: what is left behind them is at
  *    least the window, so that no row from then on sees that far (`wrapped`, `reach`);
  *  - a layer that borrows another's keys holds nothing, and sees what the other holds.
  * Without a pool the first rows' keys are turned on where they are held (`Layers.turnFirst`),
  * so that they stand right before what is left, as they would if the sequence had begun
  * there. Under a pool no row is turned within what the model was trained for: every row
  * keeps the position it was written at, so that a page that comes back is at its true
  * distance from everything.
  *
  * A sequence that goes on can make a pool of the pages between its first rows and the
  * newest it has written (`makePool`, docs/design.md, "Pages that come back"): nothing is
  * out yet, so the pool is made in place, and every page of it gets its fingerprint. When
  * the cache is full, the oldest pages of the newest rows behind it are paged into the pool's
  * slots, and the pages the pool held in them leave for host memory (`paging`); the sequence
  * goes on with nothing lost. From then on its passes score the pages (`scoring`), and the
  * out pages worth most come back in place of the pool pages worth least, each layer its
  * own (`PageWorth`): while a prompt is read, inside the pass, before each layer attends
  * (`choosing`); after a token of an answer, before the next pass.
  *
  * Where `pooling`, the sequence makes that pool by itself where its cache is full and it
  * would otherwise forget (`poolMade`). Beyond what the model was trained for (`trained`), a
  * page cannot come back at its true distance: the pages farther behind the pass than that
  * are let go, and the first rows are turned on to stand right before the oldest page that
  * can still come back (`horizon`).
  *
  * @param layout  what a cache of so many positions looks like for this model
  * @param pooling whether a sequence that goes on keeps what it cannot hold in a pool of pages
  * @param trained the positions the model was trained for, at least `context`
  * @param host    the host memory its pages out may take (`heldBack`)
  * @param mayAllocate asked for every size before a cache in one piece of it is made, the largest first
  * @param gives   whether the sequence shares one memory with others, so that a cache that is used
  *                again for less goes back to the size that fits, as where experts borrow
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
  /** The rows in host memory and how many they are, while the sequence has no cache (`stow`). */
  private var away = Option.empty[(Int, Stowed[KvLayout, backend.KvCache])]
  private def released: Boolean = damage.exists(_.released)
  /** Rows at the beginning that stay when the sequence outgrows the cache: its task. */
  private var head = 0
  /** Positions behind them that were taken out, in all. */
  private var gone = 0
  /** The pool of pages between the first rows and the newest, where the sequence has one,
    * and the pages it holds out of the cache: the two belong together, for a page that is
    * out comes back only into a slot of the pool. The pool's tables are the sequence's; the
    * pages out are closed where the pool is given up.
    */
  private final case class Paged(pool: KvPool, out: KvOut[backend.KvCache, backend.Buf], worth: PageWorth)
      extends PoolPages[backend.KvCache, backend.Buf]:
    def pools(layer: Int): Boolean = pool.pooled(layer)
    def choose(layer: Int): Unit   = chooseNow(this, layer)
  private var pooled: Option[Paged] = None
  /** How far back the widest ring of the whole context sees, behind the row it writes. */
  private val reach = wrapped(layout(context), context)

  private lazy val acceptsPool = backend.poolsKv && shapes.forall(s => s.window != ModelConfig.Unlimited || backend.scoresPages(s))

  /** Whether the sequence makes a pool by itself where it would forget: where asked, where it
    * goes on, where the backend takes a pool and the model has a layer to pool, and where
    * the context is within what the model was trained for.
    */
  private val pools = pooling && goesOn && acceptsPool && trained >= context &&
    layout(context).layers.indices.exists(layout(context).pooled)

  /** The cache, where it was not lost. Where it was, the sequence cannot go on. */
  def cache: backend.KvCache =
    checkUsable
    if away.nonEmpty then comeBack()
    held

  /** Gives the device memory back while nobody continues the sequence, its `written` positions
    * copied to host memory, where there is room for them. They come back when the sequence is
    * wound back to where it goes on, or its cache is asked for.
    */
  def stow(written: Int): Boolean =
    val rows = written - gone
    try grows && usable && away.isEmpty && pooled.isEmpty && backend.stowKv(held, rows).exists { host =>
      owned = None
      away = Some(rows -> host)
      beside().stow(rows)
      true
    }
    catch case lost: KvLost =>
      // Of the cache or of what belongs to it nothing is left that could be read. It is made anew when a request comes.
      val host = away
      owned = None
      away = None
      damage = Some(Damage(lost.getMessage, released = true))
      host.foreach(_._2.close())
      throw lost

  /** Host memory that the rows given up take there. */
  def stowedBytes: Long = away.fold(0L)(_._2.bytes) + beside().stowedBytes

  private def floor: Int = if backend.expertsBorrow then first.min(SessionCache.Small) else first

  /** The size a cache of `rows` rows has that began with `floor` and grew as it does here. */
  private def fitting(rows: Int): Int = SessionRoom.fitting(rows, floor, context, SessionRoom.step(backend))

  private def comeBack(smaller: Boolean = false): Unit = for (rows, host) <- away do
    // The size that fits, or where that may not be had now, what the rows need: the cache grows again as others give.
    // One that comes back `smaller` than it was takes nothing that it has to ask for.
    val size = Seq(fitting(rows), rows.max(floor)).find(size => smaller || mayAllocate.forall(_(layout(size)))).getOrElse(throw ContextOverflow(fitting(rows), 0))
    if !beside().room(size) then throw ContextOverflow(size, 0)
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

  /** An empty cache of the first size in place of what there is, which nothing is left of. */
  private def beginAnew(): Unit =
    val before = owned
    owned = None
    damage = Some(Damage("no memory for the sequence's cache", released = true))
    Closing.inOrder(() => away.foreach(_._2.close()), () => before.foreach(backend.releaseKv))
    away = None
    if !freshEmpty(fitting(0)) then throw ContextOverflow(fitting(0), 0)

  /** Where experts or other sequences use what a sequence does not, a cache of which less than a quarter is left goes
    * back to the size that fits: a sequence that is wound back a little keeps the size it has.
    */
  private def trim(rows: Int): Unit =
    if grows && pooled.isEmpty && 4L * rows < reserved && fitting(rows) < reserved && (backend.expertsBorrow || gives) then
      if rows == 0 then beginAnew() else if stow(rows + gone) then comeBack(smaller = true)
  private def checkUsable: Unit = damage.foreach(d => throw IllegalStateException(d.message))

  def pool: Option[KvPool] = pooled.map(_.pool)

  /** The pages the pool holds out of the cache, where it holds any: their host copies and
    * fingerprints, closed where the pool is given up. For tests.
    */
  def out: Option[KvOut[backend.KvCache, backend.Buf]] = pooled.map(_.out)

  /** Where the queries of a pass score the pages of the pool: where pages are out of it, for
    * only then is there a choice to make.
    */
  def scoring: Option[KvOut[backend.KvCache, backend.Buf]] = pooled.filter(_ => gone > 0).map(_.out)

  /** Where a pass scores the pages of the pool and chooses them inside it, layer by layer,
    * while a prompt is read: where pages are out of it, as for `scoring`.
    */
  def choosing: Option[PoolPages[backend.KvCache, backend.Buf]] = pooled.filter(_ => gone > 0)

  /** Brings the out pages of `tables` (by pooled layer, a page for every slot) into the slots
    * the tables give them, where the pool does not hold them already: each must be out and
    * not in another slot. Nothing is scored or chosen. For tests.
    */
  private[model] def place(tables: Seq[Seq[Int]]): Unit = pooled.foreach { pages =>
    val layers = (0 until pages.pool.layers).filter(pages.pool.pooled)
    require(tables.length == layers.length && tables.forall(_.length == pages.pool.pages), "a page for every slot of every pooled layer")
    for (l, table) <- layers.zip(tables) do
      swapped(pages, l, table.zipWithIndex.collect { case (page, slot) if pages.pool.page(l, slot) != page => PageWorth.Swap(page, slot) })
  }

  /** What the pages of the pool are worth so far, where there is one. For tests. */
  private[model] def worth: Option[PageWorth] = pooled.map(_.worth)

  /** Positions there is memory for at this moment. */
  def positions: Int = if away.isEmpty then reserved else 0

  def hasNext(written: Int): Boolean = pooled.isEmpty && written - gone < reserved

  /** Whether the sequence goes on beyond what its cache holds, with rows taken out of it:
    * where it was asked to, and the model's layers all see every position, on one axis.
    */
  def goesOn: Boolean = turnFirst.isDefined

  /** Makes the `pages` pages behind the first rows a pool, each page in the slot it was
    * written to, and gives it to the cache with the pages the sequence will hold out of it:
    * nothing pages out yet, so a pool made in place and a sequence with one compute what
    * they compute without one.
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
    * how many of its first positions to read, and from where to read on, the middle left
    * unread; none where it is read whole. What is read behind the first rows leaves a
    * quarter of the room for what follows.
    */
  def plan(length: Int): Option[SessionCache.PromptEnds] =
    val first = Math.min(length, context / 4)
    val from  = length - Math.max(1, (context - first) / 4 * 3)
    // A sequence that keeps its pages reads the whole prompt: what is not held is kept.
    Option.when(goesOn && !pools && gone == 0 && length > context && from > first)(SessionCache.PromptEnds(first, from))

  /** Leaves `n` positions unread behind the `used` rows the cache holds, which are the first
    * of the sequence and what stays of it from here on.
    */
  def skip(n: Int, used: Int): Unit = turnFirst.foreach { turn =>
    require(gone == 0, "positions are left unread only before any were taken out")
    require(pooled.isEmpty, "positions are left unread only where there is no pool")
    head = used
    if head > 0 then turn(held, layout(reserved), head, n, used)
    gone += n
  }

  /** The most rows a pass may add to such a sequence, of which `written` positions are there
    * and `pending` rows of the prompt or answer at hand are still to be read, so that room
    * can be made for them: behind the pool's end where there is one, for the newest rows are
    * paged there, within the cache the sequence has, and to `SessionCache.PagingPass` while
    * pages are out. Where the sequence is to make a pool, a pass fills the context to its end
    * and the next goes an eighth past it, so that the pool is made of a full cache at its size
    * and not cut down to make room for a long pass (the newest rows keep a quarter). And while pages are out the last
    * `SessionCache.PromptTail` rows of a prompt are read in a pass of their own: the pages a
    * pass chooses serve all of its rows, and the last rows of a prompt, the question the
    * answer follows, choose them better alone than among hundreds of rows before them.
    * If growth is refused, a cut must cover what the free rows cannot.
    */
  def passRoom(written: Int, pending: Int): Int = selectPass(written, pending, identity)

  /** Grow for the scheduler's share, respecting whole input blocks. Zero means no pass fits. */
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
    // Behind a pool rows are paged in whole pages: what a ring sees is left of what is behind.
    val beside = if pooled.isDefined then (end - first - reach) / KvPool.Rows * KvPool.Rows else end - first - reach
    // The lookback limits how many rows a cut can move. A pass that already fits needs none.
    if written.toLong - gone + pending <= reserved then Math.min(pending, most)
    else most.min((end - first) / 2).min(beside).max(1)

  private def cutHead: Int =
    if gone == 0 then (Math.min(head, reserved / 4) to 0 by -1).find(blockBoundary).get else head

  private def rowsToCut(first: Int, used: Int): Int =
    val limit = used - first - wrapped(layout(reserved), used)
    (limit to 1 by -1).find(n => blockBoundary(first + gone + n)).getOrElse(0)

  /** Positions that were taken out so that the sequence could go on. */
  def cutAway: Int = gone

  /** The first `rows` positions are what stays when rows are taken out: said when a sequence
    * begins, and held to a quarter of the cache when it comes to that.
    */
  def keep(rows: Int): Unit = if gone == 0 && pooled.isEmpty then head = Math.max(0, rows)

  /** The row of the cache that `position` lies in. */
  def row(position: Int): Int = if position < head then position else position - gone

  /** Whether the sequence can be wound back to `position`: not into what was taken out, nor
    * before it, since what came after was computed with it there; nor where a ring would
    * see back to the first rows, which it does not hold; nor before the end of a pool with
    * pages out, whose rows before that were moved into the pool or out of it and are not
    * behind the pool's end; nor into a pool in place, which a wind back into gives up
    * without loss (`windBack`).
    */
  private def reaches(position: Int): Boolean =
    pooled.forall { pages =>
      if gone > 0 then position >= pages.pool.until + gone + reach
      else position >= pages.pool.until || pages.pool.inPlace
    } && (gone == 0 || position >= head + gone + reach)

  /** Where a wind back to `position` comes to: `position` where the sequence reaches it, a
    * pool in place that ends behind `position` given up without loss, for every page of it
    * is where it was written; where it does not, the sequence begins anew (`rewound`).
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

  /** Whether rows that waited in host memory are back for a sequence that goes on from `position`.
    * Where none of them is wanted, or there is no memory for them now, the cache begins anew.
    */
  private def returned(position: Int): Boolean =
    val back = position > 0 && reaches(position) && {
      try { comeBack(); true }
      catch
        case _: ContextOverflow => false
        case error if VerificationShortage.allocationFailed(error) => false
    }
    if !back then beginAnew()
    back

  /** Whether the cache is usable, including after a repair that had to make it anew. */
  private[model] def usable: Boolean = (owned.nonEmpty || away.nonEmpty) && damage.isEmpty

  /** A lost cache is made anew, empty, where the memory for it is there again: the sequence
    * has to begin anew, and the session may be used by another. Where it is not, it stays lost.
    */
  private def remade(): Boolean =
    try freshEmpty(if grows then fitting(0) else reserved)
    catch
      case scallama.backend.MemoryFault.Terminal(error) => throw error
      case scala.util.control.NonFatal(_) => false

  /** The sequence begins anew: nothing is taken out of an empty cache. */
  def rewound(): Int =
    unpool()
    gone = 0
    0

  /** Takes the pool away from the cache and the sequence and closes the pages it held out:
    * no row moves, and the pages that were out are lost with their host copies.
    */
  private def unpool(): Unit =
    pooled.foreach { pages => backend.poolKv(held, None); pages.out.close() }
    pooled = None

  /** Whether the sequence, of which `written` positions are there, can reach `end`: within
    * the context and with memory for it, for which the cache is enlarged here where it has to
    * be; or, where neither is to be had, with room made by taking rows out behind the first
    * ones without a pool, and behind the pool by paging where there is one. Where that cannot
    * be done a sequence ends where its cache does; and where its cache was lost, what is
    * left of the sequence fails here. Asked before every pass, so that where a pool has pages
    * out, the pages the passes since the last choice scored highest come back first (`choose`).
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

  /** Bytes the backend has still to give before a sequence with `written` positions holds
    * `end`: whole pages, or a larger cache beside the one it has until its rows are moved.
    */
  def lacking(end: Long, written: Int): Long =
    val rows = (end - gone).min(context).toInt
    if paged then (Math.ceilDiv(rows, KvPages.BlockSize) - Math.ceilDiv(written - gone, KvPages.BlockSize)) * backend.kvCacheBytes(layout(KvPages.BlockSize))
    else if rows <= reserved then 0L
    else backend.kvCacheBytes(layout(rows))

  /** Takes out what is needed, and a quarter of what lies behind at the least, so that it
    * is not done for every token; never so much that a ring which has gone round would see
    * back past what is left. Where the sequence has a pool, or makes one now (`poolMade`),
    * the newest rows behind it are paged into its slots instead (`paging`) and nothing is
    * turned; without one, the first rows are turned on to stand before what is left, as they
    * would if the sequence had begun there.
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

  /** Makes a pool by itself where the cache is full and nothing was taken out yet, so that
    * what the sequence cannot hold is kept: of the pages between the first rows (a sixteenth
    * of the cache at the most: what else of the first prompt is looked at comes back as pages,
    * and a quarter, as a cut keeps, left the facts of a long document a pool too small to find
    * them in, `docs/performance.md`, "Pages that come back, at work") and the newest rows,
    * which keep a quarter of the cache, or what the pass needs and the widest ring sees where
    * that is more. Where not a
    * page, or too few for the pass, would be in it, or the pool cannot be made (no device
    * memory for its fingerprints), none is made and the sequence forgets, as without.
    */
  private def poolMade(rows: Long, used: Int): Boolean =
    // The first rows a pool keeps are fewer than a cut keeps: they are the pool's only if it
    // is made, and a sequence that forgets after all keeps what it kept before.
    val from = Math.min(head, reserved / SessionCache.PoolHead)
    val needed = rows - reserved
    val newest = Math.max(reserved / 4L, needed + wrapped(layout(reserved), used))
    val paged  = ((newest + KvPool.Rows - 1) / KvPool.Rows) * KvPool.Rows
    val pages  = Math.max(0L, (used - from - paged) / KvPool.Rows).toInt
    val incoming = ((needed + KvPool.Rows - 1) / KvPool.Rows).toInt
    pages > 0 && pages.toLong * KvPool.Rows >= needed &&
      (0 to (pages + incoming)).forall(p => blockBoundary(from + p * KvPool.Rows)) && {
        try { makePool(from, pages, used); true }
        catch
          case MemoryFault.Terminal(error) => throw error
          case error if usable && VerificationShortage.allocationFailed(error) && error.getSuppressed.isEmpty => false
      }

  /** The horizon, beyond what the model was trained for: where a pass that ends at `end`
    * would see the first rows or a page farther behind it than `trained`, the pages from the
    * first on that would be are let go, in every layer (`KvOut.letGo`): a slot that holds one
    * takes the out page worth most that is not, and the first rows are turned on by the pages
    * let go, to stand right before the oldest page that can still come back. There are always
    * enough such pages, for what the cache holds is no more than `trained`. Host pressure
    * may advance the same horizon earlier.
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

  /** The first page to keep within the host memory the pages out may take: where they take
    * more than `host`, an eighth more of the oldest pages that can still come
    * back are let go as beyond the horizon. A block store counts the blocks the pending
    * page-outs would reserve, including space left in its last block.
    */
  private def heldBack(pages: Paged, writes: Iterator[(Int, Int)] = Iterator.empty): Int =
    val kept = pages.out.kept
    val bytes = pages.out match
      case blocks: HostPageBlocks =>
        Option.when(writes.hasNext) {
          blocks.reservedAfter(writes.collect { case (l, slot) if !pages.out.out(l, pages.pool.page(l, slot)) => l })
        }
      case out => Option.when(!writes.hasNext)(out.hostBytes) // payload is charged after the cut
    if bytes.forall(_ <= host) then kept
    else
      val entered = pages.pool.pages + gone / KvPool.Rows
      kept + Math.max(1, (entered - kept) / 8)

  /** The choice between passes: where the passes since the last choice scored the pages,
    * their scores are added to what the pages were worth, and in every pooled layer the out
    * pages worth most come back into the slots of the pool pages worth least
    * (`PageWorth.swaps`), each slot's page written out first where it is not out yet. Each
    * layer has its own table, so a failure leaves every layer with whole pages where they are
    * recorded.
    */
  private def choose(): Unit = pooled.foreach { pages =>
    pages.out.scored().foreach { scored =>
      pages.worth.add(scored)
      for l <- 0 until pages.pool.layers if pages.pool.pooled(l) do
        chooseLayer(pages, l, PageWorth.Moves)
    }
  }

  /** The choice inside a pass while a prompt is read, for pooled layer `layer` before it
    * attends: what the pass's queries scored there (`KvOut.scored(layer)`) is added to what
    * the layer's pages were worth, and the out pages worth most come back into the slots of
    * the pool pages worth least while they are worth more, at most `PageWorth.MovesReading`.
    * Where the layer was not scored, nothing changes.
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
    * leaves first (written out where it is not out yet), before any slot is written over:
    * leaving changes nothing in the cache, so a failure there (no pinned memory left) leaves
    * the layer as it was.
    */
  private def swapped(pages: Paged, layer: Int, swaps: Seq[PageWorth.Swap]): Unit =
    for PageWorth.Swap(_, slot) <- swaps do pages.out.pageOut(held, layer, slot)
    for PageWorth.Swap(page, slot) <- swaps do pages.out.pageIn(held, layer, page, slot)

  private def pagesToCut(pool: KvPool, used: Int): Int =
    val rows = Math.max(0, used - pool.until - wrapped(layout(reserved), used))
    (1 to Math.min(rows / KvPool.Rows, pool.pages)).iterator.takeWhile(p => blockBoundary(pool.until + gone + p * KvPool.Rows)).size

  /** Pages `k` whole pages of the newest rows behind the pool out into the pool's slots, and
    * moves the rows behind them down: enough for the rows needed and a quarter of the newest
    * rows at the least, never more than the pool has slots, never so many that a ring which
    * has gone round would see back past what is left. In every pooled layer the `k` slots
    * that hold the pages worth least (`PageWorth.leaving`: the oldest where nothing was
    * scored) give them up to host memory (`KvOut.pageOut`), the oldest `k` pages of the
    * newest rows take their places (`KvOut.pageDown`), and the rows behind move down by `64k`
    * (`Backend.cutKv` at the pool's end), their positions moving with them (`gone`). No page
    * is taken where not even the rows needed would fit: the sequence ends, as without a pool.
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
      // If this cut alone cannot fit, every surviving page is resident. The arriving
      // pages replace the oldest k in each layer directly.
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

  /** How many rows behind the one it writes the widest ring of `now` sees, of the rings that
    * have gone round when `used` rows are written; none where no ring has.
    */
  private def wrapped(now: KvLayout, used: Int): Int =
    now.layers.iterator.filter(l => l.width > 0 && l.capacity < used).map(_.window - 1).maxOption.getOrElse(0)

  /** Twice the size where the device has memory for that, else half as much again,
    * a quarter, or what is needed now and a little more: never less than `SessionCache.Least`
    * further, so that a cache at the border of memory is not made anew for every token.
    * Where the cache is lost on the way, that is thrown on and not made up for: the memory
    * it had is gone, and so are the pages the pool held out.
    */
  private def enlarged(end: Long, written: Int, affordable: Option[KvLayout => Boolean], want: Long = 0L): Boolean =
    val sizes = SessionRoom.growthSizes(reserved, end, want, context, floor, SessionRoom.step(backend))
    // What is kept beside the cache grows first, while the old cache is still the smaller one: it is
    // smaller than the cache, so where the larger cache fits in the end, both of its copies fit now.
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

  /** What a sequence that cannot reach `end` is held to: the context, or the memory there is. */
  def reach(end: Long): Int = if end - gone > context then context else reserved

  /** Gives the memory back, and closes the pages the pool holds out. The cache is not used
    * again. Where it was lost, its memory was taken already, and there is nothing to give
    * back. Each step runs even where an earlier one fails.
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

/** The pool of a sequence that has pages out, as the layers of a pass see it: what its
  * queries score the pages with (`out`), and the choice of a layer's pages inside the pass,
  * from what the pass has scored in that layer, before the layer attends (`choose`).
  */
private[model] trait PoolPages[C, Q]:
  def out: KvOut[C, Q]
  /** Whether `layer` has a pool of pages: the others have nothing to choose. */
  def pools(layer: Int): Boolean
  def choose(layer: Int): Unit

private[scallama] object SessionCache:
  /** The ends of a prompt longer than what is held: `lead` first positions, then from `resume`. */
  final case class PromptEnds(lead: Int, resume: Int)

  def layout(config: ModelConfig, maxBatch: Int, maxPass: Int): Int => KvLayout =
    import config.*
    // A borrower may revisit the first chunk after its producer finished the whole pass.
    // Size the producer for every reader and all the rows that can have been written ahead.
    val borrowers = attention.iterator.flatMap(a => a.borrowed.map(_ -> a.window)).toSeq.groupMapReduce(_(0))(_(1))(Math.max)
    val cacheWidths = kvWidths.toIndexedSeq
    val cacheWindows = attention.indices.map { l =>
      // Decision heads revisit marked prefixes. Recurrent checkpoints have their own rewind rules: a looped model's
      // visits that see a window keep a ring, and a place it can go back to keeps what the ring held (`LayerMemory`).
      if !causal || decision.isDefined then ModelConfig.Unlimited
      else if memory.isDefined then looping.fold(ModelConfig.Unlimited)(_.windowOf(l))
      else Math.max(attention(l).window, borrowers.getOrElse(l, 0))
    }
    positions => KvLayout.windowed(positions, cacheWidths, cacheWindows)(l => if borrowers.contains(l) then maxPass else maxBatch)

  /** What a sequence keeps beside its cache that needs room for as many positions. */
  trait Beside:
    /** Whether it has, or gets now, room for `positions`. */
    def room(positions: Int): Boolean
    /** Gives its device memory back until `room` is asked for again. What belongs to the first `rows` rows is kept in
      * host memory, where there is room for it.
      */
    def stow(rows: Int): Unit
    def stowedBytes: Long
  object Alone extends Beside:
    def room(positions: Int): Boolean = true
    def stow(rows: Int): Unit = ()
    def stowedBytes: Long = 0L

  /** Positions a cache is enlarged by at the least. */
  val Least = 256

  /** Whether a sequence that goes on keeps what it cannot hold in a pool of pages out of the
    * card, where nothing else says (`EngineOptions.pagesOut`): it does, for with half a text
    * held it found two to three times the facts that forgetting found, near what the whole
    * text finds, at answers 10 to 40% slower than forgetting's once the context is full
    * (`docs/performance.md`, "Pages that come back, at work"). `--at-context-end forget`
    * forgets.
    */
  val PagesOut = true

  /** The first rows a pool keeps at the most, as a part of the cache: a sixteenth, as the
    * research note's experiment kept 128 of 2,048 (`research/context-paging.md`).
    * `SCALLAMA_PAGE_HEAD` sets another, for comparisons.
    */
  val PoolHead: Int = sys.env.get("SCALLAMA_PAGE_HEAD").flatMap(_.toIntOption).filter(_ > 0).getOrElse(16)

  /** The last rows of a prompt read in a pass of their own while pages are out (`passRoom`):
    * as many as score the pages inside a pass at the most (`KvOut.Choosing`), so that every
    * one of them chooses. `SCALLAMA_PAGE_TAIL` sets another (0: none), for comparisons.
    */
  val PromptTail: Int = sys.env.get("SCALLAMA_PAGE_TAIL").flatMap(_.toIntOption).filter(_ >= 0).getOrElse(16)

  /** The host memory the engine's pages out may take: a quarter of what's available, for
    * they lie in pinned memory, which the system cannot page out. `SCALLAMA_PAGE_HOST_MB` sets
    * another, for tests and comparisons.
    */
  def hostBytes: Long = sys.env.get("SCALLAMA_PAGE_HOST_MB").flatMap(_.toLongOption).filter(_ > 0).map(_ << 20)
    .getOrElse(HostMemory.available.getOrElse(java.lang.management.ManagementFactory.getPlatformMXBean(classOf[com.sun.management.OperatingSystemMXBean]).getFreeMemorySize) / 4)

  /** The most rows of a pass while pages are out, where the pages chosen inside it serve all
    * of its rows: none but what the pool leaves (`passRoom`) unless `SCALLAMA_PAGE_PASS` sets
    * one, for comparisons.
    */
  val PagingPass: Int = sys.env.get("SCALLAMA_PAGE_PASS").flatMap(_.toIntOption).filter(_ > 0).getOrElse(Int.MaxValue)

  /** Positions a cache has memory for at first, where a backend can enlarge it: the context
    * every sequence had before the engine chose one, so that a short conversation is what it
    * was. `SCALLAMA_FIRST_POSITIONS` sets another, for tests and comparisons.
    */
  private val asked = sys.env.get("SCALLAMA_FIRST_POSITIONS").flatMap(_.toIntOption).filter(_ > 0)
  def initial(rows: Int): Int = asked.getOrElse(rows)
  val First: Int = initial(4096)
  /** Initial cache size where experts borrow unused conversation memory (`Backend.expertsBorrow`). */
  val Small: Int = initial(512)
