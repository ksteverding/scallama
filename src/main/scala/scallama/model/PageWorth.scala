package scallama.model

import scallama.backend.KvPool

/** What the pages of each pooled layer of one sequence are worth to its queries. It also
  * chooses which pages are in the pool from those scores (docs/design.md, "Pages that come
  * back"). The scores from the passes since the last choice (`KvOut.scored`) are added to
  * the part of the earlier worth that is kept (`PageWorth.Decay`: nothing by default), so that
  * the latest passes weigh most. A page scored for the first time counts as if it had received the same
  * score at every pass before. Then a page that has just entered the pool is not the first to
  * leave it because it was scored once.
  *
  * The choice is made for each layer. The out pages worth most come back into the slots of
  * the pool pages worth least, as long as the out page is worth more. At most
  * `PageWorth.Moves` pages per layer move between two passes. When the pool takes the oldest
  * pages of the newest rows, the pages worth least leave it. Among pages worth the same, the
  * oldest page leaves first, including pages that have not been scored yet (the order the
  * first step forgets in).
  */
private[model] final class PageWorth(layers: Int):
  import PageWorth.*

  // The worth of every page of every layer, by page number, with NaN where it was never scored.
  // The arrays change at every choice (`add`) and grow as more pages are scored.
  private val worth = Array.fill(layers)(Array.emptyDoubleArray)

  /** What page `page` of `layer` is worth so far: 0 where it was never scored. */
  def apply(layer: Int, page: Int): Double =
    val all = worth(layer)
    if page < all.length && !all(page).isNaN then all(page) else 0.0

  /** Adds what the passes since the last choice gave each page, by layer and page number. */
  def add(scored: IArray[Array[Float]]): Unit =
    require(scored.length == layers, s"scores of $layers layers")
    for (now, l) <- scored.zipWithIndex if now.nonEmpty do add(l, now)

  /** Adds what the queries since that layer's last choice gave each page of `layer`, by page
    * number. Of the layer's earlier worth, the share `Decay` is kept. This is for the choice
    * of one layer inside a pass.
    */
  def add(layer: Int, now: Array[Float]): Unit =
    val all = if worth(layer).length >= now.length then worth(layer) else worth(layer).padTo(now.length, Double.NaN)
    scallama.loop(now.length) { page =>
      all(page) = if all(page).isNaN then now(page) / (1.0 - Decay) else Decay * all(page) + now(page)
    }
    worth(layer) = all

  /** Returns the pages of `layer` to bring back and the slots to bring them into, at most
    * `most`. It considers pages `kept until pages` that are not in `pool` and for which `out`
    * is true. It takes the ones worth most, each into the slot of the pool page worth least,
    * as long as the incoming page is worth more.
    */
  def swaps(pool: KvPool, layer: Int, pages: Int, out: Int => Boolean, most: Int = Moves, kept: Int = 0): Seq[Swap] =
    val active = kept until pages
    val inPool = new Array[Boolean](active.length)
    scallama.loop(pool.pages) { slot =>
      val page = pool.page(layer, slot)
      if active.contains(page) then inPool(page - kept) = true
    }
    val coming = first(most, active.filter(page => !inPool(page - kept) && out(page))) { (a, b) =>
      val (wa, wb) = (this(layer, a), this(layer, b))
      wa > wb || wa == wb && a < b
    }
    leaving(pool, layer, most).zip(coming).takeWhile((slot, page) => this(layer, page) > this(layer, pool.page(layer, slot)))
      .map((slot, page) => Swap(page, slot))

  /** The `k` slots of `layer` whose pages are worth least, with the oldest page first when
    * worths are equal.
    */
  def leaving(pool: KvPool, layer: Int, k: Int): Seq[Int] =
    first(k, 0 until pool.pages) { (a, b) =>
      val (pa, pb) = (pool.page(layer, a), pool.page(layer, b))
      val (wa, wb) = (this(layer, pa), this(layer, pb))
      wa < wb || wa == wb && pa < pb
    }

  /** Returns the first `k` of `items` in the order `before` (strict and total). It gives the
    * same result as sorting them and taking `k`, without sorting them all, because every
    * token of an answer chooses.
    */
  private def first(k: Int, items: IndexedSeq[Int])(before: (Int, Int) => Boolean): Seq[Int] =
    items.foldLeft(Vector.empty[Int]) { (best, item) =>
      if best.length >= k && (k == 0 || !before(item, best.last)) then best
      else
        val at = best.indexWhere(before(item, _))
        (if at < 0 then best :+ item else best.patch(at, Seq(item), 0)).take(k)
    }

private[model] object PageWorth:
  /** This value sets how much of a page's worth is kept at every choice. It is nothing by
    * default, so that the queries of the latest pass alone choose. The research note's
    * experiment kept half (`research/context-paging.md`). While serving, keeping half found 6
    * and 4 of the facts of the research task. Keeping nothing found 8 and 6 (qwen3:1.7b, a
    * quarter of the text held: `docs/performance.md`, "Pages that come back, at work").
    * `SCALLAMA_PAGE_DECAY` sets another value, for comparisons.
    */
  val Decay: Double = sys.env.get("SCALLAMA_PAGE_DECAY").flatMap(_.toDoubleOption).filter(d => d >= 0 && d < 1).getOrElse(0.0)

  /** The most pages a layer brings back between two passes. Each page is a copy from host
    * memory to the card and a 64th of a context's rows. A choice that wavers between two pages
    * should not cost a pass more than a few copies. This is a stated default, to be measured
    * in step (5). `SCALLAMA_PAGE_MOVES` sets another value, for comparisons.
    */
  val Moves: Int = sys.env.get("SCALLAMA_PAGE_MOVES").flatMap(_.toIntOption).filter(_ > 0).getOrElse(4)

  /** The most pages a layer brings back inside a pass while a prompt is read, before the
    * layer attends. The pass is long, and its rows may look elsewhere than the passes before
    * did. A page is still a copy from host memory, a quarter of a megabyte a layer for eight
    * key heads of 128. This is a stated default, to be measured in step (5).
    * `SCALLAMA_PAGE_MOVES_READING` sets another value, for comparisons.
    */
  val MovesReading: Int = sys.env.get("SCALLAMA_PAGE_MOVES_READING").flatMap(_.toIntOption).filter(_ > 0).getOrElse(16)

  /** Page `page` comes back into slot `slot`, whose page leaves. */
  final case class Swap(page: Int, slot: Int)
