package scallama.model

import scallama.backend.KvPool

/** What the pages of each pooled layer of one sequence are worth to its queries, and which
  * pages are in its pool by that (docs/design.md, "Pages that come back"). The scores of the
  * passes since the last choice (`KvOut.scored`) are added to what came before, halved at
  * every choice, so that the passes just past weigh most; a page scored for the first time
  * counts as if it had been scored so at every pass before, so that a page that has just
  * entered the pool is not the first to leave it for having been scored once.
  *
  * The choice is by layer: the out pages worth most come back into the slots of the pool
  * pages worth least, as long as they are worth more, at most `PageWorth.Moves` a layer
  * between two passes; and when the pool takes the oldest pages of the newest rows, the
  * pages worth least leave it, the oldest first among equals and where nothing was scored
  * yet (the order the first step forgets in).
  */
private[model] final class PageWorth(layers: Int):
  import PageWorth.*

  // What every page of every layer is worth, by page number, NaN where it was never scored:
  // the arrays change at every choice (`add`) and grow as more pages are scored.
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
    * number, the layer's worth halved first: the choice of one layer inside a pass.
    */
  def add(layer: Int, now: Array[Float]): Unit =
    val all = if worth(layer).length >= now.length then worth(layer) else worth(layer).padTo(now.length, Double.NaN)
    scallama.loop(now.length) { page =>
      all(page) = if all(page).isNaN then now(page) / (1.0 - Decay) else Decay * all(page) + now(page)
    }
    worth(layer) = all

  /** The pages of `layer` to bring back and the slots to bring them into, at most
    * `most`: of the pages `kept until pages` that are not in `pool` and are `out`, the ones
    * worth most, each into the slot of the pool page worth least, as long as it is worth more.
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

  /** The `k` slots of `layer` whose pages are worth least, the oldest first among equals. */
  def leaving(pool: KvPool, layer: Int, k: Int): Seq[Int] =
    first(k, 0 until pool.pages) { (a, b) =>
      val (pa, pb) = (pool.page(layer, a), pool.page(layer, b))
      val (wa, wb) = (this(layer, pa), this(layer, pb))
      wa < wb || wa == wb && pa < pb
    }

  /** The first `k` of `items` in the order `before` (strict and total): what sorting them
    * and taking `k` gives, without sorting them all, as every token of an answer chooses.
    */
  private def first(k: Int, items: IndexedSeq[Int])(before: (Int, Int) => Boolean): Seq[Int] =
    items.foldLeft(Vector.empty[Int]) { (best, item) =>
      if best.length >= k && (k == 0 || !before(item, best.last)) then best
      else
        val at = best.indexWhere(before(item, _))
        (if at < 0 then best :+ item else best.patch(at, Seq(item), 0)).take(k)
    }

private[model] object PageWorth:
  /** What a page's worth keeps of itself at every choice: nothing, so that the queries of the
    * latest pass alone choose. The research note's experiment kept the half
    * (`research/context-paging.md`); at work it found 6 and 4 of the facts of the research
    * task where nothing kept found 8 and 6 (qwen3:1.7b, a quarter of the text held:
    * `docs/performance.md`, "Pages that come back, at work"). `SCALLAMA_PAGE_DECAY` sets
    * another, for comparisons.
    */
  val Decay: Double = sys.env.get("SCALLAMA_PAGE_DECAY").flatMap(_.toDoubleOption).filter(d => d >= 0 && d < 1).getOrElse(0.0)

  /** The most pages a layer brings back between two passes: each is a copy from host memory
    * to the card, a 64th of a context's rows, and a choice that wavers between two pages
    * should not cost a pass more than a few. A stated default, to be measured in step (5);
    * `SCALLAMA_PAGE_MOVES` sets another, for comparisons.
    */
  val Moves: Int = sys.env.get("SCALLAMA_PAGE_MOVES").flatMap(_.toIntOption).filter(_ > 0).getOrElse(4)

  /** The most pages a layer brings back inside a pass while a prompt is read, before the
    * layer attends: the pass is long, and its rows may look elsewhere than the passes before
    * did, but a page is still a copy from host memory, a quarter of a megabyte a layer for
    * eight key heads of 128. A stated default, to be measured in step (5);
    * `SCALLAMA_PAGE_MOVES_READING` sets another, for comparisons.
    */
  val MovesReading: Int = sys.env.get("SCALLAMA_PAGE_MOVES_READING").flatMap(_.toIntOption).filter(_ > 0).getOrElse(16)

  /** Page `page` comes back into slot `slot`, whose page leaves. */
  final case class Swap(page: Int, slot: Int)
