package scallama.backend

/** The pages of a sequence's cache between its first rows and its newest ones, in any order
  * (docs/design.md, "Pages that come back"). Rows `from until until` of every pooled layer
  * (`KvLayout.pooled`) are `pages` slots of `KvPool.Rows` rows each, and each such layer has
  * its own table: slot `j` holds the page `page(l, j)`, page `p` being the `p`-th page behind
  * the first rows in the order the sequence wrote them. A key is stored turned by its
  * position, so attention does not care which slot a page is in; every row of the pool is
  * older than every query, which therefore sees all of it. The tables belong to the sequence
  * whose cache this is; they change only when a backend has moved a page's rows (`place`).
  */
final class KvPool private (val from: Int, val pages: Int, tables: IArray[Array[Int]]):
  import KvPool.*
  require(from >= 0 && pages > 0, s"a pool of $pages pages from row $from")
  // The table arrays are the pool's own mutable state: an entry changes only in `place`, when
  // the backend that owns this pool has moved a page's rows into another slot.
  def until: Int = endOf(from, pages)
  def layers: Int = tables.length
  def pooled(layer: Int): Boolean = tables(layer).nonEmpty
  def page(layer: Int, slot: Int): Int =
    require(pooled(layer) && 0 <= slot && slot < pages)
    tables(layer)(slot)

  def slotOf(layer: Int, page: Int): Option[Int] =
    val found = tables(layer).indexOf(page)
    if found < 0 then None else Some(found)

  def rows(slot: Int): Range =
    require(0 <= slot && slot < pages)
    val first = from + slot * Rows
    first.until(first + Rows)

  /** Requires that `place(layer, slot, page)` may be done: a page is in at most one slot of
    * a layer, and the slot it is in already may keep it. Asked before a slot is written over,
    * so that a refusal leaves the slot and the table in step.
    */
  def placeable(layer: Int, slot: Int, page: Int): Unit =
    require(pooled(layer) && 0 <= slot && slot < pages && page >= 0)
    slotOf(layer, page).foreach(holding => require(holding == slot, s"page $page is already in slot $holding"))

  def place(layer: Int, slot: Int, page: Int): Unit =
    placeable(layer, slot, page)
    tables(layer)(slot) = page

  def inPlace: Boolean = tables.forall(table => table.indices.forall(slot => table(slot) == slot))

  /** Whether this pool is one `layout` could hold: a table for every layer of it, within its
    * rows, pooling the layers it pools.
    */
  def fits(layout: KvLayout): Boolean =
    layers == layout.layers.length && until <= layout.positions &&
      layout.layers.indices.forall(l => pooled(l) == layout.pooled(l))

object KvPool:
  val Rows: Int = KvPages.BlockSize
  private def endOf(from: Int, pages: Int): Int = Math.addExact(from, Math.multiplyExact(pages, Rows))

  /** A pool of `pages` slots from row `from` in each layer that `layout` pools, each slot
    * holding the page that was written there.
    */
  def inPlace(layout: KvLayout, from: Int, pages: Int): KvPool =
    require(layout.layers.indices.exists(layout.pooled),
      "a pool needs a layer that holds keys of its own and has no window")
    require(endOf(from, pages) <= layout.positions,
      "the pool reaches past the end of the cache")
    KvPool(from, pages, IArray.tabulate(layout.layers.length)(l =>
      if layout.pooled(l) then Array.range(0, pages) else Array.emptyIntArray))
