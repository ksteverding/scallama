package scallama.backend

import scala.util.control.NonFatal

/** Host memory for sequences of a model with recurrent state (docs/design.md, "Parked
  * conversations"). Whole pages of their rows go out and come back as those of other models
  * do. Where the model has an indexer, a page holds the keys of its blocks too. In addition
  * to the pages, host memory holds states. A state holds what the layers remember at a
  * mark, together with the rows behind the last whole page that a sequence that continues
  * from there needs. A state lies in pages of the same size.
  *
  * Copies are queued behind the work the device was given. They are done when `finish`
  * returns. Until then, neither the pages nor the rows they go to are used for anything else.
  *
  * `C` is the backend's cache and `M` its memory.
  */
trait StateParking[C, M] extends KvParking[StateParking.Rows[C, M]]:
  /** How many pages the state kept at `position` takes. */
  def pages(position: Int): Int

  /** Copies `state` to `to`, in as many pages as the state kept at `position` takes. `state`
    * is what the layers of the sequence of `rows` remember at `position`.
    */
  def out(rows: StateParking.Rows[C, M], state: M, position: Int, to: IndexedSeq[Page]): Unit

  /** Copies what `out` wrote back into `state` and into the part of `rows` behind the last
    * whole page before `position`.
    */
  def in(rows: StateParking.Rows[C, M], state: M, position: Int, from: IndexedSeq[Page]): Unit

  def finish(): Unit

  /** Finishes the copies that are under way when `error` was thrown, before the pages and the
    * rows they go to are given up.
    */
  final def abandon(error: Throwable): Unit =
    try finish()
    catch case NonFatal(other) => if other ne error then error.addSuppressed(other)

  /** `pages` more pages will be asked for before long. A backend may take their memory while
    * the passes run. That work may hold up the passes for `share` of their time. The call
    * returns what it has taken since the last call. Any page it has not taken is asked for
    * by `allocate`.
    */
  def reservePages(pages: Int, share: Double): StateParking.ReservedPages[Page] = StateParking.ReservedPages(Nil, 0L)

  /** Stops the work that runs during the passes. */
  def close(): Unit = ()

object StateParking:
  /** Memory for pages that was reserved in advance, and the nanoseconds that took. */
  final case class ReservedPages[P](pages: Seq[P], nanos: Long)

  /** What a sequence holds at each position: its keys and values, and the keys of its indexer
    * where the model has one.
    */
  final case class Rows[C, M](cache: C, index: Option[M])

  /** What the sequences of a model hold: the width of the keys and values of each layer; for
    * the layers that remember, how many there are and what each keeps.
    *
    * @param blocks where the model has an indexer, the layers that have one and what it keeps
    */
  final case class Shape(widths: IndexedSeq[Int], remembering: Int, state: MemorySize, blocks: Option[Blocks])

  /** Keys of an indexer: for each of `layers`, a pooled key of `dim` floats per block of `rows` positions. */
  final case class Blocks(layers: Int, rows: Int, dim: Int)
