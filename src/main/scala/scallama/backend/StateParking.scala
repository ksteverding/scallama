package scallama.backend

/** Host memory for sequences of a model with recurrent state (docs/design.md, "Parked conversations"). Whole pages of
  * their rows go out and come back as those of other models do; where the model has an indexer, a page holds the
  * keys of its blocks too. Beside them go states: what the layers remember at a position, with what a
  * sequence that goes on from there needs of the rows behind the last whole page. A state lies in pages of the same size.
  *
  * Copies are queued behind the work the device was given: they are done when `finish` returns, and until then
  * neither the pages nor the rows they go to are used for anything else.
  *
  * `C` is the backend's cache and `M` its memory.
  */
trait StateParking[C, M] extends KvParking[StateParking.Rows[C, M]]:
  /** How many pages the state at `position` takes. */
  def pages(position: Int): Int

  /** Copies `state`, what the layers of the sequence of `rows` remember at `position`, to `to`, so many pages. */
  def out(rows: StateParking.Rows[C, M], state: M, position: Int, to: IndexedSeq[Page]): Unit

  /** Copies what `out` wrote into `state` and behind the last whole page before `position` of `rows`. */
  def in(rows: StateParking.Rows[C, M], state: M, position: Int, from: IndexedSeq[Page]): Unit

  def finish(): Unit

  /** Ends the copies that are under way when `error` was thrown, before the pages and the rows they go to are given up. */
  final def abandon(error: Throwable): Unit =
    try finish()
    catch case scala.util.control.NonFatal(other) => if other ne error then error.addSuppressed(other)

  /** So many pages more will be asked for before long. A backend may take their memory beside the passes, which that may hold up
    * for `share` of their time: what it has taken since the last call. What it has not is asked for by `allocate`.
    */
  def ahead(pages: Int, share: Double): StateParking.Ahead[Page] = StateParking.Ahead(Nil, 0L)

  /** Ends what works beside the passes. */
  def close(): Unit = ()

object StateParking:
  /** Memory for pages that was taken ahead, and the nanoseconds that took. */
  final case class Ahead[P](pages: Seq[P], nanos: Long)

  /** What a sequence holds by position: its keys and values, and the keys of its indexer where the model has one. */
  final case class Rows[C, M](cache: C, index: Option[M])

  /** What the sequences of a model hold: the width of the keys and values of each layer, and of the layers that remember
    * how many there are and what each keeps.
    *
    * @param blocks where the model has an indexer, the layers that have one and what it keeps
    */
  final case class Shape(widths: IndexedSeq[Int], remembering: Int, state: MemorySize, blocks: Option[Blocks])

  /** Keys of an indexer: in each of `layers` a raw key of `dim` floats a position and one a block of `rows` positions. */
  final case class Blocks(layers: Int, rows: Int, dim: Int)
