package scallama

import scallama.model.Transformer
import scala.collection.mutable

/** Gives the device memory of sequences that nobody continues to the experts, where the
  * expert pool is partial (docs/design.md, "Memory lent to experts"). A sequence that ended
  * may continue with its next turn or never, and nobody knows which. So the sequence keeps
  * its memory until the experts have lost as much time without that memory as giving it up
  * costs. Giving it up costs the copy to host memory and back, or reading the sequence again
  * where the host has no room for the copy or a copy does not pay. Then the cost is at most
  * twice the cost of the better choice, whichever that was.
  *
  * The memory goes to the store of parked conversations (`Parking`), a few pages after each
  * pass, so that no request's tokens wait for the copy, and comes back from there into any
  * slot. Where there is no such store, or the store does not take the sequence, a cache in one
  * piece waits next to its slot. Pages that sequences share do not go there. They are given up
  * once the experts have lost the time it takes to read them again.
  *
  * @param shared whether the sequences share pages
  * @param parked the store of parked conversations, where there is one
  */
private[scallama] final class IdleMemory[M <: Transformer & Singleton](val model: M, shared: Boolean)(parked: Option[IdleMemory.Host[model.Session]] = None):
  import IdleMemory.{Copying, Host, Share}
  private val lost = mutable.Map.empty[Transformer#Session, Double] // nanoseconds the experts lost, per idle sequence
  // Nanoseconds that copies to the store may take now.
  private var credit = 0.0

  /** A sequence whose memory is due. A page copy that has not been timed yet is taken to last
    * `copying` nanoseconds. `copied` says whether the experts have lost the time of a copy
    * next to its slot. `again` says whether they have lost the time to read the sequence again.
    */
  private final case class Leaving(session: model.Session, copying: Double, copied: Boolean, again: Boolean)

  /** Called after a pass of `rows` rows that took `nanos`. `rate` is how many inputs of a
    * prompt are read in a second.
    */
  def passed(idle: collection.Seq[model.Session], rows: Int, nanos: Long, rate: Option[Double]): Unit =
    lost.filterInPlace((session, _) => idle.exists(_ eq session))
    val leaving = idle.toVector.flatMap(due(_, rows, rate))
    credit = if leaving.isEmpty then 0.0 else credit + nanos * Share
    for next <- leaving.headOption; store <- parked do park(next, store)

  /** Counts what the pass cost the experts for want of `session`'s memory. It gives that
    * memory up where it is due. However many rows a pass has, more memory saves the pass no
    * more time than bringing its bytes of experts once.
    */
  private def due(session: model.Session, rows: Int, rate: Option[Double]): Option[Leaving] =
    val held = if shared then session.position else session.reservedPositions
    val bytes = model.cacheBytes(held)
    (if held > 0 then model.backend.lendingWorth(bytes) else None).flatMap { worth =>
      def copying(positions: Int): Double = model.cacheBytes(positions) * worth.perByte
      val waited = lost.getOrElse(session, 0.0) + (rows * worth.savedPerRow).min(bytes * worth.perByte)
      lost(session) = waited
      if waited == 0 then None
      else
        val page = copying(ParkedStore.Rows)
        val leaving = Leaving(session, page, copied = waited >= 2 * copying(session.position), again = rate.exists(r => waited >= session.position / r * 1e9))
        parked.flatMap(_.wayBack(session, page)) match
          case Some(way) => Option.when(waited >= way)(leaving)
          case None =>
            beside(leaving)
            None
    }

  /** Sends as many pages to the store as the credit pays for. Once the last of them is
    * there, the sequence gives up its device memory.
    */
  private def park(leaving: Leaving, store: Host[model.Session]): Unit =
    import leaving.*
    val pages = (credit / store.out(copying)).toInt
    if pages > 0 then
      credit = 0.0
      store.parkMore(session, pages) match
        case Copying.Whole =>
          session.truncate(0): Unit
          session.capacity.stow(): Unit
        case Copying.Partly => ()
        // The host has no memory for another page, or parking does not pay. Then the sequence
        // goes the same way as when there is no store.
        case Copying.Stuck => beside(leaving)

  /** Gives up the memory of a sequence without the store. Its rows wait next to its slot,
    * or they are read again.
    */
  private def beside(leaving: Leaving): Unit =
    import leaving.*
    if !(copied && session.capacity.stow()) && again then session.truncate(0): Unit

private object IdleMemory:
  /** Where the pages of idle sequences wait in host memory (`Parking.idle`). */
  trait Host[S]:
    /** Nanoseconds to copy one page out. `copying` stands for the time of a copy that has not
      * been timed yet.
      */
    def out(copying: Double): Double
    /** What it takes to copy the pages of `session` out and to bring them back once. It is
      * None where the pages do not go there, or where that does not pay.
      */
    def wayBack(session: S, copying: Double): Option[Double]
    /** Copies up to `most` more pages of `session`. A state takes several pages whole. */
    def parkMore(session: S, most: Int): Copying

  /** How far the copy of a sequence is: all its pages are there, some were added and others
    * are lacking, or some are lacking and none was added.
    */
  enum Copying:
    case Whole, Partly, Stuck

  /** The share of the time of passes that copies of idle sequences may take, as uploads of experts do. */
  val Share = 0.05
