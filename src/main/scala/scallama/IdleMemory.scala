package scallama

import scallama.model.Transformer
import scala.collection.mutable

/** Gives experts the device memory of sequences that nobody continues, beside a partial expert
  * pool (docs/design.md, "Memory lent to experts"). A sequence that ended may go on with its next
  * turn or never, which nobody knows. So it keeps its memory until the experts have lost as much
  * time without it as giving it up costs: the copy to host memory and back, or reading the
  * sequence again where the host has no room for the copy or a copy does not pay. Then it costs at
  * most twice what the better choice would have cost, whichever that was.
  *
  * It goes to the store of parked conversations (`Parking`), a few pages after each pass, so that nobody's
  * tokens wait for the copy, and comes back from there into any slot. Where there is no such store, or it does not
  * take the sequence, a cache in one piece waits beside its slot. Pages that sequences share do not: they go
  * once the experts have lost the time it takes to read them again.
  *
  * @param shared whether the sequences share pages
  * @param parked the store of parked conversations, where there is one
  */
private[scallama] final class IdleMemory[M <: Transformer & Singleton](val model: M, shared: Boolean)(parked: Option[IdleMemory.Host[model.Session]] = None):
  import IdleMemory.{Host, Share}
  private val lost = mutable.Map.empty[Transformer#Session, Double] // nanoseconds, per idle sequence
  // Nanoseconds that copies to the store may take now.
  private var credit = 0.0

  /** A sequence whose memory is due. A copy of a page that was not timed yet is taken to last `copying` nanoseconds;
    * `copied` and `again` say whether experts have lost the time of a copy beside its slot, and that to read it again.
    */
  private final case class Leaving(session: model.Session, copying: Double, copied: Boolean, again: Boolean)

  /** After a pass of `rows` rows that took `nanos`; `rate` is how many of a prompt are read a second. */
  def passed(idle: collection.Seq[model.Session], rows: Int, nanos: Long, rate: Option[Double]): Unit =
    lost.filterInPlace((session, _) => idle.exists(_ eq session))
    val leaving = idle.toVector.flatMap(due(_, rows, rate))
    credit = if leaving.isEmpty then 0.0 else credit + nanos * Share
    for next <- leaving.headOption; store <- parked do park(next, store)

  /** Counts what the pass cost experts for want of `session`'s memory, and gives that up where it is due. However
    * many rows a pass has, more memory saves it no more than bringing its bytes of experts once.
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

  /** As many pages as the credit pays for go to the store, and after the last of them the sequence. */
  private def park(leaving: Leaving, store: Host[model.Session]): Unit =
    import leaving.*
    val pages = (credit / store.out(copying)).toInt
    if pages > 0 then
      credit = 0.0
      store.parkMore(session, pages) match
        case Some(0) =>
          session.truncate(0): Unit
          session.capacity.stow(): Unit
        case Some(_) => ()
        // The host has no memory for another page, or it does not pay: then it goes as where there is no store.
        case None => beside(leaving)

  /** Gives up the memory of a sequence without the store: its rows wait beside its slot, or are read again. */
  private def beside(leaving: Leaving): Unit =
    import leaving.*
    if !(copied && session.capacity.stow()) && again then session.truncate(0): Unit

private object IdleMemory:
  /** Where the pages of idle sequences wait on the host (`Parking.idle`). */
  trait Host[S]:
    /** Nanoseconds to copy a page out, where `copying` stands for a copy that was not timed yet. */
    def out(copying: Double): Double
    /** What it takes to copy the pages of `session` out and to bring them back, once; None where its pages do
      * not go there, or where that does not pay.
      */
    def wayBack(session: S, copying: Double): Option[Double]
    /** Copies up to `most` more pages of `session`, a state that takes several of them whole: how many are not there yet;
      * None where none was added.
      */
    def parkMore(session: S, most: Int): Option[Int]

  /** The part of the time of passes that copies of idle sequences may take, as uploads of experts do. */
  val Share = 0.05
