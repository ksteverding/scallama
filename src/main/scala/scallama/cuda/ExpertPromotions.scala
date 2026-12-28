package scallama.cuda

import scallama.backend.Closing
import java.util.concurrent.{CompletableFuture, Executors}
import scala.annotation.tailrec
import scala.util.{Failure, Success, Try}
import scala.util.control.NonFatal

/** The inference thread withdraws victims between passes and publishes only experts whose
  * copy has completed. The copy thread uses its pinned buffer and its nonblocking CUDA stream
  * until the copy completes. Decode can continue while a copy runs. After the last failure,
  * the inference thread drains the stream before returning expert slots to the pool.
  */
private[cuda] final class ExpertPromotions(tiers: Seq[ExpertTier], transfer: ExpertTransfer,
    report: String => Unit = Console.err.println) extends AutoCloseable:
  def this(driver: Driver, tiers: Seq[ExpertTier], rewriter: DownRewriter) = this(tiers, ExpertTransfer(driver, tiers.map(_.bytes).max, rewriter))
  import ExpertPromotions.*

  private val worker = Executors.newSingleThreadExecutor(Thread.ofPlatform().daemon().name("expert-promotion").factory())
  // An expert slot may take several token budgets to fill. At most one batch owns the stream.
  private var remaining = List.empty[Piece]
  private var flight = Option.empty[Flight]
  private var observed = Double.PositiveInfinity

  private var failures = 0
  private var credit = 0.0 // unspent decode bytes, including fractional grants
  private val minimum = tiers.map(_.bytes).min.min(4096L) // batch up to 4 KiB of small grants to amortize copy setup

  /** A link sample starts with the pinned buffer already prepared. A foreground miss must also
    * pay to assemble that buffer.
    */
  def measure(layers: Seq[DevExperts], to: DevPtr, probed: Long => Unit, clock: () => Long = System.nanoTime): Transfer =
    val samples = (0 to LinkSamples).map { i =>
      val set = layers(i * layers.size / (LinkSamples + 1))
      val expert = i * set.count / (LinkSamples + 1)
      set.load(expert)
      val start = clock()
      transfer.prepare(set, expert, 0L, set.slotBytes)
      val ready = clock()
      transfer.upload(to, set.slotBytes)
      val done = clock()
      probed(set.slotBytes)
      Transfer(set.slotBytes.toDouble / (done - ready).max(1L), set.slotBytes.toDouble / (done - start).max(1L))
    }
    Transfer(median(samples.tail.map(_.link)), median(samples.tail.map(_.foreground)))

  private def next(eligible: ExpertTier => Boolean): Option[Piece] =
    tiers.filter(eligible).flatMap(t => t.heat.candidate.map(m => Piece(t, m, t.at(m.slot), 0L, t.bytes)))
      .maxByOption(p => p.move.gain / p.tier.bytes).map { p =>
        p.tier.heat.withdraw(p.move)
        p
      }

  private def take(bytes: Long, eligible: ExpertTier => Boolean): List[Piece] =
    @tailrec def collect(left: Long, pieces: List[Piece]): List[Piece] =
      if left == 0 then pieces.reverse
      else remaining.headOption.orElse(next(eligible)) match
        case None => pieces.reverse
        case Some(p) =>
          val length = left.min(p.length)
          remaining = remaining.drop(1)
          if length < p.length then remaining = p.copy(offset = p.offset + length, length = p.length - length) :: remaining
          collect(left - length, p.copy(length = length) :: pieces)
    collect(bytes, Nil)

  private def failed(pieces: List[Piece], error: Throwable): Unit =
    failures += 1
    val action = if failures == Attempts then "stopping promotions for this placement" else "will retry"
    report(s"expert promotion failed ($failures/$Attempts), $action: ${scallama.Messages.text(error)}")
    remaining = pieces.map(_.again) ::: remaining
    if failures == Attempts then
      // Several pieces can belong to one expert slot. Return it only once, and only after the
      // failed copy can no longer write to it.
      val idle = Try(transfer.awaitIdle())
      idle.failed.foreach(e => report(s"could not drain the expert copy stream: ${scallama.Messages.text(e)}"))
      remaining.foreach(p => p.tier.heat.spoiled(p.move.fresh, p.move.slot, idle.isSuccess && p.tier.has(p.move.slot)))
      remaining = Nil

  /** Passes while a copy is already in flight earn no credit. Small grants accumulate until
    * there is a useful copy to submit. Wall time between passes never buys bytes.
    */
  def between(nanos: Long, rate: Double, eligible: ExpertTier => Boolean = _ => true)(account: (Long, Int) => Unit): Unit =
    arrived(account)
    if failures < Attempts && flight.isEmpty && nanos > 0 then
      credit += budget(nanos, rate.min(observed))
      if credit >= remaining.headOption.fold(minimum)(p => minimum.min(p.length)) then
        val pieces = take(credit.toLong, eligible)
        credit = 0
        if pieces.nonEmpty then
          try
            transfer.follow()
            val retry = failures > 0
            flight = Some(Flight(pieces, CompletableFuture.supplyAsync(() => send(pieces, retry), worker)))
          catch case NonFatal(error) => failed(pieces, error)

  /** Ends the copies into expert slots that are given back. It waits for the batch in progress
    * if it has one of them, and drops the pieces that were still to go there.
    */
  def leave(gone: (ExpertTier, Int) => Boolean)(account: (Long, Int) => Unit): Unit =
    def there(p: Piece) = gone(p.tier, p.move.slot)
    flight.filter(_.pieces.exists(there)).foreach(batch => Try(batch.done.join()))
    arrived(account)
    val (stopped, kept) = remaining.partition(there)
    remaining = kept
    stopped.foreach(p => p.tier.heat.abandon(p.move))

  private def arrived(account: (Long, Int) => Unit): Unit =
    flight.filter(_.done.isDone).foreach { batch =>
      flight = None
      Try(batch.done.join()) match
        case Failure(error) => failed(batch.pieces, error)
        case Success(receipt) =>
          failures = 0
          receipt.finished.foreach(p => p.tier.heat.publish(p.move))
          account(receipt.bytes, receipt.finished.size)
          observed = receipt.bytes.toDouble / receipt.nanos
    }

  private def send(pieces: List[Piece], retry: Boolean): Receipt =
    // A failed synchronization can report an earlier CUDA error. Make sure the stream is
    // idle before reusing the pinned source buffer of the failed batch.
    if retry then transfer.awaitIdle()
    val start = System.nanoTime()
    pieces.foreach { p =>
      val (set, e) = p.tier.members(p.move.fresh)
      transfer.copy(set, e, p.to, p.offset, p.length)
    }
    Receipt(pieces.map(_.length).sum, (System.nanoTime() - start).max(1L),
      pieces.filter(p => p.offset + p.length == p.tier.bytes))

  def close(): Unit =
    Closing.inOrder(worker.close, () => flight.filter(_.done.isDone).foreach { batch =>
      Try(batch.done.join()).failed.foreach(e => report(s"expert promotion failed at shutdown: ${scallama.Messages.text(e)}"))
    }, transfer.close)

private[cuda] object ExpertPromotions:
  final case class Transfer(link: Double, foreground: Double)
  // `to` is read on the engine thread: expert slots are lent and given back while a copy runs.
  private final case class Piece(tier: ExpertTier, move: ExpertHeat.Move, to: DevPtr, offset: Long, length: Long):
    /** What to send after a failure. After an expert's last piece, the card may already have
      * rewritten its down matrix (`RewrittenDown`); then the whole matrix must come as stored
      * once more.
      */
    def again: Piece =
      val (set, _) = tier.members(move.fresh)
      val from = if set.rewritten.isDefined && offset + length == tier.bytes then offset.min(set.downAt) else offset
      copy(offset = from, length = offset + length - from)
  private final case class Flight(pieces: List[Piece], done: CompletableFuture[Receipt])
  private final case class Receipt(bytes: Long, nanos: Long, finished: List[Piece])
  private val LinkSamples = 3 // samples taken after one warm transfer
  def median(values: Seq[Double]): Double = values.sorted.apply(values.size / 2)
  private val Attempts = 3
  val Share = 0.2
  def budget(nanos: Long, bytesPerNano: Double): Double = nanos * Share * bytesPerNano
