package scallama.cuda

import scallama.backend.Closing
import java.lang.foreign.MemorySegment
import java.util.concurrent.Executors
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger, AtomicLongArray, AtomicReference}
import java.util.concurrent.locks.ReentrantLock
import scala.annotation.{nowarn, tailrec}

/** Experts on their way from the mapped file to the card, piece by piece. Helper threads
  * gather the pieces into a ring of pinned memory. The calling thread gives the ready pieces
  * to the link, in order. Gathering an expert takes about as long as copying it, so doing one
  * and then the other would leave the link idle half of the time. The caller gathers a
  * piece that no helper has begun, so it never waits for a thread to wake up. Callers take
  * turns. An expert that already has a copy in pinned memory (`PinnedExperts`) needs no gathering.
  *
  * @param pinned the memory of the ring, which this closes
  */
private[cuda] final class ExpertUploads(pinned: ExpertCache.PinnedBuffer, link: ExpertUploads.Link) extends AutoCloseable:
  import ExpertUploads.*

  private val helpers = (Runtime.getRuntime.availableProcessors() / 2).max(1).min(Helpers)
  private val threads = Executors.newFixedThreadPool(helpers, Thread.ofPlatform().daemon().name("expert-gather-", 0).factory())

  private val turn = ReentrantLock(true)
  // A failed finish can leave the ring in use. The next caller waits before writing it.
  private val pending = AtomicBoolean()

  private def finish(): Unit =
    link.finish()
    pending.set(false)

  /** Returns when every expert is on the card. A failure leaves the destinations undefined. */
  def send(experts: Seq[Item]): Unit =
    turn.lock()
    try
      if pending.getAndSet(true) then link.finish()
      Closing.inOrder(() => sending(experts), finish)
    finally turn.unlock()

  // Experts that are already in pinned memory go straight from there. They all go
  // before the first expert that has to be gathered.
  private def sending(experts: Seq[Item]): Unit =
    val straight = experts.map(item => item -> item.set.pieces(item.expert))
    for case (item, Some(pieces)) <- straight do
      pieces.foreach(piece => link.copy(item.to + piece.at, piece.data))
      link.arrived(item)
    val pieces = for
      case (item, None) <- straight
      at <- 0L until item.set.sentBytes by PieceBytes
    yield Piece(item, at, PieceBytes.min(item.set.sentBytes - at))
    if pieces.nonEmpty then Batch(pieces.toArray, pinned(Slots * PieceBytes)).run()

  private final class Batch(pieces: Array[Piece], ring: MemorySegment):
    private val claimed = AtomicInteger()  // pieces that someone gathers or has gathered
    private val free    = AtomicInteger()  // pieces that have left the ring or whose replacements must be skipped
    private val ready   = AtomicLongArray(Slots)
    private val failure = AtomicReference(Option.empty[Throwable])

    private def place(i: Int): MemorySegment = ring.asSlice(i % Slots * PieceBytes, pieces(i).bytes)

    @nowarn("msg=Catching Throwable") // The caller rethrows it.
    private def attempt(work: => Unit): Unit = if failure.get().isEmpty then
      try work
      catch case error: Throwable => failure.compareAndSet(None, Some(error)): Unit

    private def gather(i: Int): Unit =
      attempt(pieces(i).item.set.copyTo(pieces(i).item.expert, pieces(i).at, place(i)))
      ready.set(i % Slots, i + 1L)

    @tailrec private def help(): Unit =
      val i = claimed.getAndIncrement()
      if i < pieces.length then
        await(i - free.get() < Slots)
        gather(i)
        help()

    def run(): Unit =
      // A decode pass has few experts, and it runs while the processor's worker team needs the cores.
      (0 until (if pieces.length <= Slots then 1 else helpers).min(pieces.length - 1)).foreach(_ => threads.execute(() => help()))
      // A failed mark or wait is recorded before free advances. The helpers then skip
      // their writes but still signal ready, so the caller can wait for every piece.
      scallama.loop(pieces.length) { i =>
        if i >= Queued then
          attempt(link.settle((i - Queued) % Slots))
          free.set(i - Queued + 1)
        if claimed.compareAndSet(i, i + 1) then gather(i)
        await(ready.get(i % Slots) == i + 1L)
        attempt {
          link.copy(pieces(i).item.to + pieces(i).at, place(i))
          if pieces(i).last then link.arrived(pieces(i).item)
          link.mark(i % Slots)
        }
      }
      failure.get().foreach(throw _)

  def close(): Unit = Closing.inOrder(threads.close, link.close, pinned.close)

private[cuda] object ExpertUploads:
  /** Used for waits that finish within microseconds: a thread that sleeps would wake up later than that. */
  @tailrec private def await(done: => Boolean): Unit = if !done then
    Thread.onSpinWait()
    await(done)

  /** Copies that are issued one after another and waited for with `mark`. */
  trait Link extends AutoCloseable:
    def copy(to: DevPtr, from: MemorySegment): Unit
    /** Called after the last copy of an expert, for what the card still has to do to its expert slot. */
    def arrived(item: Item): Unit
    def mark(at: Int): Unit
    def settle(at: Int): Unit
    def finish(): Unit

  object Link:
    /** A stream of its own, made with the first copy. A copy does not wait for the products
      * that the card is working on. Those products read no expert slot that is written: the
      * layers before are done when a layer's choices are here.
      */
    def beside(driver: Driver, rewriter: DownRewriter): Link = new Link:
      private val made = AtomicReference(Option.empty[driver.CopyStream])
      private def stream: driver.CopyStream = made.get().getOrElse {
        val fresh = driver.copyStream(Slots)
        made.set(Some(fresh))
        fresh
      }
      // Not predicted: a pass that lacks experts has read its choices from the card.
      def copy(to: DevPtr, from: MemorySegment): Unit = stream.upload(to, from, independent = true)
      def arrived(item: Item): Unit = rewriter.arrived(DownRewriter.Streams.Uploads, stream)(item.set, item.expert, item.to)
      def mark(at: Int): Unit = stream.mark(at)
      def settle(at: Int): Unit = stream.settle(at)
      def finish(): Unit = made.get().foreach(_.finish())
      def close(): Unit = made.get().foreach(_.close())

    /** Copies that are done when they return. */
    def direct(put: (DevPtr, MemorySegment) => Unit): Link = new Link:
      def copy(to: DevPtr, from: MemorySegment): Unit = put(to, from)
      def arrived(item: Item): Unit = ()
      def mark(at: Int): Unit = ()
      def settle(at: Int): Unit = ()
      def finish(): Unit = ()
      def close(): Unit = ()

  /** An expert and where it goes. */
  final case class Item(set: DevExperts, expert: Int, to: DevPtr)
  private final case class Piece(item: Item, at: Long, bytes: Long):
    def last: Boolean = at + bytes == item.set.sentBytes

  /** A piece keeps the link busy for 20 to 40 µs, several times what it costs to give the link a copy. */
  private[cuda] val PieceBytes = 512L << 10
  private[cuda] val Slots = 12
  private val Queued = 4 // copies already queued on the link before a piece, so the link never waits for the next one
  private val Helpers = 4
