package scallama.cuda

import java.lang.foreign.MemorySegment
import java.util.concurrent.atomic.{AtomicBoolean, AtomicLong, AtomicReference}
import scala.annotation.tailrec
import scala.collection.mutable
import scala.util.control.NonFatal
import scallama.backend.{Closing, HostMemory}

/** A partial pool's layers in pinned host memory, from which the link takes an expert at its
  * full rate without a processor's help. Out of the mapped file it has to be gathered first,
  * which moves every byte through the host's memory twice more, while the processor computes
  * the experts that do not come. Down matrices that the card cannot take as the file has them
  * (`RewrittenDown`) are written once and kept so: writing one takes many times what its copy
  * to the card does.
  *
  * Where the device can read locked pages of a mapped file, those of the experts are locked,
  * which takes a moment and no memory. Elsewhere the experts are copied. A thread does this
  * once the engine is ready, layer by layer: a start does not wait for it, and a layer is
  * served from the file until its turn. It ends where the host has no more memory to spare or
  * refuses to pin more: the other layers stay as they are, as fast as without it.
  */
private[cuda] final class PinnedExperts(layers: Seq[DevExperts], host: PinnedExperts.Host, workers: Int = PinnedExperts.writers,
    report: String => Unit = Console.err.println) extends AutoCloseable:
  import PinnedExperts.*
  private val stopped = AtomicBoolean(false)
  private val done    = AtomicBoolean(false)
  // The thread's until it has ended.
  private val held   = mutable.ArrayBuffer.empty[MemorySegment]
  private val locked = mutable.ArrayBuffer.empty[MemorySegment]

  // When a pass was last begun: `finished` is asked at each.
  private val asked = AtomicLong(System.nanoTime() - Lately)

  /** The driver does nothing else while it pins, which takes as long as a few tokens. Beside passes
    * the thread rests after each piece, so that most of them go on as they would.
    */
  private def take(bytes: Long): MemorySegment =
    val start   = System.nanoTime()
    val segment = host.allocate(bytes)
    held += segment
    val end = System.nanoTime()
    if end - asked.get() < Lately then Thread.sleep(java.time.Duration.ofNanos(Rest * (end - start)))
    segment

  /** Writes the down matrices of layers that need it; `freed` bytes of the files are read no more. */
  @tailrec private def write(rest: List[DevExperts], freed: Long): Long = rest match
    case set :: after if !stopped.get() && host.spare(set.writtenBytes, freed + set.storedDownBytes) =>
      set.write(take(set.writtenBytes), team, stopped.get())
      write(after, freed + set.storedDownBytes)
    case _ => freed

  private def team(work: () => Unit): Unit =
    val failure = AtomicReference(Option.empty[Throwable])
    def watched(): Unit =
      try work()
      catch case NonFatal(error) => failure.compareAndSet(None, Some(error)): Unit
    (0 until workers).map(i => Thread.ofPlatform().daemon().name(s"expert-writer-$i").start(() => watched())).foreach(_.join())
    failure.get().foreach(throw _)

  private def bytes(set: DevExperts) = set.direct.map(_.data.byteSize()).sum

  /** Locks the files' pages of as many layers as the host can do without, all of these or none. */
  private def lock(freed: Long): Seq[DevExperts] =
    val sums    = layers.scanLeft(0L)(_ + bytes(_)).tail
    val fitting = layers.zip(sums).takeWhile((_, sum) => host.spare(sum, freed + sum)).map(_(0))
    val ranges  = pages(fitting.flatMap(_.direct).map(_.data).filter(_.isMapped))
    val all = ranges.nonEmpty && ranges.forall { range =>
      val done = host.lock(range)
      if done then locked += range
      done
    }
    if all then fitting
    else
      locked.foreach(host.unlock)
      locked.clear()
      Nil

  @tailrec private def copy(rest: List[DevExperts], freed: Long): Unit = rest match
    case set :: after if !stopped.get() && host.spare(bytes(set), freed + bytes(set)) =>
      set.pin(data => take(data.byteSize()).copyFrom(data))
      copy(after, freed + bytes(set))
    case _ => ()

  private val thread = Thread.ofPlatform().daemon().name("expert-pinning").start { () =>
    val start = System.nanoTime()
    val unwritten = layers.count(_.rewrites)
    // A driver that pins no more than so much, as WSL2's does, is no fault: the rest stays in the file,
    // as it does after any other failure.
    val refused =
      try
        val freed = write(layers.filter(_.rewrites).toList, 0L)
        val here  = lock(freed)
        here.foreach(_.pin(data => if data.isMapped then data else take(data.byteSize()).copyFrom(data)))
        if here.isEmpty then copy(layers.toList, freed)
        None
      catch case NonFatal(error) => Some(scallama.Messages.text(error))
    host.reading(Some(layers.filter(_.isPinned).map(bytes).sum).filter(_ > 0))
    val (copied, pages) = (held.map(_.byteSize()).sum, locked.map(_.byteSize()).sum)
    if !stopped.get() then
      val left   = layers.count(!_.isPinned)
      val reason = refused.getOrElse("the host keeps the rest of its memory for the model's files and other programs, or the card its own")
      report(f"experts: ${(copied + pages) / 1e9}%.1f GB of host memory locked for uploads (${pages / 1e9}%.1f GB of it the file's own pages), " +
        f"${(System.nanoTime() - start) / 1e9}%.1f s" + (if left == 0 then "" else s"; $left of ${layers.size} layers are gathered from the file: $reason"))
    done.set((layers.exists(_.isPinned) || layers.count(_.rewrites) < unwritten) && !stopped.get())
  }

  /** Whether it has ended since this was asked last: experts arrive sooner now. Asked at every pass. */
  def finished(): Boolean =
    asked.set(System.nanoTime())
    done.getAndSet(false)

  /** The most that the driver takes on the card for all of this. */
  def cardBytes: Long = PinnedExperts.cardBytes(layers.map(set => set.storedBytes + set.writtenBytes).sum)

  /** Waits for the layer at hand. No copy to the card may be under way. */
  def close(): Unit =
    stopped.set(true)
    thread.join()
    host.reading(None)
    Closing.inOrder((locked.toSeq.map(range => () => host.unlock(range)) ++ held.toSeq.map(segment => () => host.release(segment)))*)

private[cuda] object PinnedExperts:
  /** @param files bytes of the model's files, `onCard` of its experts on the card */
  def of(layers: Seq[DevExperts], driver: Driver, files: Long, onCard: Long): PinnedExperts =
    new PinnedExperts(layers, Host(driver, Read(files, layers.map(_.storedBytes).sum, onCard)))

  private val Lately = 1_000_000_000L // nanoseconds within which passes are taken to go on
  private val Rest   = 4L             // times what pinning a piece took

  /** Half of the processors, so that requests that come meanwhile are served. */
  private def writers: Int = (Runtime.getRuntime.availableProcessors() / 2).max(1)

  /** What a model reads of its files while it serves: all but the experts that are on the card,
    * and of those that are pinned nothing either.
    */
  final case class Read(files: Long, experts: Long, onCard: Long):
    def after(pinned: Long): Long =
      val resident = onCard.min(experts)
      files - resident - (pinned * (1.0 - resident.toDouble / experts)).toLong

  /** What the host and its driver do for this. */
  trait Host:
    /** Whether `bytes` more can be pinned, after which `pinned` bytes of the files are read from there. */
    def spare(bytes: Long, pinned: Long): Boolean
    /** From now on `pinned` bytes of the files are read from pinned memory, or none any more. */
    def reading(pinned: Option[Long]): Unit
    def lock(pages: MemorySegment): Boolean
    def unlock(pages: MemorySegment): Unit
    def allocate(bytes: Long): MemorySegment
    def release(segment: MemorySegment): Unit

  object Host:
    def apply(driver: Driver, read: Read): Host = new Host:
      // Read here, by the thread that serves: the driver's answer goes through memory that this thread uses for every
      // call, so the one that pins counts what it has pinned and does not ask again.
      private val free = driver.memory.free
      private val held = AtomicLong()
      def spare(bytes: Long, pinned: Long): Boolean =
        PinnedExperts.spare(bytes, read.after(pinned), HostMemory.besidesCache, HostMemory.total) && cardSpares(held.get() + bytes, free)
      def reading(pinned: Option[Long]): Unit = HostMemory.reading(pinned.map(read.after))
      def lock(pages: MemorySegment): Boolean =
        val done = driver.lockMapped(pages)
        if done then
          held.addAndGet(pages.byteSize())
          HostMemory.lock(pages.byteSize())
        done
      def unlock(pages: MemorySegment): Unit =
        driver.unlockMapped(pages)
        held.addAndGet(-pages.byteSize())
        HostMemory.unlock(pages.byteSize())
      def allocate(bytes: Long): MemorySegment =
        val segment = driver.allocPinned(bytes)
        held.addAndGet(bytes)
        segment
      def release(segment: MemorySegment): Unit = driver.freePinned(segment)

  /** What the driver takes on the card to reach `bytes` of pinned host memory: eight bytes for each page, in
    * steps of 2 MiB. On an RTX 4080 19.5 GB took 36 MiB and 16.8 GB took 28 MiB.
    */
  def cardBytes(bytes: Long): Long = Math.ceilDiv(Math.ceilDiv(bytes, Page) * 8, CardStep) * CardStep
  private val CardStep = 2L << 20

  /** Whether the card can reach `pinned` bytes of the host's memory in all and keep half of the `free` bytes it had
    * before: the driver loads code there later, and the plan of the experts leaves it 128 MiB, which the 65 GB of
    * a large model's experts would take alone.
    */
  def cardSpares(pinned: Long, free: Long): Boolean = cardBytes(pinned) <= free / 2

  /** Whether the host can give `bytes` more and still keep in its page cache the `read` bytes that
    * the model goes on reading from its files, and an eighth of its memory for all else. A host
    * that cannot pins nothing: it would read from the disk what it gave away.
    */
  def spare(bytes: Long, read: Long, available: Option[Long], total: Option[Long]): Boolean =
    val room = for now <- available; all <- total yield now - read - all / PinnedPages.ReserveShare
    room.exists(_ >= bytes)

  /** Whether a conversation's rows may stay in host memory until its next turn: what is pinned and
    * what waits there leave the same part of the host together, whichever came first.
    */
  def leaves(bytes: Long, available: => Option[Long] = HostMemory.besidesCache): Boolean =
    HostMemory.read.forall(spare(bytes, _, available, HostMemory.total))

  /** The whole pages that `parts` of mapped files lie in, each page once: parts that share a page
    * or follow on each other are one stretch.
    */
  def pages(parts: Seq[MemorySegment]): Seq[MemorySegment] =
    val stretches = parts.map(p => (p.address() / Page * Page, Math.ceilDiv(p.address() + p.byteSize(), Page) * Page)).sorted
    stretches.foldLeft(List.empty[(Long, Long)]) {
      case ((from, until) :: before, (start, end)) if start <= until => (from, until.max(end)) :: before
      case (before, next) => next :: before
    }.reverse.map((from, until) => MemorySegment.ofAddress(from).reinterpret(until - from))

  private val Page = 4096L
