package scallama.cuda

import java.lang.foreign.{FunctionDescriptor, Linker, MemorySegment}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_LONG}
import java.util.concurrent.{CountDownLatch, ThreadFactory}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicLong, AtomicReference}
import scala.annotation.{nowarn, tailrec}
import scala.collection.mutable
import scallama.backend.{Closing, HostMemory}
import java.time.Duration

/** The layers of a partial pool in pinned host memory. From there the link copies an expert at
  * its full rate without help from the processor. When an expert comes from the mapped file, it
  * has to be gathered first. Gathering moves every byte through host memory twice more, while
  * the processor computes the experts that do not come to the card.
  *
  * Where the device can read locked pages of a mapped file, the experts' pages are locked. That
  * takes a moment and no memory. Elsewhere a few threads copy the experts to ordinary memory,
  * and the driver pins that memory once it is filled. The driver pins eight times as many bytes
  * a second as it allocates pinned memory, and it is free for other work while the threads copy.
  * One thread does this layer by layer, starting when the ways of a miss have been timed at load.
  * The start does not wait for it, and a layer is served from the file until its turn. Locking
  * waits until the engine is about to serve. It is one call that holds the driver for two
  * seconds. During the load, nothing could be brought to the card in that time; once the engine
  * serves, the card computes on a prompt meanwhile. The work ends when the host has no more
  * memory to spare or refuses to pin more: the other layers stay as they are, as fast as without
  * it.
  */
private[cuda] final class PinnedExperts(layers: Seq[DevExperts], private[cuda] val host: PinnedExperts.Host, workers: Int = PinnedExperts.writers,
    report: String => Unit = Console.err.println, writer: ThreadFactory = PinnedExperts.writer) extends AutoCloseable:
  import PinnedExperts.*
  private val stopped = AtomicBoolean(false)
  private val done    = AtomicBoolean(false)
  private val loaded  = CountDownLatch(1)
  // The pinning thread's buffers; close releases them once it has ended.
  private val held   = mutable.ArrayBuffer.empty[MemorySegment]
  private val locked = mutable.ArrayBuffer.empty[MemorySegment]

  // When a pass last began; `finished` is asked at each pass.
  private val asked = AtomicLong(System.nanoTime() - Lately)

  /** A copy of `data` in memory that is pinned once it is filled, and that lies in one piece: a
    * copy to the card cannot go across two pieces. The driver does nothing else while it pins,
    * and pinning takes as long as a few tokens. When passes are under way, the thread rests
    * after each pin, so that most passes continue as they would.
    */
  @nowarn("msg=Catching Throwable") // The failure is rethrown.
  private def duplicate(data: MemorySegment): MemorySegment =
    val segment = host.allocate(data.byteSize())
    val nanos =
      try
        fill(segment, data)
        val start = System.nanoTime()
        host.pin(segment)
        System.nanoTime() - start
      catch case failure: Throwable =>
        host.free(segment)
        throw failure
    held += segment
    if System.nanoTime() - asked.get() < Lately then Thread.sleep(Duration.ofNanos(Rest * nanos))
    segment

  private def fill(to: MemorySegment, from: MemorySegment): Unit =
    val next = AtomicLong()
    @tailrec def parts(): Unit =
      val at = next.getAndAdd(Part)
      if at < from.byteSize() then
        MemorySegment.copy(from, at, to, at, Part.min(from.byteSize() - at))
        parts()
    team(() => parts())

  /** Returns or throws when none of the threads is running `work` any more: what they write to
    * may be freed then.
    */
  private def team(work: () => Unit): Unit =
    val failure = AtomicReference(Option.empty[Throwable])
    val threads = Seq.fill(workers)(writer.newThread(() => work()))
    // A page of the file that cannot be read ends a thread with an `InternalError`.
    threads.foreach(_.setUncaughtExceptionHandler((_, error) => failure.compareAndSet(None, Some(error)): Unit))
    try threads.foreach(_.start())
    finally threads.foreach(_.join()) // returns at once for one that the system did not let start
    failure.get().foreach(throw _)

  private def bytes(set: DevExperts) = set.direct.map(_.data.byteSize()).sum

  /** Whether the device can read locked pages of these files; this is tried with the first of
    * them. Where the driver fails at that, the experts are copied. A page the driver does not let
    * go of is released at the end.
    */
  private def lockable: Boolean =
    val first = layers.iterator.flatMap(_.direct).map(_.data).find(_.isMapped)
    try
      first.exists(data => pages(Seq(data.asSlice(0L, 1L))).forall { page =>
        val done = host.lock(page)
        if done then
          locked += page
          host.unlock(page)
          locked -= page
        done
      })
    catch case error: CudaError if !error.terminal => false

  /** Locks the files' pages for as many layers as the host has memory to spare for, all of these
    * or none.
    */
  private def lock(): Seq[DevExperts] =
    val sums    = layers.scanLeft(0L)(_ + bytes(_)).tail
    val fitting = layers.zip(sums).takeWhile((_, sum) => host.spare(sum, sum)).map(_(0))
    val ranges  = pages(fitting.flatMap(_.direct).map(_.data).filter(_.isMapped))
    val all = ranges.nonEmpty && ranges.forall { range =>
      val done = host.lock(range)
      if done then locked += range
      done
    }
    if all then fitting
    else
      locked.toSeq.foreach { range =>
        host.unlock(range)
        locked -= range
      }
      Nil

  /** Copies the layers one by one; the bytes of the files counted in `freed` are no longer read. */
  @tailrec private def copy(rest: List[DevExperts], freed: Long): Unit = rest match
    case set :: after if !stopped.get() && host.spare(bytes(set), freed + bytes(set)) =>
      set.pin(duplicate)
      copy(after, freed + bytes(set))
    case _ => ()

  @nowarn("msg=Catching Throwable") // File read and thread start errors are reported as driver errors.
  private def run(): Unit =
    def said[A](work: => A) = try Right(work) catch case error: Throwable => Left(scallama.Messages.text(error))
    val locks = said(lockable)
    if locks.contains(true) then loaded.await()
    val start = System.nanoTime()
    // A driver that refuses to pin beyond some amount, as WSL2's does, is not a failure: the rest
    // stays in the file, as it does after any other failure.
    val refused = locks.flatMap { able =>
      said {
        val here = if able && !stopped.get() then lock() else Nil
        here.foreach(_.pin(data => if data.isMapped then data else duplicate(data)))
        if here.isEmpty then copy(layers.toList, 0L)
      }
    }.left.toOption
    host.reading(Some(layers.filter(_.isPinned).map(bytes).sum).filter(_ > 0))
    done.set(layers.exists(_.isPinned) && !stopped.get()) // before it is said, since who hears it may ask at once
    val (copied, pages) = (held.map(_.byteSize()).sum, locked.map(_.byteSize()).sum)
    if !stopped.get() then
      val left   = layers.count(!_.isPinned)
      val reason = refused.getOrElse("the host keeps the rest of its memory for the model's files and other programs, or the card its own")
      report(f"experts: ${(copied + pages) / 1e9}%.1f GB of host memory locked for uploads (${pages / 1e9}%.1f GB of it the file's own pages), " +
        f"${(System.nanoTime() - start) / 1e9}%.1f s" + (if left == 0 then "" else s"; $left of ${layers.size} layers are gathered from the file: $reason"))

  private val thread = Thread.ofPlatform().daemon().name("expert-pinning").start(() => run())

  /** The experts have taken their memory on the card (`Host.cardPlanned`). */
  def cardPlanned(): Unit = host.cardPlanned()

  /** The load has brought everything it brings to the card. */
  def serving(): Unit = loaded.countDown()

  /** Whether pinning has ended since this was last asked: experts now arrive sooner. Asked at
    * every pass.
    */
  def finished(): Boolean =
    asked.set(System.nanoTime())
    done.getAndSet(false)

  /** The most that the driver takes on the card for all these layers. */
  def cardBytes: Long = PinnedExperts.cardBytes(layers.map(_.storedBytes).sum)

  /** Waits for the layer it is working on to finish. No copy to the card may be under way. */
  def close(): Unit =
    stopped.set(true)
    serving()
    thread.join()
    host.reading(None)
    Closing.inOrder((locked.toSeq.map(range => () => host.unlock(range)) ++ held.toSeq.flatMap(segment => Seq(() => host.unpin(segment), () => host.free(segment))))*)

private[cuda] object PinnedExperts:
  /** @param files  bytes of the model's files; `onCard` is the bytes of its experts that are on
    *               the card once it serves
    */
  def of(layers: Seq[DevExperts], driver: Driver, files: Long, onCard: Long, libraryCode: Long): PinnedExperts =
    new PinnedExperts(layers, Host(driver, reading(layers, files, onCard), libraryCode))

  /** Expanded slots free fewer bytes in the file cache than they take on the card.
    * Before the pool chooses its experts, allow for the smallest stored pair.
    */
  private[cuda] def reading(layers: Seq[DevExperts], files: Long, onCard: Long): Read =
    val resident = layers.iterator.filter(_.expands).foldLeft(onCard) { (least, layer) =>
      least.min(onCard / layer.slotBytes * (layer.storedBytes / layer.count))
    }
    Read(FileBytes(files), FileBytes(layers.map(_.storedBytes).sum), FileBytes(resident))

  private val Lately = 1_000_000_000L // nanoseconds within which passes count as still under way
  private val Rest   = 4L             // the thread rests for this multiple of the time that pinning a piece took
  private val Part   = 4L << 20       // bytes that one of the threads copies at a time

  /** Half of the processors, so that requests that arrive meanwhile are served. */
  private def writers: Int = (Runtime.getRuntime.availableProcessors() / 2).max(1)
  private def writer: ThreadFactory = Thread.ofPlatform().daemon().name("expert-writer-", 0).factory()

  /** What a model reads from its files while it serves: everything except the experts that are on
    * the card and those that are pinned.
    */
  final case class Read(files: FileBytes, experts: FileBytes, onCard: FileBytes):
    def after(pinned: Long): Long =
      val resident = onCard.count.min(experts.count)
      files.count - resident - (pinned * (1.0 - resident.toDouble / experts.count)).toLong

  /** What the host and its driver do for this. */
  trait Host:
    /** The experts have taken their memory on the card: what is pinned from now on is limited to
      * what they left free. The thread that serves says so, and it alone may ask the driver: the
      * driver's answer goes through memory it uses for every call.
      */
    def cardPlanned(): Unit = ()
    /** Whether `bytes` more can be pinned, after which `pinned` bytes of the files are read from
      * pinned memory.
      */
    def spare(bytes: Long, pinned: Long): Boolean
    /** From now on `pinned` bytes of the files are read from pinned memory, or none any more. */
    def reading(pinned: Option[Long]): Unit
    def lock(pages: MemorySegment): Boolean
    def unlock(pages: MemorySegment): Unit
    /** Ordinary memory in whole pages of its own that nothing has written yet. */
    def allocate(bytes: Long): MemorySegment
    def free(segment: MemorySegment): Unit
    def pin(segment: MemorySegment): Unit
    def unpin(segment: MemorySegment): Unit

  object Host:
    def apply(driver: Driver, read: Read, libraryCode: Long = 0L): Host = new Host:
      private val held = AtomicLong()
      // What was pinned and what the card had free when the experts had taken their memory. Before
      // that, a plan of the card's memory sees what pinning took.
      private val planned = AtomicReference(Option.empty[(Long, Long)])
      override def cardPlanned(): Unit = planned.set(Some(held.get() -> (driver.memory.free - libraryCode).max(0L)))
      def spare(bytes: Long, pinned: Long): Boolean =
        PinnedExperts.spare(bytes, read.after(pinned), HostMemory.besidesCache, HostMemory.total) && planned.get().forall((before, free) => cardSpares(held.get() - before + bytes, free))
      def reading(pinned: Option[Long]): Unit = HostMemory.reading(pinned.map(read.after))
      def lock(pages: MemorySegment): Boolean =
        val done = driver.lockMapped(pages)
        if done then
          held.addAndGet(pages.byteSize())
          HostMemory.lock(pages.byteSize())
        done
      def unlock(pages: MemorySegment): Unit =
        driver.unpin(pages)
        held.addAndGet(-pages.byteSize())
        HostMemory.unlock(pages.byteSize())
      def allocate(bytes: Long): MemorySegment = Unwritten.allocate(bytes)
      def free(segment: MemorySegment): Unit = Unwritten.free(segment)
      def pin(segment: MemorySegment): Unit =
        driver.pin(segment)
        held.addAndGet(segment.byteSize()): Unit
      def unpin(segment: MemorySegment): Unit = driver.unpin(segment)

  /** Memory from the C library. An arena would first write zeros to all of it with one thread. */
  private object Unwritten:
    private val linker = Linker.nativeLinker()
    private def function(name: String, of: FunctionDescriptor) = linker.downcallHandle(linker.defaultLookup().find(name).orElseThrow(), of)
    private val alignedAlloc = function("aligned_alloc", FunctionDescriptor.of(ADDRESS, JAVA_LONG, JAVA_LONG))
    private val release      = function("free", FunctionDescriptor.ofVoid(ADDRESS))

    def allocate(bytes: Long): MemorySegment =
      val at = alignedAlloc.invokeExact(Page, Math.ceilDiv(bytes, Page) * Page): MemorySegment
      if at.address() == 0L then throw IllegalStateException(s"the host has no $bytes bytes of memory for them")
      at.reinterpret(bytes)
    def free(segment: MemorySegment): Unit = release.invokeExact(segment): Unit

  /** What the driver takes on the card to reach `bytes` of pinned host memory: eight bytes for each
    * page, rounded up in steps of 2 MiB. On an RTX 4080, 19.5 GB took 36 MiB and 16.8 GB took
    * 28 MiB.
    */
  def cardBytes(bytes: Long): Long = Math.ceilDiv(Math.ceilDiv(bytes, Page) * 8, CardStep) * CardStep
  private val CardStep = 2L << 20

  /** Whether the card can reach `pinned` more bytes of the host's memory and still keep half of the
    * `free` bytes it had before. The driver loads code there later, and the plan for the experts
    * leaves 128 MiB free, which the 65 GB of a large model's experts would take alone.
    */
  def cardSpares(pinned: Long, free: Long): Boolean = cardBytes(pinned) <= free / 2

  /** Whether the host can give `bytes` more and still keep in its page cache the `read` bytes that
    * the model continues to read from its files, plus an eighth of its memory for everything else.
    * A host that cannot pins nothing: it would read from the disk what it gave away.
    */
  def spare(bytes: Long, read: Long, available: Option[Long], total: Option[Long]): Boolean =
    val room = for now <- available; all <- total yield now - read - all / PinnedPages.ReserveShare
    room.exists(_ >= bytes)

  /** Whether a conversation's rows may stay in host memory until its next turn: the pinned experts
    * and the rows that wait there must leave the same part of the host free, whichever came first.
    */
  def leaves(bytes: Long, available: => Option[Long] = HostMemory.besidesCache): Boolean =
    HostMemory.read.forall(spare(bytes, _, available, HostMemory.total))

  /** The whole pages that `parts` of mapped files lie in, each page once. Parts that share a page
    * or follow each other without a gap form one range.
    */
  def pages(parts: Seq[MemorySegment]): Seq[MemorySegment] =
    val stretches = parts.map(p => (p.address() / Page * Page, Math.ceilDiv(p.address() + p.byteSize(), Page) * Page)).sorted
    stretches.foldLeft(List.empty[(Long, Long)]) {
      case ((from, until) :: before, (start, end)) if start <= until => (from, until.max(end)) :: before
      case (before, next) => next :: before
    }.reverse.map((from, until) => MemorySegment.ofAddress(from).reinterpret(until - from))

  private val Page = 4096L
