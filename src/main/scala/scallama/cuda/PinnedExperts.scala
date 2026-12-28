package scallama.cuda

import java.lang.foreign.{FunctionDescriptor, Linker, MemorySegment}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_LONG}
import java.util.concurrent.{CountDownLatch, ThreadFactory}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicLong, AtomicReference}
import scala.annotation.tailrec
import scala.collection.mutable
import scallama.backend.{Closing, HostMemory}

/** A partial pool's layers in pinned host memory, from which the link takes an expert at its
  * full rate without a processor's help. Out of the mapped file it has to be gathered first,
  * which moves every byte through the host's memory twice more, while the processor computes
  * the experts that do not come.
  *
  * Where the device can read locked pages of a mapped file, those of the experts are locked,
  * which takes a moment and no memory. Elsewhere the experts are copied to ordinary memory by a
  * few threads, and the driver pins that once it is filled: it pins eight times as many bytes a
  * second as it allocates pinned ones, and is free for others while they are copied. A thread
  * does this layer by layer, from when the ways of a miss have been timed at load: a start does not
  * wait for it, and a layer is served from the file until its turn. Locking waits until the engine
  * is about to serve: it is one call that holds the driver for two seconds, in which the load could
  * bring nothing to the card, while a prompt has the card compute meanwhile. It ends where the host has no more memory to spare or
  * refuses to pin more: the other layers stay as they are, as fast as without it.
  */
private[cuda] final class PinnedExperts(layers: Seq[DevExperts], private[cuda] val host: PinnedExperts.Host, workers: Int = PinnedExperts.writers,
    report: String => Unit = Console.err.println, writer: ThreadFactory = PinnedExperts.writer) extends AutoCloseable:
  import PinnedExperts.*
  private val stopped = AtomicBoolean(false)
  private val done    = AtomicBoolean(false)
  private val loaded  = CountDownLatch(1)
  // The thread's until it has ended.
  private val held   = mutable.ArrayBuffer.empty[MemorySegment]
  private val locked = mutable.ArrayBuffer.empty[MemorySegment]

  // When a pass was last begun: `finished` is asked at each.
  private val asked = AtomicLong(System.nanoTime() - Lately)

  /** A copy of `data` in memory that is pinned once it is filled, and in one piece: a copy to the
    * card cannot go across two. The driver does nothing else while it
    * pins, which takes as long as a few tokens. Beside passes the thread rests after that, so
    * that most of them go on as they would.
    */
  @scala.annotation.nowarn("msg=Catching Throwable") // The failure goes on.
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
    if System.nanoTime() - asked.get() < Lately then Thread.sleep(java.time.Duration.ofNanos(Rest * nanos))
    segment

  private def fill(to: MemorySegment, from: MemorySegment): Unit =
    val next = AtomicLong()
    @tailrec def parts(): Unit =
      val at = next.getAndAdd(Part)
      if at < from.byteSize() then
        MemorySegment.copy(from, at, to, at, Part.min(from.byteSize() - at))
        parts()
    team(() => parts())

  /** Returns or throws when none of the threads is at `work` any more: what they write to may be freed then. */
  private def team(work: () => Unit): Unit =
    val failure = AtomicReference(Option.empty[Throwable])
    val threads = Seq.fill(workers)(writer.newThread(() => work()))
    // A page of the file that cannot be read ends a thread with an `InternalError`.
    threads.foreach(_.setUncaughtExceptionHandler((_, error) => failure.compareAndSet(None, Some(error)): Unit))
    try threads.foreach(_.start())
    finally threads.foreach(_.join()) // at once for one that the system did not let start
    failure.get().foreach(throw _)

  private def bytes(set: DevExperts) = set.direct.map(_.data.byteSize()).sum

  /** Whether the device can read locked pages of these files: tried with the first of them. Where the
    * driver fails at that the experts are copied. A page it does not let go of is given back at the end.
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
    catch case _: CudaError => false

  /** Locks the files' pages of as many layers as the host can do without, all of these or none. */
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

  /** Copies layers one by one; `freed` bytes of the files are read no more. */
  @tailrec private def copy(rest: List[DevExperts], freed: Long): Unit = rest match
    case set :: after if !stopped.get() && host.spare(bytes(set), freed + bytes(set)) =>
      set.pin(duplicate)
      copy(after, freed + bytes(set))
    case _ => ()

  @scala.annotation.nowarn("msg=Catching Throwable") // Errors of reading the file and of starting a thread are said like the driver's.
  private def run(): Unit =
    val locks = lockable
    if locks then loaded.await()
    val start = System.nanoTime()
    // A driver that pins no more than so much, as WSL2's does, is no fault: the rest stays in the file,
    // as it does after any other failure.
    val refused =
      try
        val here = if locks && !stopped.get() then lock() else Nil
        here.foreach(_.pin(data => if data.isMapped then data else duplicate(data)))
        if here.isEmpty then copy(layers.toList, 0L)
        None
      catch case error: Throwable => Some(scallama.Messages.text(error))
    host.reading(Some(layers.filter(_.isPinned).map(bytes).sum).filter(_ > 0))
    val (copied, pages) = (held.map(_.byteSize()).sum, locked.map(_.byteSize()).sum)
    if !stopped.get() then
      val left   = layers.count(!_.isPinned)
      val reason = refused.getOrElse("the host keeps the rest of its memory for the model's files and other programs, or the card its own")
      report(f"experts: ${(copied + pages) / 1e9}%.1f GB of host memory locked for uploads (${pages / 1e9}%.1f GB of it the file's own pages), " +
        f"${(System.nanoTime() - start) / 1e9}%.1f s" + (if left == 0 then "" else s"; $left of ${layers.size} layers are gathered from the file: $reason"))
    done.set(layers.exists(_.isPinned) && !stopped.get())

  private val thread = Thread.ofPlatform().daemon().name("expert-pinning").start(() => run())

  /** The experts have taken the card's memory (`Host.cardPlanned`). */
  def cardPlanned(): Unit = host.cardPlanned()

  /** The load has brought to the card what it brings. */
  def serving(): Unit = loaded.countDown()

  /** Whether it has ended since this was asked last: experts arrive sooner now. Asked at every pass. */
  def finished(): Boolean =
    asked.set(System.nanoTime())
    done.getAndSet(false)

  /** The most that the driver takes on the card for all of this. */
  def cardBytes: Long = PinnedExperts.cardBytes(layers.map(_.storedBytes).sum)

  /** Waits for the layer at hand. No copy to the card may be under way. */
  def close(): Unit =
    stopped.set(true)
    serving()
    thread.join()
    host.reading(None)
    Closing.inOrder((locked.toSeq.map(range => () => host.unlock(range)) ++ held.toSeq.flatMap(segment => Seq(() => host.unpin(segment), () => host.free(segment))))*)

private[cuda] object PinnedExperts:
  /** @param files bytes of the model's files, `onCard` of its experts on the card once it serves */
  def of(layers: Seq[DevExperts], driver: Driver, files: Long, onCard: Long, libraryCode: Long): PinnedExperts =
    new PinnedExperts(layers, Host(driver, Read(files, layers.map(_.storedBytes).sum, onCard), libraryCode))

  private val Lately = 1_000_000_000L // nanoseconds within which passes are taken to go on
  private val Rest   = 4L             // times what pinning a piece took
  private val Part   = 4L << 20       // bytes that one of the threads copies at a time

  /** Half of the processors, so that requests that come meanwhile are served. */
  private def writers: Int = (Runtime.getRuntime.availableProcessors() / 2).max(1)
  private def writer: ThreadFactory = Thread.ofPlatform().daemon().name("expert-writer-", 0).factory()

  /** What a model reads of its files while it serves: all but the experts that are on the card,
    * and of those that are pinned nothing either.
    */
  final case class Read(files: Long, experts: Long, onCard: Long):
    def after(pinned: Long): Long =
      val resident = onCard.min(experts)
      files - resident - (pinned * (1.0 - resident.toDouble / experts)).toLong

  /** What the host and its driver do for this. */
  trait Host:
    /** The experts have taken the card's memory: what is pinned from now on is held to what they left. The thread that
      * serves says so, and it alone may ask the driver: the answer goes through memory it uses for every call.
      */
    def cardPlanned(): Unit = ()
    /** Whether `bytes` more can be pinned, after which `pinned` bytes of the files are read from there. */
    def spare(bytes: Long, pinned: Long): Boolean
    /** From now on `pinned` bytes of the files are read from pinned memory, or none any more. */
    def reading(pinned: Option[Long]): Unit
    def lock(pages: MemorySegment): Boolean
    def unlock(pages: MemorySegment): Unit
    /** Ordinary memory in whole pages of its own, which nothing has written yet. */
    def allocate(bytes: Long): MemorySegment
    def free(segment: MemorySegment): Unit
    def pin(segment: MemorySegment): Unit
    def unpin(segment: MemorySegment): Unit

  object Host:
    def apply(driver: Driver, read: Read, libraryCode: Long = 0L): Host = new Host:
      private val held = AtomicLong()
      // What was pinned and what the card had free when the experts had taken their memory. Before that a plan of the
      // card's memory sees what pinning took.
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

  /** Memory from the C library. An arena would write zeros to all of it first, with one thread. */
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

  /** What the driver takes on the card to reach `bytes` of pinned host memory: eight bytes for each page, in
    * steps of 2 MiB. On an RTX 4080 19.5 GB took 36 MiB and 16.8 GB took 28 MiB.
    */
  def cardBytes(bytes: Long): Long = Math.ceilDiv(Math.ceilDiv(bytes, Page) * 8, CardStep) * CardStep
  private val CardStep = 2L << 20

  /** Whether the card can reach `pinned` bytes more of the host's memory and keep half of the `free` bytes it had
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
