package scallama.backend

import scala.collection.mutable.ArrayBuffer
import scala.annotation.nowarn

/** Physical pages for one sequence, owned by the backend thread. `copyPage` receives the
  * source and then the destination. Each allocation is released by its original allocator
  * after its last mapping is removed. The session releases its mappings with `truncate(0)`.
  */
private[scallama] final class KvPages[A](val capacity: Int, allocate: () => A, release: A => Unit, copyPage: (A, A) => Unit,
    group: KvPages.AllocationGroup = KvPages.Direct):
  import KvPages.*
  require(capacity >= 0)

  private val allocations = group.forTable()
  private var mapping = Mapping(Vector.empty[Page[A]])
  private var prepared = 0 // The final physical page may only be partly prepared.

  def apply(pageIndex: Int): A = mapping(pageIndex)

  /** Immutable snapshot, also used by device backends to detect page-table changes. */
  def pages: IndexedSeq[A] = mapping

  /** Additional physical pages, including copies of borrowed pages that will be written. */
  def needed(from: Int, until: Int): Int =
    if from >= until then 0 else
      val first = from / BlockSize
      val end = Math.ceilDiv(until, BlockSize)
      (end - first.max(mapping.length)).max(0) + (first until end.min(mapping.length)).count(i => mapping.refs(i).shared)

  /** One row which a replayed store can write without a new page or a private copy. */
  def writable(position: Int): Boolean =
    position >= 0 && position < prepared && !mapping.refs(position / BlockSize).shared

  def requireWritable(from: Int, until: Int): Unit =
    val allowed = if from < until && until == from + 1 then writable(from)
      else 0 <= from && from <= until && until <= prepared && needed(from, until) == 0
    require(allowed, "KV writes require privately prepared rows")

  @nowarn("msg=Catching Throwable") // Host OOM must also roll back earlier physical allocations.
  def prepare(from: Int, until: Int): Unit =
    require(0 <= from && from <= prepared && from <= until && until <= capacity, "invalid KV append range")
    if from < until then
      val old = mapping.refs
      val first = from / BlockSize
      val end = Math.ceilDiv(until, BlockSize)
      if end > old.length || (first until end).exists(i => old(i).shared) then
        val changed = (first until end).filter(i => i >= old.length || old(i).shared)
        val next = allocations.allocating {
          val fresh = ArrayBuffer.empty[Page[A]]
          fresh.sizeHint(changed.size)
          // Keep all old references until every allocation and copy has succeeded. A failed
          // grow can then be retried with the same prefix and the same table.
          try
            Mapping(changed.foldLeft(old) { (refs, i) =>
              val page = Page(allocate, release)
              fresh += page
              if i < old.length then
                copyPage(old(i).value, page.value)
                refs.updated(i, page)
              else refs :+ page
            })
          catch
            case error: Throwable =>
              dropAll(fresh.reverseIterator, Some(error))
              throw error
        }
        mapping = next
        prepared = prepared.max(until)
        dropAll(changed.iterator.takeWhile(_ < old.length).map(old))
      else prepared = prepared.max(until)

  /** An append after a partial rewind can replace a shared page. Hold its
    * reference through the append on both devices. On failure, truncation
    * alone would keep the private copy that replaced it.
    */
  @nowarn("msg=Catching Throwable") // A later allocation can fail on the heap.
  def preservingTail[B](from: Int)(append: => B): B =
    if from != prepared || from % BlockSize == 0 || !mapping.refs.last.shared then append
    else
      val saved = mapping
      val tail = saved.refs.last
      tail.retain()
      val result =
        try append
        catch case error: Throwable =>
          val discard = mapping.refs.iterator.drop(saved.length - 1)
          mapping = saved
          prepared = from
          dropAll(discard, Some(error))
          throw error
      tail.drop()
      result

  def truncate(keep: Int): Unit =
    require(0 <= keep && keep <= prepared, "invalid KV truncation")
    val count = Math.ceilDiv(keep, BlockSize)
    val old = mapping.refs
    if count < old.length then mapping = Mapping(old.take(count))
    prepared = keep
    if count < old.length then dropAll(old.iterator.drop(count))

  def shareFrom(source: KvPages[A], tokens: Int): Unit =
    require(tokens >= 0 && tokens <= capacity && tokens <= source.prepared && tokens % BlockSize == 0,
      "shared KV prefix must fit both caches and contain only complete pages")
    if source eq this then truncate(tokens)
    else
      val next = Mapping(source.mapping.refs.take(tokens / BlockSize))
      val old = mapping.refs
      // A target may already own some of these pages.
      next.refs.foreach(_.retain())
      mapping = next
      prepared = tokens
      dropAll(old.iterator)

private[scallama] object KvPages:
  trait AllocationGroup:
    def forTable(): AllocationGroup = this
    def allocating[B](build: => B): B

  object Direct extends AllocationGroup:
    def allocating[B](build: => B): B = build

  val BlockSize = 64

  private final class Page[A](allocate: () => A, release: A => Unit):
    private var owners = 1
    val value: A = allocate()
    def shared: Boolean = owners > 1
    def retain(): Unit = owners += 1
    def drop(): Unit =
      owners -= 1
      if owners == 0 then release(value)

  private final class Mapping[A](val refs: Vector[Page[A]]) extends IndexedSeq[A]:
    def length: Int = refs.length
    def apply(i: Int): A = refs(i).value

  /** Allocations are distinguished by identity, not by equality of the backend payload. */
  def unique[A](tables: Seq[KvPages[A]]): Seq[A] =
    tables.iterator.flatMap(_.mapping.refs).distinct.map(_.value).toVector

  /** Tries every release. While unwinding, it attaches errors to the failure that the caller
    * is rethrowing.
    */
  @nowarn("msg=Catching Throwable")
  private def dropAll[A](pages: Iterator[Page[A]], failure: Option[Throwable] = None): Unit =
    val first = pages.foldLeft(failure) { (earlier, page) =>
      try
        page.drop()
        earlier
      catch
        case error: Throwable => earlier match
          case Some(cause) =>
            if cause ne error then cause.addSuppressed(error)
            earlier
          case None => Some(error)
    }
    if failure.isEmpty then first.foreach(throw _)
