package scallama.cuda

import scallama.backend.{KvPages, MemoryFault, PageAllocation}
import scala.collection.mutable
import scala.util.control.NonFatal
import scala.annotation.nowarn

/** Slabs owned by the device thread. Only the slab bases belong to the arena. A page can be
  * reused as soon as its last mapping goes away, because KV work runs on the default stream.
  */
private[cuda] final class PagePool(arena: DeviceMemory) extends KvPages.AllocationGroup:
  private final class Slab(val base: DevPtr, val plan: PageAllocation):
    val returned = mutable.Stack.empty[DevPtr]
    var used = 0L

  // Fill the fullest slab that has room. This leaves whole empty slabs that can be drained.
  // Remove a slab from the ordered set before changing its occupancy.
  private given Ordering[Slab] = Ordering.by(s => (-s.used, s.base.address))
  private val available = mutable.Map.empty[Long, mutable.TreeSet[Slab]]
  private val idle = mutable.Map.empty[PageAllocation, mutable.Set[Slab]]
  // These slabs belong to the advertised slots even while every slot is idle.
  private val reserved = mutable.Set.empty[Slab]
  def hasReserve(size: Long): Boolean = reserved.exists(_.plan.pageBytes == size)
  def reserve(size: Long, positions: Int, slots: Int): Unit =
    if size > 0 then
      val plan = arena.pageAllocation(size)
      val count = plan.cache(positions, slots) / plan.slabBytes
      val existing = (occupied.valuesIterator ++ available.get(size).iterator.flatten).filter(_.plan == plan).toSet
      def keep(slab: Slab): Unit =
        removeIdle(slab)
        reserved += slab
      existing.foreach(keep)
      for _ <- existing.size.toLong until count do
        val slab = Slab(arena.allocSlab(plan.slabBytes), plan)
        keep(slab)
        withRoom(slab)

  private val occupied = mutable.Map.empty[DevPtr, Slab]

  // The pages in use for each size, and the cap on pages of each size (`cap`).
  private val taken = mutable.Map.empty[Long, Long].withDefaultValue(0L)
  private val caps = mutable.Map.empty[Long, PagePool.Cap]

  /** Allows at most `pages` pages of `size` bytes: what the caches of all sequences may hold
    * together. Past that limit, `acquire` takes a page only after `reclaim` gives one back. If
    * `reclaim` gives none, `acquire` refuses as a full device does.
    */
  def cap(size: Long, pages: Long, reclaim: () => Boolean): Unit = caps(size) = PagePool.Cap(pages, reclaim)

  def pooledBytes: Long = idle.iterator.map((plan, slabs) => plan.slabBytes * slabs.size).sum

  // A state owns its leases, including interior addresses in an older slab. Only slabs that a
  // failed build opened can disappear on rollback. Drains can occur inside a build.
  private final class Group:
    val id = new Object
    val tables = mutable.ArrayBuffer.empty[KvPages[?]]
    val pages = mutable.LinkedHashSet.empty[DevPtr]
    val opened = mutable.LinkedHashSet.empty[Slab]
    // Recheck admission on commit. A failed state restores these already-admitted slabs.
    val borrowed = mutable.LinkedHashSet.empty[Slab]

  private val groups = mutable.Stack.empty[Group]

  def track(table: KvPages[?]): Unit = groups.headOption.foreach(_.tables += table)

  // A tracked table rolls back its references. A page shared into another table stays leased.
  def tableAllocations: KvPages.AllocationGroup = tableGroup(mapped = true)
  override def forTable(): KvPages.AllocationGroup = tableGroup(mapped = false)

  private def tableGroup(mapped: Boolean): KvPages.AllocationGroup =
    // Only scopes that own the table may roll back leases it has published.
    val owners = groups.iterator.map(_.id).toSet
    new KvPages.AllocationGroup:
      def allocating[A](build: => A): A = grouped(groups.find(g => owners.contains(g.id)), mapped)(build)

  def allocating[A](build: => A): A = grouped(groups.headOption, mapped = false)(build)

  @nowarn("msg=Catching Throwable") // Roll back a partial build on host OOM as well.
  private def grouped[A](parent: Option[Group], mapped: Boolean)(build: => A): A =
    val group = Group()
    groups.push(group)
    try
      val result = build
      parent match
        case Some(outer) =>
          outer.tables ++= group.tables
          if !mapped then outer.pages ++= group.pages
          outer.opened ++= group.opened
          outer.borrowed ++= group.borrowed
        case None =>
          group.borrowed.toVector.filter(_.used == 0).foreach { slab =>
            if pooledBytes > arena.free / PagePool.Fraction then release(slab)
          }
      result
    catch
      case cause: Throwable =>
        def undo(f: => Unit): Unit =
          try f catch case NonFatal(e) => cause.addSuppressed(e)
        group.tables.reverseIterator.foreach(table => undo(table.truncate(0)))
        group.pages.toVector.reverseIterator.foreach(p => undo(relinquish(p, keep = true)))
        group.opened.toVector.filter(_.used == 0).foreach(s => undo(release(s)))
        throw cause
    finally groups.pop(): Unit

  private def withRoom(slab: Slab): Unit =
    available.getOrElseUpdate(slab.plan.pageBytes, mutable.TreeSet.empty) += slab

  private def removeIdle(slab: Slab): Unit = idle.get(slab.plan).foreach { empty =>
    empty -= slab
    if empty.isEmpty then idle.remove(slab.plan): Unit
  }

  private def remove(slab: Slab): Unit = available.get(slab.plan.pageBytes).foreach(_ -= slab)

  private def release(slab: Slab): Unit =
    remove(slab)
    removeIdle(slab)
    groups.foreach { group =>
      group.opened -= slab
      group.borrowed -= slab
    }
    arena.release(slab.base)

  private def carve(slab: Slab): DevPtr =
    val page = if slab.returned.nonEmpty then slab.returned.pop() else slab.base + slab.used * slab.plan.pageBytes
    if slab.used == 0 && idle.get(slab.plan).exists(_.contains(slab)) then
      groups.headOption.foreach(_.borrowed += slab)
      removeIdle(slab)
    remove(slab)
    slab.used += 1
    taken(slab.plan.pageBytes) += 1
    if slab.used < slab.plan.pagesPerSlab then withRoom(slab)
    occupied(page) = slab
    groups.headOption.foreach(_.pages += page)
    page

  /** A vacant page of the right size, possibly never used before. */
  def take(size: Long): Option[DevPtr] =
    if arena.released then None else available.get(size).flatMap(_.headOption).map(carve)

  def acquire(size: Long): DevPtr =
    require(!arena.released, "KV pages were requested after backend release")
    if size == 0 then DevPtr.Null
    else caps.get(size).filter(_.pages <= taken(size)) match
      // A conversation that nobody continues can give up a page. If none does, the caller gets
      // the same error as from a full device.
      case Some(full) =>
        if full.reclaim() then acquire(size)
        else throw CudaError(s"out of GPU memory for the caches: all ${full.pages} pages of ${size >> 10} kB that they may have are in use", outOfMemory = true)
      case None => vacant(size)

  private def vacant(size: Long): DevPtr =
    take(size).getOrElse {
      val plan = arena.pageAllocation(size)
      try
        val slab = Slab(arena.allocSlab(plan.slabBytes), plan)
        groups.headOption.foreach(_.opened += slab)
        carve(slab)
      catch
        // A lender can vacate a page in a live slab without freeing a whole driver block.
        case e: CudaError if MemoryFault.allocationFailed(e) => take(size).getOrElse(throw e)
    }

  private def relinquish(page: DevPtr, keep: Boolean): Unit =
    val slab = occupied.remove(page).get
    groups.foreach(_.pages -= page)
    remove(slab)
    slab.used -= 1
    taken(slab.plan.pageBytes) -= 1
    slab.returned.push(page)
    withRoom(slab)
    if slab.used == 0 && !reserved(slab) then
      if keep || groups.exists(_.borrowed.contains(slab)) || pooledBytes + slab.plan.slabBytes <= arena.free / PagePool.Fraction then
        idle.getOrElseUpdate(slab.plan, mutable.Set.empty) += slab
      else release(slab)

  def give(page: DevPtr): Unit =
    if !arena.released && page != DevPtr.Null then relinquish(page, keep = false)

  def drain(): Boolean =
    val empty = idle.valuesIterator.flatten.toVector
    empty.foreach(release)
    empty.nonEmpty

  def forget(): Unit =
    available.clear()
    idle.clear()
    occupied.clear()
    reserved.clear()
    taken.clear()
    caps.clear()
    groups.foreach { group =>
      group.tables.clear()
      group.pages.clear()
      group.opened.clear()
      group.borrowed.clear()
    }

private[cuda] object PagePool:
  val Fraction = 8L

  /** The most pages of a size, and the callback that gives one back beyond that limit. */
  private final case class Cap(pages: Long, reclaim: () => Boolean)
