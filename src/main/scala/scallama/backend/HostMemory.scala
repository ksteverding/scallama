package scallama.backend

import java.nio.file.{Files, Path}
import java.util.regex.Matcher
import scala.jdk.CollectionConverters.*
import scala.util.Try
import java.util.concurrent.atomic.{AtomicLong, AtomicReference}

/** Memory available to this process. A parent cgroup's limit is shared by all its children,
  * so its headroom must be computed from its own usage, which includes the process's siblings.
  */
private[scallama] final class HostMemory(proc: Path):
  private def lines(file: Path): Seq[String] = Try(Files.readAllLines(file).asScala.toVector).getOrElse(Vector.empty)
  private def bytes(file: Path): Option[Long] = Try(Files.readString(file)).toOption.flatMap(_.trim.toLongOption).filter(_ >= 0)
  private def said(what: String, file: String = "meminfo"): Option[Long] = lines(proc.resolve(file)).collectFirst {
    case s"$name:${kilobytes}kB" if name == what => kilobytes.trim.toLongOption.map(_ * 1024)
  }.flatten

  private final case class Mount(root: Path, at: Path, unified: Boolean, controllers: Set[String]):
    def directories(group: Path): Iterator[Path] =
      // A cgroup namespace can report a path relative to the visible mount root.
      val relative = if group.startsWith(root) then root.relativize(group) else group.getRoot.relativize(group)
      Iterator.unfold(Option(at.resolve(relative))) { _.map(dir => dir -> Option.when(dir != at)(dir.getParent)) }

  // mountinfo quotes whitespace and backslashes as octal escapes.
  private def path(field: String): Path = Path.of("""\\([0-7]{3})""".r.replaceAllIn(field,
    m => Matcher.quoteReplacement(Integer.parseInt(m.group(1), 8).toChar.toString)))

  private lazy val mounts = lines(proc.resolve("self/mountinfo")).flatMap { line =>
    line.split(" - ", 2) match
      case Array(left, right) =>
        val fields = left.split(" ")
        right.split(" ") match
          case Array(kind, _, options) if fields.length >= 5 && (kind == "cgroup2" || kind == "cgroup") =>
            Some(Mount(path(fields(3)), path(fields(4)), kind == "cgroup2", options.split(",").toSet))
          case _ => None
      case _ => None
  }

  private def directories(controller: String): Iterator[(Path, Boolean)] = for
    line <- lines(proc.resolve("self/cgroup")).iterator
    case Array(id, controllers, group) <- Iterator.single(line.split(":", 3))
    unified = id == "0" && controllers.isEmpty
    if (unified || controllers.split(",").contains(controller)) && group.startsWith("/")
    mount <- mounts.iterator if mount.unified == unified && (unified || mount.controllers(controller))
    dir <- mount.directories(Path.of(group).normalize)
  yield dir -> unified

  /** The quota and period at every visible ancestor in the CPU controller. Two fractional
    * quotas can round to the same processor count. Unlimited and absent controls add no limit.
    */
  def cpuQuota: String = directories("cpu").flatMap { (dir, unified) =>
    if unified then lines(dir.resolve("cpu.max")).map(_.trim).filterNot(_.startsWith("max "))
    else for
      quota <- bytes(dir.resolve("cpu.cfs_quota_us")).toSeq
      period <- bytes(dir.resolve("cpu.cfs_period_us"))
    yield s"$quota $period"
  }.mkString("|")

  private def limits(headroom: Boolean, all: Boolean = false): Iterator[Long] = for
    (dir, unified) <- directories("memory")
    limit <- bytes(dir.resolve(if unified then "memory.max" else "memory.limit_in_bytes"))
  yield
    if headroom then bytes(dir.resolve(if unified then "memory.current" else "memory.usage_in_bytes")).fold(0L) { used =>
      (limit - used + droppable(dir, unified, all)).min(limit).max(0L)
    }
    else limit

  /** File cache that the kernel drops before it refuses memory to the group, as `MemAvailable`
    * counts it on the host. A container's usage includes every file it has read, such as
    * models just downloaded. Version 1 reports the group's own and its children's pages as
    * `total_inactive_file`.
    *
    * @param all whether pages read more than once count too
    */
  private def droppable(dir: Path, unified: Boolean, all: Boolean): Long =
    val names = ("inactive_file" +: Option.when(all)("active_file").toSeq).map(name => if unified then name else s"total_$name")
    lines(dir.resolve("memory.stat")).collect {
      case s"$key $value" if names.contains(key) => value.trim.toLongOption.filter(_ >= 0).getOrElse(0L)
    }.sum

  def available: Option[Long] = (said("MemAvailable").iterator ++ limits(headroom = true)).minOption
  /** The same as `available`, but with every page of the file cache counted. This is for a
    * caller who states how much of the cache has to stay: a model that has been read once
    * sits in the pages that `available` leaves out.
    */
  def besidesCache: Option[Long] = (said("MemAvailable").iterator ++ limits(headroom = true, all = true)).minOption
  def resident: Option[Long] = said("VmRSS", "self/status")
  def total: Option[Long] = (said("MemTotal").iterator ++ limits(headroom = false)).minOption

private[scallama] object HostMemory:
  private val system = new HostMemory(Path.of("/proc"))
  export system.{total, resident, cpuQuota}

  // Pages of mapped files that the engine has locked. The kernel continues to count them as available.
  private val locked = AtomicLong()
  private[scallama] def lock(bytes: Long): Unit   = locked.addAndGet(bytes): Unit
  private[scallama] def unlock(bytes: Long): Unit = locked.addAndGet(-bytes): Unit

  // What a model with pinned experts continues to read from its files, which has to stay in the page cache.
  private val files = AtomicReference(Option.empty[Long])
  private[scallama] def reading(bytes: Option[Long]): Unit = files.set(bytes)
  private[scallama] def read: Option[Long] = files.get()

  def available: Option[Long] = system.available.map(bytes => (bytes - locked.get()).max(0L))
  def besidesCache: Option[Long] = system.besidesCache.map(bytes => (bytes - locked.get()).max(0L))

  /** Whether `bytes` can wait in host memory for a moment while twice as much is available. */
  def has(bytes: Long): Boolean = available.exists(_ / 2 >= bytes)

  /** Only called when a split host cache needs new planes. Already allocated planes and
    * native weights are charged in the live heap and cgroup readings.
    */
  def kvRoom(reserve: Long = 0L): Long => Boolean =
    val ram = available
    val heap = HeapMemory.snapshot
    bytes => fitsKv(bytes + reserve, ram, heap)

  def kvBudget(free: Long): Long = free - free / 10

  private[backend] def fitsKv(bytes: Long, ram: Option[Long], heap: HeapMemory.Heap): Boolean =
    def fits(free: Long) = bytes <= kvBudget(free)
    ram.forall(fits) && fits(heap.freeFor(fits))
