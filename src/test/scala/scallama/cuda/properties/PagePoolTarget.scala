package scallama.cuda.properties

import scallama.cuda.{CudaError, DevPtr, DeviceBlocks, DeviceMemory}
import scallama.backend.{KvPages, MemoryUse}
import scallama.properties.{Draw, Failure, Target}
import scala.collection.mutable

/** The slab pool of the device arena over a finite fake driver (no card). The pool is the
  * real one; the model is the set of outstanding leases, and the driver's own list of live
  * blocks says which slabs hold a lease: those that do not are the idle ones, and the pool
  * has to report exactly their bytes.
  */
object PagePoolTarget extends Target:
  private val mib     = 1L << 20
  private val granule = 2 * mib

  /** A driver with `total` bytes in blocks of whole granules, as `DeviceBlocksFixture` is. */
  final class Blocks(total: Long) extends DeviceBlocks:
    val live = mutable.Map.empty[DevPtr, Long]
    private var next = granule
    def memory = MemoryUse(total - live.values.sum, total)
    def synchronize(): Unit = ()
    def upload(dst: DevPtr, src: Array[Long] | Array[Int] | Array[Double]): Unit = throw IllegalStateException("no upload")
    def alloc(bytes: Long): DevPtr =
      val rounded = Math.ceilDiv(bytes, granule) * granule
      if rounded > memory.free then throw CudaError("shortage", outOfMemory = true)
      val base = DevPtr(next)
      next += rounded
      live(base) = rounded
      base
    def free(ptr: DevPtr): Unit = if live.remove(ptr).isEmpty then throw IllegalStateException(s"invalid driver free at ${ptr.address}")

  final case class Shape(total: Long, sizes: Vector[Long])
  type Setup = Shape

  final case class Lease(address: Long, size: Long)
  final case class Ref(leases: Vector[Lease])

  final class Rig(val driver: Blocks, val arena: DeviceMemory):
    var refused = Option.empty[Long]
    var shortage = Option.empty[Boolean]
    /** Driver blocks and pooled bytes when a group began, and whether a refusal happened inside it. */
    var openedWith = Option.empty[(Set[DevPtr], Long)]
    var refusedInGroup = false
  type Real = Rig

  /** What a group does; the numbers are the group's own names for its leases, so that a refusal
    * of one cannot shift another.
    */
  enum Step:
    case Take(local: Int, size: Long)
    case GiveOwn(local: Int)
    case Nested(steps: Vector[Step], fail: Boolean)

  enum Cmd:
    case Acquire(size: Long)
    case Give(index: Int)
    case Drain
    case Shortage
    case Group(steps: Vector[Step], fail: Boolean)
    case Settle

  val properties = Seq(
    "outstanding pages are distinct and lie in live driver blocks",
    "pooled bytes are exactly the bytes of the slabs that hold no page",
    "a refusal is a real shortage, a shortage drains the pool, a failed group returns its pages",
    "once every page is returned and the pool drained, the driver holds nothing")

  def setup(draw: Draw): Shape =
    Shape(granule * draw.between(8, 48), Vector(mib / 4, mib, 3 * mib / 2, 3 * mib).take(draw.between(2, 4)))

  def fresh(s: Shape): (Rig, Ref) =
    val driver = Blocks(s.total)
    (Rig(driver, DeviceMemory(driver)), Ref(Vector.empty))

  def draw(s: Shape, ref: Ref, rnd: Draw): Option[Cmd] =
    rnd.below(20) match
      case n if n < 9  => Some(Cmd.Acquire(rnd.pick(s.sizes)))
      case n if n < 14 => Option.when(ref.leases.nonEmpty)(Cmd.Give(rnd.below(ref.leases.length)))
      case 14          => Some(Cmd.Drain)
      case 15          => Some(Cmd.Shortage)
      case 16 | 17 | 18 => Some(Cmd.Group(stepsFor(s, rnd, 0, 2)._1, rnd.chance(60)))
      case _ => Option.when(rnd.chance(40))(Cmd.Settle)

  /** Steps with fresh local names from `next`; a nested group at most once. */
  private def stepsFor(s: Shape, rnd: Draw, next: Int, depth: Int): (Vector[Step], Int) =
    val count = rnd.between(1, 4)
    (0 until count).foldLeft((Vector.empty[Step], next)) { case ((steps, n), _) =>
      val live = steps.collect { case Step.Take(l, _) => l }.filterNot(l => steps.contains(Step.GiveOwn(l)))
      if live.nonEmpty && rnd.chance(30) then (steps :+ Step.GiveOwn(rnd.pick(live)), n)
      else if depth > 0 && rnd.chance(25) then
        val (inner, after) = stepsFor(s, rnd, n, depth - 1)
        (steps :+ Step.Nested(inner, rnd.chance(40)), after)
      else (steps :+ Step.Take(n, rnd.pick(s.sizes)), n + 1)
    }

  private def wellFormed(s: Shape, steps: Vector[Step], known: Set[Int]): Option[Set[Int]] =
    steps.foldLeft(Option(known)) {
      case (Some(live), Step.Take(l, size)) => Option.when(s.sizes.contains(size) && !live.contains(l))(live + l)
      case (Some(live), Step.GiveOwn(l))    => Option.when(live.contains(l))(live - l)
      case (Some(live), Step.Nested(inner, _)) => wellFormed(s, inner, live).map(_ => live)
      case (None, _)                        => None
    }

  def legal(s: Shape, ref: Ref, cmd: Cmd): Boolean = cmd match
    case Cmd.Acquire(size) => s.sizes.contains(size)
    case Cmd.Give(i)       => i >= 0 && i < ref.leases.length
    case Cmd.Group(steps, _) => steps.nonEmpty && wellFormed(s, steps, Set.empty).isDefined
    case _ => true

  private def acquire(rig: Rig, size: Long): Option[Lease] =
    try Some(Lease(rig.arena.pagePool.acquire(size).address, size))
    catch case e: CudaError if e.outOfMemory => None

  def run(s: Shape, rig: Rig, ref: Ref, cmd: Cmd): Ref =
    rig.refused = None
    rig.shortage = None
    val pool = rig.arena.pagePool
    cmd match
      case Cmd.Acquire(size) =>
        acquire(rig, size).fold { rig.refused = Some(size); ref }(lease => Ref(ref.leases :+ lease))
      case Cmd.Give(i) =>
        pool.give(DevPtr(ref.leases(i).address))
        Ref(ref.leases.patch(i, Nil, 1))
      case Cmd.Drain =>
        pool.drain()
        ref
      case Cmd.Shortage =>
        rig.shortage = Some(
          try
            rig.arena.alloc(rig.driver.memory.free + pool.pooledBytes + (1L << 40))
            false
          catch case e: CudaError => e.outOfMemory)
        ref
      case Cmd.Group(steps, fail) =>
        rig.openedWith = Some((rig.driver.live.keySet.toSet, pool.pooledBytes))
        rig.refusedInGroup = false
        def exec(steps: Vector[Step], own: Map[Int, Lease]): Map[Int, Lease] = steps.foldLeft(own) {
          case (held, Step.Take(l, size)) =>
            acquire(rig, size).fold { rig.refusedInGroup = true; held }(lease => held + (l -> lease))
          case (held, Step.GiveOwn(l)) =>
            held.get(l).foreach(lease => pool.give(DevPtr(lease.address)))
            held - l
          case (held, Step.Nested(inner, innerFail)) =>
            try
              rig.arena.allocatingState {
                val result = exec(inner, held)
                if innerFail then throw IllegalStateException("the inner state failed")
                result
              }
            catch case _: IllegalStateException => held
        }
        try
          val own = rig.arena.allocatingState {
            val result = exec(steps, Map.empty)
            if fail then throw IllegalStateException("the state failed")
            result
          }
          Ref(ref.leases ++ own.toVector.sortBy(_._1).map(_._2))
        catch case _: IllegalStateException => ref
      case Cmd.Settle =>
        ref.leases.foreach(l => pool.give(DevPtr(l.address)))
        pool.drain()
        Ref(Vector.empty)

  /** Blocks of the driver and the pages inside each. */
  private def occupancy(rig: Rig, ref: Ref): Map[DevPtr, Seq[Lease]] =
    rig.driver.live.toMap.map { (base, bytes) =>
      base -> ref.leases.filter(l => l.address >= base.address && l.address < base.address + bytes)
    }

  def verify(property: String, s: Shape, rig: Rig, before: Ref, cmd: Cmd, after: Ref): Option[Failure] =
    val pool = rig.arena.pagePool
    val held = occupancy(rig, after)
    val state = s"leases ${after.leases.map(_.address)}, blocks ${rig.driver.live.map((b, n) => s"${b.address}+$n").toSeq.sorted}"
    property match
      case p if p == properties(0) =>
        val outside = after.leases.filterNot(l => rig.driver.live.exists((b, n) => l.address >= b.address && l.address + l.size <= b.address + n))
        val sorted  = after.leases.sortBy(_.address)
        val overlap = sorted.zip(sorted.drop(1)).find((a, b) => a.address + a.size > b.address)
        outside.headOption.map(l => Failure(p, s"lease at ${l.address} inside a live block ($state)", "outside every block"))
          .orElse(overlap.map((a, b) => Failure(p, s"distinct pages ($state)", s"${a.address} (${a.size} bytes) overlaps ${b.address}")))
      case p if p == properties(1) =>
        val idle = rig.driver.live.toSeq.filter((b, _) => held(b).isEmpty).map(_._2).sum
        Option.when(pool.pooledBytes != idle)(Failure(p, s"$idle bytes in idle slabs ($state)", s"${pool.pooledBytes}"))
      case p if p == properties(2) =>
        cmd match
          case Cmd.Acquire(size) =>
            rig.refused.flatMap { _ =>
              val rounded = Math.ceilDiv(rig.arena.pageAllocation(size).slabBytes, granule) * granule
              val plan = rig.arena.pageAllocation(size)
              val hole = occupancy(rig, after).collectFirst { case (b, in) if in.count(_.size == size) > 0 && in.count(_.size == size) < plan.pagesPerSlab => b.address }
              if rig.driver.memory.free >= rounded || pool.pooledBytes > 0 then
                Some(Failure(p, s"a refusal only when a slab of $rounded bytes does not fit and nothing idle can be drained ($state)", s"free ${rig.driver.memory.free}, pooled ${pool.pooledBytes}"))
              else hole.map(b => Failure(p, s"a refusal only when no slab of $size-byte pages has a vacant page ($state)", s"the block at $b holds fewer than ${plan.pagesPerSlab} of them"))
            }
          case Cmd.Shortage =>
            if !rig.shortage.contains(true) then Some(Failure(p, "a CudaError for an impossible allocation", s"${rig.shortage}"))
            else Option.when(pool.pooledBytes != 0)(Failure(p, s"an empty pool after the shortage ($state)", s"${pool.pooledBytes} pooled"))
          case Cmd.Group(_, true) =>
            // The state failed: what it took is back, the slabs are as they were (unless a refusal drained the pool inside it).
            rig.openedWith.flatMap { (blocks, pooled) =>
              if after.leases != before.leases then Some(Failure(p, s"leases ${before.leases.map(_.address)} after the failed state", s"${after.leases.map(_.address)}"))
              else if rig.refusedInGroup then None
              else if rig.driver.live.keySet.toSet != blocks then Some(Failure(p, s"the driver blocks of before the state ${blocks.map(_.address).toSeq.sorted}", s"${rig.driver.live.keySet.toSeq.map(_.address).sorted}"))
              else Option.when(pool.pooledBytes != pooled)(Failure(p, s"$pooled pooled bytes as before the state", s"${pool.pooledBytes}"))
            }
          case _ => None
      case p =>
        cmd match
          case Cmd.Settle => Option.when(rig.driver.live.nonEmpty)(Failure(p, "no live driver block", rig.driver.live.map((b, n) => s"${b.address}+$n").mkString(", ")))
          case _          => None

  def smaller(s: Shape, cmd: Cmd): Seq[Cmd] = cmd match
    case Cmd.Group(steps, fail) =>
      val dropped = steps.indices.map(i => Cmd.Group(steps.patch(i, Nil, 1), fail))
      val flattened = steps.collect { case Step.Nested(inner, _) => Cmd.Group(inner, fail) }
      val all: Seq[Cmd] = dropped ++ flattened ++ Option.when(!fail)(Cmd.Group(steps, true))
      all.filter(g => legal(s, Ref(Vector.empty), g))
    case Cmd.Give(i) if i > 0 => Seq(Cmd.Give(0))
    case Cmd.Acquire(size)    => s.sizes.filter(_ < size).map(Cmd.Acquire(_))
    case _                    => Seq.empty

  private def showSteps(steps: Vector[Step]): String = steps.map {
    case Step.Take(l, n)        => s"acquire($n) as #$l"
    case Step.GiveOwn(l)        => s"give(#$l)"
    case Step.Nested(inner, f)  => s"allocating { ${showSteps(inner)}${if f then "; fail" else ""} }"
  }.mkString("; ")

  def show(cmd: Cmd): String = cmd match
    case Cmd.Acquire(size)    => s"acquire($size)"
    case Cmd.Give(i)          => s"give(lease $i)"
    case Cmd.Drain            => "drain"
    case Cmd.Shortage         => "an allocation that cannot fit (shortage)"
    case Cmd.Group(steps, f)  => s"allocating { ${showSteps(steps)}${if f then "; fail" else ""} }"
    case Cmd.Settle           => "give every lease back and drain"
  def showSetup(s: Shape): String = s"driver of ${s.total} bytes, page sizes ${s.sizes}"

/** Reserve the same slot layout at different sizes before admitting work. A smaller
  * request keeps the slabs already promised to the larger one.
  */
object PageReserveTarget extends Target:
  type Setup = Long // bytes per page
  final case class Reserve(positions: Int, slots: Int)
  type Cmd = Reserve
  type Ref = Int // maximum number of pages promised so far
  type Real = PagePoolTarget.Rig

  val properties = Seq("reserved slabs supply every promised page and stay out of the idle pool")
  def setup(draw: Draw): Long = draw.pick(Vector(256L << 10, 1L << 20, 3L << 20))
  def fresh(size: Long): (Real, Ref) =
    val driver = PagePoolTarget.Blocks(128L << 20)
    (PagePoolTarget.Rig(driver, DeviceMemory(driver)), 0)

  def draw(size: Long, promised: Int, rnd: Draw): Option[Reserve] =
    Some(Reserve(rnd.between(1, 3 * KvPages.BlockSize), rnd.between(1, 4)))
  def legal(size: Long, promised: Int, cmd: Reserve): Boolean = cmd.positions > 0 && cmd.slots > 0
  def run(size: Long, rig: Real, promised: Int, cmd: Reserve): Int =
    rig.arena.pagePool.reserve(size, cmd.positions, cmd.slots)
    promised.max(Math.ceilDiv(cmd.positions, KvPages.BlockSize) * cmd.slots)

  def verify(property: String, size: Long, rig: Real, before: Int, cmd: Reserve, promised: Int): Option[Failure] =
    val pool = rig.arena.pagePool
    val bytes = rig.arena.pageAllocation(size).bytes(promised.toLong)
    val pages = Vector.fill(promised)(pool.take(size)).flatten
    pages.foreach(pool.give)
    // This page size differs from every reserved size. Its empty slab alone is drainable.
    val other = 2L << 20
    pool.give(pool.acquire(other))
    val idle = pool.pooledBytes
    val drained = pool.drain()
    val fits = pool.hasReserve(size) && !pool.hasReserve(other) && pages.distinct.size == promised
    Option.when(!fits || idle != other || !drained || pool.pooledBytes != 0L || rig.driver.live.values.sum != bytes)(
      Failure(property, s"$promised available pages in $bytes reserved bytes, only $other bytes drainable",
        s"${pages.distinct.size} pages, $idle idle bytes, drain $drained, ${rig.driver.live.values.sum} bytes left"))

  def smaller(size: Long, cmd: Reserve): Seq[Reserve] =
    Seq(cmd.copy(positions = 1), cmd.copy(slots = 1)).filterNot(_ == cmd)
  def show(cmd: Reserve): String = s"reserve(${cmd.positions} positions, ${cmd.slots} slots)"
  def showSetup(size: Long): String = s"$size bytes per page"
