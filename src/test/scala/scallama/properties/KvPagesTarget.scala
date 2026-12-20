package scallama.properties

import scala.collection.mutable
import scallama.backend.KvPages

/** Several `KvPages` tables over one allocator with failures, against a model that keeps for
  * each table the value of every committed row and a label for each physical page. The
  * labels are the model's own: the real allocations must be equal exactly where the labels
  * are equal. Owners are counted by scanning the tables, so a page is live while some
  * table maps it. Pages are 64 rows, as in production.
  */
object KvPagesTarget extends Target:
  private val block = KvPages.BlockSize

  final case class Shape(tables: Int, capacity: Int)
  type Setup = Shape

  /** A payload page. Its id says which allocation it is. */
  final class Slab(val id: Int, val rows: Array[Int]):
    var released = false

  /** The allocator under the tables: counts, fails on request, and sees double releases. */
  final class Store:
    val live = mutable.Set.empty[Slab]
    var allocations = 0
    var doubleReleases = 0
    var calls = 0
    var copyCalls = 0
    var failAllocation = Option.empty[Int]
    var failCopy       = Option.empty[Int]
    var hit = Option.empty[Boolean] // whether the injected failure was the one that threw: true for a copy, false for an allocation
    def allocate(): Slab =
      if failAllocation.contains(calls) then
        calls += 1
        hit = Some(false)
        throw OutOfMemoryError("injected allocation failure")
      calls += 1
      allocations += 1
      val slab = Slab(allocations, new Array[Int](block))
      live += slab
      slab
    def release(slab: Slab): Unit =
      if slab.released then doubleReleases += 1
      else
        slab.released = true
        live -= slab
    def copy(from: Slab, to: Slab): Unit =
      val ordinal = copyCalls
      copyCalls += 1
      if failCopy.contains(ordinal) then
        hit = Some(true)
        throw IllegalStateException("injected copy failure")
      Array.copy(from.rows, 0, to.rows, 0, block)

  /** What the real tables looked like after a failed attempt and before the retry. */
  final case class Aftermath(threw: Boolean, ids: Vector[Vector[Int]], live: Int)

  final class Rig(val tables: Vector[KvPages[Slab]], val store: Store):
    var asked = 0
    var allocatedBefore = 0
    var failed = Option.empty[Aftermath]
    var rowsInFailure = Option.empty[String]
    var faultKind = Option.empty[Boolean]
    var idsBefore = Vector.empty[Vector[Int]]
  type Real = Rig

  final case class Fault(copy: Boolean, ordinal: Int)

  enum Cmd:
    case Append(table: Int, rows: Int)
    case Prepare(table: Int, from: Int, until: Int, fault: Option[Fault])
    case Write(table: Int, rows: Int)
    case Truncate(table: Int, keep: Int)
    case Share(target: Int, source: Int, tokens: Int)

  final case class Table(rows: Vector[Int], prepared: Int, labels: Vector[Int]):
    def committed: Int = rows.length
  final case class Ref(tables: Vector[Table], nextLabel: Int, nextValue: Int)

  val properties = Seq(
    "every committed row read through a table agrees with the row map",
    "each live allocation has one reference per mapping and is released once",
    "needed agrees with the allocations a prepare makes",
    "a failed prepare keeps the target and returns what it took, and the retry matches a clean append")

  def setup(draw: Draw): Shape = Shape(draw.between(2, 4), block * draw.between(2, 5) - draw.pick(Seq(0, 0, 1, 17)))

  def fresh(s: Shape): (Rig, Ref) =
    val store = Store()
    (Rig(Vector.fill(s.tables)(KvPages(s.capacity, store.allocate, store.release, store.copy)), store),
      Ref(Vector.fill(s.tables)(Table(Vector.empty, 0, Vector.empty)), 0, 0))

  // ---- the model ----

  private def owners(ref: Ref, label: Int): Int = ref.tables.map(_.labels.count(_ == label)).sum

  /** The pages a preparation of `from` until `until` has to give a fresh page, in order. */
  private def changed(ref: Ref, t: Int, from: Int, until: Int): Seq[Int] =
    if from >= until then Nil
    else
      val table = ref.tables(t)
      (from / block until Math.ceilDiv(until, block)).filter(i => i >= table.labels.length || owners(ref, table.labels(i)) > 1)

  private def prepared(ref: Ref, t: Int, from: Int, until: Int): Ref =
    val table = ref.tables(t)
    val fresh = changed(ref, t, from, until)
    val labels = fresh.zipWithIndex.foldLeft(table.labels) { case (l, (i, n)) =>
      val label = ref.nextLabel + n
      if i < l.length then l.updated(i, label) else l :+ label
    }
    ref.copy(tables = ref.tables.updated(t, table.copy(labels = labels, prepared = Math.max(table.prepared, until))), nextLabel = ref.nextLabel + fresh.length)

  private def written(ref: Ref, t: Int, rows: Int): Ref =
    val table = ref.tables(t)
    ref.copy(tables = ref.tables.updated(t, table.copy(rows = table.rows ++ Vector.tabulate(rows)(ref.nextValue + _))), nextValue = ref.nextValue + rows)

  private def truncated(ref: Ref, t: Int, keep: Int): Ref =
    val table = ref.tables(t)
    ref.copy(tables = ref.tables.updated(t, Table(table.rows.take(keep), keep, table.labels.take(Math.ceilDiv(keep, block)))))

  private def shared(ref: Ref, target: Int, source: Int, tokens: Int): Ref =
    val from = ref.tables(source)
    ref.copy(tables = ref.tables.updated(target, Table(from.rows.take(tokens), tokens, from.labels.take(tokens / block))))

  /** Whether the failure asked for is reached by this preparation. */
  private def fails(ref: Ref, t: Int, from: Int, until: Int, fault: Option[Fault]): Boolean =
    val fresh = changed(ref, t, from, until)
    fault.exists(f => if f.copy then f.ordinal < fresh.count(_ < ref.tables(t).labels.length) else f.ordinal < fresh.length)

  // ---- commands ----

  def draw(s: Shape, ref: Ref, rnd: Draw): Option[Cmd] =
    val seams = (0 to s.capacity / block).map(_ * block)
    val t = rnd.below(s.tables)
    val table = ref.tables(t)
    rnd.below(20) match
      case n if n < 8 =>
        val room = s.capacity - table.committed
        Option.when(room > 0)(Cmd.Append(t, rnd.nearSeam(1, room, seams.map(_ - table.committed))))
      case n if n < 11 =>
        val from  = rnd.nearSeam(0, table.prepared, seams)
        val until = rnd.nearSeam(from, s.capacity, seams)
        Some(Cmd.Prepare(t, from, until, Option.when(rnd.chance(40))(Fault(rnd.chance(50), rnd.below(3)))))
      case n if n < 13 =>
        val room = table.prepared - table.committed
        Option.when(room > 0)(Cmd.Write(t, rnd.between(1, room)))
      case n if n < 16 => Some(Cmd.Truncate(t, rnd.nearSeam(0, table.prepared, seams)))
      case _ =>
        val source = rnd.below(s.tables)
        val whole = (0 to ref.tables(source).committed / block).map(_ * block).filter(_ <= s.capacity)
        Option.when(whole.nonEmpty)(Cmd.Share(t, source, rnd.pick(whole)))

  def legal(s: Shape, ref: Ref, cmd: Cmd): Boolean = cmd match
    case Cmd.Append(t, n)           => n >= 1 && ref.tables(t).committed + n <= s.capacity
    case Cmd.Prepare(t, from, u, fault) =>
      0 <= from && from <= ref.tables(t).prepared && from <= u && u <= s.capacity && (fault.isEmpty || fails(ref, t, from, u, fault))
    case Cmd.Write(t, n)            => n >= 1 && ref.tables(t).committed + n <= ref.tables(t).prepared && privateRange(ref, t, ref.tables(t).committed, n)
    case Cmd.Truncate(t, keep)      => 0 <= keep && keep <= ref.tables(t).prepared
    case Cmd.Share(t, src, tokens)  => tokens >= 0 && tokens % block == 0 && tokens <= s.capacity && tokens <= ref.tables(src).committed

  /** Writes belong to pages that only their table maps: they were prepared for it. */
  private def privateRange(ref: Ref, t: Int, from: Int, rows: Int): Boolean =
    (from / block to (from + rows - 1) / block).forall(i => owners(ref, ref.tables(t).labels(i)) == 1)

  private def put(rig: Rig, ref: Ref, t: Int, rows: Int): Unit =
    val from = ref.tables(t).committed
    for p <- from until from + rows do rig.tables(t)(p / block).rows(p % block) = ref.nextValue + (p - from)

  private def snapshot(rig: Rig, threw: Boolean) = Aftermath(threw, rig.tables.map(_.pages.map(_.id).toVector), rig.store.live.size)

  private def prepare(rig: Rig, ref: Ref, t: Int, from: Int, until: Int, fault: Option[Fault]): Ref =
    rig.asked = rig.tables(t).needed(from, until)
    rig.idsBefore = rig.tables.map(_.pages.map(_.id).toVector)
    rig.allocatedBefore = rig.store.allocations
    rig.failed = None
    rig.store.calls = 0
    rig.store.copyCalls = 0
    rig.store.failAllocation = fault.filterNot(_.copy).map(_.ordinal)
    rig.store.failCopy = fault.filter(_.copy).map(_.ordinal)
    rig.store.hit = None
    val threw = fault match
      case None =>
        rig.tables(t).prepare(from, until) // an exception here is not expected: it propagates
        false
      case Some(_) =>
        try
          rig.tables(t).prepare(from, until)
          false
        catch case _: OutOfMemoryError | _: IllegalStateException => true
    rig.faultKind = rig.store.hit
    rig.store.failAllocation = None
    rig.store.failCopy = None
    if fault.isDefined then
      rig.failed = Some(snapshot(rig, threw))
      // The rows must be readable between the failure and the retry, not only after it.
      rig.rowsInFailure = if threw then rowsAgree(rig, ref) else None
      if threw then
        rig.store.calls = 0
        rig.store.copyCalls = 0
        rig.tables(t).prepare(from, until)
    prepared(ref, t, from, until)

  def run(s: Shape, rig: Rig, ref: Ref, cmd: Cmd): Ref = cmd match
    case Cmd.Append(t, n) =>
      val from = ref.tables(t).committed
      val next = prepare(rig, ref, t, from, from + n, None)
      put(rig, next, t, n)
      written(next, t, n)
    case Cmd.Prepare(t, from, until, fault) => prepare(rig, ref, t, from, until, fault)
    case Cmd.Write(t, n) =>
      rig.failed = None
      put(rig, ref, t, n)
      written(ref, t, n)
    case Cmd.Truncate(t, keep) =>
      rig.failed = None
      rig.tables(t).truncate(keep)
      truncated(ref, t, keep)
    case Cmd.Share(t, src, tokens) =>
      rig.failed = None
      rig.tables(t).shareFrom(rig.tables(src), tokens)
      shared(ref, t, src, tokens)

  // ---- properties ----

  private def rowsAgree(rig: Rig, after: Ref): Option[String] =
    (for t <- after.tables.indices; p <- 0 until after.tables(t).committed
         if rig.tables(t)(p / block).rows(p % block) != after.tables(t).rows(p)
    yield s"table $t row $p: expected ${after.tables(t).rows(p)}, read ${rig.tables(t)(p / block).rows(p % block)}").headOption

  private def accounting(rig: Rig, after: Ref): Option[String] =
    val mapped = rig.tables.flatMap(_.pages).toSet
    val cells  = for t <- after.tables.indices; i <- after.tables(t).labels.indices yield (t, i)
    val real   = (t: Int, i: Int) => rig.tables(t)(i).id
    val label  = (t: Int, i: Int) => after.tables(t).labels(i)
    val wrongShape = rig.tables.indices.find(t => rig.tables(t).pages.length != after.tables(t).labels.length)
    wrongShape.map(t => s"table $t maps ${rig.tables(t).pages.length} pages, the model ${after.tables(t).labels.length}").orElse {
      cells.flatMap(a => cells.map(b => (a, b))).collectFirst {
        case (a, b) if (real.tupled(a) == real.tupled(b)) != (label.tupled(a) == label.tupled(b)) =>
          s"cells $a and $b: same allocation is ${real.tupled(a) == real.tupled(b)}, the model says ${label.tupled(a) == label.tupled(b)}"
      }
    }.orElse(Option.when(rig.store.doubleReleases > 0)(s"${rig.store.doubleReleases} pages were released twice"))
      .orElse(Option.when(rig.store.live != mapped)(s"live allocations ${rig.store.live.map(_.id).toSeq.sorted} but mapped ${mapped.map(_.id).toSeq.sorted}"))
      .orElse(Option.when(rig.store.live.size != after.tables.flatMap(_.labels).toSet.size)(s"${rig.store.live.size} live allocations, the model has ${after.tables.flatMap(_.labels).toSet.size} distinct pages"))

  override def fired(rig: Rig, cmd: Cmd): Option[Boolean] = cmd match
    case Cmd.Prepare(_, _, _, Some(fault)) => Some(rig.faultKind.contains(fault.copy))
    case _                                 => None

  def verify(property: String, s: Shape, rig: Rig, before: Ref, cmd: Cmd, after: Ref): Option[Failure] =
    val state = after.tables.map(t => s"rows ${t.committed}, prepared ${t.prepared}, pages ${t.labels}").mkString("; ")
    property match
      case p if p == properties(0) => rowsAgree(rig, after).map(Failure(p, s"row map agrees ($state)", _))
      case p if p == properties(1) => accounting(rig, after).map(Failure(p, s"allocations as the model ($state)", _))
      case p if p == properties(2) =>
        cmd match
          case Cmd.Prepare(t, from, until, _) =>
            val expected = changed(before, t, from, until).length
            Option.when(rig.asked != expected)(Failure(p, s"$expected pages needed for $from until $until, tables ($state)", s"${rig.asked}"))
          case Cmd.Append(t, n) =>
            val from = before.tables(t).committed
            val expected = changed(before, t, from, from + n).length
            Option.when(rig.asked != expected || rig.store.allocations - rig.allocatedBefore != expected)(
              Failure(p, s"$expected pages for appending $n rows at $from", s"needed ${rig.asked}, allocated ${rig.store.allocations - rig.allocatedBefore}"))
          case _ => None
      case p =>
        cmd match
          case Cmd.Prepare(t, from, until, fault) =>
            rig.failed.flatMap { aftermath =>
              val expectFail = fails(before, t, from, until, fault)
              if aftermath.threw != expectFail then Some(Failure(p, s"failure ${if expectFail then "expected" else "not expected"} for $fault at $from until $until", s"threw ${aftermath.threw}", "fault"))
              else if aftermath.threw && !rig.faultKind.contains(fault.exists(_.copy)) then Some(Failure(p, s"the injected ${if fault.exists(_.copy) then "copy" else "allocation"} failure to be the one that threw", s"${rig.faultKind}", "phase"))
              else if aftermath.threw && aftermath.ids != rig.idsBefore then Some(Failure(p, s"tables keep their pages ${rig.idsBefore}", s"${aftermath.ids}", "leases"))
              else rig.rowsInFailure.map(Failure(p, "committed rows readable after the failure and before the retry", _, "rows"))
            }.orElse(rig.failed.flatMap(a => Option.when(a.threw && a.live != before.tables.flatMap(_.labels).toSet.size)(
              Failure(p, s"${before.tables.flatMap(_.labels).toSet.size} live pages after the failure", s"${a.live}", "live"))))
              .orElse(rowsAgree(rig, after).map(Failure(p, s"the retry matches a clean append ($state)", _, "rows")))
              .orElse(accounting(rig, after).map(Failure(p, s"the retry matches a clean append ($state)", _, "accounting")))
          case _ => None

  def smaller(s: Shape, cmd: Cmd): Seq[Cmd] = cmd match
    case Cmd.Append(t, n)           => Seq(n - 1, n / 2, n - n % block).filter(_ >= 1).distinct.map(Cmd.Append(t, _))
    case Cmd.Prepare(t, f, u, fault) => fault.map(_ => Cmd.Prepare(t, f, u, None)).toSeq ++ Seq(u - 1, u - u % block).filter(_ > f).distinct.map(Cmd.Prepare(t, f, _, fault)) ++ Seq(f - 1, 0).filter(_ >= 0).distinct.map(Cmd.Prepare(t, _, u, fault))
    case Cmd.Write(t, n)            => Seq(n - 1, n / 2).filter(_ >= 1).distinct.map(Cmd.Write(t, _))
    case Cmd.Truncate(t, keep)      => Seq(keep - 1, keep - keep % block, 0).filter(_ >= 0).distinct.map(Cmd.Truncate(t, _))
    case Cmd.Share(t, src, tokens)  => Seq(tokens - block, 0).filter(_ >= 0).distinct.map(Cmd.Share(t, src, _))

  def show(cmd: Cmd): String = cmd match
    case Cmd.Append(t, n)              => s"table $t: prepare and write $n rows after its committed rows"
    case Cmd.Prepare(t, f, u, fault)   => s"table $t: prepare($f, $u)${fault.fold("")(x => s" failing at ${if x.copy then "copy" else "allocation"} ${x.ordinal}, then retry")}"
    case Cmd.Write(t, n)               => s"table $t: write $n prepared rows"
    case Cmd.Truncate(t, keep)         => s"table $t: truncate($keep)"
    case Cmd.Share(t, src, tokens)     => s"table $t: shareFrom(table $src, $tokens)"
  def showSetup(s: Shape): String = s"${s.tables} tables of capacity ${s.capacity}, pages of $block rows"
