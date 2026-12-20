package scallama.properties

import scala.util.chaining.*
import scallama.backend.{Backend, CpuBackend, KvCacheType, KvOut, KvOutFixture, KvPool, Span}

/** The pages one pooled cache has out, on the CPU backend, against a table of which page each
  * slot holds and which pages have a host copy. What a slot holds is read back the way the
  * engine reads it, through attention, and compared with a plain cache that stores the same
  * rows in the same order (the construction `KvOutSuite` uses for one fixed arrangement).
  */
final class KvOutTarget(format: KvCacheType) extends Target:
  import KvOutFixture.*

  private val pooled = Vector(0, 2)
  private val pageBytes: Long =
    if format == KvCacheType.Q8 then 2L * KvPool.Rows * KvCacheType.q8RowBytes(width) else 2L * KvPool.Rows * width * 4

  type Setup = Unit
  /** `layer` indexes the pooled layers (0 is layer 0, 1 is layer 2). */
  enum Cmd:
    case PageOut(layer: Int, slot: Int)
    case PageIn(layer: Int, page: Int, slot: Int)
    case LetGo(page: Int)
  final case class Ref(held: Vector[Vector[Int]], out: Vector[Set[Int]], kept: Int)

  final class Rig(val backend: Backend):
    val pool = KvPool.inPlace(layout, first, pages)
    val cache: backend.KvCache = filled()
    backend.poolKv(cache, Some(pool))
    val out: KvOut[backend.KvCache, backend.Buf] = backend.outKv(layout)
    for l <- pooled do
      out.pageOut(cache, l, 0)
      out.pageOut(cache, l, 1)
      out.pageDown(cache, l, until, 0, 4)
      out.pageDown(cache, l, until + KvPool.Rows, 1, 5)
    backend.cutKv(cache, until, positions - until - newest, positions)

    private def filled(): backend.KvCache = plain(Seq((positions, 0, 0)))

    /** A cache with no pool that stores `segments` (rows, at, from) one after another in passes of at most 8 rows. */
    def plain(segments: Seq[(Int, Int, Int)]): backend.KvCache =
      val c = backend.kvCache(layout)
      for (rows, at, from) <- segments; piece <- 0 until rows by 8 do
        val n = Math.min(8, rows - piece)
        val (k, v) = (backend.alloc(n * width), backend.alloc(n * width))
        backend.write(k, keys.slice((from + piece) * width, (from + piece + n) * width), n * width)
        backend.write(v, values.slice((from + piece) * width, (from + piece + n) * width), n * width)
        for l <- layout.layers.indices do backend.kvStore(c, l, Span(0, n, at + piece), k, v)
      c

    def seen(c: backend.KvCache, layer: Int): List[Float] =
      val window = if layer == 1 then 7 else Int.MaxValue
      val (q, o) = (backend.alloc(queries.length), backend.alloc(queries.length))
      backend.write(q, queries, queries.length)
      backend.attention(q, c, layer, Span(0, 5, until + 8), heads, kvHeads, headDim, 0.35f, window, o)
      val got = new Array[Float](queries.length)
      backend.read(o, 0, got)
      got.toList
  type Real = Rig

  val properties = Seq(
    "what each slot holds is what the table says, read through attention",
    "pages are out, held and let go as the table says, and the host bytes are those of the copies kept")

  def setup(draw: Draw): Unit = ()
  def fresh(s: Unit): (Rig, Ref) = (Rig(CpuBackend(kvCacheType = format)), Ref(Vector.fill(2)(Vector(4, 5, 2, 3)), Vector.fill(2)(Set(0, 1)), 0))

  def draw(s: Unit, ref: Ref, rnd: Draw): Option[Cmd] =
    val layer = rnd.below(2)
    rnd.below(10) match
      case n if n < 4 => Some(Cmd.PageOut(layer, rnd.below(pages)))
      case n if n < 9 =>
        val coming = ref.out(layer).toVector.sorted
        Option.when(coming.nonEmpty)(Cmd.PageIn(layer, rnd.pick(coming), rnd.below(pages)))
      case _ => Some(Cmd.LetGo(rnd.between(ref.kept, 6)))

  def legal(s: Unit, ref: Ref, cmd: Cmd): Boolean = cmd match
    case Cmd.PageOut(l, slot) => slot >= 0 && slot < pages
    case Cmd.PageIn(l, page, slot) =>
      slot >= 0 && slot < pages && ref.out(l)(page) && ref.out(l)(ref.held(l)(slot)) &&
        ref.held(l).indexOf(page).pipe(at => at < 0 || at == slot)
    case Cmd.LetGo(page) => page >= ref.kept && page <= 6 && ref.held.forall(_.forall(_ >= page))

  def run(s: Unit, rig: Rig, ref: Ref, cmd: Cmd): Ref = cmd match
    case Cmd.PageOut(l, slot) =>
      rig.out.pageOut(rig.cache, pooled(l), slot)
      ref.copy(out = ref.out.updated(l, ref.out(l) + ref.held(l)(slot)))
    case Cmd.PageIn(l, page, slot) =>
      rig.out.pageIn(rig.cache, pooled(l), page, slot)
      ref.copy(held = ref.held.updated(l, ref.held(l).updated(slot, page)))
    case Cmd.LetGo(page) =>
      rig.out.letGo(page)
      ref.copy(out = ref.out.map(_.filter(_ >= page)), kept = page)

  def verify(property: String, s: Unit, rig: Rig, before: Ref, cmd: Cmd, after: Ref): Option[Failure] =
    property match
      case p if p == properties(0) =>
        pooled.indices.collectFirst(Function.unlift { i =>
          val order = after.held(i)
          val expected = rig.plain(Seq((first, 0, 0)) ++ order.indices.map(j => (KvPool.Rows, first + j * KvPool.Rows, pageRow(order(j)))) :+ ((newest, until, positions - newest)))
          val got = rig.seen(rig.cache, pooled(i))
          val want = rig.seen(expected, pooled(i))
          Option.when(!got.lazyZip(want).forall((a, b) => Math.abs(a - b) <= 0f))(
            Failure(properties(0), s"layer ${pooled(i)} attends over pages $order as a plain cache holding them would", s"different scores (first at ${got.zip(want).indexWhere(_ != _)})"))
        })
      case p =>
        val seen = for i <- pooled.indices; page <- 0 to 5 yield (i, page, rig.out.out(pooled(i), page), after.out(i)(page) && page >= after.kept)
        seen.collectFirst { case (i, page, real, expected) if real != expected => Failure(p, s"layer ${pooled(i)} page $page out = $expected (copies ${after.out(i).toSeq.sorted}, kept from ${after.kept})", s"$real") }
          .orElse {
            val expected = pageBytes * after.out.map(_.count(_ >= after.kept)).sum
            Option.when(rig.out.hostBytes != expected)(Failure(p, s"host bytes $expected for copies ${after.out.map(_.toSeq.sorted)}", s"${rig.out.hostBytes}"))
          }
          .orElse(pooled.indices.collectFirst { case i if (0 until pages).map(rig.pool.page(pooled(i), _)).toList != after.held(i).toList =>
            Failure(p, s"layer ${pooled(i)} slots hold ${after.held(i)}", s"${(0 until pages).map(rig.pool.page(pooled(i), _)).toList}")
          })

  override def finish(rig: Rig): Unit = rig.out.close()

  def smaller(s: Unit, cmd: Cmd): Seq[Cmd] = cmd match
    case Cmd.LetGo(page)         => Option.when(page > 0)(Cmd.LetGo(page - 1)).toSeq
    case Cmd.PageIn(l, pg, slot) => Option.when(slot > 0)(Cmd.PageIn(l, pg, slot - 1)).toSeq ++ Option.when(l > 0)(Cmd.PageIn(0, pg, slot))
    case Cmd.PageOut(l, slot)    => Option.when(slot > 0)(Cmd.PageOut(l, slot - 1)).toSeq ++ Option.when(l > 0)(Cmd.PageOut(0, slot))

  def show(cmd: Cmd): String = cmd match
    case Cmd.PageOut(l, slot)      => s"layer ${pooled(l)}: pageOut(slot $slot)"
    case Cmd.PageIn(l, pg, slot)   => s"layer ${pooled(l)}: pageIn(page $pg, slot $slot)"
    case Cmd.LetGo(page)           => s"letGo($page)"
  def showSetup(s: Unit): String = s"CPU backend, ${format}, pool of $pages slots after $first rows, pages 0 and 1 out and pages 4 and 5 down into slots 0 and 1"
