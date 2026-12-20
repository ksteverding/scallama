package scallama.properties

import scallama.backend.{Backend, CpuBackend, KvLayout, Span}
import scallama.model.{Input, Reading, SessionHistory, SourceId}

/** `SessionHistory` against a plain vector of identities, a simulation of the physical slots of
  * every ring of keys (for each slot, which absolute position wrote it last), and the CPU
  * backend's own rings: every row written carries values of its own, so a query at the next
  * position reads the same from the ring as from a dense cache only if the rows of its window
  * are the ones the identities say. The real code decides a cut with one number
  * (`rewindFloor`); the simulation decides it from the slots.
  */
object HistoryTarget extends Target:
  /** `ahead` is the widest pass the layout was built for. */
  final case class Shape(positions: Int, windows: Vector[Int], ahead: Int):
    def layout: KvLayout = KvLayout.windowed(positions, windows.map(_ => 2), windows)(_ => ahead)
    /** The rings that wrap: layers with a capacity below the context. */
    def rings: Vector[(Int, Int)] =
      windows.map(w => (Math.min(positions.toLong, w.toLong - 1 + ahead).toInt, w)).filter((cap, _) => cap < positions).distinct
  type Setup = Shape

  /** A piece of an append: one token, or the rows of one block that must stay in one pass. */
  enum Part:
    case Token(id: Int)
    case Block(rows: Int)
    def size: Int = this match
      case Token(_)  => 1
      case Block(n)  => n

  enum Cmd:
    case Append(parts: Vector[Part])
    case Cut(keep: Int)
    case Retake(keep: Int, chunk: Int)

  final case class Ref(ids: Vector[Input], blocks: Vector[Int], slots: Vector[Vector[Int]]):
    def length: Int = ids.length

  /** The real history, its two physical caches, and what its last command reported. */
  final class Rig(val shape: Shape, val history: SessionHistory):
    val backend: Backend = CpuBackend()
    val ring: backend.KvCache  = backend.kvCache(shape.layout)
    val dense: backend.KvCache = backend.kvCache(shape.positions, Seq.fill(shape.windows.length)(2))
    var reached = 0
    var kept = Vector.empty[Input]
    var version = 0
    private val query = Vector(0.8f, -0.3f)

    /** Stores rows `at` until `at + n` in both caches, each row with values nobody wrote before. */
    def store(at: Int, n: Int): Unit =
      val rows = Vector.tabulate(n) { i => version += 1; (at + i, version) }
      def values(scale: Float) = rows.flatMap((p, v) => Seq(Math.sin(v * 0.7 + scale).toFloat, Math.cos(v * 1.3 + p * scale).toFloat)).toArray
      val (k, v) = (backend.alloc(2 * n), backend.alloc(2 * n))
      backend.write(k, values(0.1f), 2 * n)
      backend.write(v, values(2.9f), 2 * n)
      for l <- shape.windows.indices do
        backend.kvStore(ring, l, Span(0, n, at), k, v)
        backend.kvStore(dense, l, Span(0, n, at), k, v)

    /** What the query of row `at` reads in `layer`, with the window of the rows a resume at `at + 1` needs, from the ring and from the dense cache. */
    def read(layer: Int, at: Int): (List[Float], List[Float]) =
      val q = backend.alloc(2)
      backend.write(q, query.toArray, 2)
      def from(cache: backend.KvCache) =
        val out = backend.alloc(2)
        backend.attention(q, cache, layer, Span(0, 1, at), 1, 1, 2, 0.6f, if shape.windows(layer) == Int.MaxValue then Int.MaxValue else shape.windows(layer) - 1, out)
        val got = new Array[Float](2)
        backend.read(out, 0, got)
        got.toList
      (from(ring), from(dense))
  type Real = Rig

  val properties = Seq(
    "takesBack agrees with whether the needed predecessor rows survive the proposed writes",
    "length, identities and common prefix agree with the vector, also for a shorter prompt",
    "a cut keeps exactly the position from which the window can resume",
    "taking back a suffix and appending it again restores the transcript from the model's cut",
    "the rows a resume needs read from the ring as a dense cache holds them")

  def setup(draw: Draw): Shape =
    val windows = Vector.fill(draw.between(1, 3))(draw.pick(Seq(1, 4, 5, 6, 7, 8, 9, Int.MaxValue)))
    Shape(draw.between(24, 64), windows, draw.between(1, 5))

  def fresh(s: Shape): (Rig, Ref) =
    (Rig(s, SessionHistory(s.layout)), Ref(Vector.empty, Vector.empty, s.rings.map((cap, _) => Vector.fill(cap)(-1))))

  // ---- the reference ----

  private def written(s: Shape, slots: Vector[Vector[Int]], from: Int, rows: Int): Vector[Vector[Int]] =
    s.rings.indices.toVector.map(r => (from until from + rows).foldLeft(slots(r))((v, p) => v.updated(p % s.rings(r)._1, p)))

  private def resumable(s: Shape, slots: Vector[Vector[Int]], cut: Int): Boolean =
    s.rings.indices.forall { r =>
      val (cap, window) = s.rings(r)
      (Math.max(0, cut - window + 1) until cut).forall(q => slots(r)(q % cap) == q)
    }

  /** The cut a request for `keep` rows ends in: not inside a block, and one the slots can resume from. */
  private def cutTo(s: Shape, ref: Ref, keep: Int): Int =
    val end  = Math.max(0, Math.min(keep, ref.length))
    val snap = Iterator.iterate(end)(_ - 1).dropWhile(c => c > 0 && c < ref.length && ref.blocks(c) >= 0 && ref.blocks(c - 1) == ref.blocks(c)).next()
    if snap == 0 || resumable(s, ref.slots, snap) then snap else 0

  private def takesBack(s: Shape, ref: Ref, n: Int, keepNew: Int): Boolean =
    resumable(s, written(s, ref.slots, ref.length, n), ref.length + keepNew)

  private def inputsOf(parts: Vector[Part], at: Int): Vector[Input] =
    parts.foldLeft((Vector.empty[Input], at)) { case ((acc, position), part) =>
      part match
        case Part.Token(id) => (acc :+ Input.token(id), position + 1)
        case Part.Block(n)  =>
          val source = SourceId(position, Reading.Together)
          (acc ++ Vector.tabulate(n)(Input.row(source, _)), position + n)
    }._1

  private def blocksOf(parts: Vector[Part], at: Int): Vector[Int] =
    parts.foldLeft((Vector.empty[Int], at)) { case ((acc, position), part) =>
      part match
        case Part.Token(_) => (acc :+ -1, position + 1)
        case Part.Block(n) => (acc ++ Vector.fill(n)(position), position + n)
    }._1

  private def appended(s: Shape, ref: Ref, inputs: Vector[Input], blocks: Vector[Int]): Ref =
    Ref(ref.ids ++ inputs, ref.blocks ++ blocks, written(s, ref.slots, ref.length, inputs.length))

  /** The suffix as passes of index ranges that keep every block whole, each of at most `limit` rows. */
  private def passes(blocks: Vector[Int], limit: Int): Vector[Range] =
    val units = blocks.indices.foldLeft(Vector.empty[Range]) { (acc, i) =>
      if i > 0 && blocks(i) >= 0 && blocks(i) == blocks(i - 1) then acc.init :+ (acc.last.start to i) else acc :+ (i to i)
    }
    units.foldLeft(Vector.empty[Range]) { (acc, unit) =>
      if acc.nonEmpty && acc.last.length + unit.length <= limit then acc.init :+ (acc.last.start to unit.last) else acc :+ unit
    }

  // ---- commands ----

  def draw(s: Shape, ref: Ref, rnd: Draw): Option[Cmd] =
    val ends   = s.rings.flatMap((cap, w) => Seq(cap, cap + w - 1, 2 * cap))
    val seams  = (s.rings.flatMap((cap, w) => Seq(ref.length - cap + w - 1, ref.length - cap)) :+ ref.length).filter(_ >= 0)
    rnd.below(10) match
      case n if n < 6 => Option.when(ref.length + 1 <= s.positions)(Cmd.Append(partsFor(s, ref, rnd, ends)))
      case n if n < 9 => Option.when(ref.length > 0)(Cmd.Cut(rnd.nearSeam(0, ref.length, seams)))
      case _          => Option.when(ref.length > 0)(Cmd.Retake(rnd.nearSeam(0, ref.length, seams), rnd.between(1, s.ahead)))

  private def partsFor(s: Shape, ref: Ref, rnd: Draw, ends: Seq[Int]): Vector[Part] =
    val width = Math.min(s.ahead, s.positions - ref.length)
    val rows  = rnd.nearSeam(1, width, ends.map(_ - ref.length))
    @scala.annotation.tailrec
    def fill(left: Int, acc: Vector[Part]): Vector[Part] =
      if left == 0 then acc
      else if left >= 2 && rnd.chance(35) then
        val size = rnd.between(2, left)
        fill(left - size, acc :+ Part.Block(size))
      else fill(left - 1, acc :+ Part.Token(rnd.below(6)))
    fill(rows, Vector.empty)

  def legal(s: Shape, ref: Ref, cmd: Cmd): Boolean = cmd match
    case Cmd.Append(parts) =>
      val rows = parts.map(_.size).sum
      parts.nonEmpty && rows <= s.ahead && ref.length + rows <= s.positions && parts.forall { case Part.Block(n) => n >= 2; case _ => true }
    case Cmd.Cut(keep)       => keep >= 0 && keep <= ref.length
    case Cmd.Retake(keep, c) => keep >= 0 && keep <= ref.length && c >= 1 && c <= s.ahead

  def run(s: Shape, rig: Rig, ref: Ref, cmd: Cmd): Ref = cmd match
    case Cmd.Append(parts) =>
      val (ids, blocks) = (inputsOf(parts, ref.length), blocksOf(parts, ref.length))
      rig.history.append(ids.toArray)
      rig.store(ref.length, ids.length)
      appended(s, ref, ids, blocks)
    case Cmd.Cut(keep) =>
      rig.reached = rig.history.reachable(keep)
      rig.history.truncate(rig.reached)
      cutRef(ref, cutTo(s, ref, keep))
    case Cmd.Retake(keep, chunk) =>
      val modelCut = cutTo(s, ref, keep)
      rig.reached = rig.history.reachable(keep)
      rig.kept = ref.ids
      rig.history.truncate(rig.reached)
      val base = cutRef(ref, modelCut)
      // The model decides what is appended again; if the engine cut elsewhere the property says so.
      if rig.reached != modelCut then base
      else
        val (tail, tailBlocks) = (ref.ids.drop(modelCut), ref.blocks.drop(modelCut))
        passes(tailBlocks, chunk).foldLeft(base) { (r, range) =>
          val pass = tail.slice(range.start, range.end + 1)
          rig.history.append(pass.toArray)
          rig.store(r.length, pass.length)
          appended(s, r, pass, tailBlocks.slice(range.start, range.end + 1))
        }

  private def cutRef(ref: Ref, cut: Int): Ref = ref.copy(ids = ref.ids.take(cut), blocks = ref.blocks.take(cut))

  // ---- properties ----

  def verify(property: String, s: Shape, rig: Rig, before: Ref, cmd: Cmd, after: Ref): Option[Failure] =
    val h = rig.history
    val shown = Vector.tabulate(h.length)(h(_))
    property match
      case p if p == properties(0) =>
        (for n <- 1 to s.ahead; k <- 0 to n yield (n, k)).collectFirst {
          case (n, k) if h.takesBack(n, k) != takesBack(s, after, n, k) =>
            Failure(p, s"takesBack($n, $k) = ${takesBack(s, after, n, k)} at length ${after.length}, ring slots ${after.slots}", s"${h.takesBack(n, k)}")
        }
      case p if p == properties(1) =>
        val perturbed = after.ids.indices.map(j => (j, after.ids.updated(j, Input.token(99))))
        if h.length != after.length then Some(Failure(p, s"length ${after.length}", s"${h.length}"))
        else if !after.ids.indices.forall(i => h(i) == after.ids(i)) then Some(Failure(p, show(after.ids), show(shown)))
        else if h.commonPrefix(after.ids.toArray) != after.length then Some(Failure(p, s"common prefix ${after.length}", s"${h.commonPrefix(after.ids.toArray)}"))
        else
          perturbed.collectFirst { case (j, other) if h.commonPrefix(other.toArray) != j => Failure(p, s"common prefix $j", s"${h.commonPrefix(other.toArray)}") }
            .orElse(after.ids.indices.collectFirst { case j if h.commonPrefix(after.ids.take(j).toArray) != j => Failure(p, s"common prefix $j of a prompt of $j", s"${h.commonPrefix(after.ids.take(j).toArray)}") })
            .orElse(Option.when(h.commonPrefix((after.ids :+ Input.token(1)).toArray) != after.length)(Failure(p, s"common prefix ${after.length}", "longer prompt differs")))
      case p if p == properties(2) =>
        cmd match
          case Cmd.Cut(keep) =>
            val expected = cutTo(s, before, keep)
            Option.when(rig.reached != expected)(
              Failure(p, s"reachable($keep) = $expected from length ${before.length}, ring slots ${before.slots}, blocks ${before.blocks}", s"${rig.reached}"))
          case _ => None
      case p if p == properties(3) =>
        cmd match
          case Cmd.Retake(keep, _) =>
            val modelCut = cutTo(s, before, keep)
            if rig.reached != modelCut then Some(Failure(p, s"the cut of the model, $modelCut", s"${rig.reached}"))
            else Option.when(rig.kept != after.ids || shown != after.ids)(Failure(p, s"transcript ${show(rig.kept)}", s"${show(shown)} (cut at ${rig.reached} for keep $keep)"))
          case _ => None
      case p =>
        if h.length == 0 then None
        else s.windows.indices.filter(l => s.windows(l) > 1).collectFirst(Function.unlift { l =>
          val (ring, dense) = rig.read(l, h.length - 1)
          Option.when(!ring.lazyZip(dense).forall((a, b) => Math.abs(a - b) <= 1e-5f))(
            Failure(p, s"layer $l (window ${s.windows(l)}) at ${h.length} reads $dense as a dense cache does", s"$ring from the ring (slots ${after.slots})"))
        })

  def smaller(s: Shape, cmd: Cmd): Seq[Cmd] = cmd match
    case Cmd.Append(parts) =>
      parts.indices.filter(_ => parts.length > 1).map(i => Cmd.Append(parts.patch(i, Nil, 1))) ++
        parts.indices.flatMap(i => parts(i) match
          case Part.Block(n) => Seq(Cmd.Append(parts.updated(i, Part.Token(0)))) ++ Option.when(n > 2)(Cmd.Append(parts.updated(i, Part.Block(n - 1)))).toSeq
          case _             => Seq.empty)
    case Cmd.Cut(keep)       => Seq(keep - 1, keep / 2).filter(_ >= 0).distinct.map(Cmd.Cut(_))
    case Cmd.Retake(keep, c) => Seq(Cmd.Cut(keep)) ++ Seq(c - 1).filter(_ >= 1).map(Cmd.Retake(keep, _)) ++ Seq(keep - 1).filter(_ >= 0).map(Cmd.Retake(_, c))

  private def show(ids: Vector[Input]): String = ids.map(i => if i.isToken then i.toString else s"b${i.source.hashCode % 100}").mkString("[", " ", "]")
  def show(cmd: Cmd): String = cmd match
    case Cmd.Append(parts)   => s"append ${parts.map { case Part.Token(i) => s"$i"; case Part.Block(n) => s"block of $n" }.mkString("[", " ", "]")}"
    case Cmd.Cut(keep)       => s"truncate(reachable($keep))"
    case Cmd.Retake(k, c)    => s"take back to the model's cut for $k and append the suffix again in passes of $c"
  def showSetup(s: Shape): String = s"context ${s.positions}, windows ${s.windows.map(w => if w == Int.MaxValue then "dense" else w.toString).mkString(",")}, write-ahead ${s.ahead}, rings (capacity, window) ${s.rings}"
