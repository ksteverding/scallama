package scallama.properties

import scallama.gguf.GgufFile
import scallama.model.{Input, Sources, Transformer, VerificationShortage}

/** Explicitly widened passes of the CPU model, as lookup makes them: several lanes, each with a
  * pending input and some proposals, scored in one pass that asks for a row after every checked
  * input (`evalTogetherEach`, retryable). The reference is scalar decoding: for each lane a fresh
  * sequence that reads the committed tokens and then one input at a time. Greedy verdicts are
  * taken from the scalar rows, the real session is rewound to the kept proposals, and the next
  * pending input is the correction or bonus the scalar rows give. In the faulty variant the pass
  * fails at a chosen phase from the input upload to readback. The plain retry of the original
  * one-row batch is compared with the scalar twin.
  */
final class WidenedPassTarget(file: GgufFile, faulty: Boolean, maxBatch: Int) extends Target:
  import WidenedPassTarget.*

  final case class Shape(lanes: Int, start: Int)
  type Setup = Shape

  /** One lane of a pass: `k` proposals, the first `agree` of which are the scalar greedy tokens. */
  final case class Ask(lane: Int, k: Int, agree: Int)
  final case class Cmd(asks: Vector[Ask], phase: Option[PassFault])
  final case class Lane(committed: Vector[Int], pending: Int)
  final case class Ref(lanes: Vector[Lane])

  final class Rig(val shape: Shape):
    val tap   = PassBackend()
    val model = Transformer(tap, file, maxBatch = maxBatch)
    val sessions: Vector[model.Session] = Vector.fill(shape.lanes)(model.newSession(64))
    var problem = Option.empty[String]
    var shortage = false
  type Real = Rig

  val properties = Seq(if faulty then Retry else Verified)

  def setup(draw: Draw): Shape = Shape(draw.between(1, 4), draw.between(6, 30))

  private def prefix(lane: Int, n: Int): Vector[Int] = Vector.tabulate(n)(i => 1 + (lane * 5 + i * 3 + i / 4) % 16)
  private def argmax(row: Array[Float]): Int = row.indices.maxBy(row(_))

  /** A fresh sequence that has read `tokens`, and the logits after them. */
  private def scalar(rig: Rig, tokens: Vector[Int]): (rig.model.Session, Array[Float]) =
    val session = rig.model.newSession(64)
    (session, session.eval(tokens.map(Input.token).toArray).clone())

  def fresh(s: Shape): (Rig, Ref) =
    val rig = Rig(s)
    val lanes = Vector.tabulate(s.lanes) { l =>
      val tokens = prefix(l, s.start + l)
      val row = rig.sessions(l).eval(tokens.map(Input.token).toArray).clone()
      Lane(tokens, argmax(row))
    }
    (rig, Ref(lanes))

  def draw(s: Shape, ref: Ref, rnd: Draw): Option[Cmd] =
    val order = Vector.range(0, s.lanes).filter(_ => rnd.chance(70)).take(maxBatch)
    val lanes = if order.isEmpty then Vector(rnd.below(s.lanes)) else order
    val asks = lanes.foldLeft(Vector.empty[Ask]) { (acc, lane) =>
      val room = maxBatch - acc.map(1 + _.k).sum - (lanes.length - acc.length - 1)
      val k = if room <= 1 then 0 else rnd.between(0, Math.min(4, room - 1))
      acc :+ Ask(lane, k, rnd.between(0, k))
    }
    val widened = asks.exists(_.k > 0)
    Some(Cmd(asks, Option.when(faulty && widened)(rnd.pick(PassFault.perSlot))))

  def legal(s: Shape, ref: Ref, cmd: Cmd): Boolean =
    cmd.asks.nonEmpty && cmd.asks.map(_.lane).distinct.length == cmd.asks.length && cmd.asks.forall(a => a.lane < s.lanes && a.k >= 0 && a.agree >= 0 && a.agree <= a.k &&
      ref.lanes(a.lane).committed.length + 1 + a.k < 60) && cmd.asks.map(1 + _.k).sum <= maxBatch &&
      (cmd.phase.isDefined == (faulty && cmd.asks.exists(_.k > 0)))

  /** What scalar decoding gives for a lane: the proposals, the rows after each checked input, and how many proposals are kept. */
  private final case class Scalar(proposals: Vector[Int], rows: Vector[Array[Float]], kept: Int)

  private def lookahead(rig: Rig, lane: Lane, ask: Ask): Scalar =
    val (session, first) = scalar(rig, lane.committed)
    val row0 = session.eval(Array(Input.token(lane.pending))).clone()
    val (proposals, rows) = (0 until ask.k).foldLeft((Vector.empty[Int], Vector(row0))) { case ((props, rows), j) =>
      val token = if j < ask.agree then argmax(rows.last) else 1 + (argmax(rows.last) + 3 + j * 5) % 16
      (props :+ token, rows :+ session.eval(Array(Input.token(token))).clone())
    }
    val kept = proposals.indices.takeWhile(j => proposals(j) == argmax(rows(j))).length
    val _ = first
    Scalar(proposals, rows, kept)

  def run(s: Shape, rig: Rig, ref: Ref, cmd: Cmd): Ref =
    rig.problem = None
    rig.shortage = false
    rig.tap.fired = None
    val ahead = cmd.asks.map(a => a -> lookahead(rig, ref.lanes(a.lane), a))
    val parts = ahead.map((a, sc) => (rig.sessions(a.lane), (Vector(ref.lanes(a.lane).pending) ++ sc.proposals).map(Input.token).toArray))
    rig.tap.armed = cmd.phase
    val rows: Vector[Vector[Array[Float]]] =
      try rig.model.evalTogetherEach(parts, Sources.none, cmd.asks.map(1 + _.k), None, () => (), retryable = true).map(_.collect { case r: Array[Float] => r.clone() }.toVector).toVector
      catch case _: VerificationShortage =>
        rig.shortage = true
        rig.tap.armed = None
        // The retry of the original batch: the pending input of each lane alone.
        rig.model.evalTogether(parts.map((session, inputs) => (session, inputs.take(1)))).map(r => Vector(r.clone())).toVector
    rig.tap.armed = None
    rig.problem = cmd.phase.filterNot(p => rig.tap.fired.contains(p) && rig.shortage).map(p => s"no verification shortage at $p")
    val lanes = ahead.zip(rows).foldLeft(ref.lanes) { case (all, ((ask, sc), got)) =>
      val lane = all(ask.lane)
      val session = rig.sessions(ask.lane)
      val kept = if rig.shortage then 0 else sc.kept
      if !rig.shortage && ask.k > 0 then
        WidenedPassTarget.proposed.incrementAndGet()
        (if kept == ask.k then WidenedPassTarget.all else if kept == 0 then WidenedPassTarget.none else WidenedPassTarget.partial).incrementAndGet(): Unit
      val committed = lane.committed ++ Vector(lane.pending) ++ sc.proposals.take(kept)
      val expectedRows = sc.rows.take(got.length)
      val worst = got.zip(expectedRows).map((a, b) => a.zip(b).map((x, y) => Math.abs(x - y)).maxOption.getOrElse(0f)).maxOption.getOrElse(0f)
      val reached = if rig.shortage then session.position else session.truncate(committed.length)
      def tokens = Vector.tabulate(session.position)(i => session.history(i).fold(identity)((_, _) => -1))
      val problem =
        if got.length != (if rig.shortage then 1 else ask.k + 1) then Some(s"lane ${ask.lane}: ${got.length} rows returned")
        else if worst > 1e-4f then Some(s"lane ${ask.lane}: rows differ from scalar decoding by $worst")
        else if reached != committed.length || session.position != committed.length then Some(s"lane ${ask.lane}: position ${session.position} (rewound to $reached), expected ${committed.length} for pending and $kept kept proposals of ${ask.k}")
        else if tokens != committed then Some(s"lane ${ask.lane}: committed ids differ from the scalar twin's (first difference at ${tokens.zip(committed).takeWhile(_ == _).length})")
        else None
      rig.problem = rig.problem.orElse(problem)
      all.updated(ask.lane, Lane(committed, argmax(sc.rows(kept))))
    }
    Ref(lanes)

  override def fired(rig: Rig, cmd: Cmd): Option[Boolean] = cmd.phase.map(p => rig.tap.fired.contains(p) && rig.shortage)

  def verify(property: String, s: Shape, rig: Rig, before: Ref, cmd: Cmd, after: Ref): Option[Failure] =
    rig.problem.map(Failure(property, if faulty then "positions, rows and committed ids of the plain twin after the retry" else "the rows, positions and committed ids of scalar decoding", _, cmd.phase.fold("verified")(_.toString)))

  def smaller(s: Shape, cmd: Cmd): Seq[Cmd] =
    val fewer = if cmd.asks.length > 1 then cmd.asks.indices.map(i => cmd.copy(asks = cmd.asks.patch(i, Nil, 1))) else Nil
    val shorter = cmd.asks.indices.flatMap { i =>
      val a = cmd.asks(i)
      Seq(a.copy(k = a.k - 1, agree = Math.min(a.agree, a.k - 1)), a.copy(agree = a.agree - 1)).filter(n => n.k >= 0 && n.agree >= 0).map(n => cmd.copy(asks = cmd.asks.updated(i, n)))
    }
    (fewer ++ shorter).map(c => if c.asks.exists(_.k > 0) then c else c.copy(phase = None)).filter(_ != cmd)

  def show(cmd: Cmd): String = cmd.asks.map(a => s"lane ${a.lane}: pending + ${a.k} proposals (${a.agree} as scalar decoding would draw them)").mkString("pass of ", "; ", "") +
    cmd.phase.fold("")(p => s", fails at $p, then plain retry")
  def showSetup(s: Shape): String = s"${s.lanes} lanes read from ${s.start} tokens, maxBatch $maxBatch"

object WidenedPassTarget:
  /** Lanes widened with proposals, and those of them that kept some but not all: so that a suite can say what it exercised. */
  val proposed = java.util.concurrent.atomic.AtomicInteger(0)
  val partial  = java.util.concurrent.atomic.AtomicInteger(0)
  val all      = java.util.concurrent.atomic.AtomicInteger(0)
  val none     = java.util.concurrent.atomic.AtomicInteger(0)
  val Retry    = "after a failed widened pass the plain retry has the positions, rows and committed ids of the plain twin"
  val Verified = "a widened pass gives the rows scalar decoding gives and commits exactly the pending input and the kept proposals"
