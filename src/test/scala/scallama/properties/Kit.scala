package scallama.properties

import scallama.CardSuite
import java.util.Random
import scala.util.control.NonFatal

/** A seeded source of choices. */
final class Draw(seed: Long):
  private val random = Random(seed)
  def below(n: Int): Int                 = random.nextInt(n)
  def between(low: Int, high: Int): Int  = low + random.nextInt(high - low + 1)
  def chance(percent: Int): Boolean      = below(100) < percent
  def pick[A](choices: Seq[A]): A        = choices(below(choices.length))

  /** A number in `low..high`, in half of the cases within one of `seams` (a seam and its neighbours). */
  def nearSeam(low: Int, high: Int, seams: Seq[Int]): Int =
    val near = seams.flatMap(s => Seq(s - 1, s, s + 1)).filter(n => n >= low && n <= high)
    if near.nonEmpty && chance(50) then pick(near) else between(low, high)

/** What went wrong: which property, and what the reference and the real object said. `kind` is
  * the fault phase or the exception type, so that a shrunk trace keeps failing in the same way.
  */
final case class Failure(property: String, expected: String, actual: String, kind: String = "")

/** One thing under test. The reference state `Ref` is immutable, so the legality of a command
  * is decided against the reference alone and an engine defect cannot change which commands
  * are drawn; the real object `Real` is changed by [[run]].
  */
trait Target:
  type Setup
  type Cmd
  type Real
  type Ref

  def properties: Seq[String]
  def setup(draw: Draw): Setup
  def fresh(setup: Setup): (Real, Ref)
  def draw(setup: Setup, ref: Ref, rnd: Draw): Option[Cmd]
  def legal(setup: Setup, ref: Ref, cmd: Cmd): Boolean

  /** Applies `cmd` to the real object and says what the reference becomes. */
  def run(setup: Setup, real: Real, ref: Ref, cmd: Cmd): Ref

  /** Checks one property after a command; `before` and `after` are the reference around it. */
  def verify(property: String, setup: Setup, real: Real, before: Ref, cmd: Cmd, after: Ref): Option[Failure]

  /** Simpler versions of a command: arguments moved toward the seams the property is about. */
  def smaller(setup: Setup, cmd: Cmd): Seq[Cmd]
  def show(cmd: Cmd): String

  /** Whether the fault `cmd` asked for hit its phase (None: it asked for none). A case whose fault
    * never fired is redrawn, and the hits are counted per configuration.
    */
  def fired(real: Real, cmd: Cmd): Option[Boolean] = None

  /** Called when a run, drawn or replayed, is over: releases what the real object holds. */
  def finish(real: Real): Unit = ()
  def showSetup(setup: Setup): String

/** The properties `checked` of one target, all after each command of one drawn case: the
  * cases do not depend on the property, so one pass checks them all. A failure names the
  * property that failed.
  */
final class Property[T <: Target](val target: T, val checked: Seq[String]):
  import target.*

  /** The first of `among` that fails after a command. */
  private def check(among: Seq[String], s: Setup, real: Real, before: Ref, cmd: Cmd, after: Ref): Option[Failure] =
    among.iterator.flatMap(verify(_, s, real, before, cmd, after)).nextOption()

  /** Commands run while drawing cases, so that a suite can say how much it did. */
  var executed = 0

  /** A failing trace: where it first diverged and how. */
  final case class Found(setup: Setup, trace: List[Cmd], at: Int, failure: Failure)

  private def raised(e: Throwable): Failure = Failure("raised", "no exception", e.toString, e.getClass.getName)

  /** Replays a trace checking the properties `among`; `Left(())` when a command is not legal, else the first failure. */
  private def replay(s: Setup, trace: List[Cmd], among: Seq[String]): Either[Unit, Option[(Int, Failure)]] =
    val (real, start) = fresh(s)
    @scala.annotation.tailrec
    def go(rest: List[Cmd], ref: Ref, index: Int): Either[Unit, Option[(Int, Failure)]] = rest match
      case Nil => Right(None)
      case cmd :: tail =>
        if !legal(s, ref, cmd) then Left(())
        else
          val outcome =
            try
              val after = run(s, real, ref, cmd)
              check(among, s, real, ref, cmd, after).toLeft(after)
            catch case NonFatal(e) => Left(raised(e))
          outcome match
            case Left(failure) if among.contains(failure.property) || failure.property == "raised" => Right(Some((index, failure)))
            case Left(_)                                                                       => go(tail, ref, index + 1)
            case Right(after)                                                                  => go(tail, after, index + 1)
    try go(trace, start, 0) finally finish(real)

  /** Fault commands drawn and fault commands that hit their phase, over all cases. */
  var faults = 0
  var hits   = 0

  /** Draws and runs one case from its seed; the trace is cut at the first failure. `None` for a case
    * that passed; `Left(())` for one whose fault never fired (it is redrawn, not counted as a pass).
    */
  def attempt(seed: Long, minCommands: Int, maxCommands: Int): Either[Unit, Option[Found]] =
    val rnd = Draw(seed)
    val s   = setup(rnd)
    val length = rnd.between(minCommands, maxCommands)
    val (real, start) = fresh(s)
    var unfired = false
    @scala.annotation.tailrec
    def go(left: Int, ref: Ref, done: List[Cmd]): Option[(List[Cmd], Failure)] =
      if left == 0 || unfired then None
      else Iterator.continually(draw(s, ref, rnd)).take(30).flatten.find(legal(s, ref, _)) match
        case None => None
        case Some(cmd) =>
          val outcome =
            try
              executed += 1
              val after = run(s, real, ref, cmd)
              fired(real, cmd).foreach { hit =>
                faults += 1
                if hit then hits += 1 else unfired = true
              }
              check(checked, s, real, ref, cmd, after).toLeft(after)
            catch case NonFatal(e) => Left(raised(e))
          outcome match
            case Left(failure) => Some(((cmd :: done).reverse, failure))
            case Right(after)  => go(left - 1, after, cmd :: done)
    val drawn = try go(length, start, Nil) finally finish(real)
    if unfired && drawn.isEmpty then Left(())
    else Right(drawn.map { (cmds, failure) =>
      // A failure that a replay does not repeat is reported as it was drawn, unshrunk: it is a finding too.
      replay(s, cmds, checked).toOption.flatten.fold(Found(s, cmds, cmds.length - 1, failure.copy(actual = s"${failure.actual} (not repeated by a replay)")))((at, f) => Found(s, cmds, at, f))
    })

  /** A shrunk trace is checked for the property that failed alone, as if it were the only one
    * asked for, so that another property failing earlier on the way does not stop the shrinking.
    */
  private def failsSame(s: Setup, trace: List[Cmd], original: Failure): Option[(Int, Failure)] =
    val among = if checked.contains(original.property) then Seq(original.property) else checked
    replay(s, trace, among).toOption.flatten.filter((_, f) => f.property == original.property && f.kind == original.kind)

  /** Deletes chunks of commands, then single commands, then simplifies arguments, keeping a
    * candidate only if it is legal and fails the same property.
    */
  def shrink(found: Found): Found =
    val s = found.setup
    def candidates(trace: List[Cmd]): Iterator[List[Cmd]] =
      val n = trace.length
      val sizes = Iterator.iterate(n / 2)(_ / 2).takeWhile(_ >= 1).toList.distinct
      val deletions = for size <- sizes.iterator; from <- Iterator.range(0, n - size + 1) yield trace.take(from) ++ trace.drop(from + size)
      val smaller1 = for i <- trace.indices.iterator; alt <- smaller(s, trace(i)).iterator if alt != trace(i) yield trace.updated(i, alt)
      (deletions ++ smaller1).filter(_ != trace)
    @scala.annotation.tailrec
    def loop(current: Found, budget: Int): Found =
      val better = candidates(current.trace).take(budget).flatMap { c =>
        failsSame(s, c, current.failure).map((at, f) => Found(s, c.take(at + 1), at, f))
      }.nextOption()
      better match
        case Some(next) if budget > 0 => loop(next, budget - 1)
        case _                        => current
    loop(found, 2000)

  def report(base: Long, seed: Long, original: Found, minimal: Found): String =
    val lines = minimal.trace.zipWithIndex.map((c, i) => s"  ${if i == minimal.at then ">" else " "}$i. ${show(c)}")
    s"""property failed: ${minimal.failure.property} (checked: ${checked.mkString("; ")})
       |base seed $base, case seed $seed, ${original.trace.length} commands shrunk to ${minimal.trace.length}
       |setup: ${showSetup(minimal.setup)}
       |minimal trace:
       |${lines.mkString("\n")}
       |first divergent command: #${minimal.at} ${show(minimal.trace(minimal.at))}
       |expected: ${minimal.failure.expected}
       |actual:   ${minimal.failure.actual}""".stripMargin

object Property:
  val baseSeed: Long = 20261201L

  /** SCALLAMA_PROPERTY_CASES raises (or lowers) the number of cases of every suite. */
  def cases(default: Int): Int =
    sys.env.get("SCALLAMA_PROPERTY_CASES").flatMap(_.toIntOption).filter(_ > 0).getOrElse(default)

/** A suite that checks properties; a failing case is reported with its shrunk trace. */
trait PropertySuite extends CardSuite:
  /** One test that checks every property of `target` in one pass over the cases. */
  def checkAll[T <: Target](name: String, target: T, defaultCases: Int, minCommands: Int, maxCommands: Int): Unit =
    test(name)(runProperties(target, target.properties, defaultCases, minCommands, maxCommands))

  def runProperty[T <: Target](target: T, property: String, defaultCases: Int, minCommands: Int, maxCommands: Int): Unit =
    runProperties(target, Seq(property), defaultCases, minCommands, maxCommands)

  /** Draws the cases once and checks each of `properties` after every command; the first failure
    * is shrunk and reported with its property and seeds. A case whose fault did not fire is redrawn
    * (up to three times as many seeds), and a configuration that drew faults and hit none fails.
    */
  def runProperties[T <: Target](target: T, properties: Seq[String], defaultCases: Int, minCommands: Int, maxCommands: Int): Unit =
    val prop  = Property(target, properties)
    val property = properties.mkString("; ")
    val wanted = Property.cases(defaultCases)
    val tries = Iterator.from(0).take(3 * wanted).map { i =>
      val seed = Property.baseSeed + 7919L * i
      (seed, prop.attempt(seed, minCommands, maxCommands))
    }
    @scala.annotation.tailrec
    def draw(left: Int, ran: Int): (Int, Option[(Long, prop.Found)]) =
      if left == 0 || !tries.hasNext then (ran, None)
      else tries.next() match
        case (_, Left(_))              => draw(left, ran)
        case (seed, Right(Some(found))) => (ran, Some((seed, found)))
        case (_, Right(None))          => draw(left - 1, ran + 1)
    val (ran, first) = draw(wanted, 0)
    println(s"$property: $ran cases, ${prop.executed} commands run, faults hit ${prop.hits} of ${prop.faults}")
    first.foreach { (seed, found) => fail(prop.report(Property.baseSeed, seed, found, prop.shrink(found))) }
    if prop.faults > 0 then assert(prop.hits > 0, s"$property: faults were drawn but none hit its phase")
    assert(ran >= wanted / 2, s"$property: only $ran of $wanted cases kept their fault (redrawn too often)")
