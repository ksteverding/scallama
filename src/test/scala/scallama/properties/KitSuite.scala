package scallama.properties

/** The kit itself: one pass over the cases checks every property of a target, and a failure
  * names the property that failed and the seeds that repeat it.
  */
class KitSuite extends PropertySuite:
  /** A counter moved by steps of `low` to `high`: it must not go below zero, nor reach five. */
  private final class Counter(low: Int, high: Int) extends Target:
    type Setup = Unit
    type Cmd   = Int
    type Real  = Array[Int]
    type Ref   = Int

    val properties = Seq("the count is not negative", "the count stays below five")
    def setup(draw: Draw): Unit                            = ()
    def fresh(s: Unit): (Array[Int], Int)                  = (Array(0), 0)
    def draw(s: Unit, ref: Int, rnd: Draw): Option[Int]    = Some(rnd.between(low, high))
    def legal(s: Unit, ref: Int, cmd: Int): Boolean        = cmd != 0
    def run(s: Unit, real: Array[Int], ref: Int, cmd: Int): Int =
      real(0) = real(0) + cmd
      ref + cmd
    def verify(property: String, s: Unit, real: Array[Int], before: Int, cmd: Int, after: Int): Option[Failure] =
      if property == properties(0) then Option.when(real(0) < 0)(Failure(property, "0 or more", s"${real(0)}"))
      else Option.when(real(0) >= 5)(Failure(property, "below 5", s"${real(0)}"))
    def smaller(s: Unit, cmd: Int): Seq[Int] = if cmd.abs > 1 then Seq(cmd.sign) else Nil
    def show(cmd: Int): String               = s"add $cmd"
    def showSetup(s: Unit): String           = "a counter from 0"

  private def failure(counter: Counter): String =
    intercept[munit.FailException](runProperties(counter, counter.properties, 20, 8, 24)).getMessage

  test("one pass over the cases names the property that failed, and the seeds that repeat it") {
    for (counter, failed) <- Seq(Counter(1, 2) -> 1, Counter(-2, -1) -> 0) do
      val said = failure(counter)
      assert(said.contains(s"property failed: ${counter.properties(failed)} (checked: "), said)
      assert(said.contains(s"base seed ${Property.baseSeed}, case seed "), said)
      assert(said.contains("minimal trace:"), said)
  }

