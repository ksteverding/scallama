package scallama

import scala.util.Random

/** The length of the assistant's bursts for several requests, chosen from what was measured:
  * a device and a text are made up here, and the choice has to find what is best for them.
  */
class DraftLengthSuite extends munit.FunSuite:
  import DraftLength.{Round, Work}

  /** A device: the time of a pass by its rows and of a step of the assistant by its requests, in nanoseconds. */
  private final case class Device(pass: Int => Double, step: Int => Double)

  /** A pass that reads its weights once for up to eight rows and goes another, dearer way for more. */
  private val rowsOfEight = Device(rows => if rows <= 8 then 10e6 + 0.3e6 * rows else 16e6 + 0.9e6 * rows, lanes => 0.1e6 + 0.1e6 * lanes)
  /** A pass in which every row costs nearly what the first does. */
  private val dearRows = Device(rows => 4e6 + 4e6 * rows, lanes => 1e6 * lanes)
  /** A pass of which the rows are a small part. */
  private val cheapRows = Device(rows => 20e6 + 0.1e6 * rows, lanes => 0.3e6)

  /** The tokens a nanosecond that bursts of `k` give on `device`, a round being the pass and the assistant's steps, where a token drafted at place `i` is kept with `shares(i)`. */
  private def truth(device: Device, shares: Int => Double, lanes: Int, others: Int, k: Int): Double =
    val expected = (0 until k).scanLeft(1.0)((so, place) => so * shares(place)).tail.sum
    (others + lanes * (1 + expected)) / (device.pass(others + lanes * (1 + k)) + k * device.step(lanes))

  /** Runs `rounds` rounds of `lanes` requests at work and returns the lengths chosen in the last hundred. */
  private def atWork(device: Device, shares: Int => Double, lanes: Int, others: Int, most: Int, rounds: Int = 1200, seed: Int = 5): Seq[Int] =
    val length = DraftLength()
    val work = Work(lanes, others, dense = false)
    val random = Random(seed)
    (0 until rounds).map { _ =>
      val k = length.choose(work, most)
      length.passed(Round(work, k), ((device.pass(others + lanes * (1 + k)) + k * device.step(lanes)) * (0.95 + 0.1 * random.nextDouble())).toLong)
      for _ <- 0 until lanes do
        val kept = (0 until k).takeWhile(place => random.nextDouble() < shares(place)).length
        (0 until kept).foreach(length.checked(_, wasKept = true))
        if kept < k then length.checked(kept, wasKept = false)
      k
    }.takeRight(100)

  private def best(device: Device, shares: Int => Double, lanes: Int, others: Int, most: Int): Int =
    (0 to most).maxBy(truth(device, shares, lanes, others, _))

  /** What was chosen is within 3% of the best there is, in all but the choices that look beside it. */
  private def nearBest(device: Device, shares: Int => Double, lanes: Int, others: Int, most: Int): Unit =
    val chosen = atWork(device, shares, lanes, others, most)
    val top    = truth(device, shares, lanes, others, best(device, shares, lanes, others, most))
    val near   = chosen.count(k => truth(device, shares, lanes, others, k) >= 0.97 * top)
    assert(near >= 90, s"$lanes requests and $others others, at most $most: chose ${chosen.groupMapReduce(identity)(_ => 1)(_ + _).toSeq.sorted}, best ${best(device, shares, lanes, others, most)}")

  test("one request is drafted for as far as its rows go with one reading of the weights") {
    assertEquals(best(rowsOfEight, _ => 0.9, lanes = 1, others = 0, most = 12), 7)
    nearBest(rowsOfEight, _ => 0.9, lanes = 1, others = 0, most = 12)
    // Tokens that are kept less often are worth fewer steps of the assistant.
    assertEquals(best(rowsOfEight, _ => 0.6, lanes = 1, others = 0, most = 12), 4)
    nearBest(rowsOfEight, _ => 0.6, lanes = 1, others = 0, most = 12)
  }

  test("four requests take short bursts where a pass of more than eight rows goes a dearer way") {
    assertEquals(best(rowsOfEight, _ => 0.7, lanes = 4, others = 0, most = 5), 1)
    nearBest(rowsOfEight, _ => 0.7, lanes = 4, others = 0, most = 5)
    nearBest(rowsOfEight, _ => 0.7, lanes = 3, others = 1, most = 5)
  }

  test("where every row costs a pass, or the assistant guesses badly, nothing is drafted") {
    assertEquals(best(dearRows, _ => 0.7, lanes = 4, others = 0, most = 5), 0)
    assertEquals(atWork(dearRows, _ => 0.7, lanes = 4, others = 0, most = 5).count(_ == 0) >= 90, true)
    assertEquals(best(rowsOfEight, _ => 0.02, lanes = 2, others = 0, most = 5), 0)
    assert(atWork(rowsOfEight, _ => 0.02, lanes = 2, others = 0, most = 5).count(_ == 0) >= 90)
  }

  test("where rows cost little and the assistant guesses well, the bursts are as long as they may be") {
    assertEquals(best(cheapRows, place => 0.9 - 0.02 * place, lanes = 4, others = 0, most = 5), 5)
    nearBest(cheapRows, place => 0.9 - 0.02 * place, lanes = 4, others = 0, most = 5)
    nearBest(cheapRows, place => 0.9 - 0.02 * place, lanes = 8, others = 0, most = 3)
  }

  test("a text that turns hard to guess shortens the bursts while it is being written") {
    val length = DraftLength()
    val work = Work(2, 0, dense = false)
    val random = Random(11)
    def rounds(n: Int, share: Double): Seq[Int] = (0 until n).map { _ =>
      val k = length.choose(work, 5)
      length.passed(Round(work, k), (cheapRows.pass(2 * (1 + k)) + k * cheapRows.step(2)).toLong)
      for _ <- 0 until 2 do
        val kept = (0 until k).takeWhile(_ => random.nextDouble() < share).length
        (0 until kept).foreach(length.checked(_, wasKept = true))
        if kept < k then length.checked(kept, wasKept = false)
      k
    }
    assert(rounds(400, 0.9).takeRight(50).count(_ == 5) >= 45)
    // On this device a row is a two-hundredth of a pass, so a burst pays while one token in some dozens is kept.
    assert(rounds(600, 0.0).takeRight(50).count(_ <= 1) >= 45)
    assert(rounds(600, 0.9).takeRight(50).count(_ == 5) >= 45)
  }

  test("a round that something held up does not keep a length that pays at rest") {
    val length = DraftLength()
    val work = Work(1, 0, dense = false)
    val random = Random(7)
    // The first trials of a length of one, and later one round in a hundred, take ten times as long.
    val chosen = (0 until 600).map { round =>
      val k = length.choose(work, 2)
      val held = round == DraftLength.Trials || round % 100 == 99
      length.passed(Round(work, k), ((cheapRows.pass(1 + k) + k * cheapRows.step(1)) * (if held then 10 else 1)).toLong)
      val kept = (0 until k).takeWhile(_ => random.nextDouble() < 0.8).length
      (0 until kept).foreach(length.checked(_, wasKept = true))
      if kept < k then length.checked(kept, wasKept = false)
      k
    }
    assertEquals(best(cheapRows, _ => 0.8, lanes = 1, others = 0, most = 2), 2)
    assert(chosen.slice(10, 60).count(_ == 2) >= 45, chosen.take(60))
    assert(chosen.drop(60).count(_ == 2) >= 480, chosen.groupMapReduce(identity)(_ => 1)(_ + _))
  }

  test("nothing to draft for, or no room for a draft, is no burst") {
    val length = DraftLength()
    assertEquals(length.choose(Work(0, 4, false), 5), 0)
    assertEquals(length.choose(Work(4, 0, false), 0), 0)
  }

  test("empty confidence trials back off and a successful refresh resumes drafting") {
    val length = DraftLength()
    val work = Work(2, 0, false)
    for _ <- 1 to DraftLength.Trials do length.passed(Round(work, 0), 100)
    for _ <- 1 to DraftLength.Trials do
      assertEquals(length.choose(work, 3), 1)
      length.attempted(Round(work, 1), full = false)
    val choices = Vector.fill(2 * DraftLength.Refresh)(length.choose(work, 3))
    assertEquals(choices.count(_ == 1), 2)
    assertEquals(choices.count(_ == 0), choices.size - 2)
    length.attempted(Round(work, 1), full = true)
    assertEquals(length.choose(work, 3), 1)
  }

  test("a trial cut short in one lane falls back to the length every lane can supply") {
    val length = DraftLength()
    val work = Work(2, 0, false)
    for _ <- 1 to DraftLength.Trials do
      length.passed(Round(work, 0), 100)
      length.passed(Round(work, 1), 100)
      length.attempted(Round(work, 2), full = false)
    val choices = Vector.fill(DraftLength.Refresh)(length.choose(work, 3))
    assertEquals(choices.count(_ == 1), DraftLength.Refresh - 1)
    assertEquals(choices.count(_ == 2), 1)
  }

  test("the elapsed round includes consuming its own verdict before the next round begins") {
    val length = DraftLength()
    val work = Work(1, 0, false)
    for cycle <- 0 until DraftLength.Trials do
      val start = 1000L * cycle
      // Proposal and verification take 50, consuming the kept tokens takes another 150.
      length.await(Round(work, 1), start)
      length.finish(2, dense = false, start + 200)
      length.await(Round(work, 0), start + 200)
      length.finish(1, dense = false, start + 300)
    // A burst gives 1.5 tokens in 200, a plain step gives one in 100.
    assertEquals(length.choose(work, 1), 0)
  }

  test("separate evaluations, retirement, and a change of output mode discard an awaited sample") {
    val work = Work(1, 0, false)
    val length = DraftLength()
    length.passed(Round(work, 0), 10)
    length.await(Round(work, 0), 0)
    length.invalidate()
    length.finish(1, false, 10000)
    length.await(Round(work, 0), 10000)
    length.finish(1, true, 20000)
    assertEquals(length.choose(work, 1), 0)
    length.await(Round(work, 0), 20000)
    length.finish(1, false, 20010)
    assertEquals(length.choose(work, 1), 1)
  }

  test("equal verification widths do not share trials across lane counts or dense outputs") {
    val length = DraftLength()
    val two = Work(2, 0, false)
    val one = Work(1, 2, false)
    val dense = two.copy(dense = true)
    for work <- Seq(one, two, dense); _ <- 1 to DraftLength.Trials do length.passed(Round(work, 0), 100)
    for _ <- 1 to DraftLength.Trials do length.passed(Round(two, 1), 100)
    assertEquals(Round(one, 1).rows, Round(two, 1).rows)
    assertEquals(length.choose(two, 2), 2)
    assertEquals(length.choose(one, 2), 1)
    assertEquals(length.choose(dense, 2), 1)
  }
