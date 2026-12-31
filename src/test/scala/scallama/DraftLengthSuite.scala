package scallama

import scala.util.Random

/** The length of the assistant's bursts for several requests, chosen from what was measured:
  * a device and a text are made up here, and the choice has to find what is best for them.
  */
class DraftLengthSuite extends munit.FunSuite:
  import DraftLength.{Round, Work}

  /** A device: the time of a pass by its rows and of a step of the assistant by its requests, in nanoseconds.
    * With `whole` a step drafts tokens for any length at once.
    */
  private final case class Device(pass: Int => Double, step: Int => Double, whole: Boolean = false):
    def round(lanes: Int, others: Int, k: Int): Double =
      pass(others + lanes * (1 + k)) + (if whole then k.min(1) else k) * step(lanes)
    def lengths(most: Int): Seq[Int] = if whole then DraftLength.blockLengths(most) else 0 to most

  /** A pass that reads its weights once for up to eight rows and goes another, dearer way for more. */
  private val rowsOfEight = Device(rows => if rows <= 8 then 10e6 + 0.3e6 * rows else 16e6 + 0.9e6 * rows, lanes => 0.1e6 + 0.1e6 * lanes)
  /** A pass in which every row costs nearly what the first does. */
  private val dearRows = Device(rows => 4e6 + 4e6 * rows, lanes => 1e6 * lanes)
  /** A pass of which the rows are a small part. */
  private val cheapRows = Device(rows => 20e6 + 0.1e6 * rows, lanes => 0.3e6)
  /** A draft that costs more than half a pass, whatever its length. */
  private val block = Device(rows => 20e6 + 0.8e6 * rows, lanes => 14e6, whole = true)

  /** The tokens a nanosecond that bursts of `k` give on `device`, a round being the pass and the assistant's steps, where a token drafted at place `i` is kept with `shares(i)`. */
  private def truth(device: Device, shares: Int => Double, lanes: Int, others: Int, k: Int): Double =
    val expected = (0 until k).scanLeft(1.0)((so, place) => so * shares(place)).tail.sum
    (others + lanes * (1 + expected)) / device.round(lanes, others, k)

  /** Runs `rounds` rounds of `lanes` requests at work and returns the lengths chosen in the last hundred. */
  private def atWork(device: Device, shares: Int => Double, lanes: Int, others: Int, most: Int, rounds: Int = 1200, seed: Int = 5): Seq[Int] =
    val length = DraftLength()
    val work = Work(lanes, others, dense = false)
    val random = Random(seed)
    (0 until rounds).map { _ =>
      val k = length.choose(work, most, device.whole)
      length.passed(Round(work, k), (device.round(lanes, others, k) * (0.95 + 0.1 * random.nextDouble())).toLong)
      for _ <- 0 until lanes do
        val kept = (0 until k).takeWhile(place => random.nextDouble() < shares(place)).length
        (0 until kept).foreach(length.checked(_, wasKept = true))
        if kept < k then length.checked(kept, wasKept = false)
      k
    }.takeRight(100)

  private def best(device: Device, shares: Int => Double, lanes: Int, others: Int, most: Int): Int =
    device.lengths(most).maxBy(truth(device, shares, lanes, others, _))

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

  test("a draft that is computed at once is as long as pays, though a short one would lose") {
    assert(truth(block, _ => 0.65, lanes = 1, others = 0, k = 1) < truth(block, _ => 0.65, lanes = 1, others = 0, k = 0))
    assertEquals(best(block, _ => 0.65, lanes = 1, others = 0, most = 15), 8)
    nearBest(block, _ => 0.65, lanes = 1, others = 0, most = 15)
    assertEquals(best(block, _ => 0.9, lanes = 1, others = 0, most = 15), 15)
    nearBest(block, _ => 0.9, lanes = 1, others = 0, most = 15)
    assertEquals(best(block, _ => 0.9, lanes = 4, others = 0, most = 7), 7)
    nearBest(block, _ => 0.9, lanes = 4, others = 0, most = 7)
    assertEquals(best(block, _ => 0.2, lanes = 1, others = 0, most = 15), 0)
    nearBest(block, _ => 0.2, lanes = 1, others = 0, most = 15)
  }

  test("drafts computed at once come back soon after a text that was hard to guess") {
    val length = DraftLength()
    val work = Work(1, 0, dense = false)
    val random = Random(3)
    def rounds(n: Int, share: Double): Seq[Int] = (0 until n).map { _ =>
      val k = length.choose(work, 15, whole = true)
      length.passed(Round(work, k), block.round(1, 0, k).toLong)
      val kept = (0 until k).takeWhile(_ => random.nextDouble() < share).length
      (0 until kept).foreach(length.checked(_, wasKept = true))
      if kept < k then length.checked(kept, wasKept = false)
      k
    }
    assert(rounds(600, 0.05).takeRight(400).count(_ > 0) <= 20)
    assert(rounds(300, 0.9).takeRight(150).count(_ >= 8) >= 140)
  }

  test("drafts computed at once grow within a short answer that is easy to guess") {
    val length = DraftLength()
    val work = Work(1, 0, dense = false)
    val random = Random(7)
    def rounds(n: Int, share: Double): Seq[Int] = (0 until n).map { _ =>
      val k = length.choose(work, 15, whole = true)
      length.passed(Round(work, k), block.round(1, 0, k).toLong)
      val kept = (0 until k).takeWhile(_ => random.nextDouble() < share).length
      (0 until kept).foreach(length.checked(_, wasKept = true))
      if kept < k then length.checked(kept, wasKept = false)
      k
    }
    // As in a text that is drafted for with short bursts.
    rounds(400, 0.74): Unit
    assert(rounds(60, 0.98).takeRight(30).count(_ == 15) >= 25)
  }

  test("nothing to draft for, or no room for a draft, is no burst") {
    val length = DraftLength()
    assertEquals(length.choose(Work(0, 4, false), 5), 0)
    assertEquals(length.choose(Work(4, 0, false), 0), 0)
  }

  /** A text for which the proposer is sure of its next token `sure` of the time. The model keeps the
    * share `kept` of the tokens it is sure of.
    */
  private final case class Text(sure: Double, kept: Double):
    /** One round of drafts of at most `k` for `lanes` requests: its time on `device`, and what was drafted and kept for each. */
    def round(device: Device, lanes: Int, k: Int, random: Random): (Double, Seq[(Int, Int)]) =
      val drafts = Seq.fill(lanes) {
        val drafted = (0 until k).takeWhile(_ => random.nextDouble() < sure).length
        drafted -> (0 until drafted).takeWhile(_ => random.nextDouble() < kept).length
      }
      // A step computes the token that the proposer turns out not to be sure of, too.
      val steps = (0 until k).map(step => drafts.count((drafted, _) => drafted >= step)).filter(_ > 0).map(device.step).sum
      (device.pass(lanes + drafts.map(_(0)).sum) + steps, drafts)

    /** The tokens a nanosecond that drafts of at most `k` give over many rounds. */
    def rate(device: Device, lanes: Int, k: Int): Double =
      val random = Random(17)
      val rounds = Seq.fill(4000)(round(device, lanes, k, random))
      rounds.map((_, drafts) => drafts.map(1 + _(1)).sum).sum / rounds.map(_(0)).sum

  private def note(length: DraftLength, k: Int, drafts: Seq[(Int, Int)]): Unit =
    for (drafted, kept) <- drafts do
      (0 until kept).foreach(length.checked(_, wasKept = true))
      if kept < k then length.checked(kept, wasKept = false)

  test("drafts that end where the proposer is not sure are allowed as long as pays") {
    for
      (device, name) <- Seq(cheapRows -> "cheap rows", rowsOfEight -> "eight rows at once", dearRows -> "dear rows")
      text <- Seq(Text(sure = 0.8, kept = 0.9), Text(sure = 0.5, kept = 0.9), Text(sure = 0.1, kept = 0.7))
      lanes <- Seq(1, 4)
    do
      val rates  = (0 to 5).map(text.rate(device, lanes, _))
      val length = DraftLength()
      val work   = Work(lanes, 0, dense = false)
      val random = Random(5)
      val chosen = (0 until 2000).map { _ =>
        val k = length.choose(work, 5)
        val (nanos, drafts) = text.round(device, lanes, k, random)
        length.passed(Round(work, k), nanos.toLong)
        note(length, k, drafts)
        k
      }.takeRight(1000)
      val got  = chosen.map(rates).sum / chosen.length / rates.max
      val none = rates(0) / rates.max
      // Rounds of one length differ in their rows, so a mean of the last few wavers. Where drafts gain
      // next to nothing, that can keep them away.
      assert(got >= 0.97 || none >= 0.94 && got >= 0.99 * none,
        f"$name, $text, $lanes requests: $got%.3f of the best, which ${rates.indexOf(rates.max)} gives. ${chosen.groupMapReduce(identity)(_ => 1)(_ + _).toSeq.sorted}")
  }

  test("a proposer that is never sure rests, and drafts again soon after it is sure") {
    val length = DraftLength()
    val work = Work(2, 0, false)
    val random = Random(9)
    def rounds(n: Int, text: Text): Seq[Int] = Seq.fill(n) {
      val k = length.choose(work, 3)
      val (nanos, drafts) = text.round(cheapRows, 2, k, random)
      length.passed(Round(work, k), nanos.toLong)
      note(length, k, drafts)
      k
    }
    assert(rounds(600, Text(sure = 0, kept = 1)).takeRight(400).count(_ > 0) <= 400 / DraftLength.Refresh + 1)
    assert(rounds(300, Text(sure = 0.95, kept = 0.95)).takeRight(100).count(_ == 3) >= 95)
  }

  test("the elapsed round includes consuming its own check result before the next round begins") {
    val length = DraftLength()
    val work = Work(1, 0, false)
    for cycle <- 0 until DraftLength.Trials do
      val start = 1000L * cycle
      // Proposal and verification take 50, consuming the kept tokens takes another 150.
      length.await(Round(work, 1), rows = 2, start)
      length.finish(2, dense = false, start + 200)
      length.await(Round(work, 0), rows = 1, start + 200)
      length.finish(1, dense = false, start + 300)
    // A burst gives 1.5 tokens in 200, a plain step gives one in 100.
    assertEquals(length.choose(work, 1), 0)
  }

  test("separate evaluations, retirement, and a change of output mode discard an awaited sample") {
    val work = Work(1, 0, false)
    val length = DraftLength()
    length.passed(Round(work, 0), 10)
    length.await(Round(work, 0), rows = 1, 0)
    length.invalidate()
    length.finish(1, false, 10000)
    length.await(Round(work, 0), rows = 1, 10000)
    length.finish(1, true, 20000)
    assertEquals(length.choose(work, 1), 0)
    length.await(Round(work, 0), rows = 1, 20000)
    length.finish(1, false, 20010)
    assertEquals(length.choose(work, 1), 1)
  }

  test("passes of as many rows do not share trials across lane counts or dense outputs") {
    val length = DraftLength()
    val two = Work(2, 0, false)
    val one = Work(1, 2, false)
    val dense = two.copy(dense = true)
    for work <- Seq(one, two, dense); _ <- 1 to DraftLength.Trials do length.passed(Round(work, 0), 100)
    for _ <- 1 to DraftLength.Trials do length.passed(Round(two, 1), 100)
    assertEquals(length.choose(two, 2), 2)
    assertEquals(length.choose(one, 2), 1)
    assertEquals(length.choose(dense, 2), 1)
  }

  test("a losing prediction pair lets a few requests pass before it follows a prompt again") {
    val length = DraftLength()
    val work = DraftLength.Work(1, 0, dense = false)
    def trial(nanos: Long, kept: Boolean): Unit =
      for k <- Seq.fill(DraftLength.Trials)(0) ++ Seq.fill(DraftLength.PairTrial)(1) do
        assert(!length.prefersPlain(work))
        assertEquals(length.choosePair(work), k)
        length.passed(DraftLength.Round(work, k), if k == 0 then 10L else nanos)
        if k == 1 then length.checked(0, kept)
    trial(30L, kept = false)
    assert(length.prefersPlain(work))
    for _ <- 1 to DraftLength.PairRest do assert(!length.tryPair(work))
    assert(length.tryPair(work))
    // Nothing of the lost text counts in the next trial.
    trial(15L, kept = true)
    assert(!length.prefersPlain(work))
    assertEquals(length.choosePair(work), 1)
  }

  test("a slow start of the pair does not rule it out") {
    val length = DraftLength()
    val work = DraftLength.Work(1, 0, dense = false)
    for _ <- 1 to DraftLength.Trials do length.passed(DraftLength.Round(work, 0), 10L)
    for i <- 1 to DraftLength.PairTrial do
      assert(!length.prefersPlain(work), s"after ${i - 1} rounds")
      length.passed(DraftLength.Round(work, 1), if i <= 4 then 60L else 15L)
      length.checked(0, wasKept = i % 8 != 0)
    assertEquals(length.choosePair(work), 1)
  }
