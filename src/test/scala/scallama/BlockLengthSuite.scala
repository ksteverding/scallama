package scallama

import scala.util.Random

class BlockLengthSuite extends munit.FunSuite:
  import DraftLength.{Round, Work}

  // One-request RTX A5000 throughput ratios supplied with the issue, including both ends
  // of the story range. There were no per-length times or acceptance traces. Model a round
  // in plain-step units with a fixed cost and a cost per proposal, and solve for a constant
  // conditional acceptance probability that gives the supplied ratio at four proposals.
  private val work = Work(1, 0, dense = false)
  private def time(k: Int) = if k == 0 then 1.0 else 1.55 + 0.12 * k
  private def tokens(k: Int, p: Double) = (0 to k).map(i => math.pow(p, i)).sum
  private def probability(rate: Double): Double =
    val (lo, hi) = (1 to 40).foldLeft((0.0, 1.0)) { case ((low, high), _) =>
      val mid = (low + high) / 2
      if tokens(4, mid) < rate * time(4) then (mid, high) else (low, mid)
    }
    (lo + hi) / 2

  private def simulate(length: DraftLength, rate: Double, seed: Int, rounds: Int): Double =
    val p = probability(rate)
    val draws = Random(seed)
    val noise = Random(seed + 100)
    var plain = 0
    var elapsed = 0.0
    var written = 0
    for _ <- 0 until rounds do
      val k = length.choose(work, 7, whole = true)
      if k == 0 then plain += 1
      // The first two plain measurements can both be slow. Count the trials too.
      val delay = if k == 0 && plain <= 2 then 1.25 else 1.0
      val duration = time(k) * delay * (0.97 + 0.06 * noise.nextDouble())
      val kept = (0 until k).takeWhile(_ => draws.nextDouble() < p).length
      for i <- 0 until kept do length.checked(i, wasKept = true)
      if kept < k then length.checked(kept, wasKept = false)
      length.passed(Round(work, k), math.round(1e6 * duration))
      elapsed += duration
      written += kept + 1
    written / elapsed

  // Adjacent seeds below all give a first rejection. Also exercise different first
  // draws, so the short runs cover both an immediate pause and early acceptance.
  private val starts = Random(317)
  private val seeds = Vector.fill(64)(starts.nextInt())

  for rate <- Seq(0.90, 0.92, 1.02, 1.13, 1.15) do
    test(s"a block at $rate times plain speed gives way on a loss and keeps a gain") {
      val samples = (1 to 24).map(seed => simulate(DraftLength(), rate, seed, 1024))
      val actual = samples.sum / samples.size
      val short = (1 to 24).map(seed => simulate(DraftLength(), rate, seed, 128))
      println(f"Block at $rate%.2f, simulated speed $actual%.4f times plain, lowest ${samples.min}%.4f, mean at 128 rounds ${short.sum / short.size}%.4f")
      val varied = seeds.map(seed => simulate(DraftLength(), rate, seed, 1024))
      val opening = seeds.map(seed => simulate(DraftLength(), rate, seed, 128))
      println(f"Varied starts at $rate%.2f, mean and lowest over 1024 rounds ${varied.sum / seeds.size}%.4f ${varied.min}%.4f, " +
        f"over 128 rounds ${opening.sum / seeds.size}%.4f ${opening.min}%.4f")
      val least = if rate < 1 then 0.98 else if rate < 1.1 then 1.0 else rate - 0.04
      assert(actual >= least, s"at $rate got $actual times plain speed, need $least")
      assert(varied.sum / varied.size >= least)
      assert(short.sum / short.size >= 0.98)
      assert(opening.sum / opening.size >= 0.98)
    }

  test("ordinary steps get timed again while a long block wins") {
    val length = DraftLength()
    val widths = Vector.fill(256) {
      val k = length.choose(work, 7, whole = true)
      length.passed(Round(work, k), if k == 0 then 1000 else 2000)
      for i <- 0 until k do length.checked(i, wasKept = true)
      k
    }
    assert(widths.drop(64).contains(0), widths.groupMapReduce(identity)(_ => 1)(_ + _))
  }

  test("even a probe that costs several plain steps stays within two percent after warmup") {
    val length = DraftLength()
    def round(): Int =
      val k = length.choose(work, 7, whole = true)
      if k > 0 then length.checked(0, wasKept = false)
      val steps = if k == 0 then 1 else 4
      length.passed(Round(work, k), 1000L * steps)
      steps
    for _ <- 1 to 100 do round(): Unit
    val elapsed = Vector.fill(1024)(round()).sum
    assert(1024.0 / elapsed >= 0.98, s"1024 tokens took $elapsed plain steps")
  }

  test("a replay contributes only the time in excess of an ordinary step") {
    val length = DraftLength()
    for _ <- 0 until DraftLength.Trials do
      length.passed(Round(work, 0), 100)
    for i <- 0 until DraftLength.Trials do
      val start = i * 1000L
      length.await(Round(work, 4), 5, start)
      length.replay(5, dense = false, start + 140, 2)
      length.finish(2, dense = false, start + 260, steps = false)
    assertEquals(length.best(work), Some(tokens(4, 0.5) / 160))
  }

  test("a new single request keeps the times and estimates acceptance afresh") {
    val length = DraftLength()
    for _ <- 1 to 80 do
      val k = length.choose(work, 7, whole = true)
      length.passed(Round(work, k), if k == 0 then 100 else 200)
      for i <- 0 until k do length.checked(i, wasKept = true)
    assert(length.best(work).exists(_ > 0.03))
    length.endBlockText()
    assertEquals(length.best(work), Some(0.01))
  }
