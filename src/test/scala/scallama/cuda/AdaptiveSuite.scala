package scallama.cuda

import java.nio.file.Files
import scala.util.{Random, Using}

/** The comparison of the two sets for a few requests at work, without a device: the state
  * of the card from synthetic readings, and the machine from synthetic pass times.
  */
class AdaptiveSuite extends munit.FunSuite:
  import CardState.{ByHeat, ByPower, NotThrottled, Readings, Seen}
  import Comparing.{Decision, Event, How, Machine, Pass}

  private val Ms = 1_000_000L
  private val Power = PowerLimit.PowerCap
  private val Hot   = 0x20L

  // ---- the card's state ----

  test("a stretch counts only while the card works, and nothing is said before a second of work") {
    val idle = Readings().after(500 * Ms, 100 * Ms, Seq.fill(5)(Power))
    assertEquals(idle, Readings())
    val half = Readings().after(500 * Ms, 500 * Ms, Seq.fill(5)(Power))
    assertEquals(half.seen, None)
    assertEquals(half.after(500 * Ms, 480 * Ms, Seq.fill(5)(Power)).seen, Some(Seen(ByPower, 0)))
  }

  test("the state is the reason in half of the last readings of work or more, heat before power, else not throttled") {
    assertEquals(CardState.verdict(Seq.fill(10)(Power | Hot)), Some(ByHeat))
    assertEquals(CardState.verdict(Seq.fill(5)(Power) ++ Seq.fill(5)(Hot)), Some(ByHeat))
    assertEquals(CardState.verdict(Seq.fill(6)(Power) ++ Seq.fill(4)(Hot)), Some(ByPower))
    assertEquals(CardState.verdict(Seq.fill(4)(Power) ++ Seq.fill(6)(0L)), Some(NotThrottled))
    // Other reasons (the clock asked for by the application, a brake from outside) are not these.
    assertEquals(CardState.verdict(Seq.fill(10)(0x1L | 0x80L)), Some(NotThrottled))
    assertEquals(CardState.verdict(Seq.fill(9)(Hot)), None)
  }

  test("a state stands for the work since it began, over the readings of the last ten seconds of work") {
    def work(from: Readings, stretches: Int, mask: Long) = (1 to stretches).foldLeft(from)((r, _) => r.after(500 * Ms, 500 * Ms, Seq.fill(5)(mask)))
    val powered = work(Readings(), 40, Power)
    assertEquals(powered.seen.map(_.state), Some(ByPower))
    assertEquals(powered.seen.map(_.since), Some(38 * 500 * Ms)) // from the second stretch, the tenth reading
    // Heat has to be in half of the window of a hundred readings: ten stretches of it.
    assertEquals(work(powered, 9, Hot).seen.map(_.state), Some(ByPower))
    val hot = work(powered, 10, Hot)
    assertEquals(hot.seen, Some(Seen(ByHeat, 0)))
    // Idle stretches between change nothing: the window is of work.
    assertEquals(hot.after(500 * Ms, 0, Seq.fill(5)(0L)), hot)
  }

  // ---- the machine ----

  /** A step of `n` requests, one row each, that took `nanos` and ended at `at`. */
  private def step(n: Int, nanos: Long, at: Long) = Pass(n, n, stepped = true, nanos, at)

  /** `count` steps of `n` requests of 40 ms each from `at` on, the card seen as `seen`. */
  private def steps(from: Machine, count: Int, seen: Seen, n: Int = 3, at: Long = 0): Machine =
    (1 to count).foldLeft(from)((m, i) => m.after(step(n, 40 * Ms, at + i * 40 * Ms), Some(seen))(0))

  /** Feeds passes of `n` requests until the pair is decided or `most` passes went: the pass
    * time of what stands is about 40 ms, growing with the positions, scattered by 4.5% from
    * pass to pass (blocks of two seconds then differ by 0.6%, as on the A4000 at a steady
    * load); `other` is the other set's time as a share of that, by the nanoseconds of work
    * in the state. The card's state has stood for `seen.since` when the first pass begins.
    * What the machine said and when, by the work in the state, and the machine.
    */
  private def runBy(seed: Int, other: Long => Double, start: Machine, seen: Seen, n: Int = 3, most: Int = 20_000): (Machine, Seq[(Event, Long)]) =
    val random  = Random(seed)
    val key     = Comparing.key(n).get
    val verdict = start.stands(key)
    @scala.annotation.tailrec
    def go(m: Machine, i: Int, at: Long, said: Vector[(Event, Long)]): (Machine, Seq[(Event, Long)]) =
      if i >= most || m.decided.contains((seen.state, key)) then (m, said)
      else
        val base  = 40e6 * (1 + i * 2e-5) * (1 + 0.045 * random.nextGaussian())
        val nanos = (if m.profile(key) == verdict then base else base * other(seen.since + at)).toLong
        val (next, event) = m.after(step(n, nanos, at + nanos), Some(seen.copy(since = seen.since + at + nanos)))
        go(next, i + 1, at + nanos, said ++ event.map(_ -> (seen.since + at + nanos)))
    go(start, 0, 0, Vector.empty)

  private def run(seed: Int, other: Double, start: Machine, seen: Seen): (Machine, Seq[Event]) =
    val (m, said) = runBy(seed, _ => other, start, seen)
    (m, said.map(_(0)))

  /** Three requests kept in flight, each of 300 to 440 tokens after a prompt of 30, as a
    * server is given them: when one ends, half the time the other two take a step alone,
    * and then a pass reads the next prompt with them. A step of the three takes `base`
    * nanoseconds and a ten-thousandth more for every position of the three (on qwen3:14b on
    * the A4000 3 ms from positions 30 to 300 of three requests, of 36 ms), scattered by 4.5%;
    * `other` is the other set's time as a share of that. The state has stood for half a
    * minute when the first pass begins. What the machine said, and the machine.
    */
  private def traffic(seed: Int, other: Double, start: Machine, base: Double = 12e6, most: Int = 100_000): (Machine, Seq[Event]) =
    val random  = Random(seed)
    val verdict = start.stands(3)
    def length  = 300 + random.nextInt(141)
    @scala.annotation.tailrec
    def go(m: Machine, i: Int, at: Long, positions: Vector[Int], lengths: Vector[Int], said: Vector[Event]): (Machine, Seq[Event]) =
      if i >= most || m.decided.contains((ByPower, 3)) then (m, said)
      else
        val seen = Some(Seen(ByPower, 30_000 * Ms + at))
        positions.indices.find(r => positions(r) >= lengths(r)) match
          case Some(ended) =>
            val alone = Option.when(random.nextBoolean())(Pass(2, 2, stepped = true, (base * 0.8).toLong, at + (base * 0.8).toLong))
            val read  = Pass(3, 32, stepped = false, (base * 3).toLong, alone.fold(at)(_.at) + (base * 3).toLong)
            val (next, events) = (alone.toSeq :+ read).foldLeft((m, Vector.empty[Event])) { case ((so, heard), pass) =>
              val (after, event) = so.after(pass, seen)
              (after, heard ++ event)
            }
            go(next, i + 1, read.at, positions.updated(ended, 30), lengths.updated(ended, length), said ++ events)
          case None =>
            val time  = base * (1 + 1e-4 * positions.sum) * (1 + 0.045 * random.nextGaussian())
            val nanos = (if m.profile(3) == verdict then time else time * other).toLong
            val (next, event) = m.after(step(3, nanos, at + nanos), seen)
            go(next, i + 1, at + nanos, positions.map(_ + 1), lengths, said ++ event)
    val first = Vector(30 + random.nextInt(140), 170 + random.nextInt(140), 310 + random.nextInt(130))
    go(start, 0, 0, first, Vector.fill(3)(440), Vector.empty)

  private val settled = Seen(ByPower, 40_000 * Ms)
  private def machine(verdict: Profile = Profile.Rules) = Machine(verdict, comparable = Set(2, 3, 4, 8))

  test("two sets that are the same are not told apart: the one that stands stays, nearly always") {
    val runs     = 2000
    val switched = (1 to runs).count { seed =>
      val (m, _) = run(seed, 1.0, machine(), settled)
      assert(m.decided.contains((ByPower, 3)), s"seed $seed undecided")
      m.decided((ByPower, 3)).profile != Profile.Rules
    }
    assert(switched.toDouble / runs < 0.01, s"$switched of $runs switched")
  }

  test("a set that is 5% faster is taken, after two fours, and said") {
    val runs  = 500
    val taken = (1 to runs).count { seed =>
      val (m, said) = run(seed, 1 / 1.05, machine(), settled)
      val decided   = m.decided((ByPower, 3))
      decided.how match
        case How.Compared(gains, _) if decided.profile == Profile.Measured =>
          assertEquals(gains.size, 2)
          assertEquals(said.size, 1)
          true
        case _ => false
    }
    assert(taken >= runs * 99 / 100, s"$taken of $runs taken")
  }

  test("a pair is first looked at after three seconds of its state, and compared to be kept after half a minute, for heat a minute") {
    val powered = machine().copy(state = Some(ByPower))
    assertEquals(steps(powered, 20, Seen(ByPower, 2_900 * Ms)).run, None)
    assertEquals(steps(powered, 1, Seen(ByPower, 3_000 * Ms)).run.map(_.early), Some(true))
    assertEquals(steps(powered, 1, Seen(ByPower, 30_000 * Ms)).run.map(_.early), Some(false))
    val hot    = Machine(Profile.Measured, comparable = Set(3), state = Some(ByHeat))
    assertEquals(steps(hot, 1, Seen(ByHeat, 3_000 * Ms)).run.map(_.early), Some(true))
    // Once looked at, nothing more until the state has stood for its while.
    val looked = hot.copy(looked = Map((ByHeat, 3) -> Decision(Profile.Measured, How.Compared(Seq(0.0), Seq(0.01)))))
    assertEquals(steps(looked, 100, Seen(ByHeat, 59_000 * Ms)).run, None)
    assertEquals(steps(looked, 1, Seen(ByHeat, 60_000 * Ms)).run.map(_.early), Some(false))
  }

  test("a set clearly faster from the start is taken after the first look, at once but not kept, and kept after the comparison at half a minute") {
    for seed <- 1 to 100 do
      val (m, said) = runBy(seed, _ => 1 / 1.2, machine(), Seen(ByPower, 0))
      said match
        case Seq((Event.Looked(ByPower, 3, Profile.Rules, Decision(Profile.Measured, _), _), lookedAt), (Event.Decided(ByPower, 3, Profile.Measured, Decision(Profile.Measured, _), _), decidedAt)) =>
          assert(lookedAt < 15_000 * Ms, s"seed $seed looked at ${lookedAt / 1e9} s")
          assert(decidedAt > 30_000 * Ms, s"seed $seed decided at ${decidedAt / 1e9} s")
        case other => fail(s"seed $seed said $other")
      assertEquals(m.decided((ByPower, 3)).profile, Profile.Measured)
  }

  test("a first look that misleads is undone by the comparison that is kept") {
    // The other set 10% faster in the first twenty seconds, 15% slower after.
    for seed <- 1 to 100 do
      val (m, said) = runBy(seed, since => if since < 20_000 * Ms then 1 / 1.1 else 1.15, machine(), Seen(ByPower, 0))
      assertEquals(said.map(_(0)).collect { case Event.Looked(_, _, _, d, _) => d.profile }, Seq(Profile.Measured), s"seed $seed")
      assertEquals(m.decided((ByPower, 3)).profile, Profile.Rules, s"seed $seed")
      assertEquals(m.profile(3), Profile.Rules)
  }

  test("two sets that are the same, looked at first and then compared: a first look switches now and then, the comparison that is kept nearly never") {
    val runs = 1000
    val outcomes = (1 to runs).map { seed =>
      val (_, said) = runBy(seed, _ => 1.0, machine(), Seen(ByPower, 0))
      said.map(_(0)) match
        case Seq(Event.Looked(_, _, first, looked, _), Event.Decided(_, _, before, kept, _)) => (looked.profile != first, kept.profile != before)
        case other => fail(s"seed $seed said $other")
    }
    val (looks, kept) = (outcomes.count(_(0)), outcomes.count(_(1)))
    assert(looks < runs / 10, s"$looks first looks of $runs switched")
    assert(kept < runs / 100, s"$kept comparisons of $runs switched")
  }

  /** A machine with four blocks under way for three requests, in the second block. */
  private def underWay: Machine =
    val began = steps(machine().copy(state = Some(ByPower)), 80, settled)
    assertEquals(began.run.map(_.blocks.size), Some(1))
    assert(began.run.exists(_.onOther))
    began

  test("a comparison cannot decide across missing clock readings") {
    val half = 500 * Ms
    val powered = (1 to 82).foldLeft(Readings())((r, _) => r.after(half, half, Seq.fill(5)(Power)))
    val active = steps(machine(), 80, powered.seen.get)
    assert(active.run.exists(_.onOther))
    var readings = powered
    val result = (1 to 300).foldLeft(active) { (m, i) =>
      if i % 10 == 1 then readings = readings.after(half, half, Nil)
      m.after(step(3, 50 * Ms, (80 * 40 + i * 50) * Ms), readings.seen)(0)
    }
    assert(!result.decided.contains((ByPower, 3)))
    assertEquals(result.attempts.get((ByPower, 3)), Some(1))
  }

  test("eight gaps in the readings between passes exhaust the attempts for that pair") {
    val stopped = (0 until 8).foldLeft(machine()) { (m, i) =>
      val at = i * 60_000 * Ms
      val active = steps(m, 80, settled.copy(interruptions = i), at = at)
      assert(active.run.exists(_.onOther))
      active.after(step(3, 40 * Ms, at + 5_000 * Ms), Some(Seen(ByPower, 0, i + 1)))(0)
    }
    assert(stopped.gaveUp((ByPower, 3)))
    assertEquals(Adaptive.standing(stopped, Set.empty, ByPower, 3), "capped (undecided after 8 attempts)")
    assertEquals(steps(stopped, 80, settled.copy(interruptions = 8), at = 480_000 * Ms).run, None)
  }

  test("a state change while settling or between a win and its confirmation costs one attempt") {
    val last = Comparing.Run(ByPower, 3, 3, false, 0L, Vector(2.4e9, 2e9, 2e9), settling = 0)
    val active = machine().copy(state = Some(ByPower), run = Some(last))
    val confirming = active.after(step(3, 2400 * Ms, 2400 * Ms), Some(settled))(0)
    assert(confirming.run.exists(_.won.nonEmpty))
    for interrupted <- Seq(steps(machine(), 1, settled), confirming) do
      val hot = interrupted.after(step(3, 40 * Ms, 2440 * Ms), Some(Seen(ByHeat, 0)))(0)
      assertEquals(hot.attempts.get((ByPower, 3)), Some(1))
  }

  test("a pass that is not a step of the same requests is not counted: the blocks wait for the next step of as many") {
    val at = 81 * 40 * Ms
    for interruption <- Seq(step(2, 30 * Ms, at), Pass(3, 40, stepped = false, 90 * Ms, at), Pass(3, 3, stepped = false, 40 * Ms, at)) do
      val (m, _) = underWay.after(interruption, Some(settled))
      assertEquals(m.run.map(_.copy(began = 0)), underWay.run.map(_.copy(began = 0)))
      assertEquals(m.attempts, Map.empty)
      assertEquals(m.profile(3), Profile.Measured)
      assertEquals(m.profile(2), Profile.Rules)
      // The next step of three goes on in the same block.
      assertEquals(m.after(step(3, 40 * Ms, at + 40 * Ms), Some(settled))(0).run.map(_.passes), underWay.run.map(_.passes + 1))
  }

  test("a block that has not filled within ten seconds is thrown away with its four: after a pause in the work, or where steps of its requests come too seldom") {
    val (paused, _) = underWay.after(step(3, 40 * Ms, 81 * 40 * Ms + 10_000 * Ms), Some(settled))
    assertEquals(paused.run, None)
    assertEquals(paused.attempts.get((ByPower, 3)), Some(1))
    assertEquals(paused.profile(3), Profile.Rules)
    // One step of three in ten: a block of two seconds would take twenty.
    val seldom = (1 to 40_000).foldLeft(machine().copy(state = Some(ByPower))) { (m, i) =>
      m.after(step(if i % 10 == 0 then 3 else 1, 40 * Ms, i * 40 * Ms), Some(settled))(0)
    }
    assert(seldom.gaveUp((ByPower, 3)))
    assert(!seldom.run.exists(_.key == 3))
    assertEquals(seldom.profile(3), Profile.Rules)
    assert(!seldom.decided.contains((ByPower, 3)))
  }

  test("a change of state throws the blocks away, and a state's entry is only ever written from blocks wholly in it") {
    val cool      = Seen(NotThrottled, 40_000 * Ms)
    val began     = steps(machine().copy(state = Some(NotThrottled)), 120, cool)
    val (hot, _)  = began.after(step(3, 40 * Ms, 121 * 40 * Ms), Some(Seen(ByHeat, 0)))
    assertEquals(hot.run, None)
    // A card whose state flickers between the two from pass to pass decides neither.
    val flicker = (1 to 5000).foldLeft(hot) { (m, i) =>
      m.after(step(3, (40 + i % 3) * Ms, (125 + i) * 40 * Ms), Some(if i % 50 < 25 then cool else Seen(ByHeat, 70_000 * Ms)))(0)
    }
    assertEquals(flicker.decided, Map.empty)
    // Heat that stands is decided as heat, and the cool state stays undecided.
    val (decided, _) = run(7, 1.0, hot, Seen(ByHeat, 60_000 * Ms))
    assertEquals(decided.decided.keySet, Set((ByHeat, 3)))
  }

  test("at most two fours are timed for a state and a number of requests in a process, and none after it is decided") {
    for seed <- 1 to 200 do
      val (m, said) = run(seed, 1 / (1 + seed % 7 * 0.01), machine(), settled)
      m.decided((ByPower, 3)).how match
        case How.Compared(gains, _) => assert(gains.size <= 2)
        case How.Kept               => fail("not kept")
      assert(said.size <= 1)
      val after = steps(m, 500, settled, at = 1_000_000 * Ms)
      assertEquals(after.run, None)
  }

  test("requests that start and end every second and a half are compared and decided: the same sets kept, a faster one taken") {
    val runs = 1000
    val same = (1 to runs).map(seed => traffic(seed, 1.0, machine()))
    assert(same.forall(_(0).decided.contains((ByPower, 3))), s"${same.count(!_(0).decided.contains((ByPower, 3)))} of $runs undecided")
    val switched = same.count(_(0).decided((ByPower, 3)).profile != Profile.Rules)
    assert(switched < runs / 100, s"$switched of $runs switched")
    val faster = (1 to 200).map(seed => traffic(seed, 1 / 1.05, machine()))
    val taken  = faster.count(_(0).decided.get((ByPower, 3)).exists(_.profile == Profile.Measured))
    assert(taken >= 196, s"$taken of 200 taken")
  }

  test("what stands where nothing is decided: the verdict for power and none, what stood for heat, what was decided or looked at where it was") {
    val m = Machine(Profile.Rules, comparable = Set(2, 3, 4), decided = Map((ByPower, 3) -> Decision(Profile.Measured, How.Kept), (NotThrottled, 2) -> Decision(Profile.Measured, How.Kept)),
      looked = Map((ByPower, 4) -> Decision(Profile.Measured, How.Compared(Seq(0.2), Seq(0.01)))))
    def in(state: CardState, from: Machine) = from.after(Pass(1, 1, stepped = true, 10 * Ms, 0), Some(Seen(state, 0)))(0)
    val powered = in(ByPower, m)
    assertEquals((powered.profile(2), powered.profile(3), powered.profile(4)), (Profile.Rules, Profile.Measured, Profile.Measured))
    val hot = in(ByHeat, powered)
    assertEquals((hot.profile(2), hot.profile(3), hot.profile(4)), (Profile.Rules, Profile.Measured, Profile.Measured))
    val cool = in(NotThrottled, hot)
    assertEquals((cool.profile(2), cool.profile(3), cool.profile(4)), (Profile.Measured, Profile.Rules, Profile.Rules))
    assertEquals(in(ByPower, cool).profile(4), Profile.Measured)
  }

  test("what is said when a first look or the comparison changes the set") {
    val decision = Decision(Profile.Measured, How.Compared(Seq(0.285, 0.28), Seq(0.01, 0.01)))
    val looked   = Adaptive.change(ByPower, 3, Profile.Rules, decision, 9.4, kept = false)
    assert(looked.contains("by 28.5% and 28.0% (a first look over 9 s of work); it is taken for now and compared again once the card has worked 30 s in this state"), looked)
    assert(Adaptive.change(ByPower, 3, Profile.Rules, decision, 18, kept = true, persist = false).endsWith("for this run only"))
    assert(Adaptive.change(ByPower, 3, Profile.Rules, decision, 18, kept = true).endsWith("(compared over 18 s of work); it is taken from now on and kept for this card and model"))
  }

  test("what was decided is kept under words that say it, and read back as kept") {
    assertEquals(Comparing.kept(ByHeat, 3), "set for 3 requests, throttled by heat")
    assertEquals(Comparing.kept(NotThrottled, 8), "set for 5 to 8 requests, not throttled")
    val basis = "0123456789abcdef0123456789abcdef"
    val store = Map(
      Comparing.kept(ByPower, 2) -> Comparing.write(Profile.Rules, basis),
      Comparing.kept(ByHeat, 8) -> Comparing.write(Profile.Measured, basis),
      Comparing.kept(ByHeat, 4) -> "held",
    )
    assertEquals(Comparing.write(Profile.Rules, basis), s"rules@$basis")
    assertEquals(Comparing.read(store.get, basis), Map((ByPower, 2) -> Decision(Profile.Rules, How.Kept), (ByHeat, 8) -> Decision(Profile.Measured, How.Kept)))
    // An untagged winner from an earlier build is not read.
    val old = Map(Comparing.kept(ByPower, 2) -> "rules", Comparing.kept(ByHeat, 8) -> "measured")
    assertEquals(Comparing.read(old.get, basis), Map.empty[(CardState, Int), Decision])
  }

  test("the same basis reads kept winners and does not compare again") {
    val disk = Kept(Some(Files.createTempDirectory("scallama-same-basis")))
    val store = Remembered(disk, "card")
    val basis = "basis-same"
    val key = Comparing.kept(ByPower, 3)
    store(key) = Comparing.write(Profile.Rules, basis)
    Using.resource(Adaptive("same-basis-fixture", Some(store), Profile.Measured)) { adaptive =>
      adaptive.comparing(Set(3), Set.empty, basis)
      val before = adaptive.afterWork.mkString("\n")
      assert(before.contains("3 requests capped (kept from an earlier run)"), before)
      assert(adaptive.described.exists(_.contains("(1 decided in earlier runs)")), adaptive.described)
      var at = 30_000 * Ms
      for i <- 1 to 400 do
        at += 40 * Ms
        adaptive.observe(Pass(3, 3, true, 40 * Ms, at), Some(Seen(ByPower, at)))
        if i == 1 then
          assertEquals(adaptive.stepping(3)(adaptive.profileFor(3)), Some(Profile.Rules))
          assert(!adaptive.afterWork.exists(_.contains("being compared")), adaptive.afterWork.mkString("\n"))
      assertEquals(adaptive.stepping(3)(adaptive.profileFor(3)), Some(Profile.Rules))
      val after = adaptive.afterWork.mkString("\n")
      assert(after.contains("3 requests capped (kept from an earlier run)"), after)
      assert(!after.contains("being compared") && !after.contains("compared in this run"), after)
      assertEquals(store(key), Some(Comparing.write(Profile.Rules, basis)))
    }
  }

  test("a different basis ignores the old winner and compares again") {
    val disk = Kept(Some(Files.createTempDirectory("scallama-basis-change")))
    val store = Remembered(disk, "card")
    val key = Comparing.kept(ByPower, 3)
    store(key) = "measured@A"
    Using.resource(Adaptive("basis-change-fixture", Some(store), Profile.Rules)) { adaptive =>
      adaptive.comparing(Set(3), Set.empty, "B")
      val before = adaptive.afterWork.mkString("\n")
      val poweredBefore = before.linesIterator.find(_.contains("throttled by its power limit:")).getOrElse(fail(before))
      assert(poweredBefore.contains("3 requests capped (not compared yet)"), poweredBefore)
      assertEquals(store(key), Some("measured@A"))
      adaptive.observe(Pass(3, 3, true, 40 * Ms, 2_900 * Ms), Some(Seen(ByPower, 2_900 * Ms)))
      assert(!adaptive.afterWork.exists(_.contains("being compared")), adaptive.afterWork.mkString("\n"))
      adaptive.observe(Pass(3, 3, true, 40 * Ms, 2_940 * Ms), Some(Seen(ByPower, 3_000 * Ms)))
      assert(adaptive.afterWork.exists(_.contains("being compared, a first look")), adaptive.afterWork.mkString("\n"))
      var at = 2_940 * Ms
      for _ <- 1 to 2000 do
        val current = adaptive.stepping(3)(adaptive.profileFor(3))
        val nanos = if current.contains(Profile.Measured) then 30 * Ms else 40 * Ms
        at += nanos
        adaptive.observe(Pass(3, 3, true, nanos, at), Some(Seen(ByPower, at)))
      assertEquals(store(key), Some("measured@B"))
      assert(adaptive.afterWork.exists(_.contains("measured (compared in this run")), adaptive.afterWork.mkString("\n"))
    }
  }

  test("the basis covers both sets, kernels and calibration thresholds") {
    import scallama.backend.Measuring
    import scallama.gguf.GgmlType
    import RowSharing.{Candidates, Chosen, Way}
    val format = GgmlType.Q4_K
    val cols = 4096
    val rows = 512
    val candidates = Candidates(Seq(1, 2, 4), Seq.empty)
    val rulesA = Chosen.all(1).withWay(1, Way.Rows(2))
    val rulesB = rulesA.withWay(1, Way.Rows(4))
    val measuredA = Chosen.all(1).withWay(2, Way.Rows(4))
    val measuredB = measuredA.withWay(2, Way.Rows(2))
    def choices(rules: Chosen, measured: Chosen): Seq[String] =
      Using.resource(Adaptive("basis-test-fixture", None, Profile.Rules)) { adaptive =>
        val plans = RowPlans(false, Some(adaptive))
        plans.calibrate(format, cols, rows, candidates, None, Measuring.AsKept, tried = true)((_, _, _) => Map(true -> rules, false -> measured))
        plans.choicesWritten
      }
    val baseChoices = choices(rulesA, measuredA)
    val build = RowProducts.build("source-digest", "12.4", Seq("--std=c++17", "-default-device"), "8.6", "q4-wide", wideInputs = true, wideExperts = false)
    assertEquals(Comparing.basis(build, baseChoices), Comparing.basis(build, baseChoices.reverse))
    assertNotEquals(Comparing.basis(build, baseChoices), Comparing.basis(build, choices(rulesB, measuredA)))
    assertNotEquals(Comparing.basis(build, baseChoices), Comparing.basis(build, choices(rulesA, measuredB)))
    val thresholds = RowProducts.thresholds(Map(4096 -> 4), Map(4096 -> 2), Map(2048 -> 3))
    val changedHalf = RowProducts.thresholds(Map(4096 -> 8), Map(4096 -> 2), Map(2048 -> 3))
    val changedRows = RowProducts.thresholds(Map(4096 -> 4), Map(4096 -> 4), Map(2048 -> 3))
    val changedBf16 = RowProducts.thresholds(Map(4096 -> 4), Map(4096 -> 2), Map(2048 -> 4))
    val withThresholds = Comparing.basis(build, baseChoices ++ thresholds)
    assertNotEquals(withThresholds, Comparing.basis(build, baseChoices ++ changedHalf))
    assertNotEquals(withThresholds, Comparing.basis(build, baseChoices ++ changedRows))
    assertNotEquals(withThresholds, Comparing.basis(build, baseChoices ++ changedBf16))
    val ordered = RowProducts.thresholds(scala.collection.immutable.ListMap(4096 -> 4, 1024 -> 2), Map.empty, Map.empty)
    val reordered = RowProducts.thresholds(scala.collection.immutable.ListMap(1024 -> 2, 4096 -> 4), Map.empty, Map.empty)
    assertEquals(ordered, reordered)
    assertEquals(Comparing.basis(build, baseChoices ++ ordered), Comparing.basis(build, baseChoices ++ reordered))
    val changedBuild = RowProducts.build("other-source-digest", "12.4", Seq("--std=c++17", "-default-device"), "8.6", "q4-wide", wideInputs = true, wideExperts = false)
    assertNotEquals(Comparing.basis(build, baseChoices), Comparing.basis(changedBuild, baseChoices))
    assertNotEquals(build, RowProducts.build("source-digest", "12.5", Seq("--std=c++17", "-default-device"), "8.6", "q4-wide", true, false))
    assertNotEquals(build, RowProducts.build("source-digest", "12.4", Seq("--std=c++20", "-default-device"), "8.6", "q4-wide", true, false))
    assertNotEquals(build, RowProducts.build("source-digest", "12.4", Seq("--std=c++17", "-default-device"), "9.0", "q4-wide", true, false))
    assertNotEquals(build, RowProducts.build("source-digest", "12.4", Seq("--std=c++17", "-default-device"), "8.6", "q4-stock", true, false))
    assertNotEquals(build, RowProducts.build("source-digest", "12.4", Seq("--std=c++17", "-default-device"), "8.6", "q4-wide", false, false))
    assertNotEquals(build, RowProducts.build("source-digest", "12.4", Seq("--std=c++17", "-default-device"), "8.6", "q4-wide", true, true))
  }

  test("an upgrade keeps the card state and compares only used pairs") {
    val disk = Kept(Some(Files.createTempDirectory("scallama-upgrade")))
    val store = Remembered(disk, "card")
    PowerLimit.Seen(true, 1, PowerLimit.Evidence.Readings(10, 10, 10)).keep(Some(store))
    for state <- CardState.values; k <- Comparing.Keys do store(Comparing.kept(state, k)) = Profile.Measured.written
    assertEquals(store(PowerLimit.What).flatMap(PowerLimit.read), Some(true))
    assert(PowerLimit.wasHot(Some(store)))
    val basis = "new-basis"
    Using.resource(Adaptive("upgrade-basis-fixture", Some(store), Profile.Rules)) { adaptive =>
      adaptive.comparing(Set(2, 3, 4, 8), Set.empty, basis, singletonDiffers = true)
      assertEquals(adaptive.unseededStep(adaptive.profileFor(1)), Some(Profile.Rules))
      val start = adaptive.afterWork.mkString("\n")
      assert(!start.contains("kept from an earlier run") && !start.contains("being compared"), start)
      assert(adaptive.described.forall(s => !s.contains("decided in earlier runs")), adaptive.described)
      var at = 30_000 * Ms
      for _ <- 1 to 400 do
        at += 40 * Ms
        adaptive.observe(Pass(3, 3, true, 40 * Ms, at), Some(Seen(ByPower, at)))
      val after = adaptive.afterWork.mkString("\n")
      val powered = after.linesIterator.find(_.contains("throttled by its power limit:")).getOrElse(fail(after))
      assert(powered.contains("3 requests capped (compared in this run"), powered)
      for label <- Seq("2 requests", "4 requests", "5 to 8 requests") do
        assert(powered.contains(s"$label capped (not compared yet)"), powered)
      val otherStates = after.linesIterator.filter(l => l.contains("not throttled:") || l.contains("throttled by heat:"))
      assert(otherStates.forall(_.contains("not compared yet")), after)
    }
    Using.resource(Adaptive("upgrade-heat-fixture", Some(store), Profile.Measured)) { hot =>
      hot.comparing(Set.empty, Set.empty, basis, singletonDiffers = true)
      assertEquals(hot.unseededStep(hot.profileFor(1)), Some(Profile.Rules))
    }
  }

  test("five to eight requests go as eight do, as the row-wise kernels take them; one, and more than eight, are not compared") {
    assertEquals((1 to 10).map(Comparing.key), Seq(None, Some(2), Some(3), Some(4), Some(8), Some(8), Some(8), Some(8), None, None))
    val chosen = RowSharing.Chosen(IArray.from((1 to 8).map(RowSharing.Way.Rows(_)) ++ Seq(RowSharing.Way.InEights, RowSharing.Way.InEights)))
    assertEquals(chosen.withWay(8, RowSharing.Way.Tiles(4)).byInputs.slice(4, 8).toSeq, Seq.fill(4)(RowSharing.Way.Tiles(4)))
  }

  // ---- what takes a compared set ----

  test("only a step of two to eight sequences with a row each takes a compared set: never one sequence, whose passes alone certify a prefix outside stable batching, nor a prompt") {
    assertEquals(step(1, Ms, Ms).step, None)
    assertEquals(Pass(3, 5, stepped = true, Ms, Ms).step, None)
    assertEquals(Pass(3, 3, stepped = false, Ms, Ms).step, None)
    assertEquals(step(9, Ms, Ms).step, None)
    assertEquals(step(3, Ms, Ms).step, Some(3))
    val adaptive = Adaptive.when(on = true, "0000:00:00.0", None, throttled = true).get
    try
      assertEquals(adaptive.stepping(3)(adaptive.profileFor(3)), None) // nothing to compare yet
      adaptive.comparing(Set(3, 8), Set(8), "fixture-basis")
      assertEquals(adaptive.stepping(3)(adaptive.profileFor(3)), Some(Profile.Rules))
      assertEquals(adaptive.profileFor(3), None)                         // outside a step
      assertEquals(adaptive.stepping(3)(adaptive.profileFor(2)), None)   // a product of other rows in it
      assertEquals(adaptive.stepping(1)(adaptive.profileFor(1)), None)
      assertEquals(adaptive.stepping(5)(adaptive.profileFor(5)), None)   // what `tune` chose stands
    finally adaptive.close()
    assertEquals(Adaptive.when(on = false, "0000:00:00.0", None, throttled = true), None)
  }

  test("one unseeded row stays capped after power or heat until the process ends") {
    for cause <- Seq(ByHeat, ByPower) do
      val device = s"singleton-${cause.written}"
      def load(id: String) =
        val adaptive = Adaptive.when(true, id, None, throttled = false).get
        adaptive.comparing(Set.empty, Set.empty, "singleton-basis", singletonDiffers = true)
        adaptive
      def profile(a: Adaptive) = a.unseededStep(a.profileFor(1))
      scala.util.Using.resource(load(device)) { first =>
        assertEquals(profile(first), Some(Profile.Measured))
        scala.util.Using.resource(load(device)) { concurrent =>
          concurrent.unseededStep {
            first.observe(step(1, Ms, Ms), Some(Seen(cause, 0)))
            assertEquals(concurrent.profiles.get(1), Some(Profile.Measured), "one choice for the whole pass")
          }
          assertEquals(profile(concurrent), Some(Profile.Rules))
        }
        first.observe(step(1, Ms, 2 * Ms), Some(Seen(NotThrottled, 0)))
        assertEquals(profile(first), Some(Profile.Rules))
      }
      scala.util.Using.resource(load(device)) { reopened =>
        assertEquals(profile(reopened), Some(Profile.Rules))
        assertEquals(reopened.profileFor(1), Some(Profile.Measured))
        assertEquals(reopened.singletonReport, Some("capped"))
      }
      scala.util.Using.resource(load(device + "-other"))(a => assertEquals(profile(a), Some(Profile.Measured)))
  }

  test("a capped load keeps the device capped through a later load with an empty store") {
    val device = "capped-load-fixture"
    scala.util.Using.resource(Adaptive.when(true, device, None, throttled = true).get)(_ => ())
    scala.util.Using.resource(Adaptive.when(true, device, None, throttled = false).get) { next =>
      next.comparing(Set.empty, Set.empty, "capped-load-basis", singletonDiffers = true)
      assertEquals(next.unseededStep(next.profileFor(1)), Some(Profile.Rules))
      assertEquals(next.profileFor(1), Some(Profile.Measured))
    }
  }

  test("a value of SCALLAMA_POWER_LIMIT other than throttled or free is refused, with what is known") {
    assertEquals(Overrides.throttled(None, Some("throttled")), Some(true))
    assertEquals(Overrides.throttled(None, Some("free")), Some(false))
    assertEquals(Overrides.throttled(None, Some("")), None)
    assertEquals(Overrides.throttled(Some(false), Some("held")), Some(false))
    val refused = intercept[IllegalArgumentException](Overrides.throttled(None, Some("held")))
    assert(refused.getMessage.contains("'throttled'") && refused.getMessage.contains("'free'"), refused.getMessage)
  }

  test("both sets come from one measurement: every way is timed once, and each set is what its own measurement would choose") {
    import RowSharing.{Candidates, Way}
    val times = scala.collection.mutable.Map.empty[(Way, Int), Int].withDefaultValue(0)
    def seconds(way: Way, inputs: Int) =
      times((way, inputs)) += 1
      way match
        case Way.Rows(warps)  => inputs * (1.0 + 1.0 / warps)
        case Way.Tiles(warps) => 5.5 - 0.25 * warps
        case other            => fail(s"unexpected $other")
    val candidates = Candidates(Seq(1, 2, 4, 8), Seq(1, 2, 4))
    val both       = RowSharing.measureEach(candidates, Seq(true, false), RowSharingSuite.times(seconds))
    assert(times.values.forall(_ == 1), times.toString)
    assertEquals(both(true).written, RowSharing.choose(candidates, true, RowSharingSuite.times(seconds)).written)
    assertEquals(both(false).written, RowSharing.choose(candidates, false, RowSharingSuite.times(seconds)).written)
    assertNotEquals(both(true).way(3), both(false).way(3))
  }
