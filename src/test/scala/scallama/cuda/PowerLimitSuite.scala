package scallama.cuda

import scallama.CardSuite
import java.nio.file.Files

/** Whether a card is throttled by its power limit at work: what is taken before it was seen,
  * what counts as work, what the driver's readings and its count say, and when there is
  * enough of it to say. (The readings themselves are the driver's and need a device.)
  */
class PowerLimitSuite extends CardSuite:
  override def byTheClock = true

  import PowerLimit.*

  private val second = 1_000_000_000L
  // No device sits there: nothing can be read, and nothing is needed for what is taken.
  private val nowhere = "ffffffff:ff:1f.0"

  // Masks as the driver gives them: idle, the power limit, heat by the driver, both.
  private val idle   = 0x1L
  private val capped = 0x4L
  private val hot    = 0x20L
  private val both   = 0x4L | 0x40L

  private def remembered(lines: (String, String)*): MeasureStore =
    val memory = MeasureStore(FileStore(Some(Files.createTempDirectory("scallama-power"))), "a card")
    lines.foreach((what, value) => memory(what) = value)
    memory

  /** Stretches of half a second that were work all through, each with these readings. */
  private def readings(stretches: Seq[Long]*): Watched =
    stretches.foldLeft(Watched())((so, masks) => so.after(second / 2, second / 2, Said.Reasons(masks)))

  test("a stretch counts as work if passes filled it, and the limit cannot have throttled more of it than there was") {
    assertEquals(Watched().after(second / 2, second / 2, Said.Throttled(0)), Watched(second / 2))
    assertEquals(Watched().after(second / 2, second / 4, Said.Throttled(second / 2)), Watched())
    assertEquals(Watched(second).after(second / 2, second / 2, Said.Throttled(3 * second)), Watched(3 * second / 2, throttledFor = second / 2))
    assertEquals(Watched().after(second / 2, second / 4, Said.Reasons(Seq(capped, capped))), Watched())
  }

  test("readings count the power limit by its bit, heat apart, and other reasons not at all") {
    val so = readings(Seq(capped, both, hot, idle, 0L))
    assertEquals((so.taken, so.capped, so.hot), (5, 2, 2))
  }

  test("by readings, a card is throttled if its power limit was the reason in half of them, whatever heat did") {
    def six(masks: Seq[Long]): Seq[Seq[Long]] = Seq.fill(6)(masks)
    assertEquals(readings(six(Seq(capped, capped, capped, capped, 0L))*).seen.map(_.throttled), Some(true))
    assertEquals(readings(six(Seq(capped, 0L))*).seen.map(_.throttled), Some(true))
    assertEquals(readings(six(Seq(capped, 0L, 0L))*).seen.map(_.throttled), Some(false))
    assertEquals(readings(six(Seq(hot, hot, hot))*).seen.map(_.throttled), Some(false))
    assertEquals(readings(Seq.fill(5)(Seq(capped))*).seen, None)
    assertEquals(readings(Seq.fill(3)(capped) ++ Seq.fill(6)(0L)).seen, None)
    val seen = readings(six(Seq(capped, capped, capped, capped, both))*).seen
    assertEquals(seen.map(_.by), Some(Evidence.Readings(30, 30, 6)))
    assertEquals(seen.map(_.told), Some("the reason of its clock in 30 of 30 readings over 3.0 s, heat in 6"))
  }

  test("ten readings are enough, two stretches of work: what a `bench` gives one request on a fast card") {
    val two = readings(Seq.fill(5)(capped), Seq.fill(5)(capped))
    assertEquals(two.seen.map(s => (s.throttled, s.by)), Some((true, Evidence.Readings(10, 10, 0))))
    assertEquals(two.seen.map(_.worked), Some(1.0))
    assertEquals(readings(Seq.fill(5)(0L), Seq(capped, 0L, 0L, 0L, 0L)).seen.map(_.throttled), Some(false))
    // A stretch with a reading missing leaves the verdict to the next one.
    assertEquals(readings(Seq.fill(5)(capped), Seq.fill(4)(capped)).seen, None)
    // Between two stretches that were work, others that were not change nothing.
    val apart = Seq.fill(5)(capped)
    val so    = Watched().after(second / 2, second / 2, Said.Reasons(apart)).after(second / 2, second / 10, Said.Reasons(Seq.fill(5)(0L)))
    assertEquals(so.seen, None)
    assertEquals(so.after(second / 2, second / 2, Said.Reasons(apart)).seen.map(_.throttled), Some(true))
  }

  test("readings go before the count, and the count decides only where there are none") {
    // A count that stood still (a Tesla T4 at its 70 W) does not outweigh readings.
    val mixed = Seq.fill(6)(Said.Reasons(Seq(capped, capped))) ++ Seq.fill(6)(Said.Throttled(0))
    assertEquals(mixed.foldLeft(Watched())((so, said) => so.after(second / 2, second / 2, said)).seen.map(_.throttled), Some(true))
    assertEquals(Watched(Enough).seen.map(_.throttled), Some(false))
    assertEquals(Watched(Enough, throttledFor = Enough / 3).seen.map(_.throttled), Some(false))
    assertEquals(Watched(Enough, throttledFor = Enough).seen.map(_.throttled), Some(true))
    assertEquals(Watched(4 * second, throttledFor = 2 * second).seen.map(s => (s.throttled, s.by)), Some((true, Evidence.Count(2.0))))
    assertEquals(Watched(2 * second, throttledFor = 2 * second).seen, None)
    // Stretches of which the driver gave no reading are work without evidence: no verdict (G16-001).
    assertEquals(readings(Seq.fill(6)(Seq.empty[Long])*).seen.map(_.throttled), None)
  }

  test("what was said so far reads as readings or as the count") {
    assertEquals(readings(Seq(capped, capped, 0L)).sofar, " (so far its power limit in 2 of 3 readings, of the 10 it takes)")
    assertEquals(Watched(second, throttledFor = second / 2).sofar, " (so far throttled for 0.5 s by the driver's count, of 3 s of work it takes)")
  }

  test("what was seen is read back as it was written") {
    for throttled <- Seq(true, false) do assertEquals(read(Seen(throttled, 3.0, Evidence.Readings(30, if throttled then 30 else 0, 0)).written), Some(throttled))
    assertEquals(read(Seen(true, 3.0, Evidence.Count(3.0)).written), Some(true))
    assertEquals(read("who knows"), None)
  }

  test("a card that was never seen at work is taken as not throttled, one that was as it was seen, and what is said goes before both") {
    def limit(kept: Option[MeasureStore], said: Option[Boolean]) =
      val made = PowerLimit(nowhere, kept, said)
      try (made.throttled, made.described)
      finally made.close()
    assertEquals(limit(None, None)(0), false)
    assertEquals(limit(Some(remembered()), None)(0), false)
    val seenThrottled = remembered(What -> Seen(true, 3.0, Evidence.Readings(30, 30, 0)).written)
    val (throttled, described) = limit(Some(seenThrottled), None)
    assert(throttled && described.contains("as seen with this model in an earlier run") && described.contains("two warps"), described)
    assertEquals(limit(Some(seenThrottled), Some(false)), (false, "power limit: assuming not throttled under load (as asked for)"))
    assertEquals(limit(Some(remembered(What -> Seen(false, 3.0, Evidence.Count(0.0)).written)), Some(true))(0), true)
  }

  test("where the driver cannot be asked, nothing is concluded and nothing is kept") {
    val kept = remembered()
    val made = PowerLimit(nowhere, Some(kept), None)
    try
      (1 to 50).foreach(_ => made.pass())
      assertEquals(made.throttled, false)
    finally made.close()
    assertEquals(kept(What), None)
  }

  test("missing clock readings preserve the saved power verdict") {
    val disk = remembered(What -> Seen(true, 1, Evidence.Readings(10, 10, 0)).written)
    scala.util.Using.resource(PowerLimit(nowhere, Some(disk), None)) { limit =>
      val began = System.nanoTime()
      for i <- 0 until 6 do
        limit.observe(began + i * second / 2, second / 2, second / 2, Said.Reasons(Nil))
      assertEquals(disk(What).flatMap(read), Some(true))
    }
  }

  test("two open calibration stores preserve both writers' decisions") {
    val disk = FileStore(Some(Files.createTempDirectory("scallama-writers")))
    def open() = store(disk, "card", Some("model")).get
    val power = open()
    val adaptive = open()
    val key = Comparing.kept(CardState.ByPower, 3)
    val basis = "basis-writers"
    Seen(true, 1, Evidence.Readings(10, 10, 0)).keep(Some(power))
    assertEquals(open()(What).flatMap(read), Some(true))
    adaptive(key) = Comparing.write(Profile.Rules, basis)
    val reopened = open()
    assertEquals((reopened(What).flatMap(read), reopened(key)), (Some(true), Some(Comparing.write(Profile.Rules, basis))))
    assertEquals(Comparing.read(reopened.apply, basis), Map((CardState.ByPower, 3) -> Comparing.Decision(Profile.Rules, Comparing.How.Kept)))
  }

  test("an upgraded comparison drops only winners, not card facts") {
    val disk = FileStore(Some(Files.createTempDirectory("scallama-upgrade-winners")))
    val old = store(disk, "a card", Some("model")).get
    Seen(true, 1, Evidence.Readings(10, 10, 10)).keep(Some(old))
    for state <- CardState.values; k <- Comparing.Keys do
      old(Comparing.kept(state, k)) = if k % 2 == 0 then Profile.Rules.written else Profile.Measured.written
    val reopened = store(disk, "a card", Some("model")).get
    assertEquals(reopened(What).flatMap(read), Some(true))
    assert(wasHot(Some(reopened)))
    assertEquals(Comparing.read(what => reopened(what), "new-basis"), Map.empty[(CardState, Int), Comparing.Decision])
    // The old lines stay where they were; nothing is deleted or migrated.
    assertEquals(reopened(Comparing.kept(CardState.ByPower, 3)), Some(Profile.Measured.written))
  }

  test("a winner is read only with the basis it compared") {
    val disk = FileStore(Some(Files.createTempDirectory("scallama-winner-basis")))
    val store = MeasureStore(disk, "a card")
    val key = Comparing.kept(CardState.ByPower, 3)
    store(key) = Comparing.write(Profile.Rules, "A")
    assertEquals(Comparing.write(Profile.Rules, "A"), "rules@A")
    val expected = Map((CardState.ByPower, 3) -> Comparing.Decision(Profile.Rules, Comparing.How.Kept))
    assertEquals(Comparing.read(what => store(what), "A"), expected)
    assertEquals(Comparing.read(what => store(what), "B"), Map.empty[(CardState, Int), Comparing.Decision])
    for value <- Seq("rules", "measured", "rules@", "@A", "rules@A@extra", "held@A", "") do
      val lookup = Map(key -> value).get
      assertEquals(Comparing.read(lookup, "A"), Map.empty[(CardState, Int), Comparing.Decision], value)
  }

  test("what was seen is kept for a card with a model: another model, or no model, does not read it") {
    val kept  = FileStore(Some(Files.createTempDirectory("scallama-power")))
    val large = "blk.0.attn_q.weight [5120×5120] Q4_K"
    val small = "blk.0.attn_q.weight [2048×2048] Q8_0"
    for store <- store(kept, "a card", Some(large)) do store(What) = Seen(true, 1.0, Evidence.Readings(10, 9, 0)).written
    assertEquals(store(kept, "a card", Some(large)).flatMap(_(What)).flatMap(read), Some(true))
    assertEquals(store(kept, "a card", Some(small)).flatMap(_(What)), None)
    assertEquals(store(kept, "another card", Some(large)).flatMap(_(What)), None)
    assertEquals(store(kept, "a card", None), None)
    // A line kept for the card alone, as before, is not what a model's start reads.
    MeasureStore(kept, "at work|a card")(What) = Seen(true, 3.0, Evidence.Readings(30, 30, 0)).written
    assertEquals(store(kept, "a card", Some(small)).flatMap(_(What)), None)
  }

  test("a power limit set for the card keeps its own verdicts, and the card's own limit keeps those it had") {
    val kept   = FileStore(Some(Files.createTempDirectory("scallama-limit")))
    val model  = Some("blk.0.attn_q.weight [5120×5120] Q4_K")
    val seen   = Seen(true, 1.0, Evidence.Readings(10, 9, 0)).written
    for store <- store(kept, "a card", model) do store(What) = seen
    assertEquals(store(kept, "a card", model, setLimit = Some(110)).flatMap(_(What)), None)
    for store <- store(kept, "a card", model, setLimit = Some(110)) do store(What) = Seen(false, 1.0, Evidence.Readings(10, 0, 0)).written
    assertEquals(store(kept, "a card", model, setLimit = Some(100)).flatMap(_(What)), None)
    assertEquals(store(kept, "a card", model, setLimit = Some(110)).flatMap(_(What)).flatMap(read), Some(false))
    // What was kept before a limit was known is what the card's own limit still reads.
    assertEquals(MeasureStore(kept, s"at work|a card|${model.get}")(What), Some(seen))
    assertEquals(store(kept, "a card", model).flatMap(_(What)).flatMap(read), Some(true))
  }

  test("only a wide run under the limit can clear a stored throttled verdict") {
    val root = FileStore(Some(Files.createTempDirectory("scallama-verdict")))
    def stored = MeasureStore(root, "model on card")
    val busy = second / 2
    val warm = Said.Reasons(Seq.fill(5)(capped))
    val cool = Said.Reasons(Seq.fill(5)(idle))
    def run(first: Boolean, last: Boolean, said: Said): Unit =
      Watched().after(busy, busy, said, first).after(busy, busy, said, last).seen.get.keep(Some(stored))
    run(false, false, warm)
    for (first, last) <- Seq((true, true), (false, true), (true, false)) do
      run(first, last, cool)
      assertEquals(stored(What).flatMap(read), Some(true))
    run(false, false, cool)
    assertEquals(stored(What).flatMap(read), Some(false))
    run(true, true, warm)
    assertEquals(stored(What).flatMap(read), Some(true))
  }

  test("a report makes no promise to change the power verdict at the next start") {
    val local = store(FileStore(None), "card", Some("model"), reporting = true)
    scala.util.Using.resource(PowerLimit(nowhere, local, Some(false))) { limit =>
      limit.observe(System.nanoTime(), second, second, Said.Reasons(Seq.fill(EnoughReadings)(capped)))
      assert(limit.afterWork.exists(_.contains("for this run only")), limit.afterWork)
    }
  }

  test("the after-work report says throttled when a later second is throttled after a free first one") {
    scala.util.Using.resource(PowerLimit(s"$nowhere-late-power", None, Some(false))) { limit =>
      val began = System.nanoTime()
      limit.observe(began, second, second, Said.Reasons(Seq.fill(EnoughReadings)(idle)))
      limit.observe(began + second, second, second, Said.Reasons(Seq.fill(EnoughReadings)(capped)))
      val report = limit.afterWork
      assert(!report.exists(_.contains("did not throttle")), report.mkString("\n"))
    }
  }

  test("heat after a free first observation starts the next load capped without changing its power plan") {
    val disk = FileStore(Some(Files.createTempDirectory("scallama-heat")))
    def stored = store(disk, "card", Some("model"))
    val began = System.nanoTime()
    def observe(limit: PowerLimit, mask: Long, stretch: Int) =
      limit.observe(began + stretch * second, second, second, Said.Reasons(Seq.fill(EnoughReadings)(mask)))
    scala.util.Using.resource(PowerLimit(nowhere, stored, None)) { limit =>
      assert(observe(limit, idle, 1), "keep watching after the first cool second")
      assert(!wasHot(stored))
      assert(!observe(limit, hot, 2))
    }
    assertEquals(stored.flatMap(_(What)).flatMap(read), Some(false))
    // A fresh device latch models a new JVM. Only the disk record carries across.
    scala.util.Using.resource(Adaptive.when(true, "next-process", stored, throttled = false).get) { next =>
      next.comparing(Set(3), "next-process-basis", singletonDiffers = true)
      assertEquals(next.unseededStep(next.profileFor(1)), Some(Profile.Rules))
      assertEquals(next.profileFor(1), Some(Profile.Measured))
      assertEquals(next.stepping(3)(next.profileFor(3)), Some(Profile.Measured))
    }
    Seen(false, 1, Evidence.Readings(10, 0, 0), restricted = true).keep(stored)
    assert(wasHot(stored))
    Seen(false, 3, Evidence.Count(0)).keep(stored)
    assert(wasHot(stored), "a power counter cannot see heat")
    scala.util.Using.resource(PowerLimit(nowhere, stored, None))(limit => assert(observe(limit, idle, 3)))
    assert(!wasHot(stored))
  }

  test("wide cool work clears records after restricted cool work") {
    assume(scallama.Fixtures.hasCuda, "requires a CUDA card")
    val disk = FileStore(Some(Files.createTempDirectory("scallama-wide")))
    def stored = store(disk, "card", Some("model"))
    def verdict = (stored.flatMap(_(What)).flatMap(read), wasHot(stored))
    Seen(true, 1, Evidence.Readings(10, 10, 10)).keep(stored)
    scala.util.Using.resource(Driver()) { driver =>
      scala.util.Using.resource(PowerLimit(driver.pciBusId, stored, None)) { limit =>
        val began = System.nanoTime()
        var marked = false
        limit.pass { marked = true; true }
        assume(marked, "requires an active singleton watcher")
        val cool = Said.Reasons(Seq.fill(EnoughReadings)(idle))
        assert(limit.observe(began, second, second, cool))
        assertEquals(verdict, (Some(true), true))
        limit.observe(System.nanoTime() + second, second, second, cool)
        assertEquals(verdict, (Some(false), false))
      }
    }
  }

  test("profile names in the report leave earlier power and heat records readable") {
    assertEquals(read("holds the clock at work"), Some(true))
    assertEquals(read("does not hold the clock at work"), Some(false))
    assert(wasHot(Some(remembered("singleton thermal slowdown" -> "seen"))))
    assertEquals(Profile.Rules.written, "rules")
    assertEquals(Profile.Rules.said, "capped")
  }
