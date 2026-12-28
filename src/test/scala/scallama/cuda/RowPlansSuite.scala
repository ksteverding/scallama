package scallama.cuda

import java.nio.file.Files
import scala.util.Using
import scallama.backend.Measuring
import scallama.gguf.GgmlType

class RowPlansSuite extends munit.FunSuite:
  import RowSharing.{Candidates, Chosen, Way}
  private val format = GgmlType.Q4_K
  private val cols = 4096
  private val rows = 512
  private val key = RowSharing.kept(format, cols, rows)
  private val candidates = Candidates(Seq(1, 2, 4), Seq.empty)
  private val basis = "row-plans-basis"
  private val wide = Chosen.all(1).withWay(1, Way.Rows(4))
  private val capped = wide.withWay(1, Way.Rows(2))
  private def way(plans: RowPlans, independent: Boolean = false) =
    plans.way(format, cols, if independent then 3 else 1, independent, canonicalQ4 = false)

  test("a tuned tile choice also covers the smaller batches in its range") {
    val plans = RowPlans(false, None)
    val tiles = Candidates(Seq(1), Seq(1, 2), batchGrid = true)
    plans.calibrate(format, cols, rows, tiles, None, Measuring.Anew, tried = true)((_, _, _) => Map(false -> wide))
    assert(!plans.tuned(format, cols, 6))
    plans.take(format, cols, 8, Way.Tiles(2))
    assert(!plans.tuned(format, cols, 4))
    for n <- 5 to 8 do
      assert(plans.tuned(format, cols, n))
      assertEquals(plans.way(format, cols, n, independent = false, canonicalQ4 = false), Way.Tiles(2))
    assert(!plans.tuned(format, cols, 9))
  }

  test("a legacy rules plan is repaired once and an older reader still sees its wide singleton") {
    val disk = Kept(Some(Files.createTempDirectory("scallama-rules")))
    def store = Remembered(disk, "card")
    store(key) = wide.written
    val plans = RowPlans(true, None)
    plans.calibrate(format, cols, rows, candidates, Some(store), Measuring.AsKept, tried = true) { (wanted, stood, report) =>
      assertEquals(stood(true).written, wide.written)
      RowSharing.measureEach(candidates, wanted, RowSharingSuite.times((w, n) => {
        assertEquals(n, 1)
        if w == Way.Rows(2) then 1.0 else 2.0
      }), stood, report)
    }
    assertEquals(plans.chosen(format, cols).written, capped.written)
    assertEquals(store(key), Some(wide.written))
    val again = RowPlans(true, None)
    again.calibrate(format, cols, rows, candidates, Some(store), Measuring.AsKept, tried = true)((_, _, _) => fail("unnecessary repair"))
    assertEquals(way(again), Way.Rows(2))
  }

  test("only a difference at one row starts the watcher and selects both launch paths and the graph key") {
    Using.resource(Adaptive("row-transition-fixture", None, Profile.Measured)) { adaptive =>
      val plans = RowPlans(false, Some(adaptive))
      plans.calibrate(format, cols, rows, candidates, None, Measuring.AsKept, tried = true)((_, _, _) => Map(true -> capped, false -> wide))
      plans.compare(Nil, basis)
      def graph = Products.passKind(false, Some(adaptive))
      val start = graph
      assertEquals(plans.singletonReport(false), "one unseeded request: wide")
      assertEquals(adaptive.unseededStep(graph), start)
      adaptive.observe(Comparing.Pass(1, 1, true, 1L, 1L), Some(CardState.Seen(CardState.ByPower, 0L)))
      assertEquals(plans.singletonReport(false), "one unseeded request: capped (changed from wide during this run)")
      assertEquals(graph, start)
      assert(!plans.restrictedPass(false))
      adaptive.unseededStep {
        assertNotEquals(graph, start)
        assert(plans.restrictedPass(false))
        for independent <- Seq(false, true) do assertEquals(way(plans, independent), Way.Rows(2))
      }
      for independent <- Seq(false, true) do assertEquals(way(plans, independent), Way.Rows(4))
    }
  }

  test("tuning other rows on a capped load keeps both singleton profiles at the next start") {
    val disk = Kept(Some(Files.createTempDirectory("scallama-tune-rows")))
    def store = Remembered(disk, "card")
    val tune = RowPlans(true, None)
    tune.calibrate(format, cols, rows, candidates, Some(store), Measuring.Anew, tried = true)((_, _, _) => Map(true -> capped))
    assertEquals(way(tune), Way.Rows(2))
    store(key + ", all tried") = wide.written
    def restart(expectedWide: Way, expectedCapped: Way): Unit =
      Using.resource(Adaptive("row-restart-fixture", None, Profile.Rules)) { adaptive =>
        val loaded = RowPlans(true, Some(adaptive))
        loaded.calibrate(format, cols, rows, candidates, Some(store), Measuring.AsKept, tried = true)((_, _, _) => fail("already measured"))
        loaded.compare(Nil, basis)
        assertEquals(way(loaded), expectedWide)
        assertEquals(adaptive.unseededStep(way(loaded)), expectedCapped)
        val reported = if expectedWide == expectedCapped then "as tuned" else "capped"
        assertEquals(loaded.singletonReport(false), s"one unseeded request: $reported")
      }
    tune.take(format, cols, 3, Way.Rows(2))
    tune.keepTaken(Some(store))
    restart(Way.Rows(4), Way.Rows(2))
    tune.take(format, cols, 1, Way.Rows(1))
    tune.keepTaken(Some(store))
    restart(Way.Rows(1), Way.Rows(1))
    assertEquals(store(key + ", at work"), None)
  }

  test("legacy tune records keep main's stable reduction even when only wider rows were tried") {
    for counts <- Seq(None, Some("2 3"), Some("1 2")); stable <- Seq(false, true) do
      val store = Remembered(Kept(Some(Files.createTempDirectory("scallama-old-tune"))), "card")
      val q8 = GgmlType.Q8_0
      val work = RowSharing.kept(q8, cols, rows) + ", at work"
      store(work) = wide.written
      counts.foreach(value => store(work + " for") = value)
      val plans = RowPlans(false, None)
      plans.calibrate(q8, cols, rows, candidates.copy(stableSingleton = stable), Some(store), Measuring.AsKept, tried = true)((_, _, _) => Map(false -> capped))
      val expected = if stable || counts.contains("1 2") then wide else capped
      assertEquals(plans.way(q8, cols, 1, stable, false), expected.way(1))
  }

  test("warm trials restore both singleton bursts unless an alternative wins twice") {
    for throttled <- Seq(false, true) do
      val disk = Kept(Some(Files.createTempDirectory("scallama-warm-rows")))
      def store = Remembered(disk, "card")
      val baseline = if throttled then capped else wide
      val starts = Map(true -> capped, false -> wide)
      val cell = key + ", at work, by row"
      store(key + ", all tried") = wide.written
      store(key + ", capped singleton") = capped.written
      // A second tune which finds no winner must also remove the first tune's override.
      for winner <- Seq(false, true, false) do
        val tuning = RowPlans(throttled, None)
        tuning.calibrate(format, cols, rows, candidates, Some(store), Measuring.Anew, tried = true)((_, _, _) => starts)
        val one = tuning.tunables((_, _) => candidates, _ => Nil).filter(_.rows == 1)
        assertEquals(one.map(_.chosen), Seq(baseline.way(1).said))
        val measured = scala.collection.mutable.ArrayBuffer.empty[Way]
        def rate() =
          val current = way(tuning)
          measured += current
          Some(if winner && current == Way.Rows(1) then 150.0 else if current == baseline.way(1) then 100.0 else 90.0)
        val result = scallama.Tune.trials(1, one, _ => ())(
          rate, (what, n, by, trial) => tuning.takeNamed(what, n, by, trial)((_, _) => candidates): Unit, () => tuning.keepTaken(Some(store)))
        assertEquals(result, (1, if winner then 1 else 0))
        assertEquals(measured.count(_ == Way.Rows(1)), if winner then 2 else 1)
        assertEquals(measured.last, baseline.way(1))
        assertEquals(way(tuning), if winner then Way.Rows(1) else baseline.way(1))
        if winner then assertEquals(store(cell), Some("1:1:selected"))
        else assert(store(cell).forall(_ == "::selected"), store(cell))
        Using.resource(Adaptive("warm-trial-fixture", None, Profile.Rules)) { a =>
          val next = RowPlans(true, Some(a))
          next.calibrate(format, cols, rows, candidates, Some(store), Measuring.AsKept, tried = true)((_, _, _) => fail("already measured"))
          next.compare(Nil, basis)
          assertEquals(way(next), if winner then Way.Rows(1) else wide.way(1))
          assertEquals(a.unseededStep(way(next)), if winner then Way.Rows(1) else capped.way(1))
        }
  }

  test("tuning with a forced power profile leaves normal at-work row choices intact") {
    val disk = Kept(Some(Files.createTempDirectory("scallama-forced-tune")))
    def store = Remembered(disk, "card")
    val normal = RowPlans(false, None)
    normal.calibrate(format, cols, rows, candidates, Some(store), Measuring.Anew, tried = true)((_, _, _) => Map(false -> wide))
    normal.take(format, cols, 2, Way.Rows(4)): Unit
    normal.keepTaken(Some(store))

    // A forced power profile loads without recalling normal at-work choices.
    val forced = RowPlans(true, None)
    forced.calibrate(format, cols, rows, candidates, Some(store), Measuring.Anew, tried = false)((_, _, _) => Map(true -> capped.withWay(3, Way.Rows(2))))
    val choices = forced.tunables((_, _) => candidates, _ => Nil).filter(_.rows == 3)
    scallama.Tune.trials(3, choices, _ => ())(
      () => Some(100.0), (what, n, by, trial) => forced.takeNamed(what, n, by, trial)((_, _) => candidates): Unit, () => forced.keepTaken(Some(store))): Unit

    val restarted = RowPlans(false, None)
    restarted.calibrate(format, cols, rows, candidates, Some(store), Measuring.AsKept, tried = true)((_, _, _) => fail("already measured"))
    assertEquals(restarted.triedRows((format, cols)), Set(2))
    assertEquals(restarted.chosen(format, cols).way(2), Way.Rows(4))
  }

  test("retuning in either build supersedes the other record even if a legacy retune repeats its choice") {
    val disk = Kept(Some(Files.createTempDirectory("scallama-mixed-rows")))
    def store = Remembered(disk, "card")
    def oldTune(): Unit =
      val old = store
      old(key + ", at work") = capped.written
      old(key + ", at work for") = "2"
    def load() =
      val plans = RowPlans(false, None)
      plans.calibrate(format, cols, rows, candidates, Some(store), Measuring.AsKept, tried = true)((_, _, _) => Map(false -> wide))
      plans
    def newTune(): Unit =
      val plans = load()
      plans.take(format, cols, 1, Way.Rows(1))
      plans.keepTaken(Some(store))
    for _ <- 1 to 2 do
      newTune()
      assertEquals(way(load()), Way.Rows(1))
      oldTune()
      assertEquals(way(load()), wide.way(1))
      assertEquals(load().triedRows((format, cols)), Set(2))
  }

  test("a legacy retune added after an unmarked full-plan record takes precedence") {
    val disk = Kept(Some(Files.createTempDirectory("scallama-unmarked")))
    def store = Remembered(disk, "card")
    store(key + ", at work, by row") = "1:" + wide.written
    store(key + ", at work") = capped.written
    store(key + ", at work for") = "1"
    val plans = RowPlans(false, None)
    plans.calibrate(format, cols, rows, candidates, Some(store), Measuring.AsKept, tried = true)((_, _, _) => Map(false -> wide))
    assertEquals(way(plans), capped.way(1))
  }

  test("warm tune offers one row among the physical load candidates while serving compares only several") {
    val plans = RowPlans(true, None)
    val physical = Candidates(Seq(1, 2, 4, 8), Seq(1, 2), rowLimit = 4, groupLimit = 2)
    plans.calibrate(format, cols, rows, physical, None, Measuring.Anew, tried = true)((_, _, _) => Map(true -> capped))
    val one = plans.tunables((_, _) => physical, _ => Nil).filter(_.rows == 1)
    assertEquals(one.map(_.ways), Seq(physical.singleton.map(_.said)))
    assertEquals(one.map(_.chosen), Seq(Way.Rows(2).said))
    assertEquals(Comparing.key(1), None)
  }

  test("a forced or nonadaptive throttled load applies its singleton choice to prompts and decode alike") {
    for tiles <- Seq(None, Some(4), Some(1)) do
      val plans = RowPlans(true, None, tilesFrom = tiles)
      plans.calibrate(format, cols, rows, candidates, None, Measuring.AsKept, tried = false) { (wanted, _, _) =>
        assertEquals(wanted, Seq(true))
        Map(true -> capped)
      }
      assertEquals(way(plans), if tiles.contains(1) then Way.Tiles(8) else Way.Rows(2))
      assertEquals(way(plans, independent = true), Way.Rows(2))
  }

  test("taking the displayed singleton pins both profiles, keeps the choice and evicts scores once") {
    import scallama.*
    import scallama.Fixtures.ok
    import scallama.backend.{CpuBackend, Tunable}
    import scallama.model.SlidingWindowFixture
    import scallama.sampling.SamplingParams

    Using.resource(Adaptive("explicit-singleton-fixture", None, Profile.Rules)) { adaptive =>
      val store = Remembered(Kept(None), "card")
      val plans = RowPlans(true, Some(adaptive))
      plans.calibrate(format, cols, rows, candidates, None, Measuring.AsKept, tried = true)((_, _, _) => Map(true -> capped, false -> wide))
      plans.compare(Nil, basis)
      val backend = new CpuBackend():
        override def tunables = plans.tunables((_, _) => candidates, _ => Nil)
        override private[scallama] def take(choice: Tunable, way: String) =
          plans.takeNamed(choice.what, choice.rows, way, trial = false)((_, _) => candidates)
        override def keepTaken(): Unit = plans.keepTaken(Some(store))

      SlidingWindowFixture.modelFile(51, everywhere = true, assistant = true) { file =>
        val options = EngineOptions(device = Device.Cpu, contextSize = 64)
        Using.resource(new Engine("singleton", file, _ => None, None, options, Some(() => backend))) { engine =>
          val request = CompletionRequest(Prompt.Raw("abcd"), SamplingParams.Greedy, maxTokens = 1, pastEnd = true)
          def repeat = engine.complete(request)().ok
          val n = repeat.promptTokens
          val one = engine.tunables.find(_.rows == 1).get
          assertEquals(one.chosen, capped.way(1).said)
          assertEquals(way(plans), wide.way(1))
          assertEquals(adaptive.unseededStep(way(plans)), capped.way(1))
          engine.take(one.what, one.rows, one.chosen)
          assertEquals(way(plans), capped.way(1))
          assertEquals(adaptive.unseededStep(way(plans)), capped.way(1))
          assertEquals(repeat.cachedTokens, n - 1)
          engine.keepTaken()
          val saved = RowTune.read(store, key, candidates, wide).get
          assertEquals(saved.counts, Set(1))
          assertEquals(saved.plan.way(1), capped.way(1))
          engine.take(one.what, one.rows, one.chosen)
          assertEquals(repeat.cachedTokens, n)
        }
      }
    }
  }

  test("serving a default-only row kind exposes only calibrated choices for persistence") {
    val store = Remembered(Kept(None), "card")
    val plans = RowPlans(false, None)
    plans.calibrate(format, cols, rows, candidates, Some(store), Measuring.AsKept, tried = true)((_, _, _) => Map(false -> wide))
    val q8 = GgmlType.Q8_0
    assertEquals(plans.way(q8, 256, 1, independent = false, canonicalQ4 = false), Way.Rows(1))
    def choices(tpe: GgmlType, width: Int) = Candidates(RowSharing.candidates(tpe, width), Nil)
    val displayed = plans.tunables(choices, _ => Nil).filter(_.rows == 1)
    displayed.foreach(c => plans.takeNamed(c.what, c.rows, c.chosen, trial = false)(choices))
    plans.keepTaken(Some(store))
    assertEquals(displayed.map(_.what), Seq(RowPlans.rowsOf(format, cols)))
    assertEquals(RowTune.read(store, key, candidates, wide).map(_.counts), Some(Set(1)))
  }

  test("a changed trial grid replaces only the burst measurement and keeps live tuning") {
    val store = Remembered(Kept(None), "card")
    store(key + ", all tried") = wide.written
    RowTune.keep(store, key, wide.withWay(2, Way.Rows(2)), Set(2))
    def load() = RowPlans(false, None)
    val fresh = load()
    fresh.calibrate(format, cols, rows, candidates, Some(store), Measuring.AsKept, tried = true, sampleRows = Some(rows)) {
      (_, stood, _) =>
        assert(stood.isEmpty)
        Map(false -> capped)
    }
    assertEquals(way(fresh), Way.Rows(2))
    assertEquals(fresh.chosen(format, cols).way(2), Way.Rows(2))
    assertEquals(store(key + ", all tried"), Some(wide.written))
    val again = load()
    again.calibrate(format, cols, rows, candidates, Some(store), Measuring.AsKept, tried = true, sampleRows = Some(rows)) {
      (_, _, _) => fail("trial repeated despite the identical grid")
    }
    assertEquals(way(again), Way.Rows(2))
    assertEquals(again.chosen(format, cols).way(2), Way.Rows(2))
  }
