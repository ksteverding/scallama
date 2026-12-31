package scallama.cuda

import java.nio.file.{Files, Path}
import scala.util.Using
import scallama.backend.{MeasureMode, TrialConditions}
import scallama.gguf.GgmlType

class RowPlansSuite extends munit.FunSuite:
  private val directory = FunFixture[Path](_ => Files.createTempDirectory("scallama-rows"),
    dir => Using.resource(Files.walk(dir))(_.sorted(java.util.Comparator.reverseOrder()).forEach(Files.delete(_))))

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

  directory.test("a legacy rules plan is repaired once and an older reader still sees its wide singleton") { dir =>
    val disk = FileStore(Some(dir))
    def store = MeasureStore(disk, "card")
    store(key) = wide.written
    val plans = RowPlans(true, None)
    plans.calibrate(format, cols, rows, candidates, Some(store), MeasureMode.AsKept) { (wanted, stood, report) =>
      assertEquals(stood(true).written, wide.written)
      RowSharing.measureEach(candidates, wanted, RowSharingSuite.times((w, n) => {
        assertEquals(n, 1)
        if w == Way.Rows(2) then 1.0 else 2.0
      }), stood, report)
    }
    assertEquals(plans.chosen(format, cols).written, capped.written)
    assertEquals(store(key), Some(wide.written))
    val again = RowPlans(true, None)
    again.calibrate(format, cols, rows, candidates, Some(store), MeasureMode.AsKept)((_, _, _) => fail("unnecessary repair"))
    assertEquals(way(again), Way.Rows(2))
  }

  test("only a difference at one row starts the watcher and selects both launch paths and the graph key") {
    Using.resource(Adaptive("row-transition-fixture", None, Profile.Measured)) { adaptive =>
      val plans = RowPlans(false, Some(adaptive))
      plans.calibrate(format, cols, rows, candidates, None, MeasureMode.AsKept)((_, _, _) => Map(true -> capped, false -> wide))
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

  test("a forced or nonadaptive throttled load applies its singleton choice to prompts and decode alike") {
    for tiles <- Seq(None, Some(4), Some(1)) do
      val plans = RowPlans(true, None, tilesFrom = tiles)
      plans.calibrate(format, cols, rows, candidates, None, MeasureMode.AsKept) { (wanted, _, _) =>
        assertEquals(wanted, Seq(true))
        Map(true -> capped)
      }
      assertEquals(way(plans), if tiles.contains(1) then Way.Tiles(8) else Way.Rows(2))
      assertEquals(way(plans, independent = true), Way.Rows(2))
  }

  test("a changed trial grid replaces only the burst measurement and reuses it on the next load") {
    val store = MeasureStore(FileStore(None), "card")
    store(key + ", all tried") = wide.written
    def load() = RowPlans(false, None)
    val fresh = load()
    fresh.calibrate(format, cols, rows, candidates, Some(store), MeasureMode.AsKept, sampleRows = Some(rows)) {
      (_, stood, _) =>
        assert(stood.isEmpty)
        Map(false -> capped)
    }
    assertEquals(way(fresh), Way.Rows(2))
    assertEquals(fresh.chosen(format, cols).way(2), Way.Rows(1))
    assertEquals(store(key + ", all tried"), Some(wide.written))
    val again = load()
    again.calibrate(format, cols, rows, candidates, Some(store), MeasureMode.AsKept, sampleRows = Some(rows)) {
      (_, _, _) => fail("trial repeated despite the identical grid")
    }
    assertEquals(way(again), Way.Rows(2))
    assertEquals(again.chosen(format, cols).way(2), Way.Rows(1))
  }

  directory.test("old serving records neither override load timings nor disappear on a write") { dir =>
    for (suffix, value) <- Seq(", at work" -> capped.written, ", at work, by row" -> ("1:" + capped.written), ", at work, by row" -> "1:2:selected") do
      val disk = FileStore(Some(Files.createTempDirectory(dir, "record")))
      def store = MeasureStore(disk, "card")
      store(key + suffix) = value
      if suffix == ", at work" then store(key + suffix + " for") = "1"
      val plans = RowPlans(false, None)
      plans.calibrate(format, cols, rows, candidates, Some(store), MeasureMode.AsKept)((_, _, _) => Map(false -> wide))
      assertEquals(way(plans), Way.Rows(4))
      assertEquals(store(key + suffix), Some(value))
      assertEquals(store(key + ", all tried"), Some(wide.written))
  }

  test("a single saved profile serves both ways when timing the other one is disturbed") {
    val store = MeasureStore(FileStore(None), "card")
    store(key + ", all tried") = wide.written
    for profile <- Profile.values do
      Using.resource(Adaptive(s"partial-row-$profile", None, profile)) { adaptive =>
        val plans = RowPlans(profile == Profile.Rules, Some(adaptive))
        Trials.optional("rows", () => ()) {
          plans.calibrate(format, cols, rows, candidates, Some(store), MeasureMode.AsKept) { (_, stood, _) =>
            assertEquals(stood.keySet, Set(false))
            assertEquals(way(plans), Way.Rows(4))
            throw TrialConditions.Disturbed("clock")
          }
        }
        assertEquals(plans.choicesWritten.size, 2)
        assert(plans.choicesWritten.forall(_.endsWith(wide.written)))
        assertEquals(way(plans), Way.Rows(4))
        assertEquals(store(key + ", capped singleton"), None)
      }
  }
