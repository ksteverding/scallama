package scallama.cuda

import scallama.Tune
import scallama.backend.{Measuring, TrialReading, Tunable}
import scallama.gguf.GgmlType
import scala.util.Using

class TunedRowsSuite extends munit.FunSuite:
  import RowSharing.{Candidates, Way}

  private val format = GgmlType.Q4_K
  private val cols = 2048
  private val height = 16384
  private val rows = Candidates(Seq(1, 2), Nil)
  private val tiles = rows.copy(tiles = RowSharing.tileCandidates(cols), batchGrid = true)

  private def way(plans: RowPlans, n: Int) =
    plans.way(format, cols, n, independent = false, canonicalQ4 = false)

  private def tune(plans: RowPlans, candidates: Candidates, store: Remembered, choice: Tunable, winner: Way): Unit =
    val result = Tune.trials(choice.rows, Seq(choice), _ => ())(
      () => Some(if way(plans, choice.rows) == winner then 120.0 else 100.0),
      (what, n, by, trial) => plans.takeNamed(what, n, by, trial)((_, _) => candidates): Unit,
      () => plans.keepTaken(Some(store)),
    )
    assertEquals(result, (1, 1))
    assertEquals(way(plans, choice.rows), winner)

  test("taking the displayed tile width stops widening small matrices and reports a change once") {
    val plans = RowPlans(false, None)
    plans.calibrate(format, cols, height, tiles, None, Measuring.Anew, tried = true) { (wanted, _, _) =>
      RowSharing.measureEach(tiles, wanted, RowSharingSuite.times((w, _) => if w == Way.Tiles(2) then 1.0 else 1.2))
    }
    val eight = plans.tunables((_, _) => tiles, _ => Nil).find(_.rows == 8).get
    def take() = plans.takeNamed(eight.what, eight.rows, eight.chosen, trial = false)((_, _) => tiles)
    assertEquals(way(plans, 6), Way.Tiles(2))
    assert(!plans.tuned(format, cols, 6))
    assertEquals(RowProducts.wideTiles(6, 1024, 128, 2)._1, Way.Tiles(8))
    val changed = take()
    assert(plans.tuned(format, cols, 6))
    assertEquals(way(plans, 6), Way.Tiles(2))
    assert(changed)
    assert(!take())
  }

  test("the tile chosen under load survives a restart with both profiles and a different float16 threshold") {
    val store = Remembered(Kept(None), "card")
    val times = RowSharingSuite.times((w, n) => if n >= 8 && w == Way.Tiles(1) then 0.9 else 1.0)
    def load(adaptive: Option[Adaptive], measuring: Measuring) =
      val plans = RowPlans(false, adaptive)
      plans.calibrate(format, cols, height, tiles, Some(store), measuring, tried = true) { (wanted, stood, report) =>
        RowSharing.measureEach(tiles, wanted, times, stood, report)
      }
      plans
    val first = load(None, Measuring.Anew)
    val four = first.tunables((_, _) => tiles, _ => Nil).find(_.rows == 4).get
    tune(first, tiles, store, four, Way.Tiles(2))
    Using.resource(Adaptive("tuned-tile-fixture", None, Profile.Measured)) { adaptive =>
      val next = load(Some(adaptive), Measuring.AsKept)
      next.compare(Seq(5), "tuned-tile-basis")
      assert(next.tuned(format, cols, 4))
      assertEquals(adaptive.stepping(4)(way(next, 4)), Way.Tiles(2))
      assert(!next.take(format, cols, 4, Way.Tiles(2)))
    }
  }

  test("a saved tile is pinned before a missing row profile is timed and survives a disturbed trial") {
    val store = Remembered(Kept(None), "card")
    val key = RowSharing.kept(format, cols, height)
    val burst = RowSharing.Chosen.all(1)
    store(key + ", all tried") = burst.written
    RowTune.keep(store, key, burst.withWay(8, Way.Tiles(2)), Set(8))
    def check(profile: Profile): Unit = Using.resource(Adaptive(s"partial-row-$profile", None, profile)) { adaptive =>
      val plans = RowPlans(profile == Profile.Rules, Some(adaptive))
      Trials.optional("rows", () => ()) {
        plans.calibrate(format, cols, height, tiles, Some(store), Measuring.AsKept, tried = true) { (_, stood, _) =>
          assertEquals(stood.keySet, Set(false))
          assert(plans.tuned(format, cols, 6))
          assertEquals(way(plans, 6), Way.Tiles(2))
          throw TrialReading.Disturbed("clock")
        }
      }
      assertEquals(plans.choicesWritten.size, 2)
      plans.compare(Seq(7), "partial row profiles")
      assertEquals(adaptive.stepping(6)(adaptive.profileFor(6)), None)
      assertEquals(adaptive.stepping(6)(way(plans, 6)), Way.Tiles(2))
      assertEquals(way(plans, 3), Way.Rows(1))
      assertEquals(store(key + ", capped singleton"), None)
    }
    Profile.values.foreach(check)
  }

  test("a disturbed load with no burst for this grid keeps the tuned singleton") {
    val store = Remembered(Kept(None), "card")
    val key = RowSharing.kept(format, cols, height)
    RowTune.keep(store, key, RowSharing.Chosen.all(1), Set(1))
    for mode <- Measuring.values do
      val plans = RowPlans(false, None)
      Trials.optional("rows", () => ()) {
        plans.calibrate(format, cols, height, rows, Some(store), mode, tried = true, sampleRows = Some(height)) {
          (_, _, _) => throw TrialReading.Disturbed("clock")
        }
      }
      assertEquals(way(plans, 1), Way.Rows(1), mode)
      assertEquals(plans.triedRows(format -> cols), Set(1))
      assertEquals(way(plans, 2), RowSharing.byDefault(format, cols).way(2))
  }

  test("retuning two rows keeps the previous single-row winner if only one candidate remains at load") {
    val store = Remembered(Kept(None), "card")
    def load(measuring: Measuring, secondWarp: Double = 1.2) =
      val plans = RowPlans(false, None)
      plans.calibrate(format, cols, height, rows, Some(store), measuring, tried = true) { (wanted, _, _) =>
        RowSharing.measureEach(rows, wanted, RowSharingSuite.times((w, n) =>
          if w == Way.Rows(1) then 1.0 else if n == 1 then secondWarp else 1.2))
      }
      plans
    val first = load(Measuring.Anew)
    val one = first.tunables((_, _) => rows, _ => Nil).find(_.rows == 1).get
    tune(first, rows, store, one, Way.Rows(2))
    assertEquals(way(load(Measuring.AsKept), 1), Way.Rows(2))

    val again = load(Measuring.Anew, secondWarp = 2.0)
    val bursts = Seq((Way.Rows(1), 1, 1.0), (Way.Rows(2), 1, 2.0), (Way.Rows(1), 2, 1.0), (Way.Rows(2), 2, 1.2))
    val choices = again.tunables((_, _) => rows, _ => bursts).filter(_.ways.sizeIs > 1)
    assert(!choices.exists(_.rows == 1))
    tune(again, rows, store, choices.find(_.rows == 2).get, Way.Rows(2))
    val next = load(Measuring.AsKept)
    assertEquals(way(next, 2), Way.Rows(2))
    assertEquals(way(next, 1), Way.Rows(2))
  }

  test("taking a tile while the two profiles differ also changes the next adaptive step") {
    Using.resource(Adaptive("live-row-pin", None, Profile.Measured)) { adaptive =>
      val plans = RowPlans(false, Some(adaptive))
      plans.calibrate(format, cols, height, tiles, None, Measuring.AsKept, tried = true) { (wanted, _, _) =>
        RowSharing.measureEach(tiles, wanted, RowSharingSuite.times((w, _) => if w == Way.Rows(1) then 1.0 else 1.1))
      }
      plans.compare(Nil, "live row pin")
      assertEquals(adaptive.stepping(4)(way(plans, 4)), Way.Rows(1))
      assert(plans.take(format, cols, 4, Way.Tiles(2)))
      assertEquals(adaptive.stepping(4)(way(plans, 4)), Way.Tiles(2))
    }
  }
