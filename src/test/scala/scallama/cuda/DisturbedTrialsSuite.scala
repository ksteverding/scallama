package scallama.cuda

import scallama.CardSuite

class DisturbedTrialsSuite extends CardSuite:
  override def byTheClock = true

  test("when repeated runs stall, retry a complete balanced comparison once and leave the store alone") {
    val saved = MeasureStore(FileStore(None), "made up")
    val samples = Iterator.continually(Seq(100L, 100L, 400L, 400L)).flatten.flatMap(t => Seq(0L, t))
    val timer = Trials.Timer(() => (), () => samples.next())
    val launches = scala.collection.mutable.ArrayBuffer.empty[Int]
    Trials.optional("rows", () => ()) {
      val times = timer.compare(Seq(1, 2), _ => ())(way => launches += way)
      saved("rows") = Trials.preferred(times).way.toString
    }
    assertEquals(saved("rows"), None)
    assertEquals(launches.size, 20)
  }

  test("process count, run queue and processor count can each veto even constant times") {
    import scallama.backend.TrialConditions
    val quiet = TrialConditions(sm = Some(1200), memory = Some(5000), waiting = Some(10), at = 100)
    val end = quiet.copy(at = 200)
    for busy <- Seq(end.copy(other = true),
        end.copy(processors = 1), end.copy(waiting = Some(30))) do
      for recovers <- Seq(true, false) do
        val readings = Iterator(quiet, busy, quiet, if recovers then end else busy)
        val saved = MeasureStore(FileStore(None), "card")
        val clock = Iterator.continually(Seq(100L, 90L, 90L, 100L)).flatten.flatMap(t => Seq(0L, t))
        val timer = Trials.Timer(() => (), () => clock.next())
        Trials.optional("rows", () => (), () => readings.next()) {
          saved("rows") = Trials.preferred(timer.compare(Seq(1, 2), _ => ())(_ => ())).way.toString
        }
        assertEquals(saved("rows"), Option.when(recovers)("2"))
        assert(!readings.hasNext)
  }

  test("float16 and bfloat16 rows whose trial was refused count as not timed until one succeeds") {
    import scallama.backend.TrialConditions
    import scallama.cuda.CudaBackend.DevWeight
    import scallama.gguf.GgmlType
    assume(scallama.Fixtures.hasCuda, "needs CUDA")
    scala.util.Using.resource(CudaBackend()) { gpu =>
      import gpu.setup.driver
      val kernels = gpu.setup.products.kernels
      val trials  = Trials(driver, kernels, None)
      val cols    = 64
      for (tpe, what) <- Seq(GgmlType.F16 -> "tiles", GgmlType.BF16 -> "rows") do
        val rows   = RowProducts(driver, kernels, None, None, throttled = false)
        val weight = Seq(DevWeight(DevPtr(4096), tpe, 32, cols))
        def calibrate(launch: => Unit) =
          if what == "tiles" then rows.calibrateHalf(weight, None, trials)((_, _, _, _, _) => launch)
          else rows.calibrateFloatRows(weight, None, trials)((_, _, _, _, _) => launch)
        assert(rows.ready(tpe, cols))
        calibrate(throw TrialConditions.Disturbed("clock"))
        assert(!rows.ready(tpe, cols) && !rows.complete, tpe)
        if what == "rows" then
          calibrate(())
          assert(rows.ready(tpe, cols) && rows.complete, tpe)
    }
  }

  test("the driver can report a clock and a process count on a card that exposes them") {
    assume(scallama.Fixtures.hasCuda, "needs CUDA")
    scala.util.Using.resource(Driver()) { driver =>
      Nvml.meter(driver).foreach { meter =>
        scala.util.Using.resource(meter) { m =>
          val reading = m.reading
          assert(reading.sm.forall(_ > 0) && reading.memory.forall(_ > 0))
          assert(reading.processors > 0)
        }
      }
    }
  }

  test("the last block cannot decide a live comparison when the first took twice as long") {
    import Comparing.*
    val state = CardState.NotThrottled
    val run = Run(state, 2, 2, false, 0L, Vector(4e9, 3e9, 3e9), settling = 0)
    val machine = Machine(Profile.Rules, Set(2), state = Some(state), run = Some(run))
    val (after, event) = machine.after(Pass(2, 2, true, Block, Block), Some(CardState.Seen(state, 0)))
    assertEquals(event, None)
    assert(after.decided.isEmpty)
    assertEquals(after.attempts.get(state -> 2), Some(1))
  }

  test("a failure during cleanup still reaches the caller") {
    val failure = scallama.backend.TrialConditions.Disturbed("clock")
    failure.addSuppressed(IllegalStateException("cleanup"))
    intercept[scallama.backend.TrialConditions.Disturbed] {
      Trials.optional("product", () => ())(throw failure)
    }
  }

  test("a disturbed report leaves the saved row profile installed") {
    import scallama.backend.{MeasureMode, TrialConditions}
    import scallama.gguf.GgmlType
    val store = MeasureStore(FileStore(None), "rows")
    val rows = RowSharing.Candidates(Seq(1, 2), Nil)
    val best = RowSharing.Way.Rows(2)
    def run(mode: MeasureMode) =
      val plans = RowPlans(false, None)
      Trials.optional("rows", () => ()) {
        plans.calibrate(GgmlType.Q4_K, 2048, 8192, rows, Some(store), mode) { (wanted, _, report) =>
          if report then throw TrialConditions.Disturbed("clock")
          RowSharing.measureEach(rows, wanted, RowSharingSuite.times((w, _) => if w == best then 1.0 else 1.5))
        }
      }
      plans.sharing.get(GgmlType.Q4_K -> 2048).map(_.way(2))
    assertEquals(run(MeasureMode.AsKept), Some(best))
    assertEquals(run(MeasureMode.ForReport), Some(best))
  }

  test("a short encoder comparison gets one retry and restores the load choice") {
    import scallama.backend.TrialConditions
    var clock = 0L
    var selected = "load"
    var visits = 0
    val choose = EncoderPassTrials.Choice("product", Vector("load", "alternative"), way => selected = way)
    val trials = EncoderPassTrials(Seq(choose), () => clock, () => {
      visits += 1
      TrialConditions(other = true)
    })
    for _ <- 1 to 40 do trials.run { clock += (if selected == "load" then 200L else 100L) }
    assertEquals(visits, 4)
    assertEquals(selected, "load")
  }

  test("a clock change leaves a balanced row comparison usable but rejects an absolute cost") {
    import scallama.backend.TrialConditions
    val start = TrialConditions(sm = Some(1200), memory = Some(5000))
    for end <- Seq(start.copy(sm = Some(1100)), start.copy(memory = Some(4000))) do
      val saved = MeasureStore(FileStore(None), "card")
      val readings = Iterator.continually(Seq(start, end)).flatten
      val samples = Iterator.continually(Seq(100L, 90L, 90L, 100L)).flatten.flatMap(t => Seq(0L, t))
      val timer = Trials.Timer(() => (), () => samples.next())
      Trials.optional("decoding", () => (), () => readings.next()) {
        saved("decoding") = timer.seconds(()).toString
      }
      assertEquals(saved("decoding"), None)
      Trials.optional("rows", () => (), () => readings.next()) {
        saved("rows") = Trials.preferred(timer.compare(Seq(1, 2), _ => ())(_ => ())).way.toString
      }
      assertEquals(saved("rows"), Some("2"))
  }

  test("a refused row timing does not hide a saved batch result") {
    import scallama.backend.MeasureMode
    val before = Calibration.Measured(Seq(Calibration.Sample(Calibration.Route.RowWise, 16, 1.0)), Seq(16 -> None), 0.5)
    val store = MeasureStore(FileStore(None), "batches")
    var timings = 0
    def find(what: String, priced: Boolean, measuring: MeasureMode) =
      Calibration.find(what, Some(store), priced, measuring) { _ => timings += 1; before }
    assertEquals(find("product", priced = false, MeasureMode.AsKept), None)
    assertEquals(find("product", priced = true, MeasureMode.AsKept).map(_.written), Some(before.written))
    for mode <- Seq(MeasureMode.AsKept, MeasureMode.ForReport) do
      assertEquals(find("product", priced = false, mode).map(_.written), Some(before.written))
    assertEquals(timings, 1)
    assert(find("product", priced = true, MeasureMode.ForReport).isDefined)
    assertEquals(timings, 2)
  }

  test("attention is planned on a card whose clock keeps moving") {
    import scallama.backend.TrialConditions
    val clocks = Iterator.iterate(900)(sm => if sm >= 1200 then 900 else sm + 15)
    var plan = Option.empty[AttentionPlan.Plan]
    val times = Iterator.iterate(0L)(_ + 100L)
    Trials.optional("attention", () => (), () => TrialConditions(sm = Some(clocks.next()))) {
      plan = Some(AttentionPlan.trial(mostRows = 2, mostReach = 256, Trials.Timer(() => (), () => times.next()))((_, _, _) => Some(() => ())))
    }
    assert(plan.exists(_.way(1, 256).isDefined))
  }

  test("a refused row trial reports that the default is temporary and the next load measures again") {
    import scallama.backend.{MeasureMode, TrialConditions}
    import scallama.gguf.GgmlType
    val store = MeasureStore(FileStore(None), "rejected")
    val candidates = RowSharing.Candidates(Seq(1, 2), Nil)
    val format = GgmlType.Q4_K
    val output = new java.io.ByteArrayOutputStream()
    def load(busy: Boolean) =
      val plans = RowPlans(false, None)
      val samples = Iterator.continually(Seq(90L, 100L, 100L, 90L)).flatten.flatMap(t => Seq(0L, t))
      val timer = Trials.Timer(() => (), () => samples.next())
      Console.withErr(output) {
        Trials.optional("rows", () => (), () => TrialConditions(other = busy)) {
          plans.calibrate(format, 2048, 8192, candidates, Some(store), MeasureMode.AsKept) { (wanted, _, _) =>
            RowSharing.measureEach(candidates, wanted, (ways, _) => timer.compare(ways, _ => ())(_ => ()))
          }
        }
      }
      plans
    val refused = load(true)
    assertEquals(refused.chosen(format, 2048).way(3), RowSharing.Way.Rows(2))
    assertEquals(store(RowSharing.kept(format, 2048, 8192) + ", all tried"), None)
    assertEquals(load(false).chosen(format, 2048).way(3), RowSharing.Way.Rows(1))
    val line = output.toString
    assert(line.contains("another compute process") && line.contains("not saved"), line)
  }

  test("the balanced encoder comparison can finish across a clock change") {
    var clock = 0L
    var selected = "load"
    val choice = EncoderPassTrials.Choice("product", Vector("load", "alternative"), way => selected = way)
    val trials = EncoderPassTrials(Seq(choice), () => clock, () => scallama.backend.TrialConditions(sm = Some(clock.toInt)))
    for _ <- 1 to 32 do trials.run { clock += (if selected == "load" then 200L else 100L) }
    assertEquals(selected, "alternative")
  }

  test("a clock change between the link and the products does not discard both") {
    val readings = Iterator(900, 915).map(n => scallama.backend.TrialConditions(sm = Some(n)))
    val trials = scallama.model.DensePlacement.Trials()
    assert(trials.calibrate(None, () => readings.next()).keep)
  }
