package scallama.cuda

class ConditionsSuite extends munit.FunSuite:
  test("a winning time is specific to the power limit, driver and available processors") {
    val kept = Kept(None)
    val here = TimingDevice("device|driver1", Some(140000), 8, "max")
    val records = scala.collection.mutable.Map.empty[String, Remembered]
    def store(d: TimingDevice) = records.getOrElseUpdate(d.key, Remembered(kept, d.key))
    val times = Seq(Trials.Timing("wide", 1.0), Trials.Timing("narrow", 1.2))
    store(here)("route") = Trials.preferred(times).way
    assertEquals(store(here)("route"), Some("wide"))
    for changed <- Seq(here.copy(card = "device|driver2"), here.copy(milliwatts = Some(140100)),
        here.copy(milliwatts = None), here.copy(processors = 4), here.copy(quota = "200000 100000")) do
      assertEquals(store(changed)("route"), None, changed)
  }

  test("missing space to try overlap is different from a measured win for the processor") {
    val check = DenseOverlap.Check()
    assert(!DenseRoutes.finished(Some(check)))
    for _ <- 1 to scallama.model.DensePlacement.ProbePasses do check.record(if check.mixed then 200L else 100L)
    assert(!check.mixed)
    assert(DenseRoutes.finished(Some(check)))
    assert(!DenseRoutes.finished(None))
  }

  test("a tuned batch route belongs to the arrangement of decoded weights") {
    import Calibration.Route
    val shape = Products.Shape(scallama.gguf.GgmlType.Q4_K, 1024, 2048)
    val kept = Remembered(Kept(None), "product")
    def load(layout: String) =
      val routes = BatchRoutes(Some(kept))
      routes.recall(Seq(shape), Map(shape -> layout))
      routes
    val first = load("pinned")
    val route = Trials.preferred(Seq(Trials.Timing(Route.RowWise, 1.1), Trials.Timing(Route.Float16, 1.0))).way
    first.take(shape, 16, route)
    first.keep()
    assertEquals(load("pinned").route(shape, 16), Some(Route.Float16))
    assertEquals(load("empty").route(shape, 16), None)
  }

  test("widely different repeated passes cannot confirm processor overlap") {
    val check = DenseOverlap.Check()
    for i <- 1 to scallama.model.DensePlacement.ProbePasses do check.record(if i == 7 then 400L else 100L)
    assert(!DenseRoutes.finished(Some(check)))
  }

  test("giving back decoded weights stops using and updating the old tuned batch") {
    import Calibration.Route
    val shape = Products.Shape(scallama.gguf.GgmlType.Q4_K, 1024, 2048)
    val store = Remembered(Kept(None), "product")
    val cache = new java.util.concurrent.atomic.AtomicBoolean(true)
    def load() =
      val routes = BatchRoutes(Some(store))
      routes.recall(Seq(shape), Map(shape -> "pinned"), cache.get)
      routes
    val routes = load()
    routes.take(shape, 16, Route.Float16)
    routes.keep()
    cache.set(false)
    assertEquals(routes.route(shape, 16), None)
    assertEquals(routes.described(shape), "")
    routes.take(shape, 16, Route.RowWise)
    routes.keep()
    cache.set(true)
    assertEquals(load().route(shape, 16), Some(Route.Float16))
  }

  test("the second overlap trial starts over and can fall back to the processor") {
    val check = DenseOverlap.Check()
    for _ <- 1 to scallama.model.DensePlacement.ProbePasses do check.record(if check.mixed then 200L else 100L)
    assert(!check.mixed)
    check.reset()
    for _ <- 1 to scallama.model.DensePlacement.ProbePasses do check.record(if check.mixed then 50L else 100L)
    assert(check.mixed)
    check.reject()
    assert(!check.mixed)
  }

  test("one processor can time an undisturbed comparison") {
    val reading = scallama.backend.TrialReading(processors = 1)
    assertEquals(reading.disturbance(reading), None)
  }

  test("a linear drift across processor and overlap passes cannot break a tie") {
    val check = DenseOverlap.Check()
    for ns <- 100L until 110L do check.record(ns)
    assert(check.complete)
    assertEquals(check.times._1, check.times._2)
    assert(!check.mixed)
  }
