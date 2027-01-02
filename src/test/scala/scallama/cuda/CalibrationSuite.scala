package scallama.cuda

import scallama.CardSuite
import scallama.Fixtures.upload
import scallama.backend.{Heads, TrialConditions}
import scallama.cuda.AttentionPlan.Way
import scallama.cuda.Calibration.{Measured, Plan, Route}

/** Product and attention calibration, including the order in which attention routes are timed. */
class CalibrationSuite extends CardSuite with DeviceBlocksFixture:
  override def byTheClock = true

  test("G14-015 a saved rung with neither timings nor a winner is rejected") {
    assertEquals(Measured.read("0;12:-;"), None)
  }

  test("fixed row precision skips small trials and leaves all routes available above the limit") {
    val measured = Calibration.measure((route, n) => {
      assert(n > 256, clues(route, n))
      Some(if route == Route.Float16 then 1.0 else 2.0)
    }, rowsThrough = 256)
    assertEquals(measured.samples.filter(_.rows == 384).map(_.route).toSet, Route.values.toSet)
    val saved = Measured.read(measured.written)
    assertEquals(saved, Some(measured))
    val plan = measured.plan(1)
    assertEquals(plan.route(256), Route.RowWise)
    assertEquals(plan.route(257), Route.Float16)
  }

  // Row-wise costs per row, the tensor cores less per row after a start, float16 least per
  // row after a large start: the shape of the real timings.
  private def seconds(route: Route, rows: Int): Double = route match
    case Route.RowWise => 0.02 * rows
    case Route.Tiled   => 0.4 + 0.004 * rows
    case Route.Laid | Route.HalfTiles => 0.5 + 0.002 * rows
    case Route.Float16 => 1.2 + 0.001 * rows

  /** The timings of a device, or of a matrix, without the larger tiles. */
  private def without(route: Route, rows: Int): Option[Double] = Option.when(route != Route.Laid && route != Route.HalfTiles)(seconds(route, rows))

  test("each route is chosen where it is the fastest") {
    val plan = Calibration.measure(without).plan(0)
    assertEquals(plan.route(10), Route.RowWise)
    assertEquals(plan.route(20), Route.RowWise) // answered by 24 rows: 0.48 against 0.496
    assertEquals(plan.route(100), Route.Tiled)
    assertEquals(plan.route(256), Route.Tiled)
    assertEquals(plan.route(300), Route.Float16) // answered by 384 rows
    assertEquals(plan.route(100000), Route.Float16)
    assertEquals(plan.described, "row-wise kernels up to 24 rows, tensor cores up to 256 rows, float16 beyond")
  }

  test("a route that starts far behind but scales better is still tried at larger sizes") {
    val result = Calibration.measure(without)
    assert(result.samples.exists(s => s.route == Route.Float16 && s.rows == 1024))
    // while one that has fallen far behind a better-scaling one is given up
    assert(!result.samples.exists(s => s.route == Route.RowWise && s.rows == 1024))
    assert(Calibration.measure(without, thorough = true).samples.exists(s => s.route == Route.RowWise && s.rows == 1024))
  }

  test("a route the device does not have is left out") {
    val plan = Calibration.measure((route, rows) => without(route, rows).filter(_ => route != Route.Tiled)).plan(0)
    assertEquals(plan.route(32), Route.RowWise)
    assertEquals(plan.route(100), Route.Float16) // 1.328 at 128 rows against 2.56
    // at 64 rows the two are within the scatter of timings (1.28 against 1.264), so nothing changes yet
    assertEquals(plan.described, "row-wise kernels up to 64 rows, float16 beyond")
  }

  test("larger tiles take over from the smaller ones where they are faster") {
    // 0.4 + 0.004 n against 0.5 + 0.002 n: equal at 50 rows, clearly apart from 96 on; and
    // float16 passes the larger tiles at 700 rows, clearly so from 1,024 on
    val plan = Calibration.measure((route, rows) => Some(seconds(route, rows))).plan(0)
    assertEquals(plan.route(16), Route.RowWise)
    assertEquals(plan.route(32), Route.Tiled)
    assertEquals(plan.route(128), Route.Laid)
    assertEquals(plan.route(4096), Route.Float16)
    assertEquals(plan.described, "row-wise kernels up to 24 rows, tensor cores up to 64 rows, tensor cores in larger tiles up to 768 rows, float16 beyond")
  }

  test("weights whose float16 form is at hand have a plan of their own") {
    // Float16 as above is 0.2 for the product and 1.0 for the decoding of the weights.
    def product(route: Route, rows: Int) = Some(if route == Route.Float16 then 0.2 + 0.001 * rows else seconds(route, rows))
    val measured                         = Calibration.measure(product, decoding = 1.0)
    assertEquals(measured.plan(1), Calibration.measure((route, rows) => Some(seconds(route, rows))).plan(0))
    // 0.212 at 12 rows, where the row-wise kernels take 0.24
    assertEquals(measured.plan(0).described, "float16 beyond")
    // What keeping the float16 form saves, over the sizes of the ladder: at each of them
    // something, and less than the decoding where another route was the fastest with it.
    assert(measured.gain > 0 && measured.gain < 1.0 * Calibration.Ladder.length, measured.gain)
    assertEquals(Calibration.measure((route, rows) => Some(seconds(route, rows))).gain, 0.0)
    // Four batches that share one decoding: 0.45 + 0.001 n for each, which is ahead of
    // both kinds of tile from 32 rows on, where a batch that bears it alone waits for
    // 1,024.
    assertEquals(measured.plan(0.25).described, "row-wise kernels up to 24 rows, float16 beyond")
  }

  // A pass of a few rows that is launches alone is given to the device ahead; one call of
  // the library in it has the host walk it. So for up to 32 rows float16 has to be faster
  // than a kernel by more than that is worth, and beyond 32 rows by anything.
  test("for a few rows the library is taken only where it is clearly faster than a kernel") {
    // The matrices of a small model: every route takes some tens of microseconds.
    def small(lead: Double)(route: Route, rows: Int): Option[Double] = route match
      case Route.Laid    => Some(20e-6)
      case Route.Float16 => Some(20e-6 - lead)
      case _             => None
    val measured = Calibration.measure(small(10e-6))
    val close = measured.plan(0)
    assertEquals(measured.plan(0, foreseen = false).route(16), Route.Float16, "a packed encoder pass submits every launch")
    assertEquals(Seq(12, 16, 32).map(close.route), Seq.fill(3)(Route.Laid))
    assertEquals(close.route(48), Route.Float16)
    // On a large matrix what a call costs the pass is nothing beside what the routes differ by.
    def large(route: Route, rows: Int): Option[Double] = route match
      case Route.Laid    => Some(400e-6)
      case Route.Float16 => Some(300e-6)
      case _             => None
    assertEquals(Calibration.measure(large).plan(0).route(16), Route.Float16)
  }

  test("without a measurement the tensor cores are used up to a given size or not at all") {
    assertEquals(Plan.unmeasured(0).route(50), Route.Float16)
    assertEquals(Plan.unmeasured(128).route(50), Route.Laid)
    assertEquals(Plan.unmeasured(128).route(129), Route.Float16)
  }

  test("an unmeasured decode row on heads wider than the striped kernel takes a way that exists") {
    assume(scallama.Fixtures.hasCuda, "needs CUDA")
    import scallama.backend.{Backend, CpuBackend, KvLayout, Span}
    val (dim, positions) = (1026, 4)
    def attend(b: Backend): Array[Float] =
      val cache = b.kvCache(KvLayout.dense(8, Seq(dim)))
      val keys = upload(b, scallama.Fixtures.randomVector(positions * dim, 41))
      val values = upload(b, scallama.Fixtures.randomVector(positions * dim, 43))
      b.kvStore(cache, 0, Span(0, positions, 0), keys, values)
      val q = upload(b, scallama.Fixtures.randomVector(dim, 47))
      val out = upload(b, Array.fill(dim)(Float.NaN))
      b.attention(q, cache, 0, Span(0, 1, positions - 1), 1, 1, dim, (1 / math.sqrt(dim)).toFloat, Int.MaxValue, out)
      val result = new Array[Float](dim)
      b.read(out, 0, result)
      result
    val expected = attend(CpuBackend())
    // Nothing is measured for these heads, and no kernel reads each key once at this width:
    // a single row defaults to row by row, whose striped kernel takes heads up to 1,024.
    scala.util.Using.resource(CudaBackend()) { gpu =>
      assert(scallama.Fixtures.relativeError(attend(gpu), expected) < 5e-3)
    }
  }

  // Attention: row by row costs per row and per position, the batched products start high
  // and gain with the rows, the kernel for batches is slow where it has few blocks and long
  // rows of positions to read: the shape of the real timings of wide heads.
  private def attending(way: Way, rows: Int, reach: Int): Option[Double] = way match
    case Way.Rows     => Option.when(rows <= 8)(rows * (0.01 + reach * 2e-5))
    case Way.Products => Some(0.2 + rows * reach * 1.2e-6)
    case Way.Kernel   => Some(0.01 + Math.max(rows, 64) * reach * 3e-7 + (if rows < 64 then reach * 1.2e-4 else 0))

  test("a batch plan reuses the scatter of the timed routes after a restart") {
    val samples = Seq(Calibration.Sample(Route.RowWise, 12, 102, 2), Calibration.Sample(Route.Tiled, 12, 100, 2))
    val measured = Measured(samples, Seq(12 -> None), 0)
    assertEquals(measured.plan(0).route(12), Route.RowWise)
    assertEquals(Measured.read(measured.written), Some(measured))
    assertEquals(Measured.read(measured.written).map(_.plan(0)), Some(measured.plan(0)))
  }

  test("a noisy variant cannot hide a clear win between two others") {
    for third <- Seq(99.0, 101.0) do
      val times = Seq(Trials.Timing(1, 102.0), Trials.Timing(2, 100.0, 1), Trials.Timing(3, third, 4))
      assertEquals(Trials.preferred(times).way, 2)
  }

  test("batch routes stay on the lower rung within the observed scatter even beyond five percent") {
    val samples = Seq(Calibration.Sample(Route.Tiled, 12, 100), Calibration.Sample(Route.Tiled, 16, 106, 4),
      Calibration.Sample(Route.RowWise, 16, 100, 4))
    val plan = Measured(samples.reverse, Seq(12 -> None, 16 -> None), 0).plan(0)
    assertEquals(plan.route(16), Route.Tiled)
  }

  test("one challenger must beat the previous route by both margins") {
    val costs = Seq(Trials.Timing(1, 100), Trials.Timing(2, 98), Trials.Timing(3, 90, 11))
    assertEquals(Trials.preferred(costs, Seq(1), 0.05).way, 1)
    assertEquals(Trials.preferred(costs :+ Trials.Timing(4, 93), Seq(1), 0.05).way, 4)
    assertEquals(Trials.preferred(Seq(Trials.Timing(1, 100), Trials.Timing(2, 90), Trials.Timing(3, 89)), Seq(1, 2), 0.05).way, 2)
  }

  test("each way of attention runs one more time and three timed times in a row after warming") {
    val launches = scala.collection.mutable.ArrayBuffer.empty[Way]
    val timer = Trials.Timer(() => (), () => launches.size * 40_000_000L)
    AttentionPlan.trial(1, 256, timer)((way, _, _) => Option.when(way != Way.Products)(() => launches += way))
    // One launch warms each way here: the clock goes on by 40 ms with every launch.
    assertEquals(launches.toList, List.fill(6)(Way.Rows) ++ List.fill(6)(Way.Kernel))
  }

  test("a drifting clock meets every product variant equally, with four timed runs and one prime apiece") {
    val order = scala.collection.mutable.ArrayBuffer.empty[Int]
    val events = scala.collection.mutable.ArrayBuffer.empty[String]
    val clock = Iterator.iterate(0L)(_ + 1).flatMap(i => Seq(0L, 100L + i))
    val timer = Trials.Timer(() => events += "sync", () => { events += "clock"; clock.next() })
    val ways = Seq(1, 2, 4)
    val timed = timer.compare(ways, _ => events += "away", _ => events += "select") { way =>
      order += way
      events += "launch"
    }
    assertEquals(order.toList, (ways ++ ways ++ ways.reverse ++ ways ++ ways.reverse).toList)
    assertEquals(timed.map(_.way), ways.toVector)
    timed.foreach(t => assertEqualsDouble(t.seconds * 1e9, 105.5, 1e-9))
    val prime = List("select", "launch", "sync")
    val run = List("select", "away", "sync", "clock", "launch", "sync", "clock")
    assertEquals(events.toList, List.fill(3)(prime).flatten ++ List.fill(12)(run).flatten)
  }

  test("a clear lead below one percent counts, and a single stalled launch cannot hide it") {
    val clock = Iterator(1005L, 1000L, 1000L, 1005L, 1005L, 1000L, 5000L, 1005L).flatMap(t => Seq(0L, t))
    val timer = Trials.Timer(() => (), () => clock.next())
    val times = timer.compare(Seq(1, 2), _ => ())(_ => ())
    assertEquals(Trials.preferred(times).way, 2)
  }

  test("scatter can cover a gap above one percent, whichever way was faster this time") {
    for (a, b) <- Seq((102L, 100L), (100L, 102L)) do
      val clock = Seq(a - 3, b - 3, b + 3, a + 3, a - 3, b - 3, b + 3, a + 3).iterator.flatMap(t => Seq(0L, t))
      val times = Trials.Timer(() => (), () => clock.next()).compare(Seq(1, 2), _ => ())(_ => ())
      assertEquals(Trials.preferred(times).way, 1)
  }

  test("the product warm interval starts before the first launch") {
    val events = scala.collection.mutable.ArrayBuffer.empty[String]
    val times = Iterator(0L, 40_000_000L)
    val timer = Trials.Timer(() => events += "sync", () => { events += "clock"; times.next() })
    timer.warm { events += "launch" }
    assertEquals(events.toList, List("clock", "launch", "sync", "clock"))
  }

  test("a disturbed cache probe gets one retry across all product shapes") {
    var reads = 0
    val cache = Trials.CacheProbe {
      TrialConditions.checked(() => TrialConditions(other = true)) {
        reads += 1
        8L << 20
      }(_ => false)
    }
    val sizes = List.fill(3)(Trials.accepted("product")(cache.beyondCache))
    assertEquals(reads, 2)
    assertEquals(sizes, List.fill(3)(Some(256L << 20)))
  }

  test("a rejected attention trial releases its operands as well as its temporary buffers") {
    val blocks = Blocks()
    val memory = DeviceMemory(blocks)
    val scores = memory.scratch()
    val store = MeasureStore(FileStore(None), "card")
    val heads = Heads(8, 4, 256, 1024)
    val calibration = new AttentionCalibration(false, Some(store), Trials.Timer(() => ())):
      override protected def settle(): Unit = memory.settle()
      def withSamples(shape: Heads, positions: Int, mostRows: Int)(score: AttentionPlan.Sample => AttentionPlan.Plan) =
        blocks.temporary { alloc =>
          val _ = alloc(mib)
          val _ = scores(mib)
          throw TrialConditions.Disturbed("clock")
        }
    Trials.optional("attention", memory.settle)(calibration.calibrate(Seq(heads), 256, 1))
    assertEquals(calibration.plan(heads), None)
    assertEquals(store(AttentionPlan.key(heads, 256, 1)), None)
    assertEquals(scores.capacity, 0L)
    assert(blocks.live.isEmpty)
  }

  test("the attention trial warms each available way once before timing its first cell") {
    import AttentionPlan.Cell
    // The device finishes the first launch of each way in 40 ms, longer than the warm interval.
    val launches = scala.collection.mutable.ArrayBuffer.empty[Long]
    val first = scala.collection.mutable.Map.empty[Way, Cell]
    val traces = scala.collection.mutable.LinkedHashMap.empty[Cell, scala.collection.mutable.ArrayBuffer[String]]
    var current = scala.collection.mutable.ArrayBuffer.empty[String]
    def record(event: String): Unit = current += event
    def cost(way: Way) = if way == Way.Products then 5 else 10
    val timer = Trials.Timer(() => record("sync"), () => {
      assertEquals(current.lastOption, Some("sync"))
      record("clock")
      launches.sum
    })
    val calibration = new AttentionCalibration(false, None, timer):
      def withSamples(shape: Heads, positions: Int, mostRows: Int)(score: AttentionPlan.Sample => AttentionPlan.Plan) =
        score { (way, rows, reach) =>
          val cell = Cell(rows, reach, way)
          Option.when(way != Way.Products || reach == 1024) {
            traces(cell) = scala.collection.mutable.ArrayBuffer.empty
            () =>
              current = traces(cell)
              val cold = !first.contains(way)
              first.getOrElseUpdate(way, cell)
              record("launch")
              launches += (if cold then 40L else cost(way).toLong) * 1_000_000L
          }
        }
    val shape = Heads(8, 4, 256, 1024)
    calibration.calibrate(Seq(shape), 1024, 4)
    assertEquals(first.toMap, Way.values.map(w => w -> Cell(1, if w == Way.Products then 1024 else 256, w)).toMap)
    for (cell, trace) <- traces do
      val warmRuns = if first(cell.way) == cell then 1 + 30 / cost(cell.way) else 0
      val warming = List.fill(warmRuns)(List("launch", "sync", "clock")).flatten
      assertEquals(trace.take(warming.size).toList, warming, clues(cell))
      assertEquals(trace.count(_ == "launch"), warmRuns + 1 + 3, clues(cell))
    assertEquals(calibration.plan(shape).flatMap(_.way(4, 1024)), Some(Way.Products))
  }

  test("one row of attention takes the batch kernel in a near tie and the row kernel where that is clearly faster") {
    def one(rows: Double, kernel: Double) =
      AttentionPlan.measure((way, _, _) => way match
        case Way.Rows => Some(rows)
        case Way.Kernel => Some(kernel)
        case Way.Products => None, mostRows = 1, mostReach = 256).way(1, 256)
    // An RTX 5070 Ti in one of five starts, and an RTX 3060, in microseconds.
    assertEquals(one(rows = 15.29, kernel = 15.43), Some(Way.Kernel))
    assertEquals(one(rows = 18.69, kernel = 20.31), Some(Way.Rows))
  }

  test("attention is planned by rows and by positions") {
    val plan = AttentionPlan.measure(attending, mostRows = 1024, mostReach = 8192)
    // Few positions: row by row for a row or two, then the kernel.
    assertEquals(plan.way(1, 100), Some(Way.Rows))
    assertEquals(plan.way(8, 100), Some(Way.Kernel))
    assertEquals(plan.way(500, 200), Some(Way.Kernel))
    // Many positions: the kernel's few blocks read them all, and the products are ahead
    // until the rows fill the device.
    assertEquals(plan.way(1, 8000), Some(Way.Rows))
    assertEquals(plan.way(16, 8000), Some(Way.Products))
    assertEquals(plan.way(64, 8000), Some(Way.Kernel))
    assertEquals(plan.way(1024, 8000), Some(Way.Kernel))
    // Sizes beyond those measured get the answer of the largest.
    assertEquals(plan.way(5000, 100000), Some(Way.Kernel))
    assertEquals(
      plan.described,
      "on up to 256 positions row by row up to 2 rows, one kernel beyond; on up to 1024 positions row by row up to 4 rows, one kernel beyond; " +
        "on up to 4096 positions row by row up to 2 rows, batched products up to 16 rows, one kernel beyond; beyond row by row up to 1 row, batched products up to 16 rows, one kernel beyond",
    )
  }

  // One row as an RTX 4090 times it for 16 heads on 8 of 128, in microseconds: the kernel for
  // batches is clearly ahead on 256 and on 4,096 positions and level with row by row on 1,024.
  private def oneRow(rowByRowOn1024: Double)(way: Way, rows: Int, reach: Int): Option[Double] =
    val micros = (way, reach) match
      case (Way.Kernel, 256)    => 9.3
      case (Way.Rows, 256)      => 12.1
      case (Way.Products, 256)  => 23.0
      case (Way.Kernel, 1024)   => 15.9
      case (Way.Rows, 1024)     => rowByRowOn1024
      case (Way.Products, 1024) => 27.2
      case (Way.Kernel, _)      => 21.1
      case (Way.Rows, _)        => 24.5
      case (Way.Products, _)    => 34.0
    Some(micros * 1e-6)

  test("one row keeps the way of the reach below where the timings of a longer reach are level") {
    // Row by row is 0.1 microseconds ahead on 1,024 positions, which is what two timings of
    // the same launch differ by: the kernel that won the reach below by a third stays.
    val level = AttentionPlan.measure(oneRow(rowByRowOn1024 = 15.8), mostRows = 1, mostReach = 4096)
    assertEquals(level.way(1, 200), Some(Way.Kernel))
    assertEquals(level.way(1, 1000), Some(Way.Kernel))
    assertEquals(level.way(1, 4000), Some(Way.Kernel))
    assertEquals(level.described, "one kernel")
    // A way that is clearly faster on the longer reach takes it, and gives it up again.
    val ahead = AttentionPlan.measure(oneRow(rowByRowOn1024 = 14.0), mostRows = 1, mostReach = 4096)
    assertEquals(ahead.way(1, 200), Some(Way.Kernel))
    assertEquals(ahead.way(1, 1000), Some(Way.Rows))
    assertEquals(ahead.way(1, 4000), Some(Way.Kernel))
  }

  test("a way that does not exist for a size is left out, and one that is far behind is given up") {
    val tried = scala.collection.mutable.Set.empty[(Way, Int)]
    val plan  = AttentionPlan.measure((way, rows, reach) => { tried += way -> rows; attending(way, rows, reach).filter(_ => way != Way.Kernel) }, mostRows = 1024, mostReach = 256)
    assertEquals(plan.way(4, 200), Some(Way.Rows))
    assertEquals(plan.way(100, 200), Some(Way.Products))
    assertEquals(plan.described, "row by row up to 8 rows, batched products beyond")
    // No span has more rows than it has positions to end at.
    assert(!tried.exists(_(1) > 256), tried)
  }

  test("a saved attention plan looks up each reach and row ceiling independently of file order") {
    import AttentionPlan.{Cell, Plan}
    val cells = Seq(Cell(24, 1024, Way.Products), Cell(1, 256, Way.Rows), Cell(8, 1024, Way.Rows), Cell(9, 256, Way.Kernel))
    val plan = Plan.read(Plan(cells).written).get
    assertEquals(plan.cells, cells)
    assertEquals(plan.described, Plan(cells.reverse).described)
    for reach <- Seq(128, 256, 257, 1024, 1025); rows <- Seq(1, 2, 8, 9, 24, 25) do
      val expected = if reach <= 256 then (if rows == 1 then Way.Rows else Way.Kernel)
                     else if rows <= 8 then Way.Rows else Way.Products
      assertEquals(plan.way(rows, reach), Some(expected), clues(rows, reach))
  }

  test("attention slices give every multiprocessor work without becoming too short") {
    // 8 blocks per slice on an RTX A4000 (48 SMs): doubles up to 4 * 48 / 8 = 24 slices, capped at OnceMaxSlices
    assertEquals(Attention.onceSlices(reach = 300, blocksPerSlice = 8, multiprocessors = 48), 8)
    assertEquals(Attention.onceSlices(reach = 1000, blocksPerSlice = 8, multiprocessors = 48), 24)
    assertEquals(Attention.onceSlices(reach = 65536, blocksPerSlice = 8, multiprocessors = 48), 24)
    // more multiprocessors take more slices up to OnceMaxSlices (64)
    assertEquals(Attention.onceSlices(reach = 1000, blocksPerSlice = 8, multiprocessors = 128), 16)
    assertEquals(Attention.onceSlices(reach = 4000, blocksPerSlice = 8, multiprocessors = 128), 64)
    // several rows at once bring their own blocks
    assertEquals(Attention.onceSlices(reach = 300, blocksPerSlice = 32, multiprocessors = 48), 6)
    // wide-head single-tile decode widens share once reach covers at least 3 chunks per slice
    assertEquals(Attention.fusedBlock(wide = true, group = 16, most = 8, rowTiles = 1, heads = 16, multiprocessors = 48, reach = 1024).share, 4)
    assertEquals(Attention.fusedBlock(wide = true, group = 16, most = 8, rowTiles = 1, heads = 16, multiprocessors = 48, reach = 4096).share, 8)
    assertEquals(Attention.fusedBlock(wide = true, group = 16, most = 8, rowTiles = 4, heads = 16, multiprocessors = 48, reach = 4096).share, 4)
  }

object CalibrationSuite:
  final class Clock:
    private var now = 0L
    val timer = Trials.Timer(() => (), () => now)
    def launch(seconds: Option[Double]): Option[() => Unit] =
      seconds.map(t => () => now += math.round(t * 1e9))
