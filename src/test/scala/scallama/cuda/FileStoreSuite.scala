package scallama.cuda

import scallama.backend.Heads
import scallama.cuda.AttentionPlan.Way
import scallama.cuda.Calibration.Route
import java.nio.file.Files

/** What is kept on disk between runs: that it comes back as it went, and that what cannot be
  * read is taken for not being there.
  */
class FileStoreSuite extends munit.FunSuite:
  private val folder = FunFixture[java.nio.file.Path](_ => Files.createTempDirectory("kept"), dir => Files.walk(dir).sorted(java.util.Comparator.reverseOrder()).forEach(Files.delete(_)))

  folder.test("a text is found again under its kind and name, and replaced by a later one") { dir =>
    val kept = FileStore(Some(dir.resolve("not/there/yet")))
    assertEquals(kept.text("kernels", "a"), None)
    kept.keep("kernels", "a", "first")
    kept.keep("kernels", "a", "second")
    kept.keep("measured", "a", "another kind")
    assertEquals(kept.text("kernels", "a"), Some("second"))
    assertEquals(FileStore(Some(dir.resolve("not/there/yet"))).text("measured", "a"), Some("another kind"))
  }

  folder.test("with no directory, or one that cannot be written, nothing is kept and nothing fails") { dir =>
    val nowhere = FileStore(None)
    nowhere.keep("kernels", "a", "text")
    assertEquals(nowhere.text("kernels", "a"), None)
    val file = Files.writeString(dir.resolve("a file"), "in the way")
    val barred = FileStore(Some(file))
    barred.keep("kernels", "a", "text")
    assertEquals(barred.text("kernels", "a"), None)
  }

  test("a key names what its parts decide together") {
    assertEquals(FileStore.key("a", "bc"), FileStore.key("a", "bc"))
    assertNotEquals(FileStore.key("a", "bc"), FileStore.key("ab", "c"))
    assert(FileStore.key("source").matches("[0-9a-f]{32}"))
  }

  folder.test("a benchmark can use saved choices at work without replacing them") { dir =>
    val kept = FileStore(Some(dir))
    def open(report: Boolean) = PowerLimit.store(kept, "card", Some("model"), reporting = report).get
    val key = Comparing.kept(CardState.ByPower, 3)
    val old = Comparing.write(Profile.Rules, "first")
    open(false)(key) = old
    val bench = open(true)
    assertEquals(bench(key), Some(old))
    val faster = Seq(Profile.Rules -> 2.0, Profile.Measured -> 1.0).minBy(_._2)._1
    bench(key) = Comparing.write(faster, "second")
    assertEquals(open(false)(key), Some(old))
  }

  private def trialStore(kept: FileStore, file: String, source: String): MeasureStore =
    val key = KernelCache.trialSources(Map(KernelCache.Input(file) -> true), CompileTarget(8, 6), "13.1", None)(name => if name == file then source else name)
    MeasureStore(kept, key)

  folder.test("editing only kernel comments requires new timings and leaves the original timings intact") { dir =>
    val kept = FileStore(Some(dir))
    val times = Calibration.measure((r, _) => Some(if r == Route.Tiled then 1.0 else 2.0))
    val original = "int value = 2;"
    trialStore(kept, "kernels.cu", original)("trial") = times.written
    val edited = "// more detail\nint /* in words */ value = 2; // trailing\n/* end */"
    assertEquals(trialStore(kept, "kernels.cu", edited)("trial"), None)
    assertEquals(trialStore(kept, "kernels.cu", original)("trial").flatMap(Calibration.Measured.read), Some(times))
  }

  for file <- Seq("kv_q8.cu", "experts.cu") do
    folder.test(s"changing code in $file drops saved timings") { dir =>
      val kept = FileStore(Some(dir))
      val old = Calibration.measure((_, n) => Some(n * 0.25), most = 12)
      trialStore(kept, file, "int value = 2;")("trial") = old.written
      assertEquals(trialStore(kept, file, "int value = 3;")("trial"), None)
    }

  folder.test("measurements are remembered by device and by what was measured") { dir =>
    val kept  = FileStore(Some(dir))
    val first = MeasureStore(kept, "one card, these kernels")
    assertEquals(first("product Q4_K 128 256 1024"), None)
    first("product Q4_K 128 256 1024") = "0.5;12:-;rows:12:0.25"
    val again = MeasureStore(kept, "one card, these kernels")
    assertEquals(again("product Q4_K 128 256 1024"), Some("0.5;12:-;rows:12:0.25"))
    // Other kernels, or another card, have measurements of their own.
    assertEquals(MeasureStore(kept, "one card, other kernels")("product Q4_K 128 256 1024"), None)
  }

  // A plan as an earlier trial kept it, under the name that trial gave it: the first load
  // measures again, and the next reuses what that load measured.
  private def measuredAgainOnce(dir: java.nio.file.Path, earlier: String): Unit =
    val kept = FileStore(Some(dir))
    def store = MeasureStore(kept, "device")
    val shape = Heads(8, 4, 256, 1024)
    val old = store
    old(s"$earlier 8 4 256 1024 256 1") = "1:256:rows"
    val time = Iterator.iterate(0L)(_ + 30_000_000L)
    val timer = Trials.Timer(() => (), () => time.next())
    def load(expectTrial: Boolean) =
      val calibration = new AttentionCalibration(false, Some(store), timer):
        def withSamples(heads: Heads, positions: Int, mostRows: Int)(score: AttentionPlan.Sample => AttentionPlan.Plan) =
          assert(expectTrial, "reused plan started a trial")
          score((way, _, _) => Option.when(way == Way.Kernel)(() => ()))
      calibration.calibrate(Seq(shape), 256, 1)
      calibration.plan(shape).flatMap(_.way(1, 256))
    assertEquals(load(expectTrial = true), Some(Way.Kernel))
    assertEquals(load(expectTrial = false), Some(Way.Kernel))

  folder.test("calibration replaces a cold attention plan once and reuses the measured plan on restart")(measuredAgainOnce(_, "attention"))

  folder.test("calibration replaces a plan in which one row took the bare minimum once and reuses the measured plan on restart")(measuredAgainOnce(_, "attention-v2"))

  test("the timings of a matrix come back as they were written") {
    def seconds(route: Route, rows: Int) = Some(route match
      case Route.RowWise => 0.02 * rows
      case Route.Tiled   => 0.4 + 0.004 * rows
      case Route.Laid | Route.HalfTiles => 0.5 + 0.002 * rows
      case Route.Float16 => 0.2 + 0.001 * rows)
    val measured = Calibration.measure(seconds, decoding = 1.0)
    val read     = Calibration.Measured.read(measured.written)
    assertEquals(read, Some(measured))
    assertEquals(read.map(_.plan(0.25)), Some(measured.plan(0.25)))
    // What is not such a line is not read as one.
    for broken <- Seq("", "1.0", "x;12:-;rows:12:0.1", "1.0;12:-;rows:12", "1.0;twelve:-;", measured.written.dropRight(3) + "x") do
      assertEquals(Calibration.Measured.read(broken), None, broken)
  }

  test("a plan for attention comes back as it was written") {
    val plan = AttentionPlan.measure((way, rows, reach) => Some(way match
      case Way.Rows     => rows * (0.01 + reach * 2e-5)
      case Way.Products => 0.2 + rows * reach * 1.2e-6
      case Way.Kernel   => 0.01 + Math.max(rows, 64) * reach * 3e-7), mostRows = 1024, mostReach = 8192)
    assertEquals(AttentionPlan.Plan.read(plan.written), Some(plan))
    for broken <- Seq("", "1:256", "1:256:flying", "1:256:kernel,x:256:rows") do assertEquals(AttentionPlan.Plan.read(broken), None, broken)
  }

  folder.test("saving a second measurement leaves another writer's newer first measurement alone") { dir =>
    val disk = FileStore(Some(dir))
    def store = MeasureStore(disk, "card")
    val writer = store
    writer("first") = "1"
    store("first") = "2"
    assertEquals(store("first"), Some("2"))
    writer("second") = "3"
    assertEquals(store("second"), Some("3"))
    assertEquals(store("first"), Some("2"))
  }
