package scallama.cuda

import scallama.backend.Heads
import scallama.cuda.AttentionPlan.Way
import scallama.cuda.Calibration.Route
import java.nio.file.Files

/** What is kept on disk between runs: that it comes back as it went, and that what cannot be
  * read is taken for not being there.
  */
class KeptSuite extends munit.FunSuite:
  private val folder = FunFixture[java.nio.file.Path](_ => Files.createTempDirectory("kept"), dir => Files.walk(dir).sorted(java.util.Comparator.reverseOrder()).forEach(Files.delete(_)))

  folder.test("a text is found again under its kind and name, and replaced by a later one") { dir =>
    val kept = Kept(Some(dir.resolve("not/there/yet")))
    assertEquals(kept.text("kernels", "a"), None)
    kept.keep("kernels", "a", "first")
    kept.keep("kernels", "a", "second")
    kept.keep("measured", "a", "another kind")
    assertEquals(kept.text("kernels", "a"), Some("second"))
    assertEquals(Kept(Some(dir.resolve("not/there/yet"))).text("measured", "a"), Some("another kind"))
  }

  folder.test("with no directory, or one that cannot be written, nothing is kept and nothing fails") { dir =>
    val nowhere = Kept(None)
    nowhere.keep("kernels", "a", "text")
    assertEquals(nowhere.text("kernels", "a"), None)
    val file = Files.writeString(dir.resolve("a file"), "in the way")
    val barred = Kept(Some(file))
    barred.keep("kernels", "a", "text")
    assertEquals(barred.text("kernels", "a"), None)
  }

  test("a key names what its parts decide together") {
    assertEquals(Kept.key("a", "bc"), Kept.key("a", "bc"))
    assertNotEquals(Kept.key("a", "bc"), Kept.key("ab", "c"))
    assert(Kept.key("source").matches("[0-9a-f]{32}"))
  }

  folder.test("a benchmark can use saved choices at work without replacing them") { dir =>
    val kept = Kept(Some(dir))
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

  private def trialStore(kept: Kept, file: String, source: String): Remembered =
    val key = KernelCache.trialSources(Map(KernelCache.Input(file) -> true), CompileTarget(8, 6), "13.1", None)(name => if name == file then source else name)
    Remembered(kept, key)

  folder.test("editing only kernel comments requires new timings and leaves the original timings intact") { dir =>
    val kept = Kept(Some(dir))
    val times = Calibration.measure((r, _) => Some(if r == Route.Tiled then 1.0 else 2.0))
    val original = "int value = 2;"
    trialStore(kept, "kernels.cu", original)("trial") = times.written
    val edited = "// more detail\nint /* in words */ value = 2; // trailing\n/* end */"
    assertEquals(trialStore(kept, "kernels.cu", edited)("trial"), None)
    assertEquals(trialStore(kept, "kernels.cu", original)("trial").flatMap(Calibration.Measured.read), Some(times))
  }

  for file <- Seq("kv_q8.cu", "experts.cu") do
    folder.test(s"changing code in $file drops saved timings") { dir =>
      val kept = Kept(Some(dir))
      val old = Calibration.measure((_, n) => Some(n * 0.25), most = 12)
      trialStore(kept, file, "int value = 2;")("trial") = old.written
      assertEquals(trialStore(kept, file, "int value = 3;")("trial"), None)
    }

  folder.test("measurements are remembered by device and by what was measured") { dir =>
    val kept  = Kept(Some(dir))
    val first = Remembered(kept, "one card, these kernels")
    assertEquals(first("product Q4_K 128 256 1024"), None)
    first("product Q4_K 128 256 1024") = "0.5;12:-;rows:12:0.25"
    val again = Remembered(kept, "one card, these kernels")
    assertEquals(again("product Q4_K 128 256 1024"), Some("0.5;12:-;rows:12:0.25"))
    // Other kernels, or another card, have measurements of their own.
    assertEquals(Remembered(kept, "one card, other kernels")("product Q4_K 128 256 1024"), None)
  }

  // A plan as an earlier trial kept it, under the name that trial gave it: the first load
  // measures again, and the next reuses what that load measured.
  private def measuredAgainOnce(dir: java.nio.file.Path, earlier: String): Unit =
    val kept = Kept(Some(dir))
    def store = Remembered(kept, "device")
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

  folder.test("paged Q8 trials are private until saved and independent records survive concurrent writers") { dir =>
    val file = Files.writeString(dir.resolve("model"), "weights")
    val heads = Seq(scallama.backend.Heads(4, 2, 64, Int.MaxValue))
    def load(kernels: String = "kernels", device: String = "GPU-0") =
      val plan = PagedQ8(Kept(Some(dir)), kernels, device)
      plan.configure(file, heads, 4, 1024)
      plan
    val first = load()
    val second = load()
    assert(first.select(4, 400, direct = true))
    assert(!load().hasDirect(4))
    assert(first.select(4, 400, direct = true, keep = true))
    assert(second.select(2, 150, direct = true, keep = true))
    assert(load().direct(4, 256) && load().direct(2, 128))
    assert(!load(device = "GPU-1").hasDirect(4) && !load("other kernels").hasDirect(4))
    assert(!first.select(1, 400, direct = true) && !first.select(4, 64, direct = true))
    assert(first.select(4, 400, direct = false, keep = true))
    assert(!load().hasDirect(4) && load().hasDirect(2))
    Files.writeString(file, "replacement weights")
    assert(!load().hasDirect(2))
  }

  folder.test("a paged Q8 mismatch displaces a saved direct route even if the next comparison is disturbed") { dir =>
    val file = Files.writeString(dir.resolve("model"), "weights")
    def load() =
      val plan = PagedQ8(Kept(Some(dir)), "kernels", "GPU-0")
      plan.configure(file, Seq(Heads(4, 2, 32, Int.MaxValue)), 2, 1024)
      plan
    val plan = load()
    assert(plan.select(2, 400, direct = true, keep = true))
    assert(plan.select(2, 150, direct = true, keep = true))
    assert(load().direct(2, 256))
    val results = Iterator(1f, 2f, 1f, 1f)
    scallama.TunePaged.choose(plan, 2, 400, 1, _ => ())(_ => (), _ => Seq(Array(results.next()), Array(1f))) { _ =>
      throw scallama.backend.TrialReading.Disturbed("clock")
    }
    assert(!load().direct(2, 256))
    assert(load().direct(2, 128))
    assert(results.hasNext, "continued to the shared prefix after a mismatch")
    assert(plan.select(2, 400, direct = true, keep = true))
    val shared = Iterator(1f, 1f, 0.0f, -0.0f)
    def report(line: String): Unit = if line.endsWith("match = false") then throw IllegalStateException("stopped while reporting")
    intercept[IllegalStateException] {
      scallama.TunePaged.choose(plan, 2, 400, 1, report)(_ => (), _ => Seq(Array(shared.next()), Array(1f)))(_ => true)
    }
    assert(!load().direct(2, 256))
  }

  folder.test("a clean paged comparison cannot save timings of default products") { dir =>
    val file = Files.writeString(dir.resolve("model"), "weights")
    def load() =
      val plan = PagedQ8(Kept(Some(dir)), "kernels", "GPU-0")
      plan.configure(file, Seq(Heads(4, 2, 32, Int.MaxValue)), 2, 1024)
      plan
    val basis = scallama.backend.TrialReading.Result((), Some("missing product timings"))
    scallama.TunePaged.choose(load(), 2, 400, 1, _ => (), basis)(_ => (), _ => Seq(Array(1f), Array(1f)))(_ => true)
    assert(!load().direct(2, 256))
  }

  folder.test("a saved paged Q8 route is read only as the whole known word") { dir =>
    val file = Files.writeString(dir.resolve("model"), "weights")
    val heads = Seq(scallama.backend.Heads(4, 2, 64, Int.MaxValue))
    def load() =
      val plan = PagedQ8(Kept(Some(dir)), "kernels", "GPU-0")
      plan.configure(file, heads, 4, 1024)
      plan
    assert(load().select(4, 400, direct = true, keep = true))
    val key = Kept.key("paged-q8-v2", "kernels", "GPU-0", file.toRealPath().toString, Files.size(file).toString, Files.getLastModifiedTime(file).toString)
    val record = dir.resolve("paged-q8").resolve(s"$key-4-256")
    assert(Files.isRegularFile(record), s"the tuner wrote no record at $record")
    assert(load().direct(4, 256))
    // A word that merely contains "direct" is no record: it must not choose the direct route.
    Files.writeString(record, "indirect")
    assert(!load().hasDirect(4), "an indirect record chose the direct route")
    Files.writeString(record, "direct")
    assert(load().direct(4, 256))
    Files.writeString(record, "gather")
    assert(!load().hasDirect(4))
    Files.writeString(record, "direct\n")
    assert(!load().hasDirect(4), "a record with more than the word chose the direct route")
    assertEquals(PagedQ8.saved("direct"), Some(true))
    assertEquals(PagedQ8.saved("gather"), Some(false))
    for other <- Seq("indirect", "Direct", "direct\n", "gather direct", "") do
      assertEquals(PagedQ8.saved(other), None, other)
  }

  test("a plan for attention comes back as it was written") {
    val plan = AttentionPlan.measure((way, rows, reach) => Some(way match
      case Way.Rows     => rows * (0.01 + reach * 2e-5)
      case Way.Products => 0.2 + rows * reach * 1.2e-6
      case Way.Kernel   => 0.01 + Math.max(rows, 64) * reach * 3e-7), mostRows = 1024, mostReach = 8192)
    assertEquals(AttentionPlan.Plan.read(plan.written), Some(plan))
    for broken <- Seq("", "1:256", "1:256:flying", "1:256:kernel,x:256:rows") do assertEquals(AttentionPlan.Plan.read(broken), None, broken)
  }

  test("the Q8 margin keeps the measured A4000 small-model win and rejects marginal or split trials") {
    def selected(pairs: (Double, Double)*) = pairs.forall((a, b) => scallama.TunePaged.winsBoth(1.0, a, b, 1.0))
    assert(selected(1.384 -> 1.347, 1.318 -> 1.271))
    assert(!selected(0.946 -> 0.943, 0.999 -> 1.002))
    assert(!selected(1.050 -> 1.062, 1.039 -> 1.043))
    assert(!selected(1.043 -> 1.047, 1.034 -> 1.056))
    assert(!selected(1.05 -> 1.05, 1.10 -> 1.10))
  }

  folder.test("saving a second batch shape leaves another writer's newer first shape alone") { dir =>
    import Calibration.Route
    val disk = Kept(Some(dir))
    def store = Remembered(disk, "batch")
    val first = Products.Shape(scallama.gguf.GgmlType.Q4_K, 1024, 2048)
    val second = first.copy(rows = 2048)
    val routes = BatchRoutes(Some(store))
    routes.take(first, 16, Route.RowWise)
    routes.keep()
    store(BatchRoutes.kept(first, 16)) = Route.Float16.name
    assertEquals(store(BatchRoutes.kept(first, 16)), Some(Route.Float16.name))
    routes.take(second, 16, Route.Laid)
    routes.keep()
    assertEquals(store(BatchRoutes.kept(second, 16)), Some(Route.Laid.name))
    assertEquals(store(BatchRoutes.kept(first, 16)), Some(Route.Float16.name))
  }
