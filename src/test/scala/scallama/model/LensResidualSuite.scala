package scallama.model

import scala.util.{Random, Using}
import scallama.MadeUpGguf
import scallama.backend.CpuBackend
import scallama.gguf.GgufFile

class LensResidualSuite extends munit.FunSuite:
  private val inputs = Input.tokens(Array(1, 4, 2))

  private def check(file: GgufFile, weight: String, first: LensTap, stream: Int = 0, lastRow: Boolean = false): Unit =
    val config = ModelConfig.fromGguf(file)
    val taps = for layer <- 0 until config.layers; position <- inputs.indices yield LensTap(layer, position)
    val plan = LensPlan(inputs, taps, top = 10.min(config.vocabSize))

    def read(processor: CpuBackend, observed: LensPlan, rows: Int): Unit =
      Using.resource(processor) { cpu =>
        val model = Transformer(cpu, file, maxBatch = inputs.length, positions = inputs.length)
        Using.resource(model.newSession(inputs.length)) { session =>
          val reading = Lens.read(model)(session, observed, held = 4L * rows * config.layers * config.dim)
          assertEquals(reading.cells.map(cell => LensTap(cell.layer, cell.position)), taps)
        }
      }

    // The second reading visits the same cells in a different order, one position per pass.
    def compare(other: => CpuBackend) = LensResiduals.comparing(config, taps) { store =>
      read(CpuBackend(), plan.copy(residuals = Some(store.save)), rows = inputs.length)
      read(other, plan.copy(residuals = Some(store.compare)), rows = 1)
      val result = store.result
      assertEquals(result.cells.keySet, taps.toSet)
      result
    }

    val clean = compare(CpuBackend())
    assertEquals(clean.first, None)
    for tap <- taps do assertEquals(clean.cells(tap).relative, 0.0, tap)

    val changed = compare(LayerCaptureSuite.Missing(weight, lastRow))
    val found = changed.first.getOrElse(fail(s"missing $weight went unnoticed"))
    assertEquals(found.tap, first)
    assertEquals(found.stream, stream)
    assert(found.relative.isFinite && found.relative > 0, found)
    for tap <- taps.takeWhile(_ != first) do assertEquals(changed.cells(tap).relative, 0.0, tap)

  test("a dense query first affects the second position, where it can choose between keys") {
    SlidingWindowFixture.modelFile(31, everywhere = true, family = "qwen3")(check(_, "blk.2.attn_q.weight", LensTap(2, 1)))
  }

  test("a missing Flint router first affects the experts after the two dense layers") {
    val model = FlintPassSuite.ModelFixture(Random(17))
    MadeUpGguf.withFile(model.metadata, model.tensors)(check(_, "blk.2.ffn_gate_inp.weight", LensTap(2, 0)))
  }

  test("a missing delta output projection first affects the second recurrent layer") {
    RecurrentModelFile.file(delta = true)(check(_, "blk.2.ssm_out.weight", LensTap(2, 0)))
  }

  test("a missing Qwen4 injection row first affects the fourth residual stream") {
    Qwen4File(check(_, "blk.1.hc_ffn_inject.weight", LensTap(1, 0), stream = 3, lastRow = true))
  }

  private def distances(rows: Seq[(Float, Float)]): LensResiduals.Result =
    SlidingWindowFixture.modelFile(31, everywhere = true, family = "qwen3") { file =>
      val config = ModelConfig.fromGguf(file)
      val taps = rows.indices.map(LensTap(_, 0))
      LensResiduals.comparing(config, taps) { store =>
        taps.foreach(t => store.save(t, 0, Array.fill(config.dim)(rows(t.layer)._1)))
        taps.foreach(t => store.compare(t, 0, Array.fill(config.dim)(rows(t.layer)._2)))
        store.result
      }
    }

  test("one observed layer has no neighbours to calibrate it against") {
    val single = distances(Seq(1f -> 0f))
    assertEquals(single.first.map(_.tap), Some(LensTap(0, 0)))
  }

  test("cancellation below the absolute floor cannot hide the next change") {
    val result = distances((0f -> 1e-6f) +: Seq.fill(4)(1f -> 0.8f))
    assertEquals(result.first.map(_.tap), Some(LensTap(1, 0)))
  }

  test("a growing difference after an agreeing prefix does not hide its start") {
    val result = distances(Seq(1f, 0.8f, 0.75f, 0.67f, 0.6f).map(1f -> _))
    assertEquals(result.first.map(_.tap), Some(LensTap(1, 0)))
  }

  test("gradual drift stays below the limit derived from the observed steps") {
    val result = distances(Seq(0.99f, 0.98f, 0.97f, 0.96f, 0.95f).map(1f -> _))
    assertEquals(result.first, None)
  }

  test("an initial rounding difference followed by slower growth is not an unusual first layer") {
    val result = distances((1 to 48).map(l => 1f -> (1 - 0.006 * Math.sqrt(l)).toFloat))
    assertEquals(result.first, None)
  }

  test("a nonfinite state names its location before projecting logits") {
    val error = intercept[LensResiduals.Nonfinite](distances(Seq(1f -> 1f, 1f -> Float.NaN)))
    assertEquals((error.tap, error.stream), (LensTap(1, 0), 0))
  }

  test("table and page locate a missing injection row with the prompt from the command line") {
    import scallama.{Args, Device, Engine, EngineOptions, LensCompare}
    import scallama.backend.KvCacheType
    import java.nio.file.Files
    Qwen4File { file =>
      def load(name: String, settings: EngineOptions): Engine =
        val cpu = settings.device == Device.Cpu
        assertEquals(settings.kvCacheType, if cpu then KvCacheType.Native else KvCacheType.Q8)
        def backend() = if cpu then LayerCaptureSuite.Missing("blk.1.hc_ffn_inject.weight", true) else CpuBackend()
        new Engine(name, GgufFile.open(file.path), _ => None, None, EngineOptions(device = Device.Cpu), makeBackend = Some(() => backend()))

      def run(more: String*): Unit =
        val args = List("--model", file.path.toString, "--raw", "--prompt", "bec", "--backend", "cuda", "--kv-cache", "q8", "--compare", "cpu")
        LensCompare.run(Args.parseFor("lens", args ++ more))(load)
      val out = new java.io.ByteArrayOutputStream
      Console.withOut(out)(run())
      val expected = "First unusual residual change at layer 1, position 0, stream 3"
      assert(out.toString.contains(expected), out.toString)
      val written = new java.io.ByteArrayOutputStream
      Console.withOut(written)(run("--json"))
      val json = ujson.read(written.toString)
      assertEquals((json("first_unusual")("layer").num.toInt, json("first_unusual")("position").num.toInt), (1, 0))
      assert(json("cells").arr.exists(c => c("layer").num == 1 && c("unusual").bool && c("stream").num == 3))
      val page = Files.createTempFile("comparison", ".html")
      try
        run("--html", page.toString)
        val html = Files.readString(page)
        assert(html.contains(expected))
        assert(html.contains("\"selected\":[1,0]"))
        assert(html.contains("\"unusual\":true"))
      finally Files.delete(page)
    }
  }
